//! Non-self-consistent electronic band-structure interpolation (`L-G-X-U-K-G`, etc.)
//! and Gaussian-broadened total DOS / atom- & angular-momentum-projected PDOS.

use crate::pbc::vxc::{eval_pbc_vxc_from_cache, PbcGridDensityCache};
use crate::pbc::{BandLabelOut, BandStructureResult, DosResult, PbcKpointData};
use calchem_basis::BasisSet;
use calchem_dft::{GridPoint, XcFunctional};
use calchem_int::pbc::one_electron::assemble_vnuc_lr_k;
use calchem_int::pbc::rsgdf::RsgdfEngine;
use calchem_model::{build_band_path, CalcError, KPoint, PeriodicCell};
use calchem_tensor::{c64, cmatmul, cmatmul_aherm_b, eigh_herm, herm_canonical_ortho, CMatrix2D};
use rayon::prelude::*;
use std::collections::BTreeMap;

const HARTREE_TO_EV: f64 = 27.211_386_245_988;

/// Computes the band structure along `path_spec` using the converged real-space / reciprocal-space
/// electrostatic density (`v_p` auxiliary Coulomb coefficients) and cached XC potential.
///
/// For pure DFT (`SVWN5`, `BLYP`, `PBE`, `r2SCAN`), this is 100% exact non-self-consistent
/// Kohn–Sham band interpolation. For exact-exchange hybrids (`KRHF`, `B3LYP`, `PBE0`, `HSE06`),
/// it also builds the exact exchange matrix `K(k_path)` on the fly via the converged occupied
/// states on the SCF k-mesh!
#[allow(clippy::too_many_arguments)]
pub fn compute_band_structure(
    cell: &PeriodicCell,
    basis: &BasisSet,
    rsgdf: &RsgdfEngine,
    p_scf_k: &[CMatrix2D],
    c_occ_scf_k: &[CMatrix2D],
    vxc_cache: Option<&PbcGridDensityCache>,
    grid: &[GridPoint],
    xc: Option<XcFunctional>,
    path_spec: &str,
    npts_per_seg: usize,
    n_occ_per_k: usize,
    fermi_ev: f64,
    lindep_thresh: f64,
) -> Result<BandStructureResult, CalcError> {
    let band_path = build_band_path(cell, path_spec, npts_per_seg)?;
    let n_ao = basis.n_ao;
    let n_ao2 = n_ao * n_ao;
    let n_k_path = band_path.kpoints.len();
    let active_all = vec![true; rsgdf.ls_ao.len()];

    // For pure DFT, V_eff = T(k) + V_nuc(k) + J(k) + V_xc(k).
    let vxc_path = if let (Some(f), Some(cache)) = (xc, vxc_cache) {
        Some(eval_pbc_vxc_from_cache(
            basis,
            &rsgdf.ls_ao,
            &band_path.kpoints,
            grid,
            cache,
            f.is_gga(),
            f.is_meta_gga(),
        ))
    } else {
        None
    };

    // Exact Bloch J(k_path) via contracted auxiliary Coulomb coefficients (exact even from Gamma!)
    let s_path: Vec<CMatrix2D> = band_path
        .kpoints
        .iter()
        .map(|kp| rsgdf.one_e.overlap_k(kp))
        .collect();
    let j_path = rsgdf.build_j_k_for_path(basis, p_scf_k, &band_path.kpoints, &s_path);

    let exx = xc.map_or(1.0, |f| f.exact_exchange_fraction());
    let k_scf_opt = if exx.abs() > 1e-15 {
        Some(rsgdf.build_k_all_k(c_occ_scf_k, p_scf_k, true))
    } else {
        None
    };

    // Symmetric Wigner-Seitz BvK Fourier interpolation helper for exact-exchange K(k_path)
    // (splits boundary cells ±N/2 evenly with weight 1/mult so interpolation is strictly Hermitian
    // and smooth with zero sawtooth discontinuity across Brillouin-zone faces).
    let interp_k = |mats_scf: &[CMatrix2D], kp: &KPoint| -> CMatrix2D {
        let dims = rsgdf.kmesh_dims;
        let mut out = CMatrix2D::zeros(n_ao, n_ao);
        let range_for = |n: usize| -> Vec<(i32, f64)> {
            let h = (n / 2) as i32;
            if n.is_multiple_of(2) {
                (-h..=h)
                    .map(|s| (s, if s == -h || s == h { 0.5 } else { 1.0 }))
                    .collect()
            } else {
                (-h..=h).map(|s| (s, 1.0)).collect()
            }
        };
        let r0s = range_for(dims[0]);
        let r1s = range_for(dims[1]);
        let r2s = range_for(dims[2]);
        for &(s0, w0) in &r0s {
            for &(s1, w1) in &r1s {
                for &(s2, w2) in &r2s {
                    let w_ws = w0 * w1 * w2;
                    let ang_path = 2.0
                        * std::f64::consts::PI
                        * ((s0 as f64) * kp.frac[0]
                            + (s1 as f64) * kp.frac[1]
                            + (s2 as f64) * kp.frac[2]);
                    let ph_path = c64::new(w_ws * ang_path.cos(), w_ws * ang_path.sin());
                    let mut m_r = CMatrix2D::zeros(n_ao, n_ao);
                    for (ik, ks) in rsgdf.kmesh.iter().enumerate() {
                        let ang_s = -2.0
                            * std::f64::consts::PI
                            * ((s0 as f64) * ks.frac[0]
                                + (s1 as f64) * ks.frac[1]
                                + (s2 as f64) * ks.frac[2]);
                        let w_ph = c64::new(ks.weight * ang_s.cos(), ks.weight * ang_s.sin());
                        let src = &mats_scf[ik];
                        for i in 0..n_ao2 {
                            m_r.data[i] += w_ph * src.data[i];
                        }
                    }
                    for i in 0..n_ao2 {
                        out.data[i] += ph_path * m_r.data[i];
                    }
                }
            }
        }
        out.symmetrize_herm();
        out
    };

    let bands_ev: Vec<Vec<f64>> = (0..n_k_path)
        .into_par_iter()
        .map(|ik| -> Result<Vec<f64>, CalcError> {
            let kp = &band_path.kpoints[ik];
            let s_k = &s_path[ik];
            let t_k = rsgdf.one_e.kinetic_k(kp);
            let mut v_nuc = calchem_int::pbc::one_electron::bloch_sum(
                &rsgdf.ls_ao,
                &rsgdf.one_e.v_sr_t,
                &active_all,
                n_ao,
                kp.cart_bohr_inv,
            );
            let v_lr = assemble_vnuc_lr_k(
                cell,
                basis,
                &rsgdf.ls_ao,
                &rsgdf.one_e.active_t,
                &rsgdf.g_vecs,
                &rsgdf.g_sq,
                rsgdf.omega,
                kp.cart_bohr_inv,
                s_k,
            );
            for i in 0..n_ao2 {
                v_nuc.data[i] += v_lr.data[i];
            }
            let j_k = &j_path[ik];
            let mut f_k = CMatrix2D::zeros(n_ao, n_ao);
            for i in 0..n_ao2 {
                f_k.data[i] = t_k.data[i] + v_nuc.data[i] + j_k.data[i];
            }
            if let Some(ref vxc_p) = vxc_path {
                for i in 0..n_ao2 {
                    f_k.data[i] += vxc_p[ik].data[i];
                }
            }
            if let Some(ref k_scf) = k_scf_opt {
                let k_k = interp_k(k_scf, kp);
                let hc = -0.5 * exx;
                for i in 0..n_ao2 {
                    f_k.data[i].re += hc * k_k.data[i].re;
                    f_k.data[i].im += hc * k_k.data[i].im;
                }
            }
            f_k.symmetrize_herm();
            let (x_k, _) = herm_canonical_ortho(s_k, lindep_thresh.max(1e-10))?;
            let mut f_o = cmatmul_aherm_b(&x_k, &cmatmul(&f_k, &x_k));
            f_o.symmetrize_herm();
            let eig = eigh_herm(&f_o)?;
            Ok(eig.eigenvalues.into_iter().map(|e| e * HARTREE_TO_EV).collect())
        })
        .collect::<Result<Vec<_>, CalcError>>()?;

    // Extract VBM, CBM, direct gap, indirect gap, and valence/conduction bandwidths
    let mut vbm_ev = f64::NEG_INFINITY;
    let mut vbm_min_ev = f64::INFINITY;
    let mut cbm_ev = f64::INFINITY;
    let mut cbm_max_ev = f64::NEG_INFINITY;
    let mut vbm_k = [0.0; 3];
    let mut cbm_k = [0.0; 3];
    let mut direct_gap_ev = f64::INFINITY;

    for (ik, evs) in bands_ev.iter().enumerate() {
        if n_occ_per_k > 0 && n_occ_per_k <= evs.len() {
            let v = evs[n_occ_per_k - 1];
            if v > vbm_ev {
                vbm_ev = v;
                vbm_k = band_path.kpoints[ik].frac;
            }
            if v < vbm_min_ev {
                vbm_min_ev = v;
            }
            if n_occ_per_k < evs.len() {
                let c = evs[n_occ_per_k];
                if c < cbm_ev {
                    cbm_ev = c;
                    cbm_k = band_path.kpoints[ik].frac;
                }
                if c > cbm_max_ev {
                    cbm_max_ev = c;
                }
                let dg = c - v;
                if dg < direct_gap_ev {
                    direct_gap_ev = dg;
                }
            }
        }
    }
    let indirect_gap_ev = if cbm_ev.is_finite() && vbm_ev.is_finite() {
        cbm_ev - vbm_ev
    } else {
        0.0
    };
    let valence_bandwidth_ev = if vbm_ev.is_finite() && vbm_min_ev.is_finite() {
        (vbm_ev - vbm_min_ev).max(0.0)
    } else {
        0.0
    };
    let conduction_bandwidth_ev = if cbm_ev.is_finite() && cbm_max_ev.is_finite() {
        (cbm_max_ev - cbm_ev).max(0.0)
    } else {
        0.0
    };

    let labels = band_path
        .labels
        .into_iter()
        .map(|l| BandLabelOut {
            label: l.label,
            frac: l.frac,
            index: l.index,
            dist_bohr_inv: l.dist_bohr_inv,
        })
        .collect();

    Ok(BandStructureResult {
        path_str: path_spec.to_string(),
        distances_bohr_inv: band_path.distances_bohr_inv,
        kpoints_frac: band_path.kpoints.iter().map(|k| k.frac).collect(),
        labels,
        bands_ev,
        fermi_ev,
        vbm_ev,
        cbm_ev,
        vbm_k_frac: vbm_k,
        cbm_k_frac: cbm_k,
        direct_gap_ev: if direct_gap_ev.is_finite() { direct_gap_ev } else { 0.0 },
        indirect_gap_ev,
        valence_bandwidth_ev,
        conduction_bandwidth_ev,
    })
}

/// Computes Gaussian-broadened total DOS and Mulliken-projected element / angular-momentum PDOS.
pub fn compute_dos(
    cell: &PeriodicCell,
    basis: &BasisSet,
    kpoint_data: &[PbcKpointData],
    c_all_k: &[CMatrix2D],
    s_all_k: &[CMatrix2D],
    fermi_ev: f64,
    sigma_ev: f64,
    n_pts: usize,
) -> DosResult {
    let sigma = sigma_ev.max(0.02);
    let n_pts = n_pts.max(50);
    let n_ao = basis.n_ao;

    let mut e_min = f64::INFINITY;
    let mut e_max = f64::NEG_INFINITY;
    for kd in kpoint_data {
        for &e in &kd.energies_hartree {
            let ev = e * HARTREE_TO_EV;
            if ev < e_min {
                e_min = ev;
            }
            if ev > e_max {
                e_max = ev;
            }
        }
    }
    e_min = (e_min - 2.0).max(fermi_ev - 25.0);
    e_max = (e_max + 2.0).min(fermi_ev + 20.0);
    let de = (e_max - e_min) / ((n_pts - 1) as f64);
    let energies_ev: Vec<f64> = (0..n_pts).map(|i| e_min + (i as f64) * de).collect();

    // Map each AO index to element symbol and angular-momentum label (s/p/d/f/g)
    let mut ao_elem = Vec::with_capacity(n_ao);
    let mut ao_l = Vec::with_capacity(n_ao);
    let mut elem_set = std::collections::BTreeSet::new();
    let mut l_set = std::collections::BTreeSet::new();
    for sh in &basis.shells {
        let sym = cell.molecule.atoms[sh.atom_index].symbol.clone();
        let l_lbl = match sh.shell_type.angular_momentum() {
            0 => "s",
            1 => "p",
            2 => "d",
            3 => "f",
            _ => "g",
        }
        .to_string();
        elem_set.insert(sym.clone());
        l_set.insert(l_lbl.clone());
        for _ in 0..sh.n_functions() {
            ao_elem.push(sym.clone());
            ao_l.push(l_lbl.clone());
        }
    }

    let mut total_dos = vec![0.0f64; n_pts];
    let mut pdos_by_element: BTreeMap<String, Vec<f64>> = elem_set
        .into_iter()
        .map(|s| (s, vec![0.0f64; n_pts]))
        .collect();
    let mut pdos_by_l: BTreeMap<String, Vec<f64>> = l_set
        .into_iter()
        .map(|s| (s, vec![0.0f64; n_pts]))
        .collect();

    let norm_pref = 1.0 / (sigma * (2.0 * std::f64::consts::PI).sqrt());
    let inv_2sig2 = 0.5 / (sigma * sigma);

    for (ik, kd) in kpoint_data.iter().enumerate() {
        let wk = kd.weight;
        let c_mat = &c_all_k[ik];
        let s_mat = &s_all_k[ik];
        let sc = cmatmul(s_mat, c_mat);
        let n_mo = c_mat.cols;
        for m in 0..n_mo {
            let e_ev = kd.energies_hartree[m] * HARTREE_TO_EV;
            // Mulliken weights per AO for state (k, m)
            for (ie, &ee) in energies_ev.iter().enumerate() {
                let d = ee - e_ev;
                if d.abs() > 5.0 * sigma {
                    continue;
                }
                let g = norm_pref * (-d * d * inv_2sig2).exp() * wk * 2.0; // spin factor 2
                total_dos[ie] += g;
                for mu in 0..n_ao {
                    let w_mu = (c_mat.get(mu, m).conj() * sc.get(mu, m)).re;
                    if let Some(arr) = pdos_by_element.get_mut(&ao_elem[mu]) {
                        arr[ie] += g * w_mu;
                    }
                    if let Some(arr) = pdos_by_l.get_mut(&ao_l[mu]) {
                        arr[ie] += g * w_mu;
                    }
                }
            }
        }
    }

    DosResult {
        energies_ev,
        total_dos,
        pdos_by_element,
        pdos_by_l,
        fermi_ev,
        sigma_ev: sigma,
    }
}
