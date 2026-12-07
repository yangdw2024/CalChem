//! Molecular cavity construction using interlocking Bondi van der Waals spheres and
//! Lebedev-Laikov spherical tessellation.

use calchem_dft::lebedev::LebedevDegree;
use calchem_model::{Molecule, BOHR_TO_ANGSTROM};
use serde::{Deserialize, Serialize};

/// Supported Lebedev angular grid orders for cavity boundary discretization.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum CavityLebedevOrder {
    /// 26 points per atomic sphere.
    N26,
    /// 50 points per atomic sphere (standard default).
    N50,
    /// 110 points per atomic sphere (high angular precision).
    N110,
    /// 194 points per atomic sphere.
    N194,
    /// 302 points per atomic sphere.
    N302,
}

impl Default for CavityLebedevOrder {
    fn default() -> Self {
        Self::N50
    }
}

impl From<CavityLebedevOrder> for LebedevDegree {
    fn from(order: CavityLebedevOrder) -> Self {
        match order {
            CavityLebedevOrder::N26 => LebedevDegree::N26,
            CavityLebedevOrder::N50 => LebedevDegree::N50,
            CavityLebedevOrder::N110 => LebedevDegree::N110,
            CavityLebedevOrder::N194 => LebedevDegree::N194,
            CavityLebedevOrder::N302 => LebedevDegree::N302,
        }
    }
}

/// Bondi (1964) van der Waals radii in Angstroms.
pub fn bondi_vdw_radius(atomic_number: u8) -> f64 {
    match atomic_number {
        1 => 1.20,  // H
        2 => 1.40,  // He
        3 => 1.82,  // Li
        4 => 1.53,  // Be
        5 => 1.92,  // B
        6 => 1.70,  // C
        7 => 1.55,  // N
        8 => 1.52,  // O
        9 => 1.47,  // F
        10 => 1.54, // Ne
        11 => 2.27, // Na
        12 => 1.73, // Mg
        13 => 1.84, // Al
        14 => 2.10, // Si
        15 => 1.80, // P
        16 => 1.80, // S
        17 => 1.75, // Cl
        18 => 1.88, // Ar
        19 => 2.75, // K
        20 => 2.31, // Ca
        35 => 1.85, // Br
        53 => 1.98, // I
        _ => 2.00,  // General heavy default
    }
}

/// Cavity atomic radii definition mode.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub enum CavityRadiiMode {
    /// Bondi vdW radii scaled by `scaling_factor` + `probe_radius_angstrom` (standard C-PCM / COSMO / IEF-PCM).
    BondiScaled,
    /// Unscaled SMD intrinsic Coulomb radii (Marenich-Cramer-Truhlar 2009 Eq. 16).
    SmdIntrinsic { alpha: f64 },
    /// Mantina/Bondi vdW radii + 0.40 Angstrom solvent probe radius (for SMD CDS SASA).
    SmdSasa,
}

impl Default for CavityRadiiMode {
    fn default() -> Self {
        Self::BondiScaled
    }
}

/// SMD (Marenich-Cramer-Truhlar 2009, Eq. 16) intrinsic Coulomb radii in Angstroms.
pub fn smd_intrinsic_radius(atomic_number: u8, alpha: f64) -> f64 {
    match atomic_number {
        1 => 1.20,  // H
        6 => 1.85,  // C
        7 => 1.89,  // N
        8 => {
            if alpha >= 0.43 {
                1.52
            } else {
                1.52 + 1.8 * (0.43 - alpha)
            }
        }
        9 => 1.73,  // F
        14 => 2.47, // Si
        15 => 2.12, // P
        16 => 2.49, // S
        17 => 2.38, // Cl
        35 => 3.06, // Br (SMD 2009)
        53 => 3.32, // I (SMD 2009)
        _ => bondi_vdw_radius(atomic_number),
    }
}

/// Options controlling cavity geometry and tessellation density.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct CavityOptions {
    /// Scaling multiplier applied to atomic vdW radii (standard COSMO/C-PCM default = 1.20).
    pub scaling_factor: f64,
    /// Lebedev quadrature rule applied on each atomic sphere.
    pub lebedev_order: CavityLebedevOrder,
    /// Solvent probe radius (Angstrom). Default 0.0 for vdW/solvent cavity; >0 for SAS.
    pub probe_radius_angstrom: f64,
    /// Overlap exclusion tolerance in Bohr (default 1e-5).
    pub exclusion_tol_bohr: f64,
    /// Radii selection mode (BondiScaled by default, or SmdIntrinsic / SmdSasa).
    #[serde(default)]
    pub radii_mode: CavityRadiiMode,
}

impl Default for CavityOptions {
    fn default() -> Self {
        Self {
            scaling_factor: 1.20,
            lebedev_order: CavityLebedevOrder::N50,
            probe_radius_angstrom: 0.0,
            exclusion_tol_bohr: 1e-5,
            radii_mode: CavityRadiiMode::BondiScaled,
        }
    }
}

/// Half-width (Bohr) of the C^2 SwiG/York-Karplus sphere-intersection switching window.
pub const SWIG_HALF_WIDTH_BOHR: f64 = 0.05;

/// Minimum switching factor `F_k` retained in the active cavity boundary.
pub const SWIG_KEEP_THRESHOLD: f64 = 1e-8;

/// Evaluates the C^2 quintic SwiG switching function `f(r)` and `df/dr` across
/// `[r_j - delta, r_j + delta]`: `f(x) = x^3 (10 - 15x + 6x^2)`.
#[inline]
pub fn swig_switch_and_deriv(r: f64, r_j: f64, delta: f64) -> (f64, f64) {
    let r_lo = r_j - delta;
    let r_hi = r_j + delta;
    if r <= r_lo {
        (0.0, 0.0)
    } else if r >= r_hi {
        (1.0, 0.0)
    } else {
        let inv_w = 1.0 / (2.0 * delta);
        let x = (r - r_lo) * inv_w;
        let x2 = x * x;
        let x3 = x2 * x;
        let f = x3 * (10.0 - 15.0 * x + 6.0 * x2);
        let omx = 1.0 - x;
        let df_dr = 30.0 * x2 * omx * omx * inv_w;
        (f, df_dr)
    }
}

/// Single surface element (tessera) on the molecular cavity boundary.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct Tessera {
    /// Cartesian position of the tessera center (Bohr).
    pub position_bohr: [f64; 3],
    /// Outward unit normal vector.
    pub normal: [f64; 3],
    /// Effective switched surface area of this tessera `a_k = w_k * R_i^2 * F_k` (Bohr^2).
    pub area_bohr2: f64,
    /// Unswitched Lebedev surface area `a_k^(0) = w_k * R_i^2` (Bohr^2).
    #[serde(default)]
    pub unswitched_area_bohr2: f64,
    /// Smooth SwiG switching factor `F_k in (0, 1]`.
    #[serde(default)]
    pub switching_factor: f64,
    /// Radius of the parent atomic sphere (Bohr).
    #[serde(default)]
    pub radius_bohr: f64,
    /// Index of the parent atom whose sphere generated this tessera.
    pub atom_index: usize,
}

/// Discretized molecular boundary cavity.
#[derive(Debug, Clone, PartialEq, Serialize, Deserialize)]
pub struct MolecularCavity {
    /// Collection of exposed boundary tesserae.
    pub tesserae: Vec<Tessera>,
    /// Total cavity surface area in atomic units (Bohr^2).
    pub total_area_bohr2: f64,
    /// Total cavity surface area in Angstrom^2.
    pub total_area_angstrom2: f64,
    /// Solvent-accessible surface area per atom (Angstrom^2).
    pub atomic_areas_angstrom2: Vec<f64>,
    /// Effective sphere radii per atom (Bohr) used to construct the cavity.
    #[serde(default)]
    pub radii_bohr: Vec<f64>,
}

impl MolecularCavity {
    /// Builds the molecular cavity by placing Lebedev-tessellated spheres on each atom
    /// and applying smooth C^2 York-Karplus / SwiG sphere-intersection switching.
    pub fn build(mol: &Molecule, opts: &CavityOptions) -> Self {
        let n_atoms = mol.atoms.len();
        let angstrom_to_bohr = 1.0 / BOHR_TO_ANGSTROM;

        // Compute effective sphere radii in Bohr for all atoms
        let radii_bohr: Vec<f64> = mol
            .atoms
            .iter()
            .map(|a| {
                let r_ang = match opts.radii_mode {
                    CavityRadiiMode::BondiScaled => {
                        opts.scaling_factor * bondi_vdw_radius(a.z) + opts.probe_radius_angstrom
                    }
                    CavityRadiiMode::SmdIntrinsic { alpha } => smd_intrinsic_radius(a.z, alpha),
                    CavityRadiiMode::SmdSasa => bondi_vdw_radius(a.z) + 0.40,
                };
                r_ang * angstrom_to_bohr
            })
            .collect();

        let deg: LebedevDegree = opts.lebedev_order.into();
        let lebedev_points = deg.points();
        let mut tesserae = Vec::new();
        let mut atomic_areas_bohr2 = vec![0.0f64; n_atoms];

        for (i, atom) in mol.atoms.iter().enumerate() {
            let r_i = radii_bohr[i];
            let c_i = atom.position_bohr;
            let r_i2 = r_i * r_i;

            for &(u, w) in lebedev_points {
                let s = [
                    c_i[0] + r_i * u[0],
                    c_i[1] + r_i * u[1],
                    c_i[2] + r_i * u[2],
                ];
                let unswitched_area = w * r_i2;

                let mut f_prod = 1.0f64;
                for (j, other_atom) in mol.atoms.iter().enumerate() {
                    if i == j {
                        continue;
                    }
                    let c_j = other_atom.position_bohr;
                    let r_j = radii_bohr[j];
                    let dx = s[0] - c_j[0];
                    let dy = s[1] - c_j[1];
                    let dz = s[2] - c_j[2];
                    let dist = (dx * dx + dy * dy + dz * dz).sqrt();
                    let (f_ij, _) = swig_switch_and_deriv(dist, r_j, SWIG_HALF_WIDTH_BOHR);
                    f_prod *= f_ij;
                    if f_prod <= SWIG_KEEP_THRESHOLD {
                        break;
                    }
                }

                if f_prod > SWIG_KEEP_THRESHOLD {
                    let area = unswitched_area * f_prod;
                    tesserae.push(Tessera {
                        position_bohr: s,
                        normal: u,
                        area_bohr2: area,
                        unswitched_area_bohr2: unswitched_area,
                        switching_factor: f_prod,
                        radius_bohr: r_i,
                        atom_index: i,
                    });
                    atomic_areas_bohr2[i] += area;
                }
            }
        }

        let total_area_bohr2: f64 = tesserae.iter().map(|t| t.area_bohr2).sum();
        let bohr2_to_angstrom2 = BOHR_TO_ANGSTROM * BOHR_TO_ANGSTROM;
        let total_area_angstrom2 = total_area_bohr2 * bohr2_to_angstrom2;
        let atomic_areas_angstrom2: Vec<f64> = atomic_areas_bohr2
            .iter()
            .map(|&a| a * bohr2_to_angstrom2)
            .collect();

        Self {
            tesserae,
            total_area_bohr2,
            total_area_angstrom2,
            atomic_areas_angstrom2,
            radii_bohr,
        }
    }

    /// Accumulates `coeff * (1 / F_k) * (d F_k / d R_A)` onto `grad` for tessera `k`.
    /// Note that `d a_k / d R_A = a_k * (1 / F_k) * (d F_k / d R_A)` and
    /// `d S_{kk} / d R_A = -S_{kk} * (1 / F_k) * (d F_k / d R_A)`.
    pub fn accumulate_switching_log_grad(
        &self,
        mol: &Molecule,
        tess_idx: usize,
        coeff: f64,
        grad: &mut [[f64; 3]],
    ) {
        if coeff == 0.0 {
            return;
        }
        let t = &self.tesserae[tess_idx];
        let i = t.atom_index;
        let s = t.position_bohr;
        for (j, other_atom) in mol.atoms.iter().enumerate() {
            if i == j {
                continue;
            }
            let c_j = other_atom.position_bohr;
            let r_j = self.radii_bohr[j];
            let dx = s[0] - c_j[0];
            let dy = s[1] - c_j[1];
            let dz = s[2] - c_j[2];
            let dist = (dx * dx + dy * dy + dz * dz).sqrt();
            if dist <= r_j - SWIG_HALF_WIDTH_BOHR || dist >= r_j + SWIG_HALF_WIDTH_BOHR {
                continue;
            }
            let (f_ij, df_dr) = swig_switch_and_deriv(dist, r_j, SWIG_HALF_WIDTH_BOHR);
            if f_ij > 1e-15 && dist > 1e-12 {
                let scale = coeff * (df_dr / f_ij) / dist;
                let gx = scale * dx;
                let gy = scale * dy;
                let gz = scale * dz;
                grad[i][0] += gx;
                grad[i][1] += gy;
                grad[i][2] += gz;
                grad[j][0] -= gx;
                grad[j][1] -= gy;
                grad[j][2] -= gz;
            }
        }
    }

    /// Number of exposed surface tesserae.
    pub fn n_tesserae(&self) -> usize {
        self.tesserae.len()
    }
}
