use super::Reference;
use calchem_basis::BasisSet;
use calchem_dft::{GridLevel, MolecularGrid, XcFunctional};
use calchem_model::{
    CalcError, Molecule, PointCharge, ScfOptions, ScfSummary, ScfWavefunction, UhfWavefunction,
};
use calchem_scf::{InitialGuess, ScfReusableEngines};

/// Owns the converged orbitals, quadrature grid, and reusable 2e engines for one geometry.
pub enum GasPoint {
    Restricted(ScfWavefunction, Option<(XcFunctional, MolecularGrid)>, ScfReusableEngines),
    Unrestricted(UhfWavefunction, Option<(XcFunctional, MolecularGrid)>, ScfReusableEngines),
}

impl GasPoint {
    pub fn solve(mol: &Molecule, bs: &BasisSet, reference: Reference, level: GridLevel, opts: &ScfOptions) -> Result<Self, CalcError> {
        Self::solve_with_guess_and_charges(mol, bs, reference, level, opts, None, &[])
    }

    pub fn solve_with_guess(
        mol: &Molecule,
        bs: &BasisSet,
        reference: Reference,
        level: GridLevel,
        opts: &ScfOptions,
        guess: Option<&InitialGuess>,
    ) -> Result<Self, CalcError> {
        Self::solve_with_guess_and_charges(mol, bs, reference, level, opts, guess, &[])
    }

    pub fn solve_with_guess_and_charges(
        mol: &Molecule,
        bs: &BasisSet,
        reference: Reference,
        level: GridLevel,
        opts: &ScfOptions,
        guess: Option<&InitialGuess>,
        point_charges: &[PointCharge],
    ) -> Result<Self, CalcError> {
        use calchem_scf::{
            rhf_with_guess_and_charges_with_engines,
            rks_with_grid_and_guess_and_charges_with_engines,
            uhf_with_guess_and_charges_with_engines,
            uks_with_grid_and_guess_and_charges_with_engines,
        };
        Ok(match reference.resolve(mol) {
            Reference::Uhf => {
                let (w, eng) = uhf_with_guess_and_charges_with_engines(mol, bs, opts, guess, point_charges)?;
                Self::Unrestricted(w, None, eng)
            }
            Reference::Rhf | Reference::Auto => {
                let (w, eng) = rhf_with_guess_and_charges_with_engines(mol, bs, opts, guess, point_charges)?;
                Self::Restricted(w, None, eng)
            }
            Reference::Rks(xc) => {
                let grid = MolecularGrid::build_for_basis(mol, bs, level);
                let (w, eng) = rks_with_grid_and_guess_and_charges_with_engines(mol, bs, xc, &grid, opts, guess, point_charges)?;
                Self::Restricted(w, Some((xc, grid)), eng)
            }
            Reference::Uks(xc) | Reference::DftAuto(xc) => {
                let grid = MolecularGrid::build_for_basis(mol, bs, level);
                let (w, eng) = uks_with_grid_and_guess_and_charges_with_engines(mol, bs, xc, &grid, opts, guess, point_charges)?;
                Self::Unrestricted(w, Some((xc, grid)), eng)
            }
        })
    }

    pub fn mo_guess(&self) -> InitialGuess {
        match self {
            Self::Restricted(w, _, _) => InitialGuess::Restricted {
                n_ao: w.n_ao,
                mo_coefficients: w.mo_coefficients.clone(),
            },
            Self::Unrestricted(w, _, _) => InitialGuess::Unrestricted {
                n_ao: w.n_ao,
                mo_alpha: w.mo_coefficients_alpha.clone(),
                mo_beta: w.mo_coefficients_beta.clone(),
            },
        }
    }

    pub fn energy(&self) -> f64 {
        match self {
            Self::Restricted(w, _, _) => w.total_energy_hartree,
            Self::Unrestricted(w, _, _) => w.total_energy_hartree,
        }
    }

    pub fn summary(&self) -> ScfSummary {
        match self {
            Self::Restricted(w, _, _) => w.into(),
            Self::Unrestricted(w, _, _) => w.into(),
        }
    }

    pub fn reusable_engines(&self) -> &ScfReusableEngines {
        match self {
            Self::Restricted(_, _, e) | Self::Unrestricted(_, _, e) => e,
        }
    }

    pub fn gradient(&self, mol: &Molecule, bs: &BasisSet) -> Result<Vec<[f64; 3]>, CalcError> {
        self.gradient_with_telemetry(mol, bs, false)
            .map(|r| r.gradient)
    }

    pub fn gradient_with_telemetry(
        &self,
        mol: &Molecule,
        bs: &BasisSet,
        use_gpu: bool,
    ) -> Result<calchem_grad::GradientResult, CalcError> {
        self.gradient_with_charges_and_telemetry(mol, bs, use_gpu, &[])
            .map(|(g_res, _)| g_res)
    }

    /// Computes analytical nuclear gradient (adding electrostatic QM/MM point-charge terms when
    /// `point_charges` is non-empty) and the corresponding MM point-charge energy gradients.
    pub fn gradient_with_charges_and_telemetry(
        &self,
        mol: &Molecule,
        bs: &BasisSet,
        use_gpu: bool,
        point_charges: &[PointCharge],
    ) -> Result<(calchem_grad::GradientResult, Vec<[f64; 3]>), CalcError> {
        use calchem_grad::{
            point_charge_gradients, rhf_gradient_with_engines, rks_gradient_with_grid_and_engines,
            uhf_gradient_with_engines, uks_gradient_with_grid_and_engines,
        };
        let mut g_res = match self {
            Self::Restricted(w, None, eng) => {
                rhf_gradient_with_engines(mol, bs, w, use_gpu, eng.cosx.as_ref(), eng.rij.as_ref())?
            }
            Self::Unrestricted(w, None, eng) => {
                uhf_gradient_with_engines(mol, bs, w, use_gpu, eng.cosx.as_ref(), eng.rij.as_ref())?
            }
            Self::Restricted(w, Some((xc, grid)), eng) => rks_gradient_with_grid_and_engines(
                mol,
                bs,
                *xc,
                grid,
                w,
                use_gpu,
                eng.cosx.as_ref(),
                eng.rij.as_ref(),
            )?,
            Self::Unrestricted(w, Some((xc, grid)), eng) => uks_gradient_with_grid_and_engines(
                mol,
                bs,
                *xc,
                grid,
                w,
                use_gpu,
                eng.cosx.as_ref(),
                eng.rij.as_ref(),
            )?,
        };

        if point_charges.is_empty() {
            return Ok((g_res, Vec::new()));
        }

        let p_tot = match self {
            Self::Restricted(w, _, _) => {
                let mut m = calchem_tensor::Matrix2D::zeros(w.n_ao, w.n_ao);
                m.data.copy_from_slice(&w.density_alpha[..w.n_ao * w.n_ao]);
                m
            }
            Self::Unrestricted(w, _, _) => {
                let mut m = calchem_tensor::Matrix2D::zeros(w.n_ao, w.n_ao);
                for i in 0..w.n_ao * w.n_ao {
                    m.data[i] = w.density_alpha[i] + w.density_beta[i];
                }
                m
            }
        };
        let (gq_mm, grad_mm) = point_charge_gradients(mol, bs, &p_tot, point_charges);
        for (a, ga) in gq_mm.into_iter().enumerate() {
            for c in 0..3 {
                g_res.gradient[a][c] += ga[c];
            }
        }
        Ok((g_res, grad_mm))
    }
}
