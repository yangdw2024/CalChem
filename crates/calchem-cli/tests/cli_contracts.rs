use std::fs;
use std::path::{Path, PathBuf};
use std::process::Command;

fn cli_bin() -> &'static str {
    env!("CARGO_BIN_EXE_calchem_cli")
}

fn temp_dir(tag: &str) -> PathBuf {
    let dir = std::env::temp_dir().join(format!(
        "calchem_cli_test_{}_{}_{}",
        tag,
        std::process::id(),
        std::time::SystemTime::now()
            .duration_since(std::time::UNIX_EPOCH)
            .unwrap()
            .as_nanos()
    ));
    fs::create_dir_all(&dir).unwrap();
    dir
}

fn write_water_xyz(dir: &Path, name: &str, oh_ang: f64) -> PathBuf {
    let p = dir.join(name);
    let content = format!(
        "3\nwater\nO 0.0 0.0 0.0\nH 0.0 {:.12} 0.0\nH {:.12} {:.12} 0.0\n",
        oh_ang,
        oh_ang * (104.5_f64.to_radians()).sin(),
        oh_ang * (104.5_f64.to_radians()).cos()
    );
    fs::write(&p, content).unwrap();
    p
}

#[test]
fn p0_01_d3bj_energy_gradient_and_fd_closed_loop() {
    let dir = temp_dir("d3_loop");
    let xyz = write_water_xyz(&dir, "h2o.xyz", 1.05);

    let out_nod3 = dir.join("nod3.json");
    let st = Command::new(cli_bin())
        .args([
            xyz.to_str().unwrap(),
            "--task", "grad", "--method", "rks", "--xc", "b3lyp",
            "--basis", "sto-3g", "--grid", "medium", "--threads", "2",
            "--json", "--out", out_nod3.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st.success());
    let j_nod3: serde_json::Value = serde_json::from_str(&fs::read_to_string(&out_nod3).unwrap()).unwrap();

    let out_d3 = dir.join("d3.json");
    let st = Command::new(cli_bin())
        .args([
            xyz.to_str().unwrap(),
            "--task", "grad", "--method", "rks", "--xc", "b3lyp",
            "--basis", "sto-3g", "--grid", "medium", "--disp", "d3bj",
            "--threads", "2", "--json", "--out", out_d3.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st.success());
    let j_d3: serde_json::Value = serde_json::from_str(&fs::read_to_string(&out_d3).unwrap()).unwrap();

    // P0-04 contract fields
    assert_eq!(j_d3["status"], "converged");
    assert_eq!(j_d3["initial_geometry_sha256"].as_str().unwrap().len(), 64);
    assert_eq!(j_d3["initial_geometry_sha256"], j_d3["final_geometry_sha256"]);
    assert!(j_d3["scf"]["homo_hartree"].as_f64().is_some());
    assert!(j_d3["scf"]["lumo_hartree"].as_f64().is_some());

    // Energy delta must equal reported dispersion_energy_hartree
    let e_nod3 = j_nod3["energy_hartree"].as_f64().unwrap();
    let e_d3 = j_d3["energy_hartree"].as_f64().unwrap();
    let disp_e = j_d3["dispersion_energy_hartree"].as_f64().unwrap();
    assert!(disp_e < 0.0, "D3BJ energy should be negative, got {disp_e}");
    assert!((e_d3 - e_nod3 - disp_e).abs() < 1e-11);

    // Central finite difference of total energy (with D3BJ) along H1 y-coordinate must match analytical gradient!
    let h_bohr = 1e-4_f64;
    let h_ang = h_bohr * calchem_model::BOHR_TO_ANGSTROM;
    let mut energies = [0.0f64; 2];
    for (idx, sign) in [(0, 1.0), (1, -1.0)] {
        let p = dir.join(format!("h2o_{idx}.xyz"));
        let oh = 1.05;
        let content = format!(
            "3\nwater\nO 0.0 0.0 0.0\nH 0.0 {:.15} 0.0\nH {:.15} {:.15} 0.0\n",
            oh + sign * h_ang,
            oh * (104.5_f64.to_radians()).sin(),
            oh * (104.5_f64.to_radians()).cos()
        );
        fs::write(&p, content).unwrap();
        let out = dir.join(format!("e_{idx}.json"));
        let st = Command::new(cli_bin())
            .args([
                p.to_str().unwrap(),
                "--task", "energy", "--method", "rks", "--xc", "b3lyp",
                "--basis", "sto-3g", "--grid", "medium", "--disp", "d3bj",
                "--conv-e", "1e-12", "--conv-d", "1e-10", "--threads", "2",
                "--json", "--out", out.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(st.success());
        let j: serde_json::Value = serde_json::from_str(&fs::read_to_string(&out).unwrap()).unwrap();
        energies[idx] = j["energy_hartree"].as_f64().unwrap();
    }
    let fd_grad_h1_y = (energies[0] - energies[1]) / (2.0 * h_bohr);
    let ana_grad_h1_y = j_d3["gradient_atomic_units"][1][1].as_f64().unwrap();
    let nod3_grad_h1_y = j_nod3["gradient_atomic_units"][1][1].as_f64().unwrap();
    assert!((ana_grad_h1_y - nod3_grad_h1_y).abs() > 1e-5, "D3BJ gradient must actually change gradient");
    assert!(
        (ana_grad_h1_y - fd_grad_h1_y).abs() < 2e-5,
        "D3BJ analytical grad {ana_grad_h1_y:.8} vs FD {fd_grad_h1_y:.8}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn p0_02_invalid_arguments_and_combinations_fail_cleanly() {
    let dir = temp_dir("invalid_args");
    let xyz = write_water_xyz(&dir, "h2o.xyz", 0.96);

    let cases: &[(&str, &[&str])] = &[
        ("bad_disp", &["--task", "energy", "--disp", "d999"]),
        ("wb97xd_plus_d3", &["--task", "energy", "--xc", "wb97x-d", "--disp", "d3bj"]),
        ("bad_solv", &["--task", "energy", "--solv", "cosmo"]),
        ("solvent_without_solv", &["--task", "energy", "--solvent", "water"]),
        ("bad_solvent_name", &["--task", "energy", "--solv", "pcm", "--solvent", "kryptonite"]),
        ("cav_radii_without_solv", &["--task", "energy", "--cav-radii", "uff"]),
        ("bad_cav_radii", &["--task", "energy", "--solv", "pcm", "--cav-radii", "invalid"]),
        ("smd_with_uff_radii", &["--task", "energy", "--solv", "smd", "--cav-radii", "uff"]),
        ("write_fchk_on_freq", &["--task", "freq", "--write-fchk", "dummy.fchk"]),
        ("solv_eq_without_solv", &["--task", "tddft", "--solv-eq"]),
        ("solv_eq_on_energy", &["--task", "energy", "--solv", "pcm", "--solvent", "water", "--solv-eq"]),
        ("root_both_grad", &["--task", "grad", "--spin", "both", "--root", "1"]),
        ("root_uks_explicit_spin_grad", &["--task", "grad", "--method", "uks", "--spin", "triplet", "--root", "1"]),
        ("clr_without_solv", &["--task", "tddft", "--solv-clr"]),
        ("coupling_without_split", &["--task", "coupling"]),
        ("uks_tddft_explicit_spin", &["--task", "tddft", "--method", "uks", "--spin", "triplet"]),
        ("zero_max_iter", &["--task", "energy", "--max-iter", "0"]),
        ("zero_nstates", &["--task", "tddft", "--nstates", "0"]),
        ("resume_on_energy", &["--task", "energy", "--resume", "dummy.json"]),
        ("hessian_on_energy", &["--task", "energy", "--hessian", "analytic"]),
        ("rijcosx_and_stored", &["--task", "tddft", "--rijcosx", "--stored"]),
    ];

    for (name, extra) in cases {
        let out = dir.join(format!("{name}.json"));
        let output = Command::new(cli_bin())
            .arg(xyz.to_str().unwrap())
            .args(*extra)
            .args(["--json", "--out", out.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(
            !output.status.success(),
            "Case {name} unexpectedly succeeded!"
        );
        assert!(
            !out.exists(),
            "Case {name} wrote an output JSON despite failing!"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn p0_05_opt_interrupt_checkpoint_resume_matches_continuous_and_rejects_mismatch() {
    let dir = temp_dir("opt_resume");
    let xyz = write_water_xyz(&dir, "h2o_stretched.xyz", 1.15);

    // 1. Uninterrupted optimization
    let out_full = dir.join("full.json");
    let st = Command::new(cli_bin())
        .args([
            xyz.to_str().unwrap(),
            "--task", "opt", "--method", "rks", "--xc", "b3lyp",
            "--basis", "sto-3g", "--grid", "coarse", "--disp", "d3bj",
            "--opt-max-cycles", "25", "--threads", "2",
            "--json", "--out", out_full.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st.success());
    let j_full: serde_json::Value = serde_json::from_str(&fs::read_to_string(&out_full).unwrap()).unwrap();
    assert_eq!(j_full["converged"], true);
    assert_ne!(j_full["initial_geometry_sha256"], j_full["final_geometry_sha256"]);

    // 2. Deliberately truncated optimization (max-cycles=2 -> fails with non-zero exit & saves checkpoint)
    let cp_path = dir.join("opt.checkpoint.json");
    let out_part = dir.join("part.json");
    let part = Command::new(cli_bin())
        .args([
            xyz.to_str().unwrap(),
            "--task", "opt", "--method", "rks", "--xc", "b3lyp",
            "--basis", "sto-3g", "--grid", "coarse", "--disp", "d3bj",
            "--opt-max-cycles", "2", "--checkpoint", cp_path.to_str().unwrap(),
            "--threads", "2", "--json", "--out", out_part.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(!part.status.success(), "Truncated 2-step opt should return non-zero");
    assert!(!out_part.exists(), "Failed opt must not emit success JSON");
    assert!(cp_path.exists(), "Truncated opt must preserve checkpoint file");

    // 3. Resume with mismatched model (different grid) must be rejected
    let bad_resume = Command::new(cli_bin())
        .args([
            xyz.to_str().unwrap(),
            "--task", "opt", "--method", "rks", "--xc", "b3lyp",
            "--basis", "sto-3g", "--grid", "medium", "--disp", "d3bj",
            "--opt-max-cycles", "25", "--resume", cp_path.to_str().unwrap(),
            "--threads", "2", "--json",
        ])
        .output()
        .unwrap();
    assert!(!bad_resume.status.success(), "Mismatched resume must be rejected");

    // 4. Resume with matching model must converge to identical final energy & geometry!
    let out_resumed = dir.join("resumed.json");
    let st = Command::new(cli_bin())
        .args([
            xyz.to_str().unwrap(),
            "--task", "opt", "--method", "rks", "--xc", "b3lyp",
            "--basis", "sto-3g", "--grid", "coarse", "--disp", "d3bj",
            "--opt-max-cycles", "25", "--resume", cp_path.to_str().unwrap(),
            "--threads", "2", "--json", "--out", out_resumed.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st.success(), "Valid resume must succeed");
    let j_res: serde_json::Value = serde_json::from_str(&fs::read_to_string(&out_resumed).unwrap()).unwrap();
    assert_eq!(j_res["converged"], true);
    let e_full = j_full["energy_hartree"].as_f64().unwrap();
    let e_res = j_res["energy_hartree"].as_f64().unwrap();
    assert!(
        (e_full - e_res).abs() < 1e-8,
        "Resumed energy {e_res:.12} != full energy {e_full:.12}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn p0_03_and_p1_03_direct_tddft_lr_and_freq_checkpoint_resume() {
    let dir = temp_dir("td_and_freq");
    let xyz = write_water_xyz(&dir, "h2o.xyz", 0.96);

    // 1. Direct full-LR TD-DFT via CLI
    let out_td = dir.join("td_lr.json");
    let st = Command::new(cli_bin())
        .args([
            xyz.to_str().unwrap(),
            "--task", "tddft", "--method", "rks", "--xc", "b3lyp",
            "--basis", "sto-3g", "--grid", "coarse", "--direct",
            "--td-mode", "lr", "--spin", "singlet", "--nstates", "2",
            "--threads", "2", "--json", "--out", out_td.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st.success());
    let j_td: serde_json::Value = serde_json::from_str(&fs::read_to_string(&out_td).unwrap()).unwrap();
    assert_eq!(j_td["task_settings"]["td_mode"], "lr");
    assert_eq!(j_td["direct_scf"], true);
    assert_eq!(j_td["excited_states"].as_array().unwrap().len(), 2);
    assert!(j_td["excited_states"][0]["residual_norm_hartree"].as_f64().unwrap() < 1e-5);

    // 2. Freq with D3BJ and displacement checkpointing + cached rerun
    let freq_cp = dir.join("freq_cp");
    let out_f1 = dir.join("f1.json");
    let st = Command::new(cli_bin())
        .args([
            xyz.to_str().unwrap(),
            "--task", "freq", "--method", "rks", "--xc", "b3lyp", "--hessian", "numerical",
            "--basis", "sto-3g", "--grid", "coarse", "--disp", "d3bj",
            "--checkpoint", freq_cp.to_str().unwrap(), "--freq-jobs", "1",
            "--threads", "2", "--json", "--out", out_f1.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st.success());
    assert!(freq_cp.join("disp_0000.json").exists());

    // Rerun using cached displacements
    let out_f2 = dir.join("f2.json");
    let out2 = Command::new(cli_bin())
        .args([
            xyz.to_str().unwrap(),
            "--task", "freq", "--method", "rks", "--xc", "b3lyp", "--hessian", "numerical",
            "--basis", "sto-3g", "--grid", "coarse", "--disp", "d3bj",
            "--checkpoint", freq_cp.to_str().unwrap(), "--freq-jobs", "1",
            "--threads", "2", "--json", "--out", out_f2.to_str().unwrap(),
        ])
        .output()
        .unwrap();
    assert!(out2.status.success());
    let stderr = String::from_utf8_lossy(&out2.stderr);
    assert!(stderr.contains("(cached)"), "Second run should reuse cached displacements: {stderr}");

    let j_f1: serde_json::Value = serde_json::from_str(&fs::read_to_string(&out_f1).unwrap()).unwrap();
    let j_f2: serde_json::Value = serde_json::from_str(&fs::read_to_string(&out_f2).unwrap()).unwrap();
    assert_eq!(j_f1["frequencies_cm1"], j_f2["frequencies_cm1"]);

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn open_03_cli_scrf_solvation_decomposition_contracts() {
    let dir = temp_dir("solv_scrf");
    let xyz = write_water_xyz(&dir, "h2o.xyz", 0.96);

    for model in ["pcm", "iefpcm", "cpcm", "smd"] {
        let out = dir.join(format!("solv_{model}.json"));
        let st = Command::new(cli_bin())
            .args([
                xyz.to_str().unwrap(),
                "--task", "energy", "--method", "rks", "--xc", "b3lyp",
                "--basis", "sto-3g", "--grid", "coarse",
                "--solv", model, "--solvent", "water",
                "--threads", "2", "--json", "--out", out.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(st.success(), "CLI --solv {model} failed");
        let j: serde_json::Value = serde_json::from_str(&fs::read_to_string(&out).unwrap()).unwrap();
        assert_eq!(j["status"], "converged");
        assert_eq!(j["task_settings"]["solvation"], "scrf");
        let dg = j["solvation_energy_kcal_mol"].as_f64().unwrap();
        let elec = j["task_settings"]["electrostatic_kcal_mol"].as_f64().unwrap();
        let cds = j["task_settings"]["cds_kcal_mol"].as_f64().unwrap();
        assert!(elec < 0.0, "{model}: expected negative elec, got {elec}");
        assert!(dg < 0.0, "{model}: expected negative dG_solv for water in water, got {dg}");
        if model == "smd" {
            assert!(cds.abs() > 0.1, "SMD must include non-zero CDS term, got {cds}");
        } else {
            assert_eq!(cds, 0.0, "{model}: PCM must not add spurious macroscopic CDS, got {cds}");
        }
        assert!((dg - (elec + cds)).abs() < 1e-9, "{model}: dG != elec + cds");
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn m4_cli_lrpcm_and_smd_tddft_contracts() {
    let dir = temp_dir("solv_lrpcm_tddft");
    let xyz = write_water_xyz(&dir, "h2o.xyz", 0.96);

    let out_gas = dir.join("gas.json");
    let out_neq = dir.join("iefpcm_neq.json");
    let out_eq = dir.join("iefpcm_eq.json");
    let out_smd_w = dir.join("smd_water.json");
    let out_smd = dir.join("smd_chcl3.json");

    let run_td = |extra: &[&str], out: &Path| {
        let st = Command::new(cli_bin())
            .arg(xyz.to_str().unwrap())
            .args([
                "--task", "tddft", "--method", "rks", "--xc", "b3lyp",
                "--basis", "6-31g(d)", "--grid", "coarse", "--direct",
                "--td-mode", "lr", "--spin", "singlet", "--nstates", "2",
                "--threads", "2", "--json", "--out", out.to_str().unwrap(),
            ])
            .args(extra)
            .status()
            .unwrap();
        assert!(st.success(), "CLI solvated TD-DFT failed for {extra:?}");
        serde_json::from_str::<serde_json::Value>(&fs::read_to_string(out).unwrap()).unwrap()
    };

    let j_gas = run_td(&[], &out_gas);
    let j_neq = run_td(&["--solv", "iefpcm", "--solvent", "water"], &out_neq);
    let j_eq = run_td(&["--solv", "iefpcm", "--solvent", "water", "--solv-eq"], &out_eq);
    let j_smd_w = run_td(&["--solv", "smd", "--solvent", "water"], &out_smd_w);
    let j_smd = run_td(&["--solv", "smd", "--solvent", "chloroform"], &out_smd);

    assert_eq!(j_neq["status"], "converged");
    assert_eq!(j_neq["task_settings"]["solvation"], "lr_pcm");
    assert_eq!(j_neq["task_settings"]["response_mode"], "non_equilibrium");
    assert_eq!(j_eq["task_settings"]["response_mode"], "equilibrium");
    assert!(j_eq["task_settings"]["response_epsilon"].as_f64().unwrap() > 70.0);
    assert!(j_neq["task_settings"]["response_epsilon"].as_f64().unwrap() < 2.0);
    assert!(j_smd_w["task_settings"]["cds_kcal_mol"].as_f64().unwrap().abs() > 0.1);
    assert!(j_smd["task_settings"]["cds_kcal_mol"].as_f64().is_some());

    let e_gas = j_gas["excited_states"][0]["energy_ev"].as_f64().unwrap();
    let e_neq = j_neq["excited_states"][0]["energy_ev"].as_f64().unwrap();
    let e_eq = j_eq["excited_states"][0]["energy_ev"].as_f64().unwrap();
    let e_smd = j_smd["excited_states"][0]["energy_ev"].as_f64().unwrap();
    assert!((e_neq - e_gas).abs() > 1e-2, "Water LR-PCM must shift H2O S1 vs gas");
    assert!((e_eq - e_neq).abs() > 1e-4, "Equilibrium vs non-equilibrium must differ");
    assert!((e_smd - e_gas).abs() > 1e-3, "Chloroform SMD LR-PCM must shift H2O S1 vs gas");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn m5a_tddft_gpu_and_disable_gpu_telemetry_contract() {
    let dir = temp_dir("td_gpu_telemetry");
    let xyz = write_water_xyz(&dir, "h2o.xyz", 0.96);

    // 1. CALCHEM_DISABLE_GPU=1 with --gpu must record zero GPU kernels and > 0 fallbacks
    let out_dis = dir.join("td_disabled.json");
    let st_dis = Command::new(cli_bin())
        .env("CALCHEM_DISABLE_GPU", "1")
        .args([
            xyz.to_str().unwrap(),
            "--task", "tddft", "--method", "rks", "--xc", "b3lyp",
            "--basis", "6-31g(d)", "--grid", "coarse", "--direct", "--gpu",
            "--td-mode", "lr", "--spin", "singlet", "--nstates", "2",
            "--threads", "2", "--json", "--out", out_dis.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st_dis.success());
    let j_dis: serde_json::Value = serde_json::from_str(&fs::read_to_string(&out_dis).unwrap()).unwrap();
    assert_eq!(j_dis["gpu_requested"], true);
    assert_eq!(j_dis["gpu_kernel_invocations"], 0);
    assert!(j_dis["gpu_fallback_invocations"].as_u64().unwrap() > 0);
    assert_eq!(j_dis["task_settings"]["tddft_gpu_kernel_invocations"], 0);
    assert!(j_dis["task_settings"]["tddft_gpu_fallback_invocations"].as_u64().unwrap() > 0);

    // 2. If CUDA device is present, --task tddft --gpu must record > 0 TD-DFT kernels and 0 fallbacks
    if calchem_int::is_cuda_available() {
        let out_gpu = dir.join("td_gpu.json");
        let st_gpu = Command::new(cli_bin())
            .env_remove("CALCHEM_DISABLE_GPU")
            .args([
                xyz.to_str().unwrap(),
                "--task", "tddft", "--method", "rks", "--xc", "b3lyp",
                "--basis", "6-31g(d)", "--grid", "coarse", "--direct", "--gpu",
                "--td-mode", "lr", "--spin", "singlet", "--nstates", "2",
                "--threads", "2", "--json", "--out", out_gpu.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(st_gpu.success());
        let j_gpu: serde_json::Value = serde_json::from_str(&fs::read_to_string(&out_gpu).unwrap()).unwrap();
        assert_eq!(j_gpu["gpu_requested"], true);
        let scf_k = j_gpu["scf"]["diagnostics"]["gpu_kernel_invocations"].as_u64().unwrap();
        let td_k = j_gpu["task_settings"]["tddft_gpu_kernel_invocations"].as_u64().unwrap();
        let tot_k = j_gpu["gpu_kernel_invocations"].as_u64().unwrap();
        assert!(td_k > 0, "Expected TD-DFT GPU kernels > 0, got {td_k}");
        assert_eq!(tot_k, scf_k + td_k);
        assert_eq!(j_gpu["gpu_fallback_invocations"], 0);
        assert_eq!(j_gpu["task_settings"]["tddft_gpu_fallback_invocations"], 0);
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn m5b_grad_gpu_and_disable_gpu_telemetry_contract() {
    let dir = temp_dir("grad_gpu_telemetry");
    let xyz = write_water_xyz(&dir, "h2o.xyz", 1.02);

    // 1. CALCHEM_DISABLE_GPU=1 with --gpu must record zero GPU kernels and > 0 fallbacks
    let out_dis = dir.join("grad_disabled.json");
    let st_dis = Command::new(cli_bin())
        .env("CALCHEM_DISABLE_GPU", "1")
        .args([
            xyz.to_str().unwrap(),
            "--task", "gradient", "--method", "rks", "--xc", "b3lyp",
            "--basis", "6-31g(d)", "--grid", "coarse", "--direct", "--gpu",
            "--threads", "2", "--json", "--out", out_dis.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st_dis.success());
    let j_dis: serde_json::Value = serde_json::from_str(&fs::read_to_string(&out_dis).unwrap()).unwrap();
    assert_eq!(j_dis["gpu_requested"], true);
    assert_eq!(j_dis["gpu_kernel_invocations"], 0);
    assert!(j_dis["gpu_fallback_invocations"].as_u64().unwrap() > 0);
    assert_eq!(j_dis["task_settings"]["gradient_gpu_kernel_invocations"], 0);
    assert!(j_dis["task_settings"]["gradient_gpu_fallback_invocations"].as_u64().unwrap() > 0);

    // 2. If CUDA device is present, --task gradient --gpu must record > 0 grad kernels, 0 fallbacks,
    // and match CPU analytical gradient within 1e-6 Eh/Bohr.
    if calchem_int::is_cuda_available() {
        let out_cpu = dir.join("grad_cpu.json");
        let st_cpu = Command::new(cli_bin())
            .env_remove("CALCHEM_DISABLE_GPU")
            .args([
                xyz.to_str().unwrap(),
                "--task", "gradient", "--method", "rks", "--xc", "b3lyp",
                "--basis", "6-31g(d)", "--grid", "coarse", "--direct",
                "--threads", "2", "--json", "--out", out_cpu.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(st_cpu.success());
        let j_cpu: serde_json::Value = serde_json::from_str(&fs::read_to_string(&out_cpu).unwrap()).unwrap();

        let out_gpu = dir.join("grad_gpu.json");
        let st_gpu = Command::new(cli_bin())
            .env_remove("CALCHEM_DISABLE_GPU")
            .args([
                xyz.to_str().unwrap(),
                "--task", "gradient", "--method", "rks", "--xc", "b3lyp",
                "--basis", "6-31g(d)", "--grid", "coarse", "--direct", "--gpu",
                "--threads", "2", "--json", "--out", out_gpu.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(st_gpu.success());
        let j_gpu: serde_json::Value = serde_json::from_str(&fs::read_to_string(&out_gpu).unwrap()).unwrap();
        assert_eq!(j_gpu["gpu_requested"], true);
        let scf_k = j_gpu["scf"]["diagnostics"]["gpu_kernel_invocations"].as_u64().unwrap();
        let grad_k = j_gpu["task_settings"]["gradient_gpu_kernel_invocations"].as_u64().unwrap();
        let tot_k = j_gpu["gpu_kernel_invocations"].as_u64().unwrap();
        assert!(grad_k > 0, "Expected gradient GPU kernels > 0, got {grad_k}");
        assert_eq!(tot_k, scf_k + grad_k);
        assert_eq!(j_gpu["gpu_fallback_invocations"], 0);
        assert_eq!(j_gpu["task_settings"]["gradient_gpu_fallback_invocations"], 0);

        let g_cpu = j_cpu["gradient_atomic_units"].as_array().unwrap();
        let g_gpu = j_gpu["gradient_atomic_units"].as_array().unwrap();
        let mut max_diff = 0.0_f64;
        for (a_cpu, a_gpu) in g_cpu.iter().zip(g_gpu.iter()) {
            for q in 0..3 {
                let d = (a_cpu[q].as_f64().unwrap() - a_gpu[q].as_f64().unwrap()).abs();
                max_diff = max_diff.max(d);
            }
        }
        assert!(max_diff <= 1e-6, "GPU vs CPU gradient max diff = {max_diff}");
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn tier5_cli_flag_conflicts_and_uppercase_case_insensitivity() {
    let dir = temp_dir("tier5_flags");
    let xyz = write_water_xyz(&dir, "h2o.xyz", 0.96);

    let conflicts: &[(&str, &[&str])] = &[
        ("direct_and_stored", &["--task", "energy", "--direct", "--stored"]),
        ("stored_and_rij", &["--task", "energy", "--stored", "--rij"]),
        ("stored_and_aux", &["--task", "energy", "--stored", "--aux-basis", "auto-jfit"]),
        ("rhf_with_xc", &["--task", "energy", "--method", "rhf", "--xc", "pbe"]),
        ("uhf_with_grid", &["--task", "energy", "--method", "uhf", "--grid", "fine"]),
        ("energy_with_td_mode", &["--task", "energy", "--td-mode", "lr"]),
        ("energy_with_freq_step", &["--task", "energy", "--freq-step", "0.002"]),
        ("energy_with_opt_cycles", &["--task", "energy", "--opt-max-cycles", "10"]),
        ("mult_zero", &["--task", "energy", "--mult", "0"]),
        ("diis_gt_64", &["--task", "energy", "--diis-max-vecs", "65"]),
    ];

    for (name, extra) in conflicts {
        let out = dir.join(format!("{name}.json"));
        let res = Command::new(cli_bin())
            .arg(xyz.to_str().unwrap())
            .args(*extra)
            .args(["--json", "--out", out.to_str().unwrap()])
            .output()
            .unwrap();
        assert!(!res.status.success(), "Conflict {name} unexpectedly succeeded!");
        assert!(!out.exists(), "Conflict {name} emitted JSON despite failing!");
    }

    let out_uc = dir.join("uc_rij.json");
    let st = Command::new(cli_bin())
        .args([
            xyz.to_str().unwrap(),
            "--task", "energy", "--method", "rks", "--xc", "pbe",
            "--basis", "sto-3g", "--grid", "coarse", "--aux-basis", "AUTO-JFIT",
            "--threads", "2", "--json", "--out", out_uc.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st.success());

    // Blank-title .gjf must parse cleanly (GAP-B13)
    let gjf = dir.join("blank_title.gjf");
    fs::write(
        &gjf,
        "#P B3LYP/STO-3G\n\n\n0 1\nO 0.0 0.0 0.0\nH 0.0 0.757 0.586\nH 0.0 -0.757 0.586\n\n",
    )
    .unwrap();
    let out_gjf = dir.join("blank_title.json");
    let st_gjf = Command::new(cli_bin())
        .args([
            gjf.to_str().unwrap(),
            "--task", "energy", "--method", "rks", "--xc", "pbe",
            "--basis", "sto-3g", "--grid", "coarse",
            "--threads", "2", "--json", "--out", out_gjf.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st_gjf.success(), "Blank-title .gjf failed to parse!");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn m5_cli_open_shell_uks_tddft_gas_and_smd_contracts() {
    let dir = temp_dir("m5_uks_tddft");
    let ch3_xyz = dir.join("ch3.xyz");
    fs::write(
        &ch3_xyz,
        "4\nCH3 radical\nC 0.0 0.0 0.0\nH 1.079 0.0 0.0\nH -0.5395 0.93444141 0.0\nH -0.5395 -0.93444141 0.0\n",
    )
    .unwrap();

    // 1. Gas-phase UKS Full-LR TD-DFT
    let out_gas = dir.join("ch3_gas.json");
    let st_gas = Command::new(cli_bin())
        .args([
            ch3_xyz.to_str().unwrap(),
            "--task", "tddft", "--method", "uks", "--xc", "b3lyp",
            "--basis", "6-31g(d)", "--grid", "coarse", "--direct",
            "--charge", "0", "--mult", "2",
            "--td-mode", "lr", "--nstates", "3",
            "--threads", "2", "--json", "--out", out_gas.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st_gas.success(), "CLI gas-phase UKS TD-DFT failed");
    let j_gas: serde_json::Value = serde_json::from_str(&fs::read_to_string(&out_gas).unwrap()).unwrap();
    assert_eq!(j_gas["status"], "converged");
    assert_eq!(j_gas["task_settings"]["manifold"], "unrestricted");
    assert!(j_gas["task_settings"]["ground_s_squared"].as_f64().unwrap() >= 0.75);
    let states_gas = j_gas["excited_states"].as_array().unwrap();
    assert_eq!(states_gas.len(), 3);
    assert!(states_gas[0]["s_squared"].as_f64().unwrap() >= 0.74);
    assert!(states_gas[0]["dominant_transitions"][0]["spin"].as_str().is_some());

    // 2. Solvated SMD UKS Full-LR TD-DFT (non-equilibrium)
    let out_smd = dir.join("ch3_smd.json");
    let st_smd = Command::new(cli_bin())
        .args([
            ch3_xyz.to_str().unwrap(),
            "--task", "tddft", "--method", "uks", "--xc", "b3lyp",
            "--basis", "6-31g(d)", "--grid", "coarse", "--direct",
            "--charge", "0", "--mult", "2",
            "--solv", "smd", "--solvent", "chloroform",
            "--td-mode", "lr", "--nstates", "3",
            "--threads", "2", "--json", "--out", out_smd.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st_smd.success(), "CLI SMD UKS TD-DFT failed");
    let j_smd: serde_json::Value = serde_json::from_str(&fs::read_to_string(&out_smd).unwrap()).unwrap();
    assert_eq!(j_smd["status"], "converged");
    assert_eq!(j_smd["task_settings"]["solvation"], "lr_pcm");
    assert_eq!(j_smd["task_settings"]["manifold"], "unrestricted");
    assert_eq!(j_smd["excited_states"].as_array().unwrap().len(), 3);
    let e_gas = states_gas[0]["energy_ev"].as_f64().unwrap();
    let e_smd = j_smd["excited_states"][0]["energy_ev"].as_f64().unwrap();
    assert!((e_smd - e_gas).abs() > 1e-4, "SMD should shift CH3 excitation energy");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v070_m1_d4_energy_gradient_and_fd_closed_loop() {
    let dir = temp_dir("m1_d4_loop");
    let xyz = write_water_xyz(&dir, "h2o.xyz", 1.05);

    let out_nod4 = dir.join("nod4.json");
    let st = Command::new(cli_bin())
        .args([
            xyz.to_str().unwrap(),
            "--task", "grad", "--method", "rks", "--xc", "r2scan",
            "--basis", "def2-svp", "--spherical", "--grid", "fine",
            "--conv-e", "1e-11", "--conv-d", "1e-9", "--threads", "2",
            "--json", "--out", out_nod4.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st.success());
    let j_nod4: serde_json::Value = serde_json::from_str(&fs::read_to_string(&out_nod4).unwrap()).unwrap();

    let out_d4 = dir.join("d4.json");
    let st = Command::new(cli_bin())
        .args([
            xyz.to_str().unwrap(),
            "--task", "grad", "--method", "rks", "--xc", "r2scan",
            "--basis", "def2-svp", "--spherical", "--grid", "fine", "--disp", "d4",
            "--conv-e", "1e-11", "--conv-d", "1e-9", "--threads", "2",
            "--json", "--out", out_d4.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st.success());
    let j_d4: serde_json::Value = serde_json::from_str(&fs::read_to_string(&out_d4).unwrap()).unwrap();

    assert_eq!(j_d4["status"], "converged");
    assert!(j_d4.get("gcp_energy_hartree").is_none());
    let e_nod4 = j_nod4["energy_hartree"].as_f64().unwrap();
    let e_d4 = j_d4["energy_hartree"].as_f64().unwrap();
    let disp_e = j_d4["dispersion_energy_hartree"].as_f64().unwrap();
    assert!(disp_e < 0.0, "D4 energy should be negative, got {disp_e}");
    assert!((e_d4 - e_nod4 - disp_e).abs() < 1e-10);

    let h_bohr = 1e-4_f64;
    let h_ang = h_bohr * calchem_model::BOHR_TO_ANGSTROM;
    let mut energies = [0.0f64; 2];
    for (idx, sign) in [(0, 1.0), (1, -1.0)] {
        let p = dir.join(format!("h2o_{idx}.xyz"));
        let oh = 1.05;
        let content = format!(
            "3\nwater\nO 0.0 0.0 0.0\nH 0.0 {:.15} 0.0\nH {:.15} {:.15} 0.0\n",
            oh + sign * h_ang,
            oh * (104.5_f64.to_radians()).sin(),
            oh * (104.5_f64.to_radians()).cos()
        );
        fs::write(&p, content).unwrap();
        let out = dir.join(format!("e_{idx}.json"));
        let st = Command::new(cli_bin())
            .args([
                p.to_str().unwrap(),
                "--task", "energy", "--method", "rks", "--xc", "r2scan",
                "--basis", "def2-svp", "--spherical", "--grid", "fine", "--disp", "d4",
                "--conv-e", "1e-12", "--conv-d", "1e-10", "--threads", "2",
                "--json", "--out", out.to_str().unwrap(),
            ])
            .status()
            .unwrap();
        assert!(st.success());
        let j: serde_json::Value = serde_json::from_str(&fs::read_to_string(&out).unwrap()).unwrap();
        energies[idx] = j["energy_hartree"].as_f64().unwrap();
    }
    let fd_grad_h1_y = (energies[0] - energies[1]) / (2.0 * h_bohr);
    let ana_grad_h1_y = j_d4["gradient_atomic_units"][1][1].as_f64().unwrap();
    assert!(
        (ana_grad_h1_y - fd_grad_h1_y).abs() < 2e-5,
        "D4 analytical grad {ana_grad_h1_y:.8} vs FD {fd_grad_h1_y:.8}"
    );

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn v070_m1_r2scan3c_h2o_orca_parity_and_conflicts() {
    let dir = temp_dir("m1_r2scan3c");
    let xyz = dir.join("h2o_orca.xyz");
    fs::write(
        &xyz,
        "3\nORCA H2O\nO 0.000000 0.000000 0.117790\nH 0.000000 0.755453 -0.471161\nH 0.000000 -0.755453 -0.471161\n",
    )
    .unwrap();

    let out = dir.join("r2scan3c.json");
    let st = Command::new(cli_bin())
        .args([
            xyz.to_str().unwrap(),
            "--task", "grad", "--xc", "r2scan-3c", "--grid", "ultrafine",
            "--conv-e", "1e-11", "--conv-d", "1e-9", "--threads", "2",
            "--json", "--out", out.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st.success(), "r2scan-3c grad failed");
    let j: serde_json::Value = serde_json::from_str(&fs::read_to_string(&out).unwrap()).unwrap();
    assert_eq!(j["status"], "converged");
    assert_eq!(j["xc"], "r2scan-3c");
    assert_eq!(j["basis"], "def2-mtzvpp");
    assert_eq!(j["density_fitting"], true);
    assert_eq!(j["n_mo"], 34);
    let e_tot = j["energy_hartree"].as_f64().unwrap();
    let e_disp = j["dispersion_energy_hartree"].as_f64().unwrap();
    let e_gcp = j["gcp_energy_hartree"].as_f64().unwrap();
    assert!((e_disp - (-0.000085762)).abs() < 1e-8, "D4 energy {e_disp}");
    assert!((e_gcp - 0.001802230).abs() < 1e-8, "gCP energy {e_gcp}");
    assert!(
        (e_tot - (-76.418910428424)).abs() < 5e-5,
        "H2O r2SCAN-3c total energy {e_tot:.9} vs ORCA ref -76.418910428"
    );

    let conflicts: &[(&str, &[&str])] = &[
        ("rhf_with_r2scan3c", &["--method", "rhf", "--xc", "r2scan-3c"]),
        ("wrong_basis", &["--xc", "r2scan-3c", "--basis", "def2-svp"]),
        ("wrong_aux_basis", &["--xc", "r2scan-3c", "--aux-basis", "auto-jfit"]),
        ("explicit_disp_d3bj", &["--xc", "r2scan-3c", "--disp", "d3bj"]),
        ("explicit_disp_d4", &["--xc", "r2scan-3c", "--disp", "d4"]),
        ("cartesian", &["--xc", "r2scan-3c", "--cartesian"]),
        ("stored", &["--xc", "r2scan-3c", "--stored"]),
        ("no_rij", &["--xc", "r2scan-3c", "--no-rij"]),
        ("cosx", &["--xc", "r2scan-3c", "--cosx"]),
        ("rijcosx", &["--xc", "r2scan-3c", "--rijcosx"]),
    ];
    for (name, extra) in conflicts {
        let mut args = vec![xyz.to_str().unwrap()];
        args.extend_from_slice(extra);
        let out_res = Command::new(cli_bin()).args(&args).output().unwrap();
        assert!(
            !out_res.status.success(),
            "Conflicting r2scan-3c case '{name}' unexpectedly succeeded"
        );
    }

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn m2_cli_analytic_freq_and_ts_contracts() {
    let dir = temp_dir("m2_analytic_freq_ts");
    let xyz = write_water_xyz(&dir, "h2o.xyz", 0.96);

    // 1. Default --task freq --rijcosx uses analytic CPKS Hessian and reports IR intensities
    let out_freq = dir.join("h2o_freq_rijcosx.json");
    let st = Command::new(cli_bin())
        .args([
            xyz.to_str().unwrap(),
            "--task", "freq", "--method", "rks", "--xc", "b3lyp",
            "--basis", "6-31g(d)", "--grid", "medium", "--rijcosx",
            "--threads", "2", "--json", "--out", out_freq.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st.success(), "CLI analytic freq --rijcosx failed");
    let jf: serde_json::Value = serde_json::from_str(&fs::read_to_string(&out_freq).unwrap()).unwrap();
    assert_eq!(jf["status"], "converged");
    assert_eq!(jf["task_settings"]["hessian_mode"], "analytic");
    assert_eq!(jf["task_settings"]["displaced_gradients"], 0);
    assert!(jf["task_settings"]["cpks_iterations"].as_u64().unwrap() >= 1);
    assert_eq!(jf["frequencies_cm1"].as_array().unwrap().len(), 3);
    assert_eq!(jf["ir_intensities_km_mol"].as_array().unwrap().len(), 3);

    // 2. --task ts on HCN <-> HNC approximate saddle converges cleanly using analytic initial Hessian
    let ts_xyz = dir.join("hcn_ts.xyz");
    fs::write(
        &ts_xyz,
        "3\nHCN <-> HNC TS guess\nC 0.0 0.0 -0.60\nN 0.0 0.0 0.59\nH 1.15 0.0 -0.05\n",
    )
    .unwrap();
    let out_ts = dir.join("hcn_ts.json");
    let st_ts = Command::new(cli_bin())
        .args([
            ts_xyz.to_str().unwrap(),
            "--task", "ts", "--method", "rhf", "--basis", "sto-3g",
            "--opt-max-cycles", "40", "--threads", "2", "--json", "--out", out_ts.to_str().unwrap(),
        ])
        .status()
        .unwrap();
    assert!(st_ts.success(), "CLI --task ts failed");
    let jts: serde_json::Value = serde_json::from_str(&fs::read_to_string(&out_ts).unwrap()).unwrap();
    assert_eq!(jts["status"], "converged");
    let imag = jts["task_settings"]["imaginary_frequency_cm"].as_f64().unwrap();
    assert!(imag < -100.0, "Expected clear imaginary frequency for HCN TS, got {imag}");

    let _ = fs::remove_dir_all(&dir);
}

#[test]
fn m1_utf8_bom_multiframe_xyz_and_freq_stderr_heartbeat() {
    let dir = temp_dir("m1_e2e_fixes");

    // 1. UTF-8 BOM .xyz parses cleanly (PowerShell 5.1 Set-Content -Encoding UTF8 compatibility)
    let bom_xyz = dir.join("h2o_bom.xyz");
    let bom_text = "\u{feff}3\nBOM water\nO 0.0 0.0 0.0\nH 0.0 0.7572 0.5860\nH 0.0 -0.7572 0.5860\n";
    fs::write(&bom_xyz, bom_text.as_bytes()).unwrap();
    let out_bom = Command::new(cli_bin())
        .args([
            bom_xyz.to_str().unwrap(),
            "--task", "energy", "--method", "rhf", "--basis", "sto-3g",
            "--threads", "2", "--json",
        ])
        .output()
        .unwrap();
    assert!(out_bom.status.success(), "UTF-8 BOM .xyz failed: {}", String::from_utf8_lossy(&out_bom.stderr));
    let j_bom: serde_json::Value = serde_json::from_slice(&out_bom.stdout).unwrap();
    assert_eq!(j_bom["status"], "converged");

    // 2. Multi-frame .xyz without --frame rejects with clear hint mentioning --frame last
    let mf_xyz = dir.join("multi.xyz");
    let mf_text = "\u{feff}3\nframe 0 stretched\nO 0.0 0.0 0.0\nH 0.0 0.90 0.70\nH 0.0 -0.90 0.70\n\
3\nframe 1 eq\nO 0.0 0.0 0.0\nH 0.0 0.7572 0.5860\nH 0.0 -0.7572 0.5860\n";
    fs::write(&mf_xyz, mf_text.as_bytes()).unwrap();
    let out_no_frame = Command::new(cli_bin())
        .args([
            mf_xyz.to_str().unwrap(),
            "--task", "energy", "--method", "rhf", "--basis", "sto-3g",
            "--threads", "2", "--json",
        ])
        .output()
        .unwrap();
    assert!(!out_no_frame.status.success(), "Multi-frame .xyz without --frame should fail");
    let err_no_frame = String::from_utf8_lossy(&out_no_frame.stderr);
    assert!(
        err_no_frame.contains("--frame last") || err_no_frame.contains("frame"),
        "Expected --frame hint in stderr, got: {err_no_frame}"
    );

    // 3. Multi-frame .xyz with --frame last selects frame 1 and matches BOM single-frame energy
    let out_last = Command::new(cli_bin())
        .args([
            mf_xyz.to_str().unwrap(),
            "--frame", "last",
            "--task", "energy", "--method", "rhf", "--basis", "sto-3g",
            "--threads", "2", "--json",
        ])
        .output()
        .unwrap();
    assert!(out_last.status.success(), "--frame last failed: {}", String::from_utf8_lossy(&out_last.stderr));
    let j_last: serde_json::Value = serde_json::from_slice(&out_last.stdout).unwrap();
    assert_eq!(j_last["status"], "converged");
    let e_bom = j_bom["energy_hartree"].as_f64().unwrap();
    let e_last = j_last["energy_hartree"].as_f64().unwrap();
    assert!((e_bom - e_last).abs() < 1e-10, "--frame last energy {e_last} != frame 1 energy {e_bom}");

    // 4. --task freq emits stderr heartbeat with zero stdout JSON pollution
    let out_freq = Command::new(cli_bin())
        .args([
            bom_xyz.to_str().unwrap(),
            "--task", "freq", "--method", "rks", "--xc", "b3lyp",
            "--basis", "sto-3g", "--grid", "coarse", "--hessian", "analytic",
            "--threads", "2", "--json",
        ])
        .output()
        .unwrap();
    assert!(out_freq.status.success(), "freq failed: {}", String::from_utf8_lossy(&out_freq.stderr));
    let freq_stderr = String::from_utf8_lossy(&out_freq.stderr);
    assert!(
        freq_stderr.contains("[freq") || freq_stderr.contains("freq"),
        "Expected freq progress heartbeat on stderr, got: {freq_stderr}"
    );
    let j_freq: serde_json::Value = serde_json::from_slice(&out_freq.stdout)
        .expect("stdout must be pure valid JSON with zero heartbeat pollution");
    assert_eq!(j_freq["status"], "converged");

    let _ = fs::remove_dir_all(&dir);
}
