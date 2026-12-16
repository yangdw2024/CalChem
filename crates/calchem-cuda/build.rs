use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn detect_nvcc_supported_archs() -> Vec<u32> {
    let out = match Command::new("nvcc").arg("--list-gpu-arch").output() {
        Ok(o) if o.status.success() => String::from_utf8_lossy(&o.stdout).into_owned(),
        _ => return Vec::new(),
    };
    let mut archs = Vec::new();
    for line in out.lines() {
        let trimmed = line.trim();
        if let Some(num) = trimmed.strip_prefix("compute_") {
            if let Ok(v) = num.parse::<u32>() {
                archs.push(v);
            }
        }
    }
    archs
}

fn select_target_archs() -> Vec<u32> {
    let requested: Vec<u32> = if let Ok(raw) = env::var("CALCHEM_CUDA_ARCHS") {
        raw.split([',', ';', ' '])
            .filter_map(|s| s.trim().trim_start_matches("sm_").trim_start_matches("compute_").parse::<u32>().ok())
            .collect()
    } else {
        vec![80, 86, 89, 90, 120]
    };

    let supported = detect_nvcc_supported_archs();
    if supported.is_empty() {
        return if requested.is_empty() { vec![80, 86, 89, 90, 120] } else { requested };
    }
    let filtered: Vec<u32> = requested
        .into_iter()
        .filter(|a| supported.contains(a))
        .collect();
    if !filtered.is_empty() {
        filtered
    } else if let Some(&max_arch) = supported.iter().max() {
        vec![max_arch]
    } else {
        vec![80]
    }
}

fn find_nvcc_path() -> Option<PathBuf> {
    if let Ok(cuda_path) = env::var("CUDA_PATH") {
        let exe = if cfg!(target_os = "windows") { "nvcc.exe" } else { "nvcc" };
        let cand = PathBuf::from(&cuda_path).join("bin").join(exe);
        if cand.is_file() {
            return Some(cand);
        }
    }
    let probe = if cfg!(target_os = "windows") { "where" } else { "which" };
    if let Ok(out) = Command::new(probe).arg("nvcc").output() {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout);
            if let Some(first) = s.lines().next() {
                let p = PathBuf::from(first.trim());
                if p.is_file() {
                    return Some(p);
                }
            }
        }
    }
    None
}

fn detect_cuda_lib_dir(nvcc_path: &Path) -> Option<PathBuf> {
    let subdirs: &[&[&str]] = if cfg!(target_os = "windows") {
        &[&["lib", "x64"], &["lib64"], &["lib"]]
    } else {
        &[&["lib64"], &["lib"]]
    };

    if let Ok(cuda_path) = env::var("CUDA_PATH") {
        let base = PathBuf::from(cuda_path);
        for sub in subdirs {
            let mut p = base.clone();
            for s in *sub {
                p.push(s);
            }
            if p.is_dir() {
                return Some(p);
            }
        }
    }

    if let Some(bin_dir) = nvcc_path.parent() {
        if let Some(root) = bin_dir.parent() {
            for sub in subdirs {
                let mut p = root.to_path_buf();
                for s in *sub {
                    p.push(s);
                }
                if p.is_dir() {
                    return Some(p);
                }
            }
        }
    }
    None
}

fn detect_windows_ccbin() -> Option<PathBuf> {
    if let Ok(ccbin) = env::var("CALCHEM_CUDA_CCBIN") {
        let p = PathBuf::from(ccbin.trim());
        if p.exists() {
            return Some(p);
        }
    }
    if let Ok(vc_tools) = env::var("VCToolsInstallDir") {
        let p = PathBuf::from(vc_tools.trim())
            .join("bin")
            .join("Hostx64")
            .join("x64");
        if p.join("cl.exe").is_file() {
            return Some(p);
        }
    }
    if let Ok(out) = Command::new("where").arg("cl.exe").output() {
        if out.status.success() {
            let s = String::from_utf8_lossy(&out.stdout);
            if let Some(first) = s.lines().next() {
                if let Some(parent) = PathBuf::from(first.trim()).parent() {
                    return Some(parent.to_path_buf());
                }
            }
        }
    }
    // Fallback: query Visual Studio Installer's vswhere.exe (standard Windows locator)
    if let Ok(pf86) = env::var("ProgramFiles(x86)") {
        let vswhere = PathBuf::from(pf86)
            .join("Microsoft Visual Studio")
            .join("Installer")
            .join("vswhere.exe");
        if vswhere.is_file() {
            if let Ok(out) = Command::new(&vswhere)
                .args([
                    "-latest",
                    "-products",
                    "*",
                    "-requires",
                    "Microsoft.VisualStudio.Component.VC.Tools.x86.x64",
                    "-property",
                    "installationPath",
                ])
                .output()
            {
                if out.status.success() {
                    let s = String::from_utf8_lossy(&out.stdout);
                    if let Some(install_root) = s.lines().next().map(str::trim).filter(|l| !l.is_empty()) {
                        let msvc_root = PathBuf::from(install_root).join("VC").join("Tools").join("MSVC");
                        if let Ok(entries) = std::fs::read_dir(&msvc_root) {
                            let mut versions: Vec<PathBuf> = entries
                                .flatten()
                                .map(|e| e.path())
                                .filter(|p| p.join("bin").join("Hostx64").join("x64").join("cl.exe").is_file())
                                .collect();
                            versions.sort();
                            if let Some(latest) = versions.pop() {
                                return Some(latest.join("bin").join("Hostx64").join("x64"));
                            }
                        }
                    }
                }
            }
        }
    }
    None
}

fn push_gencode_args(cmd: &mut Command, archs: &[u32]) {
    for &a in archs {
        cmd.arg(format!("-gencode=arch=compute_{a},code=sm_{a}"));
    }
    // Always include PTX JIT fallback for forward compatibility across GPU generations
    if let Some(&min_a) = archs.iter().min() {
        cmd.arg(format!("-gencode=arch=compute_{min_a},code=compute_{min_a}"));
    }
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(no_cuda)");
    println!("cargo:rerun-if-changed=src/cuda_kernels.cu");
    println!("cargo:rerun-if-env-changed=CALCHEM_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=CALCHEM_CUDA_CCBIN");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");

    let Some(nvcc_path) = find_nvcc_path() else {
        println!(
            "cargo:warning=NVCC not found; calchem-cuda will compile with CPU fallback stubs."
        );
        println!("cargo:rustc-cfg=no_cuda");
        return;
    };

    let manifest_dir = PathBuf::from(env::var("CARGO_MANIFEST_DIR").unwrap());
    let cu_path = manifest_dir.join("src").join("cuda_kernels.cu");
    let out_dir = PathBuf::from(env::var("OUT_DIR").unwrap());
    let fatbin_path = out_dir.join("calchem_kernels.fatbin");
    let lib_name = if cfg!(target_os = "windows") {
        "calchem_cuda.lib"
    } else {
        "libcalchem_cuda.a"
    };
    let lib_path = out_dir.join(lib_name);

    let archs = select_target_archs();
    let ccbin = if cfg!(target_os = "windows") {
        detect_windows_ccbin()
    } else {
        env::var("CALCHEM_CUDA_CCBIN").ok().map(PathBuf::from)
    };

    // Step 1: Compile multi-arch device fatbin (+ PTX JIT fallback) via NVCC
    let mut fb_cmd = Command::new(&nvcc_path);
    if let Some(ref cc) = ccbin {
        fb_cmd.arg("-ccbin").arg(cc);
    }
    push_gencode_args(&mut fb_cmd, &archs);
    fb_cmd.arg("--fatbin").arg("-O3");
    if cfg!(target_os = "windows") {
        fb_cmd.args([
            "-allow-unsupported-compiler",
            "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH",
            "-Xcompiler",
            "/MD",
            "-Xcompiler",
            "/wd4819",
        ]);
    } else {
        fb_cmd.args(["-Xcompiler", "-fPIC"]);
    }
    fb_cmd.arg(&cu_path).arg("-o").arg(&fatbin_path);

    let fatbin_ok = fb_cmd
        .status()
        .map(|s| s.success() && fatbin_path.exists())
        .unwrap_or(false);

    let mut compiled = false;
    if fatbin_ok {
        // Step 2: Compile host static library; fatbin is embedded in Rust via include_bytes!
        let min_a = archs.iter().min().copied().unwrap_or(80);
        let mut lib_cmd = Command::new(&nvcc_path);
        if let Some(ref cc) = ccbin {
            lib_cmd.arg("-ccbin").arg(cc);
        }
        lib_cmd
            .arg(format!("-gencode=arch=compute_{min_a},code=compute_{min_a}"))
            .arg("--lib")
            .arg("-O3")
            .arg("-DCALCHEM_USE_RUST_FATBIN");
        if cfg!(target_os = "windows") {
            lib_cmd.args([
                "-allow-unsupported-compiler",
                "-D_ALLOW_COMPILER_AND_STL_VERSION_MISMATCH",
                "-Xcompiler",
                "/MD",
                "-Xcompiler",
                "/wd4819",
            ]);
        } else {
            lib_cmd.args(["-Xcompiler", "-fPIC"]);
        }
        lib_cmd.arg(&cu_path).arg("-o").arg(&lib_path);

        if let Ok(s) = lib_cmd.status() {
            if s.success() && lib_path.exists() {
                compiled = true;
            }
        }
    }

    if compiled {
        println!("cargo:rustc-link-search=native={}", out_dir.display());
        println!("cargo:rustc-link-lib=static=calchem_cuda");
        if let Some(lib_dir) = detect_cuda_lib_dir(&nvcc_path) {
            println!("cargo:rustc-link-search=native={}", lib_dir.display());
        }
        println!("cargo:rustc-link-lib=static=cudart_static");
        println!("cargo:rustc-link-lib=dylib=cublas");
        println!("cargo:rustc-link-lib=dylib=cusolver");
        if !cfg!(target_os = "windows") {
            println!("cargo:rustc-link-lib=dylib=stdc++");
            println!("cargo:rustc-link-lib=dylib=dl");
            println!("cargo:rustc-link-lib=dylib=pthread");
            println!("cargo:rustc-link-lib=dylib=rt");
        }
    } else {
        println!("cargo:warning=CUDA kernels could not be built; using CPU fallback");
        println!("cargo:rustc-cfg=no_cuda");
    }
}
