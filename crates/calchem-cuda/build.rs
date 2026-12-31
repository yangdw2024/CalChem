use std::env;
use std::path::{Path, PathBuf};
use std::process::Command;

fn require_cuda() -> bool {
    matches!(
        env::var("CALCHEM_REQUIRE_CUDA").as_deref(),
        Ok("1") | Ok("true") | Ok("TRUE") | Ok("yes")
    )
}

fn fail_or_fallback(msg: &str) {
    if require_cuda() {
        panic!("CALCHEM_REQUIRE_CUDA=1: {msg}");
    }
    println!("cargo:warning={msg}; calchem-cuda will compile with CPU fallback stubs.");
    println!("cargo:rustc-cfg=no_cuda");
}

fn detect_nvcc_supported_archs(nvcc_path: &Path) -> Vec<u32> {
    let out = match Command::new(nvcc_path).arg("--list-gpu-arch").output() {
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

fn select_target_archs(nvcc_path: &Path) -> Vec<u32> {
    let requested: Vec<u32> = if let Ok(raw) = env::var("CALCHEM_CUDA_ARCHS") {
        raw.split([',', ';', ' '])
            .filter_map(|s| {
                s.trim()
                    .trim_start_matches("sm_")
                    .trim_start_matches("compute_")
                    .parse::<u32>()
                    .ok()
            })
            .collect()
    } else {
        vec![80, 86, 89, 90, 120]
    };

    let supported = detect_nvcc_supported_archs(nvcc_path);
    if supported.is_empty() {
        return if requested.is_empty() {
            vec![80, 86, 89, 90, 120]
        } else {
            requested
        };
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
        let exe = if cfg!(target_os = "windows") {
            "nvcc.exe"
        } else {
            "nvcc"
        };
        let cand = PathBuf::from(&cuda_path).join("bin").join(exe);
        if cand.is_file() {
            return Some(cand);
        }
    }
    let probe = if cfg!(target_os = "windows") {
        "where"
    } else {
        "which"
    };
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
                    if let Some(install_root) =
                        s.lines().next().map(str::trim).filter(|l| !l.is_empty())
                    {
                        let msvc_root = PathBuf::from(install_root)
                            .join("VC")
                            .join("Tools")
                            .join("MSVC");
                        if let Ok(entries) = std::fs::read_dir(&msvc_root) {
                            let mut versions: Vec<PathBuf> = entries
                                .flatten()
                                .map(|e| e.path())
                                .filter(|p| {
                                    p.join("bin")
                                        .join("Hostx64")
                                        .join("x64")
                                        .join("cl.exe")
                                        .is_file()
                                })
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

#[cfg(windows)]
fn find_vcvars64(ccbin: &Path) -> Option<PathBuf> {
    let mut cur = ccbin.to_path_buf();
    for _ in 0..8 {
        let cand = cur
            .join("VC")
            .join("Auxiliary")
            .join("Build")
            .join("vcvars64.bat");
        if cand.is_file() {
            return Some(cand);
        }
        if !cur.pop() {
            break;
        }
    }
    None
}

#[cfg(windows)]
fn resolve_windows_msvc_env(ccbin: &Path) -> Option<(String, String)> {
    use std::os::windows::process::CommandExt;
    if let (Ok(inc), Ok(path)) = (env::var("INCLUDE"), env::var("PATH")) {
        if !inc.trim().is_empty() {
            return Some((inc, path));
        }
    }
    let vcvars = find_vcvars64(ccbin)?;
    let raw = format!(
        "/d /s /c \"call \"{}\" >nul 2>&1 && set INCLUDE && set PATH\"",
        vcvars.display()
    );
    let out = Command::new("cmd").raw_arg(raw).output().ok()?;
    if !out.status.success() {
        return None;
    }
    let text = String::from_utf8_lossy(&out.stdout);
    let mut include_val = None;
    let mut path_val = None;
    for line in text.lines() {
        if let Some(v) = line.strip_prefix("INCLUDE=") {
            include_val = Some(v.to_string());
        } else if let Some(v) = line.strip_prefix("PATH=").or_else(|| line.strip_prefix("Path=")) {
            path_val = Some(v.to_string());
        }
    }
    Some((include_val?, path_val.unwrap_or_default()))
}

#[cfg(not(windows))]
fn resolve_windows_msvc_env(_ccbin: &Path) -> Option<(String, String)> {
    None
}

fn push_gencode_args(cmd: &mut Command, archs: &[u32]) {
    if archs.is_empty() {
        return;
    }
    let mut sorted: Vec<u32> = archs.to_vec();
    sorted.sort_unstable();
    sorted.dedup();
    let min_a = sorted[0];
    // Run the heavy LLVM frontend (`cicc`) only ONCE at `compute_{min_a}`, then emit
    // native cubins for every requested SM plus a PTX fallback for forward compatibility.
    let mut codes: Vec<String> = sorted.iter().map(|a| format!("sm_{a}")).collect();
    codes.push(format!("compute_{min_a}"));
    cmd.arg(format!("-gencode=arch=compute_{min_a},code=[{}]", codes.join(",")));
}

fn compile_host_static_lib(
    cu_path: &Path,
    out_dir: &Path,
    lib_path: &Path,
    ccbin: Option<&Path>,
) -> Result<(), String> {
    if cfg!(target_os = "windows") {
        let obj_path = out_dir.join("calchem_cuda_host.obj");
        let (cl_exe, lib_exe) = if let Some(dir) = ccbin {
            let cl = dir.join("cl.exe");
            let lb = dir.join("lib.exe");
            if cl.is_file() && lb.is_file() {
                (cl, lb)
            } else {
                (PathBuf::from("cl.exe"), PathBuf::from("lib.exe"))
            }
        } else {
            (PathBuf::from("cl.exe"), PathBuf::from("lib.exe"))
        };

        let msvc_env = ccbin.and_then(resolve_windows_msvc_env);

        let mut cl_cmd = Command::new(&cl_exe);
        cl_cmd.args([
            "/nologo",
            "/c",
            "/O2",
            "/MD",
            "/EHsc",
            "/std:c++17",
            "/wd4819",
            "/DCALCHEM_HOST_ONLY",
            "/DCALCHEM_USE_RUST_FATBIN",
            "/Tp",
        ]);
        cl_cmd.arg(cu_path);
        cl_cmd.arg(format!("/Fo:{}", obj_path.display()));
        if let Some((ref inc, ref path)) = msvc_env {
            cl_cmd.env("INCLUDE", inc);
            if !path.is_empty() {
                cl_cmd.env("PATH", path);
            }
        }
        let cl_out = cl_cmd
            .output()
            .map_err(|e| format!("failed to launch {}: {e}", cl_exe.display()))?;
        if !cl_out.status.success() {
            return Err(format!(
                "cl.exe host compile failed ({}):\n{}\n{}",
                cl_out.status,
                String::from_utf8_lossy(&cl_out.stdout),
                String::from_utf8_lossy(&cl_out.stderr)
            ));
        }

        let mut lib_cmd = Command::new(&lib_exe);
        lib_cmd.args(["/nologo", &format!("/OUT:{}", lib_path.display())]);
        lib_cmd.arg(&obj_path);
        if let Some((_, ref path)) = msvc_env {
            if !path.is_empty() {
                lib_cmd.env("PATH", path);
            }
        }
        let lib_out = lib_cmd
            .output()
            .map_err(|e| format!("failed to launch {}: {e}", lib_exe.display()))?;
        if !lib_out.status.success() || !lib_path.exists() {
            return Err(format!(
                "lib.exe archive failed ({}):\n{}\n{}",
                lib_out.status,
                String::from_utf8_lossy(&lib_out.stdout),
                String::from_utf8_lossy(&lib_out.stderr)
            ));
        }
        Ok(())
    } else {
        let obj_path = out_dir.join("calchem_cuda_host.o");
        let cxx = env::var("CXX")
            .ok()
            .filter(|s| !s.trim().is_empty())
            .or_else(|| {
                ccbin.map(|p| {
                    if p.is_file() {
                        p.display().to_string()
                    } else {
                        p.join("c++").display().to_string()
                    }
                })
            })
            .unwrap_or_else(|| "c++".to_string());

        let mut cmd = Command::new(&cxx);
        cmd.args([
            "-c",
            "-O3",
            "-std=c++17",
            "-fPIC",
            "-x",
            "c++",
            "-DCALCHEM_HOST_ONLY",
            "-DCALCHEM_USE_RUST_FATBIN",
        ]);
        cmd.arg(cu_path).arg("-o").arg(&obj_path);
        let cxx_out = cmd
            .output()
            .map_err(|e| format!("failed to launch {cxx}: {e}"))?;
        if !cxx_out.status.success() {
            return Err(format!(
                "{cxx} host compile failed ({}):\n{}\n{}",
                cxx_out.status,
                String::from_utf8_lossy(&cxx_out.stdout),
                String::from_utf8_lossy(&cxx_out.stderr)
            ));
        }

        let ar_out = Command::new("ar")
            .args(["rcs"])
            .arg(lib_path)
            .arg(&obj_path)
            .output()
            .map_err(|e| format!("failed to launch ar: {e}"))?;
        if !ar_out.status.success() || !lib_path.exists() {
            return Err(format!(
                "ar archive failed ({}):\n{}\n{}",
                ar_out.status,
                String::from_utf8_lossy(&ar_out.stdout),
                String::from_utf8_lossy(&ar_out.stderr)
            ));
        }
        Ok(())
    }
}

fn main() {
    println!("cargo:rustc-check-cfg=cfg(no_cuda)");
    println!("cargo:rerun-if-changed=src/cuda_kernels.cu");
    println!("cargo:rerun-if-env-changed=CALCHEM_CUDA_ARCHS");
    println!("cargo:rerun-if-env-changed=CALCHEM_CUDA_CCBIN");
    println!("cargo:rerun-if-env-changed=CALCHEM_REQUIRE_CUDA");
    println!("cargo:rerun-if-env-changed=CUDA_PATH");
    println!("cargo:rerun-if-env-changed=CXX");

    let Some(nvcc_path) = find_nvcc_path() else {
        fail_or_fallback("NVCC not found");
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

    let archs = select_target_archs(&nvcc_path);
    let ccbin = if cfg!(target_os = "windows") {
        detect_windows_ccbin()
    } else {
        env::var("CALCHEM_CUDA_CCBIN").ok().map(PathBuf::from)
    };

    // Step 1: Compile multi-arch device fatbin (+ PTX JIT fallback) via NVCC.
    let mut fb_cmd = Command::new(&nvcc_path);
    if let Some(ref cc) = ccbin {
        fb_cmd.arg("-ccbin").arg(cc);
    }
    push_gencode_args(&mut fb_cmd, &archs);
    fb_cmd.arg("--fatbin").arg("-O3").args(["--threads", "1"]);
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

    match fb_cmd.output() {
        Ok(o) if o.status.success() && fatbin_path.exists() => {}
        Ok(o) => {
            fail_or_fallback(&format!(
                "nvcc --fatbin failed ({}):\n{}\n{}",
                o.status,
                String::from_utf8_lossy(&o.stdout),
                String::from_utf8_lossy(&o.stderr)
            ));
            return;
        }
        Err(e) => {
            fail_or_fallback(&format!("failed to invoke nvcc --fatbin: {e}"));
            return;
        }
    }

    // Step 2: Compile host-only static library using the host C++17 toolchain.
    // No nvcc --lib, no cudart_static, no cublas/cusolver link-time dependencies.
    if let Err(err) = compile_host_static_lib(&cu_path, &out_dir, &lib_path, ccbin.as_deref()) {
        fail_or_fallback(&err);
        return;
    }

    println!("cargo:rustc-link-search=native={}", out_dir.display());
    println!("cargo:rustc-link-lib=static=calchem_cuda");
    if !cfg!(target_os = "windows") {
        println!("cargo:rustc-link-lib=dylib=stdc++");
        println!("cargo:rustc-link-lib=dylib=dl");
        println!("cargo:rustc-link-lib=dylib=pthread");
        println!("cargo:rustc-link-lib=dylib=rt");
    }
}
