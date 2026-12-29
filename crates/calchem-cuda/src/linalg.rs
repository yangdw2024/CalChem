//! Native GPU linear algebra (dynamically loaded cuBLAS GEMM & cuSOLVER
//! symmetric/generalized eigensolvers) sharing the CUDA Driver API primary
//! context, with strict `CALCHEM_MAX_GPU_MEM_MB` budgeting and graceful CPU
//! fallback when CUDA libraries are absent or unavailable.

use calchem_model::CalcError;

#[cfg(not(no_cuda))]
mod gpu {
    use super::*;
    use std::ffi::{c_char, c_void, CString};
    use std::path::{Path, PathBuf};
    use std::sync::{Mutex, OnceLock};

    const CUBLAS_OP_N: i32 = 0;
    const CUBLAS_OP_T: i32 = 1;
    const CUBLAS_FILL_MODE_LOWER: i32 = 0;
    const CUSOLVER_EIG_MODE_VECTOR: i32 = 1;
    const CUSOLVER_EIG_TYPE_1: i32 = 1;

    // Shared Primary Context C ABI implemented in `cuda_kernels.cu`
    extern "C" {
        fn calchem_cuda_bind_context() -> i32;
        fn calchem_cuda_mem_alloc(dev_ptr: *mut u64, bytes: usize) -> i32;
        fn calchem_cuda_mem_free(dev_ptr: u64) -> i32;
        fn calchem_cuda_mem_zero(dev_ptr: u64, bytes: usize) -> i32;
        fn calchem_cuda_memcpy_htod(dst: u64, src: *const c_void, bytes: usize) -> i32;
        fn calchem_cuda_memcpy_dtoh(dst: *mut c_void, src: u64, bytes: usize) -> i32;
        fn calchem_cuda_transpose_qnf_to_nqf(
            d_in: u64,
            d_out: u64,
            q_len: i32,
            n: i32,
            nf: i32,
        ) -> i32;
        fn calchem_cuda_gather_sym_submatrix_batch(
            d_pao_pao: u64,
            d_fit_ids: u64,
            d_dom_ids: u64,
            d_raw_out: u64,
            n_pao_sym: u64,
            cq_len: i32,
            n_dom: i32,
        ) -> i32;
    }

    type FnCublasCreate = unsafe extern "C" fn(*mut *mut c_void) -> i32;
    type FnCublasDestroy = unsafe extern "C" fn(*mut c_void) -> i32;
    type FnCublasDgemm = unsafe extern "C" fn(
        handle: *mut c_void,
        transa: i32,
        transb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const f64,
        a: *const f64,
        lda: i32,
        b: *const f64,
        ldb: i32,
        beta: *const f64,
        c: *mut f64,
        ldc: i32,
    ) -> i32;
    type FnCublasSgemm = unsafe extern "C" fn(
        handle: *mut c_void,
        transa: i32,
        transb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const f32,
        a: *const f32,
        lda: i32,
        b: *const f32,
        ldb: i32,
        beta: *const f32,
        c: *mut f32,
        ldc: i32,
    ) -> i32;
    type FnCublasSgemmStridedBatched = unsafe extern "C" fn(
        handle: *mut c_void,
        transa: i32,
        transb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const f32,
        a: *const f32,
        lda: i32,
        stride_a: i64,
        b: *const f32,
        ldb: i32,
        stride_b: i64,
        beta: *const f32,
        c: *mut f32,
        ldc: i32,
        stride_c: i64,
        batch_count: i32,
    ) -> i32;
    type FnCublasDgemmStridedBatched = unsafe extern "C" fn(
        handle: *mut c_void,
        transa: i32,
        transb: i32,
        m: i32,
        n: i32,
        k: i32,
        alpha: *const f64,
        a: *const f64,
        lda: i32,
        stride_a: i64,
        b: *const f64,
        ldb: i32,
        stride_b: i64,
        beta: *const f64,
        c: *mut f64,
        ldc: i32,
        stride_c: i64,
        batch_count: i32,
    ) -> i32;

    type FnCusolverCreate = unsafe extern "C" fn(*mut *mut c_void) -> i32;
    type FnCusolverDestroy = unsafe extern "C" fn(*mut c_void) -> i32;
    type FnCusolverDsyevdBufSize = unsafe extern "C" fn(
        handle: *mut c_void,
        jobz: i32,
        uplo: i32,
        n: i32,
        a: *const f64,
        lda: i32,
        w: *const f64,
        lwork: *mut i32,
    ) -> i32;
    type FnCusolverDsyevd = unsafe extern "C" fn(
        handle: *mut c_void,
        jobz: i32,
        uplo: i32,
        n: i32,
        a: *mut f64,
        lda: i32,
        w: *mut f64,
        work: *mut f64,
        lwork: i32,
        info: *mut i32,
    ) -> i32;
    type FnCusolverDsygvdBufSize = unsafe extern "C" fn(
        handle: *mut c_void,
        itype: i32,
        jobz: i32,
        uplo: i32,
        n: i32,
        a: *const f64,
        lda: i32,
        b: *const f64,
        ldb: i32,
        w: *const f64,
        lwork: *mut i32,
    ) -> i32;
    type FnCusolverDsygvd = unsafe extern "C" fn(
        handle: *mut c_void,
        itype: i32,
        jobz: i32,
        uplo: i32,
        n: i32,
        a: *mut f64,
        lda: i32,
        b: *mut f64,
        ldb: i32,
        w: *mut f64,
        work: *mut f64,
        lwork: i32,
        info: *mut i32,
    ) -> i32;

    #[cfg(windows)]
    mod os_dl {
        use super::*;
        use std::os::windows::ffi::OsStrExt;

        const LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR: u32 = 0x0000_0100;
        const LOAD_LIBRARY_SEARCH_DEFAULT_DIRS: u32 = 0x0000_1000;

        #[link(name = "kernel32")]
        extern "system" {
            fn LoadLibraryExW(
                lib_file_name: *const u16,
                file: *mut c_void,
                flags: u32,
            ) -> *mut c_void;
            fn GetProcAddress(module: *mut c_void, proc_name: *const c_char) -> *mut c_void;
        }

        pub fn load_library(name_or_path: &Path) -> Option<*mut c_void> {
            let mut wide: Vec<u16> = name_or_path.as_os_str().encode_wide().collect();
            wide.push(0);
            let flags = if name_or_path.is_absolute() {
                LOAD_LIBRARY_SEARCH_DLL_LOAD_DIR | LOAD_LIBRARY_SEARCH_DEFAULT_DIRS
            } else {
                0
            };
            let h = unsafe { LoadLibraryExW(wide.as_ptr(), std::ptr::null_mut(), flags) };
            if h.is_null() {
                None
            } else {
                Some(h)
            }
        }

        pub fn get_symbol(module: *mut c_void, name: &str) -> Option<*mut c_void> {
            let cname = CString::new(name).ok()?;
            let sym = unsafe { GetProcAddress(module, cname.as_ptr()) };
            if sym.is_null() {
                None
            } else {
                Some(sym)
            }
        }

        pub const CUBLAS_NAMES: &[&str] = &["cublas64_13.dll", "cublas64_12.dll", "cublas64_11.dll"];
        pub const CUSOLVER_NAMES: &[&str] = &[
            "cusolver64_13.dll",
            "cusolver64_12.dll",
            "cusolver64_11.dll",
        ];
    }

    #[cfg(unix)]
    mod os_dl {
        use super::*;
        use std::os::unix::ffi::OsStrExt;

        const RTLD_LAZY: i32 = 1;
        const RTLD_LOCAL: i32 = 0;

        extern "C" {
            fn dlopen(filename: *const c_char, flag: i32) -> *mut c_void;
            fn dlsym(handle: *mut c_void, symbol: *const c_char) -> *mut c_void;
        }

        pub fn load_library(name_or_path: &Path) -> Option<*mut c_void> {
            let cpath = CString::new(name_or_path.as_os_str().as_bytes()).ok()?;
            let h = unsafe { dlopen(cpath.as_ptr(), RTLD_LAZY | RTLD_LOCAL) };
            if h.is_null() {
                None
            } else {
                Some(h)
            }
        }

        pub fn get_symbol(module: *mut c_void, name: &str) -> Option<*mut c_void> {
            let cname = CString::new(name).ok()?;
            let sym = unsafe { dlsym(module, cname.as_ptr()) };
            if sym.is_null() {
                None
            } else {
                Some(sym)
            }
        }

        pub const CUBLAS_NAMES: &[&str] = &[
            "libcublas.so.13",
            "libcublas.so.12",
            "libcublas.so.11",
            "libcublas.so",
        ];
        pub const CUSOLVER_NAMES: &[&str] = &[
            "libcusolver.so.13",
            "libcusolver.so.12",
            "libcusolver.so.11",
            "libcusolver.so",
        ];
    }

    fn candidate_dirs() -> Vec<PathBuf> {
        let mut dirs = Vec::new();
        // 1. Explicit override directory
        if let Ok(raw) = std::env::var("CALCHEM_CUDA_LIB_DIR") {
            let p = PathBuf::from(raw.trim());
            if p.is_dir() {
                dirs.push(p);
            }
        }
        // 2. CUDA_PATH (including CUDA 13 bin\x64 layout)
        if let Ok(raw) = std::env::var("CUDA_PATH") {
            let base = PathBuf::from(raw.trim());
            for sub in [
                &["bin", "x64"][..],
                &["bin"][..],
                &["lib64"][..],
                &["lib", "x64"][..],
                &["lib"][..],
            ] {
                let mut p = base.clone();
                for s in sub {
                    p.push(s);
                }
                if p.is_dir() && !dirs.contains(&p) {
                    dirs.push(p);
                }
            }
        }
        // 3. Conda environment (Colab / conda-forge CUDA packages)
        if let Ok(raw) = std::env::var("CONDA_PREFIX") {
            let base = PathBuf::from(raw.trim());
            for sub in [
                &["Library", "bin"][..],
                &["lib64"][..],
                &["lib"][..],
            ] {
                let mut p = base.clone();
                for s in sub {
                    p.push(s);
                }
                if p.is_dir() && !dirs.contains(&p) {
                    dirs.push(p);
                }
            }
        }
        dirs
    }

    fn try_load_any(dirs: &[PathBuf], names: &[&str]) -> Option<*mut c_void> {
        for dir in dirs {
            for &name in names {
                let full = dir.join(name);
                if full.is_file() {
                    if let Some(h) = os_dl::load_library(&full) {
                        return Some(h);
                    }
                }
            }
        }
        // 4. System default search paths
        for &name in names {
            if let Some(h) = os_dl::load_library(Path::new(name)) {
                return Some(h);
            }
        }
        None
    }

    struct DynLinalgApi {
        _cublas_lib: *mut c_void,
        _cusolver_lib: *mut c_void,
        cublas_create: FnCublasCreate,
        cublas_destroy: FnCublasDestroy,
        cublas_dgemm: FnCublasDgemm,
        cublas_sgemm: FnCublasSgemm,
        cublas_dgemm_strided_batched: Option<FnCublasDgemmStridedBatched>,
        cublas_sgemm_strided_batched: Option<FnCublasSgemmStridedBatched>,
        cusolver_create: FnCusolverCreate,
        cusolver_destroy: FnCusolverDestroy,
        cusolver_dsyevd_bufsize: FnCusolverDsyevdBufSize,
        cusolver_dsyevd: FnCusolverDsyevd,
        cusolver_dsygvd_bufsize: FnCusolverDsygvdBufSize,
        cusolver_dsygvd: FnCusolverDsygvd,
    }
    unsafe impl Send for DynLinalgApi {}
    unsafe impl Sync for DynLinalgApi {}

    impl DynLinalgApi {
        fn load() -> Option<Self> {
            let dirs = candidate_dirs();
            let cb_lib = try_load_any(&dirs, os_dl::CUBLAS_NAMES)?;
            let cs_lib = try_load_any(&dirs, os_dl::CUSOLVER_NAMES)?;
            unsafe {
                let cublas_create: FnCublasCreate =
                    std::mem::transmute(os_dl::get_symbol(cb_lib, "cublasCreate_v2")?);
                let cublas_destroy: FnCublasDestroy =
                    std::mem::transmute(os_dl::get_symbol(cb_lib, "cublasDestroy_v2")?);
                let cublas_dgemm: FnCublasDgemm =
                    std::mem::transmute(os_dl::get_symbol(cb_lib, "cublasDgemm_v2")?);
                let cublas_sgemm: FnCublasSgemm =
                    std::mem::transmute(os_dl::get_symbol(cb_lib, "cublasSgemm_v2")?);
                let cublas_dgemm_strided_batched: Option<FnCublasDgemmStridedBatched> =
                    os_dl::get_symbol(cb_lib, "cublasDgemmStridedBatched")
                        .map(|s| std::mem::transmute(s));
                let cublas_sgemm_strided_batched: Option<FnCublasSgemmStridedBatched> =
                    os_dl::get_symbol(cb_lib, "cublasSgemmStridedBatched")
                        .map(|s| std::mem::transmute(s));

                let cusolver_create: FnCusolverCreate =
                    std::mem::transmute(os_dl::get_symbol(cs_lib, "cusolverDnCreate")?);
                let cusolver_destroy: FnCusolverDestroy =
                    std::mem::transmute(os_dl::get_symbol(cs_lib, "cusolverDnDestroy")?);
                let cusolver_dsyevd_bufsize: FnCusolverDsyevdBufSize =
                    std::mem::transmute(os_dl::get_symbol(cs_lib, "cusolverDnDsyevd_bufferSize")?);
                let cusolver_dsyevd: FnCusolverDsyevd =
                    std::mem::transmute(os_dl::get_symbol(cs_lib, "cusolverDnDsyevd")?);
                let cusolver_dsygvd_bufsize: FnCusolverDsygvdBufSize =
                    std::mem::transmute(os_dl::get_symbol(cs_lib, "cusolverDnDsygvd_bufferSize")?);
                let cusolver_dsygvd: FnCusolverDsygvd =
                    std::mem::transmute(os_dl::get_symbol(cs_lib, "cusolverDnDsygvd")?);

                Some(Self {
                    _cublas_lib: cb_lib,
                    _cusolver_lib: cs_lib,
                    cublas_create,
                    cublas_destroy,
                    cublas_dgemm,
                    cublas_sgemm,
                    cublas_dgemm_strided_batched,
                    cublas_sgemm_strided_batched,
                    cusolver_create,
                    cusolver_destroy,
                    cusolver_dsyevd_bufsize,
                    cusolver_dsyevd,
                    cusolver_dsygvd_bufsize,
                    cusolver_dsygvd,
                })
            }
        }
    }

    struct LinalgHandles {
        api: &'static DynLinalgApi,
        cublas: *mut c_void,
        cusolver: *mut c_void,
    }
    unsafe impl Send for LinalgHandles {}

    impl Drop for LinalgHandles {
        fn drop(&mut self) {
            unsafe {
                if !self.cusolver.is_null() {
                    (self.api.cusolver_destroy)(self.cusolver);
                }
                if !self.cublas.is_null() {
                    (self.api.cublas_destroy)(self.cublas);
                }
            }
        }
    }

    fn dyn_api() -> Option<&'static DynLinalgApi> {
        static API: OnceLock<Option<DynLinalgApi>> = OnceLock::new();
        API.get_or_init(DynLinalgApi::load).as_ref()
    }

    pub fn is_gpu_linalg_available() -> bool {
        with_handles(|_| Some(())).is_some()
    }

    fn with_handles<T>(f: impl FnOnce(&LinalgHandles) -> Option<T>) -> Option<T> {
        // Always bind the shared primary context on the calling thread first
        // so Rayon worker threads never run cuBLAS/cuSOLVER with a null context.
        if !crate::is_cuda_available() {
            return None;
        }
        if unsafe { calchem_cuda_bind_context() } != 0 {
            return None;
        }

        static HANDLES: OnceLock<Mutex<Option<LinalgHandles>>> = OnceLock::new();
        let mtx = HANDLES.get_or_init(|| {
            let Some(api) = dyn_api() else {
                return Mutex::new(None);
            };
            unsafe {
                let mut cb: *mut c_void = std::ptr::null_mut();
                let mut cs: *mut c_void = std::ptr::null_mut();
                if (api.cublas_create)(&mut cb) != 0 || cb.is_null() {
                    return Mutex::new(None);
                }
                if (api.cusolver_create)(&mut cs) != 0 || cs.is_null() {
                    (api.cublas_destroy)(cb);
                    return Mutex::new(None);
                }
                Mutex::new(Some(LinalgHandles {
                    api,
                    cublas: cb,
                    cusolver: cs,
                }))
            }
        });
        let guard = mtx.lock().ok()?;
        let h = guard.as_ref()?;
        f(h)
    }

    struct DevBuf {
        ptr: u64,
    }

    impl DevBuf {
        fn alloc(bytes: usize) -> Option<Self> {
            if bytes == 0 {
                return None;
            }
            let mut ptr: u64 = 0;
            let rc = unsafe { calchem_cuda_mem_alloc(&mut ptr, bytes) };
            if rc != 0 || ptr == 0 {
                return None;
            }
            Some(Self { ptr })
        }

        fn upload<T>(&self, src: &[T]) -> bool {
            let bytes = match src.len().checked_mul(std::mem::size_of::<T>()) {
                Some(b) if b > 0 => b,
                _ => return false,
            };
            unsafe {
                calchem_cuda_memcpy_htod(self.ptr, src.as_ptr() as *const c_void, bytes) == 0
            }
        }

        fn download<T>(&self, dst: &mut [T]) -> bool {
            let bytes = match dst.len().checked_mul(std::mem::size_of::<T>()) {
                Some(b) if b > 0 => b,
                _ => return false,
            };
            unsafe {
                calchem_cuda_memcpy_dtoh(dst.as_mut_ptr() as *mut c_void, self.ptr, bytes) == 0
            }
        }
    }

    impl Drop for DevBuf {
        fn drop(&mut self) {
            if self.ptr != 0 {
                unsafe {
                    let _ = calchem_cuda_mem_free(self.ptr);
                }
            }
        }
    }

    fn fits_gpu_budget(bytes: usize) -> bool {
        bytes <= crate::resolve_gpu_memory_limit()
    }

    /// Public RAII device-resident `f32` buffer sharing the CUDA primary context.
    pub struct GpuBufF32 {
        ptr: u64,
        len: usize,
    }
    unsafe impl Send for GpuBufF32 {}

    impl GpuBufF32 {
        pub fn alloc_f32(len: usize) -> Option<Self> {
            let bytes = len.checked_mul(std::mem::size_of::<f32>())?;
            if bytes == 0 || !crate::is_cuda_available() || !fits_gpu_budget(bytes) {
                return None;
            }
            let mut ptr: u64 = 0;
            let rc = unsafe { calchem_cuda_mem_alloc(&mut ptr, bytes) };
            if rc != 0 || ptr == 0 {
                return None;
            }
            Some(Self { ptr, len })
        }

        pub fn upload_f32(src: &[f32]) -> Option<Self> {
            let buf = Self::alloc_f32(src.len())?;
            if !buf.upload_slice(0, src) {
                return None;
            }
            Some(buf)
        }

        pub fn upload_slice(&self, offset: usize, src: &[f32]) -> bool {
            let Some(end) = offset.checked_add(src.len()) else { return false; };
            if end > self.len { return false; }
            if src.is_empty() { return true; }
            let (Some(bo), Some(bytes)) = (offset.checked_mul(4), src.len().checked_mul(4)) else { return false; };
            unsafe {
                calchem_cuda_memcpy_htod(self.ptr.wrapping_add(bo as u64), src.as_ptr() as *const c_void, bytes) == 0
            }
        }

        pub fn download_f32(&self, dst: &mut [f32]) -> bool {
            if dst.len() != self.len { return false; }
            let Some(bytes) = dst.len().checked_mul(4) else { return false; };
            if bytes == 0 { return true; }
            unsafe {
                calchem_cuda_memcpy_dtoh(dst.as_mut_ptr() as *mut c_void, self.ptr, bytes) == 0
            }
        }

        pub fn zero(&self) -> bool {
            let Some(bytes) = self.len.checked_mul(4) else { return false; };
            if bytes == 0 { return true; }
            unsafe { calchem_cuda_mem_zero(self.ptr, bytes) == 0 }
        }

        #[inline]
        pub fn as_dev_ptr(&self) -> u64 { self.ptr }
        #[inline]
        pub fn len(&self) -> usize { self.len }
        #[inline]
        pub fn is_empty(&self) -> bool { self.len == 0 }
    }

    impl Drop for GpuBufF32 {
        fn drop(&mut self) {
            if self.ptr != 0 {
                unsafe { let _ = calchem_cuda_mem_free(self.ptr); }
            }
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cublas_sgemm_dev(
        m: usize, n: usize, k: usize, alpha: f32,
        a: &GpuBufF32, a_off: usize, trans_a: bool,
        b: &GpuBufF32, b_off: usize, trans_b: bool,
        beta: f32, c: &GpuBufF32, c_off: usize,
    ) -> Result<bool, CalcError> {
        if m == 0 || n == 0 || k == 0 { return Ok(true); }
        let a_cols = if trans_a { m } else { k };
        let b_cols = if trans_b { k } else { n };
        if m > i32::MAX as usize || n > i32::MAX as usize || k > i32::MAX as usize {
            return Ok(false);
        }
        let ok = with_handles(|h| {
            let op_a = if trans_a { CUBLAS_OP_T } else { CUBLAS_OP_N };
            let op_b = if trans_b { CUBLAS_OP_T } else { CUBLAS_OP_N };
            let pa = a.ptr.wrapping_add((a_off * 4) as u64) as *const f32;
            let pb = b.ptr.wrapping_add((b_off * 4) as u64) as *const f32;
            let pc = c.ptr.wrapping_add((c_off * 4) as u64) as *mut f32;
            let rc = unsafe {
                (h.api.cublas_sgemm)(
                    h.cublas, op_b, op_a,
                    n as i32, m as i32, k as i32,
                    &alpha, pb, b_cols as i32, pa, a_cols as i32, &beta, pc, n as i32,
                )
            };
            if rc == 0 { Some(()) } else { None }
        });
        Ok(ok.is_some())
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cublas_sgemm_strided_batched_dev(
        m: usize, n: usize, k: usize, alpha: f32,
        a: &GpuBufF32, a_off: usize, lda: usize, stride_a: i64, trans_a: bool,
        b: &GpuBufF32, b_off: usize, ldb: usize, stride_b: i64, trans_b: bool,
        beta: f32, c: &GpuBufF32, c_off: usize, ldc: usize, stride_c: i64,
        batch_count: usize,
    ) -> Result<bool, CalcError> {
        if m == 0 || n == 0 || k == 0 || batch_count == 0 { return Ok(true); }
        if m > i32::MAX as usize || n > i32::MAX as usize || k > i32::MAX as usize || batch_count > i32::MAX as usize {
            return Ok(false);
        }
        let ok = with_handles(|h| {
            let fn_sb = h.api.cublas_sgemm_strided_batched?;
            let op_a = if trans_a { CUBLAS_OP_T } else { CUBLAS_OP_N };
            let op_b = if trans_b { CUBLAS_OP_T } else { CUBLAS_OP_N };
            let pa = a.ptr.wrapping_add((a_off * 4) as u64) as *const f32;
            let pb = b.ptr.wrapping_add((b_off * 4) as u64) as *const f32;
            let pc = c.ptr.wrapping_add((c_off * 4) as u64) as *mut f32;
            let rc = unsafe {
                fn_sb(
                    h.cublas, op_b, op_a,
                    n as i32, m as i32, k as i32,
                    &alpha, pb, ldb as i32, stride_b,
                    pa, lda as i32, stride_a,
                    &beta, pc, ldc as i32, stride_c,
                    batch_count as i32,
                )
            };
            if rc == 0 { Some(()) } else { None }
        });
        Ok(ok.is_some())
    }

    /// Public RAII device-resident `f64` buffer sharing the CUDA primary context.
    pub struct GpuBuf {
        ptr: u64,
        len: usize,
    }
    unsafe impl Send for GpuBuf {}

    impl GpuBuf {
        pub fn alloc_f64(len: usize) -> Option<Self> {
            let bytes = len.checked_mul(std::mem::size_of::<f64>())?;
            if bytes == 0 || !crate::is_cuda_available() {
                return None;
            }
            if !fits_gpu_budget(bytes) {
                return None;
            }
            let mut ptr: u64 = 0;
            let rc = unsafe { calchem_cuda_mem_alloc(&mut ptr, bytes) };
            if rc != 0 || ptr == 0 {
                return None;
            }
            Some(Self { ptr, len })
        }

        pub fn upload_f64(src: &[f64]) -> Option<Self> {
            let buf = Self::alloc_f64(src.len())?;
            if !buf.upload_slice(0, src) {
                return None;
            }
            Some(buf)
        }

        pub fn upload_slice(&self, offset: usize, src: &[f64]) -> bool {
            let Some(end) = offset.checked_add(src.len()) else {
                return false;
            };
            if end > self.len {
                return false;
            }
            if src.is_empty() {
                return true;
            }
            let Some(byte_off) = offset.checked_mul(8) else {
                return false;
            };
            let Some(bytes) = src.len().checked_mul(8) else {
                return false;
            };
            unsafe {
                calchem_cuda_memcpy_htod(
                    self.ptr.wrapping_add(byte_off as u64),
                    src.as_ptr() as *const c_void,
                    bytes,
                ) == 0
            }
        }

        pub fn download_slice(&self, offset: usize, dst: &mut [f64]) -> bool {
            let Some(end) = offset.checked_add(dst.len()) else {
                return false;
            };
            if end > self.len {
                return false;
            }
            if dst.is_empty() {
                return true;
            }
            let Some(byte_off) = offset.checked_mul(8) else {
                return false;
            };
            let Some(bytes) = dst.len().checked_mul(8) else {
                return false;
            };
            unsafe {
                calchem_cuda_memcpy_dtoh(
                    dst.as_mut_ptr() as *mut c_void,
                    self.ptr.wrapping_add(byte_off as u64),
                    bytes,
                ) == 0
            }
        }

        pub fn download_f64(&self, dst: &mut [f64]) -> bool {
            if dst.len() != self.len {
                return false;
            }
            self.download_slice(0, dst)
        }

        pub fn zero(&self) -> bool {
            let Some(bytes) = self.len.checked_mul(8) else {
                return false;
            };
            if bytes == 0 {
                return true;
            }
            unsafe { calchem_cuda_mem_zero(self.ptr, bytes) == 0 }
        }

        #[inline]
        pub fn as_dev_ptr(&self) -> u64 {
            self.ptr
        }

        #[inline]
        pub fn len(&self) -> usize {
            self.len
        }

        #[inline]
        pub fn is_empty(&self) -> bool {
            self.len == 0
        }
    }

    impl Drop for GpuBuf {
        fn drop(&mut self) {
            if self.ptr != 0 {
                unsafe {
                    let _ = calchem_cuda_mem_free(self.ptr);
                }
            }
        }
    }

    /// Device-resident row-major `C = alpha * op(A) * op(B) + beta * C` with ZERO HtoD/DtoH.
    #[allow(clippy::too_many_arguments)]
    pub fn cublas_dgemm_dev(
        m: usize,
        n: usize,
        k: usize,
        alpha: f64,
        a: &GpuBuf,
        a_off: usize,
        trans_a: bool,
        b: &GpuBuf,
        b_off: usize,
        trans_b: bool,
        beta: f64,
        c: &GpuBuf,
        c_off: usize,
    ) -> Result<bool, CalcError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(true);
        }
        let a_rows = if trans_a { k } else { m };
        let a_cols = if trans_a { m } else { k };
        let b_rows = if trans_b { n } else { k };
        let b_cols = if trans_b { k } else { n };
        let Some(a_elems) = a_rows.checked_mul(a_cols) else {
            return Ok(false);
        };
        let Some(b_elems) = b_rows.checked_mul(b_cols) else {
            return Ok(false);
        };
        let Some(c_elems) = m.checked_mul(n) else {
            return Ok(false);
        };
        if a_off.saturating_add(a_elems) > a.len()
            || b_off.saturating_add(b_elems) > b.len()
            || c_off.saturating_add(c_elems) > c.len()
        {
            return Err(CalcError::LinearAlgebra("cuBLAS dgemm_dev bounds error".into()));
        }
        if m > i32::MAX as usize || n > i32::MAX as usize || k > i32::MAX as usize {
            return Ok(false);
        }
        let ok = with_handles(|h| {
            let op_a = if trans_a { CUBLAS_OP_T } else { CUBLAS_OP_N };
            let op_b = if trans_b { CUBLAS_OP_T } else { CUBLAS_OP_N };
            let pa = a.ptr.wrapping_add((a_off * 8) as u64) as *const f64;
            let pb = b.ptr.wrapping_add((b_off * 8) as u64) as *const f64;
            let pc = c.ptr.wrapping_add((c_off * 8) as u64) as *mut f64;
            let rc = unsafe {
                (h.api.cublas_dgemm)(
                    h.cublas,
                    op_b,
                    op_a,
                    n as i32,
                    m as i32,
                    k as i32,
                    &alpha,
                    pb,
                    b_cols as i32,
                    pa,
                    a_cols as i32,
                    &beta,
                    pc,
                    n as i32,
                )
            };
            if rc == 0 { Some(()) } else { None }
        });
        Ok(ok.is_some())
    }

    /// Device-resident strided-batched row-major DGEMM:
    /// `C[g] = alpha * op(A[g]) * op(B[g]) + beta * C[g]` for `g = 0..batch_count`.
    #[allow(clippy::too_many_arguments)]
    pub fn cublas_dgemm_strided_batched_dev(
        m: usize,
        n: usize,
        k: usize,
        alpha: f64,
        a: &GpuBuf,
        a_off: usize,
        lda: usize,
        stride_a: i64,
        trans_a: bool,
        b: &GpuBuf,
        b_off: usize,
        ldb: usize,
        stride_b: i64,
        trans_b: bool,
        beta: f64,
        c: &GpuBuf,
        c_off: usize,
        ldc: usize,
        stride_c: i64,
        batch_count: usize,
    ) -> Result<bool, CalcError> {
        if m == 0 || n == 0 || k == 0 || batch_count == 0 {
            return Ok(true);
        }
        if m > i32::MAX as usize
            || n > i32::MAX as usize
            || k > i32::MAX as usize
            || lda > i32::MAX as usize
            || ldb > i32::MAX as usize
            || ldc > i32::MAX as usize
            || batch_count > i32::MAX as usize
        {
            return Ok(false);
        }
        let ok = with_handles(|h| {
            let fn_sb = h.api.cublas_dgemm_strided_batched?;
            let op_a = if trans_a { CUBLAS_OP_T } else { CUBLAS_OP_N };
            let op_b = if trans_b { CUBLAS_OP_T } else { CUBLAS_OP_N };
            let pa = a.ptr.wrapping_add((a_off * 8) as u64) as *const f64;
            let pb = b.ptr.wrapping_add((b_off * 8) as u64) as *const f64;
            let pc = c.ptr.wrapping_add((c_off * 8) as u64) as *mut f64;
            let rc = unsafe {
                fn_sb(
                    h.cublas,
                    op_b,
                    op_a,
                    n as i32,
                    m as i32,
                    k as i32,
                    &alpha,
                    pb,
                    ldb as i32,
                    stride_b,
                    pa,
                    lda as i32,
                    stride_a,
                    &beta,
                    pc,
                    ldc as i32,
                    stride_c,
                    batch_count as i32,
                )
            };
            if rc == 0 { Some(()) } else { None }
        });
        Ok(ok.is_some())
    }

    pub fn cublas_dgemm_row_major(
        m: usize,
        n: usize,
        k: usize,
        alpha: f64,
        a: &[f64],
        trans_a: bool,
        b: &[f64],
        trans_b: bool,
        beta: f64,
        c: &mut [f64],
    ) -> Result<bool, CalcError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(true);
        }
        let a_rows = if trans_a { k } else { m };
        let a_cols = if trans_a { m } else { k };
        let b_rows = if trans_b { n } else { k };
        let b_cols = if trans_b { k } else { n };
        let Some(a_elems) = a_rows.checked_mul(a_cols) else {
            return Err(CalcError::LinearAlgebra("cuBLAS dgemm A size overflow".into()));
        };
        let Some(b_elems) = b_rows.checked_mul(b_cols) else {
            return Err(CalcError::LinearAlgebra("cuBLAS dgemm B size overflow".into()));
        };
        let Some(c_elems) = m.checked_mul(n) else {
            return Err(CalcError::LinearAlgebra("cuBLAS dgemm C size overflow".into()));
        };
        if a.len() != a_elems || b.len() != b_elems || c.len() != c_elems {
            return Err(CalcError::LinearAlgebra("cuBLAS dgemm dimension mismatch".into()));
        }
        if m > i32::MAX as usize || n > i32::MAX as usize || k > i32::MAX as usize {
            return Ok(false);
        }
        let total_bytes = a_elems
            .saturating_add(b_elems)
            .saturating_add(c_elems)
            .saturating_mul(std::mem::size_of::<f64>());
        if !fits_gpu_budget(total_bytes) {
            return Ok(false);
        }

        let ok = with_handles(|h| {
            let da = DevBuf::alloc(a_elems.checked_mul(8)?)?;
            let db = DevBuf::alloc(b_elems.checked_mul(8)?)?;
            let dc = DevBuf::alloc(c_elems.checked_mul(8)?)?;
            if !da.upload(a) || !db.upload(b) {
                return None;
            }
            if beta != 0.0 && !dc.upload(c) {
                return None;
            }
            let op_a = if trans_a { CUBLAS_OP_T } else { CUBLAS_OP_N };
            let op_b = if trans_b { CUBLAS_OP_T } else { CUBLAS_OP_N };
            let rc = unsafe {
                (h.api.cublas_dgemm)(
                    h.cublas,
                    op_b,
                    op_a,
                    n as i32,
                    m as i32,
                    k as i32,
                    &alpha,
                    db.ptr as *const f64,
                    b_cols as i32,
                    da.ptr as *const f64,
                    a_cols as i32,
                    &beta,
                    dc.ptr as *mut f64,
                    n as i32,
                )
            };
            if rc != 0 || !dc.download(c) {
                return None;
            }
            Some(())
        });
        Ok(ok.is_some())
    }

    pub fn cublas_sgemm_row_major(
        m: usize,
        n: usize,
        k: usize,
        alpha: f32,
        a: &[f32],
        trans_a: bool,
        b: &[f32],
        trans_b: bool,
        beta: f32,
        c: &mut [f32],
    ) -> Result<bool, CalcError> {
        if m == 0 || n == 0 || k == 0 {
            return Ok(true);
        }
        let a_rows = if trans_a { k } else { m };
        let a_cols = if trans_a { m } else { k };
        let b_rows = if trans_b { n } else { k };
        let b_cols = if trans_b { k } else { n };
        let Some(a_elems) = a_rows.checked_mul(a_cols) else {
            return Err(CalcError::LinearAlgebra("cuBLAS sgemm A size overflow".into()));
        };
        let Some(b_elems) = b_rows.checked_mul(b_cols) else {
            return Err(CalcError::LinearAlgebra("cuBLAS sgemm B size overflow".into()));
        };
        let Some(c_elems) = m.checked_mul(n) else {
            return Err(CalcError::LinearAlgebra("cuBLAS sgemm C size overflow".into()));
        };
        if a.len() != a_elems || b.len() != b_elems || c.len() != c_elems {
            return Err(CalcError::LinearAlgebra("cuBLAS sgemm dimension mismatch".into()));
        }
        if m > i32::MAX as usize || n > i32::MAX as usize || k > i32::MAX as usize {
            return Ok(false);
        }
        let total_bytes = a_elems
            .saturating_add(b_elems)
            .saturating_add(c_elems)
            .saturating_mul(std::mem::size_of::<f32>());
        if !fits_gpu_budget(total_bytes) {
            return Ok(false);
        }

        let ok = with_handles(|h| {
            let da = DevBuf::alloc(a_elems.checked_mul(4)?)?;
            let db = DevBuf::alloc(b_elems.checked_mul(4)?)?;
            let dc = DevBuf::alloc(c_elems.checked_mul(4)?)?;
            if !da.upload(a) || !db.upload(b) {
                return None;
            }
            if beta != 0.0 && !dc.upload(c) {
                return None;
            }
            let op_a = if trans_a { CUBLAS_OP_T } else { CUBLAS_OP_N };
            let op_b = if trans_b { CUBLAS_OP_T } else { CUBLAS_OP_N };
            let rc = unsafe {
                (h.api.cublas_sgemm)(
                    h.cublas,
                    op_b,
                    op_a,
                    n as i32,
                    m as i32,
                    k as i32,
                    &alpha,
                    db.ptr as *const f32,
                    b_cols as i32,
                    da.ptr as *const f32,
                    a_cols as i32,
                    &beta,
                    dc.ptr as *mut f32,
                    n as i32,
                )
            };
            if rc != 0 || !dc.download(c) {
                return None;
            }
            Some(())
        });
        Ok(ok.is_some())
    }

    pub fn cusolver_dsyevd(
        n: usize,
        a_row_major: &[f64],
    ) -> Result<Option<(Vec<f64>, Vec<f64>)>, CalcError> {
        if n == 0 {
            return Ok(Some((Vec::new(), Vec::new())));
        }
        let Some(nn) = n.checked_mul(n) else {
            return Err(CalcError::LinearAlgebra("cuSOLVER dsyevd size overflow".into()));
        };
        if a_row_major.len() != nn {
            return Err(CalcError::LinearAlgebra("cuSOLVER dsyevd dimension mismatch".into()));
        }
        if a_row_major.iter().any(|v| !v.is_finite()) {
            return Err(CalcError::LinearAlgebra("Matrix contains NaN or infinite entries".into()));
        }
        if n > i32::MAX as usize {
            return Ok(None);
        }
        let mut sym = vec![0.0f64; nn];
        for i in 0..n {
            for j in i..n {
                let v = 0.5 * (a_row_major[i * n + j] + a_row_major[j * n + i]);
                sym[i * n + j] = v;
                sym[j * n + i] = v;
            }
        }
        let base_bytes = nn.saturating_mul(8).saturating_add(n * 8).saturating_add(64);
        if !fits_gpu_budget(base_bytes) {
            return Ok(None);
        }

        let res = with_handles(|h| {
            let da = DevBuf::alloc(nn.checked_mul(8)?)?;
            let dw = DevBuf::alloc(n.checked_mul(8)?)?;
            let dinfo = DevBuf::alloc(4)?;
            if !da.upload(&sym) {
                return None;
            }
            let mut lwork: i32 = 0;
            let rc_buf = unsafe {
                (h.api.cusolver_dsyevd_bufsize)(
                    h.cusolver,
                    CUSOLVER_EIG_MODE_VECTOR,
                    CUBLAS_FILL_MODE_LOWER,
                    n as i32,
                    da.ptr as *const f64,
                    n as i32,
                    dw.ptr as *const f64,
                    &mut lwork,
                )
            };
            if rc_buf != 0 || lwork < 0 {
                return None;
            }
            let work_bytes = (lwork as usize).max(1).saturating_mul(8);
            if !fits_gpu_budget(base_bytes.saturating_add(work_bytes)) {
                return None;
            }
            let dwork = DevBuf::alloc(work_bytes)?;
            let rc = unsafe {
                (h.api.cusolver_dsyevd)(
                    h.cusolver,
                    CUSOLVER_EIG_MODE_VECTOR,
                    CUBLAS_FILL_MODE_LOWER,
                    n as i32,
                    da.ptr as *mut f64,
                    n as i32,
                    dw.ptr as *mut f64,
                    dwork.ptr as *mut f64,
                    lwork,
                    dinfo.ptr as *mut i32,
                )
            };
            if rc != 0 {
                return None;
            }
            let mut info = [0i32; 1];
            if !dinfo.download(&mut info) || info[0] != 0 {
                return None;
            }
            let mut evals = vec![0.0f64; n];
            let mut evecs_col = vec![0.0f64; nn];
            if !dw.download(&mut evals) || !da.download(&mut evecs_col) {
                return None;
            }
            let mut evecs_row = vec![0.0f64; nn];
            for i in 0..n {
                for j in 0..n {
                    evecs_row[i * n + j] = evecs_col[j * n + i];
                }
            }
            Some((evals, evecs_row))
        });
        Ok(res)
    }

    pub fn cusolver_dsygvd(
        n: usize,
        a_row_major: &[f64],
        b_row_major: &[f64],
    ) -> Result<Option<(Vec<f64>, Vec<f64>)>, CalcError> {
        if n == 0 {
            return Ok(Some((Vec::new(), Vec::new())));
        }
        let Some(nn) = n.checked_mul(n) else {
            return Err(CalcError::LinearAlgebra("cuSOLVER dsygvd size overflow".into()));
        };
        if a_row_major.len() != nn || b_row_major.len() != nn {
            return Err(CalcError::LinearAlgebra("cuSOLVER dsygvd dimension mismatch".into()));
        }
        if a_row_major.iter().any(|v| !v.is_finite()) || b_row_major.iter().any(|v| !v.is_finite()) {
            return Err(CalcError::LinearAlgebra("Matrix contains NaN or infinite entries".into()));
        }
        if n > i32::MAX as usize {
            return Ok(None);
        }
        let mut sym_a = vec![0.0f64; nn];
        let mut sym_b = vec![0.0f64; nn];
        for i in 0..n {
            for j in i..n {
                let va = 0.5 * (a_row_major[i * n + j] + a_row_major[j * n + i]);
                let vb = 0.5 * (b_row_major[i * n + j] + b_row_major[j * n + i]);
                sym_a[i * n + j] = va;
                sym_a[j * n + i] = va;
                sym_b[i * n + j] = vb;
                sym_b[j * n + i] = vb;
            }
        }
        let base_bytes = nn
            .saturating_mul(2)
            .saturating_mul(8)
            .saturating_add(n * 8)
            .saturating_add(64);
        if !fits_gpu_budget(base_bytes) {
            return Ok(None);
        }

        let res = with_handles(|h| {
            let da = DevBuf::alloc(nn.checked_mul(8)?)?;
            let db = DevBuf::alloc(nn.checked_mul(8)?)?;
            let dw = DevBuf::alloc(n.checked_mul(8)?)?;
            let dinfo = DevBuf::alloc(4)?;
            if !da.upload(&sym_a) || !db.upload(&sym_b) {
                return None;
            }
            let mut lwork: i32 = 0;
            let rc_buf = unsafe {
                (h.api.cusolver_dsygvd_bufsize)(
                    h.cusolver,
                    CUSOLVER_EIG_TYPE_1,
                    CUSOLVER_EIG_MODE_VECTOR,
                    CUBLAS_FILL_MODE_LOWER,
                    n as i32,
                    da.ptr as *const f64,
                    n as i32,
                    db.ptr as *const f64,
                    n as i32,
                    dw.ptr as *const f64,
                    &mut lwork,
                )
            };
            if rc_buf != 0 || lwork < 0 {
                return None;
            }
            let work_bytes = (lwork as usize).max(1).saturating_mul(8);
            if !fits_gpu_budget(base_bytes.saturating_add(work_bytes)) {
                return None;
            }
            let dwork = DevBuf::alloc(work_bytes)?;
            let rc = unsafe {
                (h.api.cusolver_dsygvd)(
                    h.cusolver,
                    CUSOLVER_EIG_TYPE_1,
                    CUSOLVER_EIG_MODE_VECTOR,
                    CUBLAS_FILL_MODE_LOWER,
                    n as i32,
                    da.ptr as *mut f64,
                    n as i32,
                    db.ptr as *mut f64,
                    n as i32,
                    dw.ptr as *mut f64,
                    dwork.ptr as *mut f64,
                    lwork,
                    dinfo.ptr as *mut i32,
                )
            };
            if rc != 0 {
                return None;
            }
            let mut info = [0i32; 1];
            if !dinfo.download(&mut info) || info[0] != 0 {
                return None;
            }
            let mut evals = vec![0.0f64; n];
            let mut evecs_col = vec![0.0f64; nn];
            if !dw.download(&mut evals) || !da.download(&mut evecs_col) {
                return None;
            }
            let mut evecs_row = vec![0.0f64; nn];
            for i in 0..n {
                for j in 0..n {
                    evecs_row[i * n + j] = evecs_col[j * n + i];
                }
            }
            Some((evals, evecs_row))
        });
        Ok(res)
    }

    /// Transposes a GPU-resident `f64` tensor from `(q_len, n, nf)` to `(n, q_len, nf)` row-major.
    pub fn transpose_qnf_to_nqf_dev(
        src: &GpuBuf,
        dst: &GpuBuf,
        q_len: usize,
        n: usize,
        nf: usize,
    ) -> bool {
        let Some(need) = q_len.checked_mul(n).and_then(|v| v.checked_mul(nf)) else {
            return false;
        };
        if need == 0
            || src.len() < need
            || dst.len() < need
            || q_len > i32::MAX as usize
            || n > i32::MAX as usize
            || nf > i32::MAX as usize
        {
            return false;
        }
        unsafe {
            calchem_cuda_transpose_qnf_to_nqf(
                src.as_dev_ptr(),
                dst.as_dev_ptr(),
                q_len as i32,
                n as i32,
                nf as i32,
            ) == 0
        }
    }

    /// Persistent GPU buffer of `i32` elements (for VRAM-resident gather index arrays).
    pub struct GpuBufI32 {
        ptr: u64,
        len: usize,
    }

    impl GpuBufI32 {
        pub fn alloc(len: usize) -> Option<Self> {
            let bytes = len.checked_mul(4)?;
            if bytes == 0 {
                return Some(Self { ptr: 0, len: 0 });
            }
            if !fits_gpu_budget(bytes) {
                return None;
            }
            let mut ptr = 0u64;
            let rc = unsafe { calchem_cuda_mem_alloc(&mut ptr, bytes) };
            if rc != 0 || ptr == 0 {
                return None;
            }
            Some(Self { ptr, len })
        }

        pub fn upload_slice(&self, offset: usize, src: &[i32]) -> bool {
            if src.is_empty() {
                return true;
            }
            if offset.saturating_add(src.len()) > self.len {
                return false;
            }
            let Some(byte_off) = offset.checked_mul(4) else {
                return false;
            };
            let Some(bytes) = src.len().checked_mul(4) else {
                return false;
            };
            unsafe {
                calchem_cuda_memcpy_htod(
                    self.ptr.wrapping_add(byte_off as u64),
                    src.as_ptr() as *const c_void,
                    bytes,
                ) == 0
            }
        }

        #[inline]
        pub fn len(&self) -> usize {
            self.len
        }

        #[inline]
        pub fn is_empty(&self) -> bool {
            self.len == 0
        }
    }

    impl Drop for GpuBufI32 {
        fn drop(&mut self) {
            if self.ptr != 0 {
                unsafe {
                    let _ = calchem_cuda_mem_free(self.ptr);
                }
            }
        }
    }

    /// Gathers `cq_len` symmetric `(n_dom, n_dom)` submatrices from VRAM-resident packed
    /// lower-triangular `pao_pao` (`n_aux_sph * n_pao_sym`) with zero PCIe traffic.
    pub fn gather_sym_submatrix_batch_dev(
        pao_pao: &GpuBuf,
        fit_ids: &GpuBufI32,
        dom_ids: &GpuBufI32,
        raw_out: &GpuBuf,
        n_pao_sym: usize,
        cq_len: usize,
        n_dom: usize,
    ) -> bool {
        let Some(out_need) = cq_len.checked_mul(n_dom).and_then(|v| v.checked_mul(n_dom)) else {
            return false;
        };
        if out_need == 0
            || n_pao_sym == 0
            || fit_ids.len() < cq_len
            || dom_ids.len() < n_dom
            || raw_out.len() < out_need
            || cq_len > 65535
            || n_dom > 65535
        {
            return false;
        }
        unsafe {
            calchem_cuda_gather_sym_submatrix_batch(
                pao_pao.as_dev_ptr(),
                fit_ids.ptr,
                dom_ids.ptr,
                raw_out.as_dev_ptr(),
                n_pao_sym as u64,
                cq_len as i32,
                n_dom as i32,
            ) == 0
        }
    }
}

#[cfg(no_cuda)]
mod gpu {
    use super::*;

    pub struct GpuBufF32;
    impl GpuBufF32 {
        pub fn alloc_f32(_len: usize) -> Option<Self> { None }
        pub fn upload_f32(_src: &[f32]) -> Option<Self> { None }
        pub fn upload_slice(&self, _offset: usize, _src: &[f32]) -> bool { false }
        pub fn download_f32(&self, _dst: &mut [f32]) -> bool { false }
        pub fn zero(&self) -> bool { false }
        pub fn as_dev_ptr(&self) -> u64 { 0 }
        pub fn len(&self) -> usize { 0 }
        pub fn is_empty(&self) -> bool { true }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cublas_sgemm_dev(
        _m: usize, _n: usize, _k: usize, _alpha: f32,
        _a: &GpuBufF32, _a_off: usize, _trans_a: bool,
        _b: &GpuBufF32, _b_off: usize, _trans_b: bool,
        _beta: f32, _c: &GpuBufF32, _c_off: usize,
    ) -> Result<bool, CalcError> { Ok(false) }

    #[allow(clippy::too_many_arguments)]
    pub fn cublas_sgemm_strided_batched_dev(
        _m: usize, _n: usize, _k: usize, _alpha: f32,
        _a: &GpuBufF32, _a_off: usize, _lda: usize, _stride_a: i64, _trans_a: bool,
        _b: &GpuBufF32, _b_off: usize, _ldb: usize, _stride_b: i64, _trans_b: bool,
        _beta: f32, _c: &GpuBufF32, _c_off: usize, _ldc: usize, _stride_c: i64,
        _batch_count: usize,
    ) -> Result<bool, CalcError> { Ok(false) }

    pub struct GpuBuf;
    impl GpuBuf {
        pub fn alloc_f64(_len: usize) -> Option<Self> { None }
        pub fn upload_f64(_src: &[f64]) -> Option<Self> { None }
        pub fn upload_slice(&self, _offset: usize, _src: &[f64]) -> bool { false }
        pub fn download_slice(&self, _offset: usize, _dst: &mut [f64]) -> bool { false }
        pub fn download_f64(&self, _dst: &mut [f64]) -> bool { false }
        pub fn zero(&self) -> bool { false }
        pub fn as_dev_ptr(&self) -> u64 { 0 }
        pub fn len(&self) -> usize { 0 }
        pub fn is_empty(&self) -> bool { true }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn cublas_dgemm_dev(
        _m: usize, _n: usize, _k: usize, _alpha: f64,
        _a: &GpuBuf, _a_off: usize, _trans_a: bool,
        _b: &GpuBuf, _b_off: usize, _trans_b: bool,
        _beta: f64, _c: &GpuBuf, _c_off: usize,
    ) -> Result<bool, CalcError> { Ok(false) }

    #[allow(clippy::too_many_arguments)]
    pub fn cublas_dgemm_strided_batched_dev(
        _m: usize, _n: usize, _k: usize, _alpha: f64,
        _a: &GpuBuf, _a_off: usize, _lda: usize, _stride_a: i64, _trans_a: bool,
        _b: &GpuBuf, _b_off: usize, _ldb: usize, _stride_b: i64, _trans_b: bool,
        _beta: f64, _c: &GpuBuf, _c_off: usize, _ldc: usize, _stride_c: i64,
        _batch_count: usize,
    ) -> Result<bool, CalcError> { Ok(false) }

    pub fn is_gpu_linalg_available() -> bool {
        false
    }

    pub fn cublas_dgemm_row_major(
        _m: usize,
        _n: usize,
        _k: usize,
        _alpha: f64,
        _a: &[f64],
        _trans_a: bool,
        _b: &[f64],
        _trans_b: bool,
        _beta: f64,
        _c: &mut [f64],
    ) -> Result<bool, CalcError> {
        Ok(false)
    }

    pub fn cublas_sgemm_row_major(
        _m: usize,
        _n: usize,
        _k: usize,
        _alpha: f32,
        _a: &[f32],
        _trans_a: bool,
        _b: &[f32],
        _trans_b: bool,
        _beta: f32,
        _c: &mut [f32],
    ) -> Result<bool, CalcError> {
        Ok(false)
    }

    pub fn cusolver_dsyevd(
        _n: usize,
        _a_row_major: &[f64],
    ) -> Result<Option<(Vec<f64>, Vec<f64>)>, CalcError> {
        Ok(None)
    }

    pub fn cusolver_dsygvd(
        _n: usize,
        _a_row_major: &[f64],
        _b_row_major: &[f64],
    ) -> Result<Option<(Vec<f64>, Vec<f64>)>, CalcError> {
        Ok(None)
    }

    pub fn transpose_qnf_to_nqf_dev(
        _src: &GpuBuf,
        _dst: &GpuBuf,
        _q_len: usize,
        _n: usize,
        _nf: usize,
    ) -> bool {
        false
    }

    pub struct GpuBufI32;

    impl GpuBufI32 {
        pub fn alloc(_len: usize) -> Option<Self> {
            None
        }

        pub fn upload_slice(&self, _offset: usize, _src: &[i32]) -> bool {
            false
        }

        #[inline]
        pub fn len(&self) -> usize {
            0
        }

        #[inline]
        pub fn is_empty(&self) -> bool {
            true
        }
    }

    pub fn gather_sym_submatrix_batch_dev(
        _pao_pao: &GpuBuf,
        _fit_ids: &GpuBufI32,
        _dom_ids: &GpuBufI32,
        _raw_out: &GpuBuf,
        _n_pao_sym: usize,
        _cq_len: usize,
        _n_dom: usize,
    ) -> bool {
        false
    }
}

pub use gpu::{
    cublas_dgemm_dev, cublas_dgemm_row_major, cublas_dgemm_strided_batched_dev,
    cublas_sgemm_dev, cublas_sgemm_row_major, cublas_sgemm_strided_batched_dev,
    cusolver_dsyevd, cusolver_dsygvd, gather_sym_submatrix_batch_dev, is_gpu_linalg_available,
    transpose_qnf_to_nqf_dev, GpuBuf, GpuBufF32, GpuBufI32,
};

#[cfg(test)]
mod tests {
    use super::*;
    use calchem_tensor::{eigh_sym, Matrix2D};
    use std::sync::Mutex;

    static ENV_LOCK: Mutex<()> = Mutex::new(());

    fn make_spd(n: usize, seed: u64) -> Vec<f64> {
        let mut s = seed;
        let mut a = vec![0.0f64; n * n];
        for i in 0..n {
            for j in i..n {
                s = s.wrapping_mul(6364136223846793005).wrapping_add(1442695040888963407);
                let val = ((s >> 33) as f64) / ((1u64 << 31) as f64) - 1.0;
                let entry = if i == j {
                    (n as f64) * 0.5 + val.abs() + 2.0
                } else {
                    0.05 * val
                };
                a[i * n + j] = entry;
                a[j * n + i] = entry;
            }
        }
        a
    }

    #[test]
    fn test_cublas_dgemm_sgemm_and_cusolver_512_parity() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !crate::is_cuda_available() || !is_gpu_linalg_available() {
            return;
        }
        let n = 512usize;
        let a = make_spd(n, 42);
        let b = make_spd(n, 1337);
        let mut c_gpu = vec![0.0f64; n * n];
        let ok = cublas_dgemm_row_major(n, n, n, 1.0, &a, false, &b, false, 0.0, &mut c_gpu).unwrap();
        assert!(ok, "cublas_dgemm_row_major failed for n=512");

        let ma = Matrix2D { rows: n, cols: n, data: a.clone() };
        let mb = Matrix2D { rows: n, cols: n, data: b.clone() };
        let mc_cpu = calchem_tensor::matmul(&ma, &mb);
        let max_gemm_err = c_gpu
            .iter()
            .zip(&mc_cpu.data)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        assert!(max_gemm_err < 1e-10, "dgemm err = {max_gemm_err}");

        let a32: Vec<f32> = a.iter().map(|&v| v as f32).collect();
        let b32: Vec<f32> = b.iter().map(|&v| v as f32).collect();
        let mut c32 = vec![0.0f32; n * n];
        let ok32 = cublas_sgemm_row_major(n, n, n, 1.0, &a32, false, &b32, false, 0.0, &mut c32).unwrap();
        assert!(ok32, "cublas_sgemm_row_major failed for n=512");
        let max_s_rel_err = c32
            .iter()
            .zip(&mc_cpu.data)
            .map(|(&x, &y)| ((x as f64) - y).abs() / y.abs().max(1.0))
            .fold(0.0f64, f64::max);
        assert!(max_s_rel_err < 1e-4, "sgemm rel err = {max_s_rel_err}");

        let (evals_gpu, evecs_gpu) = cusolver_dsyevd(n, &a).unwrap().expect("dsyevd should succeed");
        let (evals_cpu, _) = eigh_sym(&ma, 100, 1e-14).unwrap();
        let max_eig_err = evals_gpu
            .iter()
            .zip(&evals_cpu)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        assert!(max_eig_err < 1e-11, "dsyevd eigenvalue err = {max_eig_err}");

        for col in [0usize, 255, 511] {
            let lam = evals_gpu[col];
            let mut max_res = 0.0f64;
            for i in 0..n {
                let mut av = 0.0;
                for k in 0..n {
                    av += a[i * n + k] * evecs_gpu[k * n + col];
                }
                max_res = max_res.max((av - lam * evecs_gpu[i * n + col]).abs());
            }
            assert!(max_res < 1e-10, "dsyevd residual col {col} = {max_res}");
        }

        let (g_evals, g_evecs) = cusolver_dsygvd(n, &a, &b).unwrap().expect("dsygvd should succeed");
        assert_eq!(g_evals.len(), n);
        assert_eq!(g_evecs.len(), n * n);
        let mv = Matrix2D { rows: n, cols: n, data: g_evecs };
        let av = calchem_tensor::matmul(&ma, &mv);
        let bv = calchem_tensor::matmul(&mb, &mv);
        let mut max_g_res = 0.0f64;
        for i in 0..n {
            for col in [0usize, 255, 511] {
                max_g_res = max_g_res.max((av.get(i, col) - g_evals[col] * bv.get(i, col)).abs());
            }
        }
        assert!(max_g_res < 1e-10, "dsygvd residual = {max_g_res}");
    }

    #[test]
    fn test_gpu_linalg_graceful_fallback_under_1mb_cap() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        let prev = std::env::var_os("CALCHEM_MAX_GPU_MEM_MB");
        std::env::set_var("CALCHEM_MAX_GPU_MEM_MB", "1");
        let n = 512usize;
        let a = make_spd(n, 7);
        let mut c = vec![0.0f64; n * n];
        let gemm_ok = cublas_dgemm_row_major(n, n, n, 1.0, &a, false, &a, false, 0.0, &mut c).unwrap();
        let eig_res = cusolver_dsyevd(n, &a).unwrap();
        match prev {
            Some(v) => std::env::set_var("CALCHEM_MAX_GPU_MEM_MB", v),
            None => std::env::remove_var("CALCHEM_MAX_GPU_MEM_MB"),
        }
        assert!(!gemm_ok, "dgemm should gracefully return false under 1 MiB cap");
        assert!(eig_res.is_none(), "dsyevd should gracefully return None under 1 MiB cap");
    }
}
