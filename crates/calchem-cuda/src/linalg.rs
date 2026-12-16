//! Native GPU linear algebra (cuBLAS GEMM & cuSOLVER symmetric/generalized eigensolvers)
//! with strict `CALCHEM_MAX_GPU_MEM_MB` budgeting and graceful CPU fallback.

use calchem_model::CalcError;

#[cfg(not(no_cuda))]
mod gpu {
    use super::*;
    use std::ffi::c_void;
    use std::sync::{Mutex, OnceLock};

    const CUDA_MEMCPY_HOST_TO_DEVICE: i32 = 1;
    const CUDA_MEMCPY_DEVICE_TO_HOST: i32 = 2;
    const CUBLAS_OP_N: i32 = 0;
    const CUBLAS_OP_T: i32 = 1;
    const CUBLAS_FILL_MODE_LOWER: i32 = 0;
    const CUSOLVER_EIG_MODE_VECTOR: i32 = 1;
    const CUSOLVER_EIG_TYPE_1: i32 = 1;

    extern "C" {
        fn cudaMalloc(dev_ptr: *mut *mut c_void, size: usize) -> i32;
        fn cudaFree(dev_ptr: *mut c_void) -> i32;
        fn cudaMemcpy(dst: *mut c_void, src: *const c_void, count: usize, kind: i32) -> i32;

        fn cublasCreate_v2(handle: *mut *mut c_void) -> i32;
        fn cublasDestroy_v2(handle: *mut c_void) -> i32;
        fn cublasDgemm_v2(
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
        fn cublasSgemm_v2(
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

        fn cusolverDnCreate(handle: *mut *mut c_void) -> i32;
        fn cusolverDnDestroy(handle: *mut c_void) -> i32;
        fn cusolverDnDsyevd_bufferSize(
            handle: *mut c_void,
            jobz: i32,
            uplo: i32,
            n: i32,
            a: *const f64,
            lda: i32,
            w: *const f64,
            lwork: *mut i32,
        ) -> i32;
        fn cusolverDnDsyevd(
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
        fn cusolverDnDsygvd_bufferSize(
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
        fn cusolverDnDsygvd(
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
    }

    struct LinalgHandles {
        cublas: *mut c_void,
        cusolver: *mut c_void,
    }
    unsafe impl Send for LinalgHandles {}

    impl Drop for LinalgHandles {
        fn drop(&mut self) {
            unsafe {
                if !self.cusolver.is_null() {
                    cusolverDnDestroy(self.cusolver);
                }
                if !self.cublas.is_null() {
                    cublasDestroy_v2(self.cublas);
                }
            }
        }
    }

    fn with_handles<T>(f: impl FnOnce(&LinalgHandles) -> Option<T>) -> Option<T> {
        static HANDLES: OnceLock<Mutex<Option<LinalgHandles>>> = OnceLock::new();
        let mtx = HANDLES.get_or_init(|| {
            if !crate::is_cuda_available() {
                return Mutex::new(None);
            }
            unsafe {
                let mut cb: *mut c_void = std::ptr::null_mut();
                let mut cs: *mut c_void = std::ptr::null_mut();
                if cublasCreate_v2(&mut cb) != 0 || cb.is_null() {
                    return Mutex::new(None);
                }
                if cusolverDnCreate(&mut cs) != 0 || cs.is_null() {
                    cublasDestroy_v2(cb);
                    return Mutex::new(None);
                }
                Mutex::new(Some(LinalgHandles {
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
        ptr: *mut c_void,
    }

    impl DevBuf {
        fn alloc(bytes: usize) -> Option<Self> {
            if bytes == 0 {
                return None;
            }
            let mut ptr: *mut c_void = std::ptr::null_mut();
            let rc = unsafe { cudaMalloc(&mut ptr, bytes) };
            if rc != 0 || ptr.is_null() {
                return None;
            }
            Some(Self { ptr })
        }

        fn upload<T>(&self, src: &[T]) -> bool {
            let bytes = match src.len().checked_mul(std::mem::size_of::<T>()) {
                Some(b) => b,
                None => return false,
            };
            unsafe {
                cudaMemcpy(
                    self.ptr,
                    src.as_ptr() as *const c_void,
                    bytes,
                    CUDA_MEMCPY_HOST_TO_DEVICE,
                ) == 0
            }
        }

        fn download<T>(&self, dst: &mut [T]) -> bool {
            let bytes = match dst.len().checked_mul(std::mem::size_of::<T>()) {
                Some(b) => b,
                None => return false,
            };
            unsafe {
                cudaMemcpy(
                    dst.as_mut_ptr() as *mut c_void,
                    self.ptr as *const c_void,
                    bytes,
                    CUDA_MEMCPY_DEVICE_TO_HOST,
                ) == 0
            }
        }
    }

    impl Drop for DevBuf {
        fn drop(&mut self) {
            if !self.ptr.is_null() {
                unsafe {
                    cudaFree(self.ptr);
                }
            }
        }
    }

    fn fits_gpu_budget(bytes: usize) -> bool {
        bytes <= crate::resolve_gpu_memory_limit()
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
            let da = DevBuf::alloc(a_elems * 8)?;
            let db = DevBuf::alloc(b_elems * 8)?;
            let dc = DevBuf::alloc(c_elems * 8)?;
            if !da.upload(a) || !db.upload(b) {
                return None;
            }
            if beta != 0.0 && !dc.upload(c) {
                return None;
            }
            let op_a = if trans_a { CUBLAS_OP_T } else { CUBLAS_OP_N };
            let op_b = if trans_b { CUBLAS_OP_T } else { CUBLAS_OP_N };
            let rc = unsafe {
                cublasDgemm_v2(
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
            let da = DevBuf::alloc(a_elems * 4)?;
            let db = DevBuf::alloc(b_elems * 4)?;
            let dc = DevBuf::alloc(c_elems * 4)?;
            if !da.upload(a) || !db.upload(b) {
                return None;
            }
            if beta != 0.0 && !dc.upload(c) {
                return None;
            }
            let op_a = if trans_a { CUBLAS_OP_T } else { CUBLAS_OP_N };
            let op_b = if trans_b { CUBLAS_OP_T } else { CUBLAS_OP_N };
            let rc = unsafe {
                cublasSgemm_v2(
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

    pub fn cusolver_dsyevd(n: usize, a_row_major: &[f64]) -> Result<Option<(Vec<f64>, Vec<f64>)>, CalcError> {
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
        // Symmetrize so row-major == col-major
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
            let da = DevBuf::alloc(nn * 8)?;
            let dw = DevBuf::alloc(n * 8)?;
            let dinfo = DevBuf::alloc(4)?;
            if !da.upload(&sym) {
                return None;
            }
            let mut lwork: i32 = 0;
            let rc_buf = unsafe {
                cusolverDnDsyevd_bufferSize(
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
                cusolverDnDsyevd(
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
            // Transpose col-major eigenvectors to row-major (row i, col j)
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
            let da = DevBuf::alloc(nn * 8)?;
            let db = DevBuf::alloc(nn * 8)?;
            let dw = DevBuf::alloc(n * 8)?;
            let dinfo = DevBuf::alloc(4)?;
            if !da.upload(&sym_a) || !db.upload(&sym_b) {
                return None;
            }
            let mut lwork: i32 = 0;
            let rc_buf = unsafe {
                cusolverDnDsygvd_bufferSize(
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
                cusolverDnDsygvd(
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
}

#[cfg(no_cuda)]
mod gpu {
    use super::*;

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

    pub fn cusolver_dsyevd(_n: usize, _a_row_major: &[f64]) -> Result<Option<(Vec<f64>, Vec<f64>)>, CalcError> {
        Ok(None)
    }

    pub fn cusolver_dsygvd(
        _n: usize,
        _a_row_major: &[f64],
        _b_row_major: &[f64],
    ) -> Result<Option<(Vec<f64>, Vec<f64>)>, CalcError> {
        Ok(None)
    }
}

pub use gpu::{cublas_dgemm_row_major, cublas_sgemm_row_major, cusolver_dsyevd, cusolver_dsygvd};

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
                let entry = if i == j { (n as f64) * 0.5 + val.abs() + 2.0 } else { 0.05 * val };
                a[i * n + j] = entry;
                a[j * n + i] = entry;
            }
        }
        a
    }

    #[test]
    fn test_cublas_dgemm_sgemm_and_cusolver_512_parity() {
        let _g = ENV_LOCK.lock().unwrap_or_else(|e| e.into_inner());
        if !crate::is_cuda_available() {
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

        // SGEMM check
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

        // cusolverDnDsyevd vs faer eigh_sym
        let (evals_gpu, evecs_gpu) = cusolver_dsyevd(n, &a).unwrap().expect("dsyevd should succeed");
        let (evals_cpu, _) = eigh_sym(&ma, 100, 1e-14).unwrap();
        let max_eig_err = evals_gpu
            .iter()
            .zip(&evals_cpu)
            .map(|(x, y)| (x - y).abs())
            .fold(0.0f64, f64::max);
        assert!(max_eig_err < 1e-11, "dsyevd eigenvalue err = {max_eig_err}");

        // Check A * V = V * Lambda residual on first 3 columns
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

        // cusolverDnDsygvd check: A V = B V Lambda -> V^T B V = I, V^T A V = Lambda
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
