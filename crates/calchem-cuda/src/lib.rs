#![cfg_attr(no_cuda, allow(dead_code, unused_variables, unused_mut))]

use calchem_model::CalcError;
use std::sync::atomic::{AtomicBool, AtomicU64, Ordering};

pub mod linalg;

#[cfg(not(no_cuda))]
#[repr(C, align(16))]
struct AlignedBytes<T: ?Sized>(T);

#[cfg(not(no_cuda))]
static CALCHEM_FATBIN: &AlignedBytes<[u8]> =
    &AlignedBytes(*include_bytes!(concat!(env!("OUT_DIR"), "/calchem_kernels.fatbin")));

#[cfg(not(no_cuda))]
#[no_mangle]
pub extern "C" fn calchem_rust_fatbin_ptr() -> *const u8 {
    CALCHEM_FATBIN.0.as_ptr()
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AuxShellGpu {
    pub center: [f64; 3],
    pub bound: f64,
    pub lp: i32,
    pub ao_offset: i32,
    pub prim_start: i32,
    pub n_prims: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AuxPrimGpu {
    pub gamma_p: f64,
    pub cp_norm: [f64; 15],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct ShellPair3CGpu {
    pub q_ij: f64,
    pub li: i32,
    pub lj: i32,
    pub same_shell: i32,
    pub col_offset: i32,
    pub prim_start: i32,
    pub n_prims: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct PrimPair3CGpu {
    pub q: f64,
    pub p_center: [f64; 3],
    pub qc: [f64; 3],
    pub qd: [f64; 3],
    pub two_pi25_kab_over_q: f64,
    pub ci_norm: [f64; 10],
    pub cj_norm: [f64; 10],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AoShellGpu {
    pub center: [f64; 3],
    pub r2_cutoff: f64,
    pub ao_offset: i32,
    pub n_funcs: i32,
    pub prim_start: i32,
    pub n_prims: i32,
    pub comp_start: i32,
    pub atom_index: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AoPrimGpu {
    pub exponent: f64,
    pub weighted_norm: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct AoCompGpu {
    pub scale: f64,
    pub lx: i32,
    pub ly: i32,
    pub lz: i32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct GridPtGpu {
    pub x: f64,
    pub y: f64,
    pub z: f64,
    pub batch_id: i32,
    pub host_atom: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Grad3cAuxShellGpu {
    pub center: [f64; 3],
    pub bound: f64,
    pub comp_scales: [f64; 10],
    pub lp: i32,
    pub ao_offset: i32,
    pub prim_start: i32,
    pub n_prims: i32,
    pub atom_index: i32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Grad3cAuxPrimGpu {
    pub gamma_p: f64,
    pub cp_lead: f64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CosxShellPairGpu {
    pub pair_bound: f64,
    pub p_center: [f64; 3],
    pub p_radius: f64,
    pub q_multipole: [f64; 7],
    pub ao_off_a: i32,
    pub ao_off_b: i32,
    pub na: i32,
    pub nb: i32,
    pub l_sum: i32,
    pub prim_start: i32,
    pub n_prims: i32,
    pub n_herm: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CosxPrimPairGpu {
    pub gamma: f64,
    pub p: [f64; 3],
    pub prefac: f64,
    pub h_offset: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CosxGradPairGpu {
    pub pair_bound: f64,
    pub p_center: [f64; 3],
    pub p_radius: f64,
    pub q_grad: [f64; 8],
    pub atom_a: i32,
    pub atom_b: i32,
    pub ao_off_a: i32,
    pub ao_off_b: i32,
    pub na: i32,
    pub nb: i32,
    pub l_sum: i32,
    pub prim_start: i32,
    pub n_prims: i32,
    pub n_herm: i32,
    pub n_herm_g: i32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CosxGradPrimGpu {
    pub gamma: f64,
    pub p: [f64; 3],
    pub prefac: f64,
    pub h_offset: u64,
    pub da_offset: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CosxHessPairGpu {
    pub pair_bound: f64,
    pub p_center: [f64; 3],
    pub p_radius: f64,
    pub q_multipole: [f64; 7],
    pub atom_a: i32,
    pub atom_b: i32,
    pub ao_off_a: i32,
    pub ao_off_b: i32,
    pub na: i32,
    pub nb: i32,
    pub l_sum: i32,
    pub prim_start: i32,
    pub n_prims: i32,
    pub n_herm: i32,
    pub n_herm_d1: i32,
    pub n_herm_d2: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct CosxHessPrimGpu {
    pub gamma: f64,
    pub p: [f64; 3],
    pub prefac: f64,
    pub h_offset: u64,
    pub da_offset: u64,
    pub daa_offset: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Grad3cShellPairGpu {
    pub q_ij: f64,
    pub ab_vec: [f64; 3],
    pub comp_scales_i: [f64; 6],
    pub comp_scales_j: [f64; 6],
    pub li: i32,
    pub lj: i32,
    pub same_shell: i32,
    pub atom_i: i32,
    pub atom_j: i32,
    pub ao_off_i: i32,
    pub ao_off_j: i32,
    pub prim_start: i32,
    pub n_prims: i32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Grad3cPrimPairGpu {
    pub q: f64,
    pub alpha: f64,
    pub beta: f64,
    pub two_pi25_kab_w_over_q: f64,
    pub p_center: [f64; 3],
    pub qc: [f64; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Grad4cShellGpu {
    pub center: [f64; 3],
    pub comp_scales: [f64; 10],
    pub l: i32,
    pub ao_offset: i32,
    pub n_funcs: i32,
    pub atom_index: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Grad4cShellPairGpu {
    pub shell_i: i32,
    pub shell_j: i32,
    pub bound: f64,
    pub prim_pair_start: i32,
    pub n_prim_pairs: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct Grad4cPrimPairGpu {
    pub gamma: f64,
    pub kab_w: f64,
    pub alpha: f64,
    pub beta: f64,
    pub p: [f64; 3],
    pub pa: [f64; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DirectShellGpu {
    pub center: [f64; 3],
    pub comp_scales: [f64; 10],
    pub l: i32,
    pub ao_offset: i32,
    pub n_funcs: i32,
    pub _pad: i32,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DirectShellPairGpu {
    pub shell_i: i32,
    pub shell_j: i32,
    pub bound: f64,
    pub prim_pair_start: i32,
    pub n_prim_pairs: i32,
    pub cached_kets: i32,
    pub cache_valid_offset: i32,
    pub cache_data_offset: u64,
}

#[repr(C)]
#[derive(Debug, Clone, Copy)]
pub struct DirectPrimPairGpu {
    pub gamma: f64,
    pub kab_w: f64,
    pub p: [f64; 3],
    pub pa: [f64; 3],
}

#[repr(C)]
#[derive(Debug, Clone, Copy, Default)]
pub struct DirectStatsGpu {
    pub computed_quartets: u64,
    pub skipped_quartets: u64,
    pub cache_hits: u64,
    pub cache_misses: u64,
    pub fp64_quartets: u64,
    pub fp32_quartets: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XcHessMetaGpu {
    pub pt_count: i32,
    pub m_ao: i32,
    pub ao_offset: i32,
    pub n_act: i32,
    pub coord_offset: i32,
    pub _pad: i32,
    pub mat_offset: u64,
    pub cw_offset: u64,
}

#[repr(C)]
#[derive(Clone, Copy, Debug)]
pub struct XcHessTileGpu {
    pub cb: i32,
    pub i0: i32,
    pub j0: i32,
}

#[cfg(not(no_cuda))]
extern "C" {
    fn calchem_cuda_is_available() -> i32;
    fn calchem_cuda_get_memory_info(free_bytes: *mut usize, total_bytes: *mut usize) -> i32;
    fn calchem_cuda_total_allocated_bytes() -> usize;
    fn calchem_cuda_adc2_transpose_01(
        d_src: u64,
        d_dst: u64,
        d0: i32,
        d1: i32,
        d2: i32,
    ) -> i32;
    fn calchem_cuda_adc2_transpose_01_f32(
        d_src: u64,
        d_dst: u64,
        d0: i32,
        d1: i32,
        d2: i32,
    ) -> i32;
    fn calchem_cuda_adc2_y_slice(
        d_w_ij: u64,
        d_w_ji: u64,
        d_eps_occ: u64,
        d_eps_vir: u64,
        i0: i32,
        j0: i32,
        len_i: i32,
        len_j: i32,
        n_vir: i32,
        is_diag_tile: i32,
        omega: f64,
        c_os: f64,
        c_ss: f64,
        os_sign: f64,
        d_y_out: u64,
        h_d2_out: *mut f64,
    ) -> i32;
    fn calchem_cuda_adc2_y_slice_f32(
        d_w_ij: u64,
        d_w_ji: u64,
        d_eps_occ: u64,
        d_eps_vir: u64,
        i0: i32,
        j0: i32,
        len_i: i32,
        len_j: i32,
        n_vir: i32,
        is_diag_tile: i32,
        omega: f64,
        c_os: f64,
        c_ss: f64,
        os_sign: f64,
        d_y_out: u64,
        h_d2_out: *mut f64,
    ) -> i32;
    fn calchem_cuda_giao_vxc_rks(
        h_shells: *const AoShellGpu,
        n_shells: i32,
        h_prims: *const AoPrimGpu,
        n_prims: i32,
        h_comps: *const AoCompGpu,
        n_comps: i32,
        h_ao_centers: *const f64,
        h_pt_coords: *const f64,
        h_pt_weights: *const f64,
        n_pts: i32,
        h_p_tot: *const f64,
        n_ao: i32,
        func_id: i32,
        h_vxc_out: *mut f64,
        memory_limit_bytes: usize,
    ) -> i32;
    fn calchem_cuda_rij_contract_coulomb_tagged(
        h_b_block: *const f64,
        h_x_block: *const f64,
        h_j: *mut f64,
        n_p: i32,
        n_ao_sq: i32,
        memory_limit_bytes: usize,
        tensor_id: u64,
    ) -> i32;
    fn calchem_cuda_rij_contract_v_tagged(
        h_b_block: *const f64,
        h_p_block: *const f64,
        h_v: *mut f64,
        n_p: i32,
        n_ao_sq: i32,
        memory_limit_bytes: usize,
        tensor_id: u64,
    ) -> i32;
    fn calchem_cuda_rij_contract_v_batch_tagged(
        h_b_block: *const f64,
        h_p_batch: *const f64,
        h_v_batch: *mut f64,
        k_vecs: i32,
        n_p: i32,
        n_ao_sq: i32,
        memory_limit_bytes: usize,
        tensor_id: u64,
    ) -> i32;
    fn calchem_cuda_rij_contract_coulomb_batch_tagged(
        h_b_block: *const f64,
        h_x_batch: *const f64,
        h_j_batch: *mut f64,
        k_vecs: i32,
        n_p: i32,
        n_ao_sq: i32,
        memory_limit_bytes: usize,
        tensor_id: u64,
    ) -> i32;
    fn calchem_cuda_build_eri3c_packed(
        h_aux_shells: *const AuxShellGpu,
        n_aux_shells: i32,
        h_aux_prims: *const AuxPrimGpu,
        n_aux_prims: i32,
        h_shell_pairs: *const ShellPair3CGpu,
        n_shell_pairs: i32,
        h_prim_pairs: *const PrimPair3CGpu,
        n_prim_pairs: i32,
        h_b_out: *mut f64,
        n_aux: i32,
        width: i32,
        memory_limit_bytes: usize,
        tensor_id: u64,
    ) -> i32;
    fn calchem_cuda_rij_release(tensor_id: u64) -> i32;
    fn calchem_cuda_rij_stream_upload(
        h_aux_shells: *const AuxShellGpu,
        n_aux_shells: i32,
        h_aux_prims: *const AuxPrimGpu,
        n_aux_prims: i32,
        h_shell_pairs: *const ShellPair3CGpu,
        n_shell_pairs: i32,
        h_prim_pairs: *const PrimPair3CGpu,
        n_prim_pairs: i32,
        max_chunk_n_aux: i32,
        width: i32,
        memory_limit_bytes: usize,
        stream_id: u64,
    ) -> i32;
    fn calchem_cuda_rij_stream_pass1_begin(
        stream_id: u64,
        h_p_packed: *const f64,
        width: i32,
    ) -> i32;
    fn calchem_cuda_rij_stream_pass1_v(
        stream_id: u64,
        h_p_packed: *const f64,
        width: i32,
        shell_start: i32,
        chunk_n_shells: i32,
        ao_start: i32,
        chunk_n_aux: i32,
        h_v_out: *mut f64,
    ) -> i32;
    fn calchem_cuda_rij_stream_pass2_begin(stream_id: u64, width: i32) -> i32;
    fn calchem_cuda_rij_stream_pass2_accum(
        stream_id: u64,
        h_x_chunk: *const f64,
        shell_start: i32,
        chunk_n_shells: i32,
        ao_start: i32,
        chunk_n_aux: i32,
        width: i32,
    ) -> i32;
    fn calchem_cuda_rij_stream_pass2_finish(
        stream_id: u64,
        h_j_packed: *mut f64,
        width: i32,
    ) -> i32;
    fn calchem_cuda_rij_stream_release(stream_id: u64) -> i32;
    fn calchem_cuda_vxc_upload_grid(
        h_shells: *const AoShellGpu,
        n_shells: i32,
        h_prims: *const AoPrimGpu,
        n_prims: i32,
        h_comps: *const AoCompGpu,
        n_comps: i32,
        h_pts: *const GridPtGpu,
        n_pts: i32,
        h_cand_offsets: *const i32,
        n_cand_offsets: i32,
        h_cand_shells: *const i32,
        n_cand_shells: i32,
        n_ao: i32,
        grid_id: u64,
        memory_limit_bytes: usize,
    ) -> i32;
    fn calchem_cuda_vxc_eval_rho(
        grid_id: u64,
        h_p_mat: *const f64,
        h_rho_grad_out: *mut f64,
        n_pts: i32,
        n_ao: i32,
    ) -> i32;
    fn calchem_cuda_vxc_eval_rho_tau(
        grid_id: u64,
        h_p_mat: *const f64,
        h_rho_grad_out: *mut f64,
        h_tau_out: *mut f64,
        n_pts: i32,
        n_ao: i32,
    ) -> i32;
    fn calchem_cuda_vxc_accum(
        grid_id: u64,
        h_wv_in: *const f64,
        h_vxc_out: *mut f64,
        n_pts: i32,
        n_ao: i32,
    ) -> i32;
    fn calchem_cuda_vxc_accum_tau(
        grid_id: u64,
        h_wv_in: *const f64,
        h_wv_tau_in: *const f64,
        h_vxc_out: *mut f64,
        n_pts: i32,
        n_ao: i32,
    ) -> i32;
    fn calchem_cuda_vxc_upload_fxc(
        grid_id: u64,
        h_fxc_singlet: *const f64,
        h_fxc_triplet: *const f64,
        n_pts: i32,
    ) -> i32;
    fn calchem_cuda_vxc_upload_fxc_mgga(
        grid_id: u64,
        h_fxc_singlet: *const f64,
        h_fxc_triplet: *const f64,
        n_pts: i32,
    ) -> i32;
    fn calchem_cuda_fxc_contract_batch(
        grid_id: u64,
        n_vecs: i32,
        h_d_sym_packed: *const f64,
        triplet: i32,
        is_gga: i32,
        h_v_out_packed: *mut f64,
        n_pts: i32,
        n_ao: i32,
    ) -> i32;
    fn calchem_cuda_fxc_contract_batch_fp64(
        grid_id: u64,
        n_vecs: i32,
        h_d_sym_packed: *const f64,
        triplet: i32,
        is_gga: i32,
        h_v_out_packed: *mut f64,
        n_pts: i32,
        n_ao: i32,
    ) -> i32;
    fn calchem_cuda_vxc_upload_weights(
        grid_id: u64,
        h_weights: *const f64,
        n_pts: i32,
    ) -> i32;
    fn calchem_cuda_vxc_eval_rks(
        grid_id: u64,
        h_p_mat: *const f64,
        func_id: i32,
        is_gga: i32,
        use_fp64: i32,
        h_vxc_out: *mut f64,
        h_exc_out: *mut f64,
        n_pts: i32,
        n_ao: i32,
    ) -> i32;
    fn calchem_cuda_vxc_release(grid_id: u64) -> i32;
    fn calchem_cuda_xc_hess_part_a_f32(
        h_metas: *const XcHessMetaGpu,
        n_cb: i32,
        h_tiles: *const XcHessTileGpu,
        n_tiles: i32,
        h_ao_mu: *const i32,
        n_ao_mu: i32,
        h_phi: *const f32,
        h_gx: *const f32,
        h_gy: *const f32,
        h_gz: *const f32,
        n_mat_elems: usize,
        h_cw_coords: *const i32,
        n_cw_coords: i32,
        h_cw_hw: *const f32,
        h_cw_wx: *const f32,
        h_cw_wy: *const f32,
        h_cw_wz: *const f32,
        h_cw_tau: *const f32,
        n_cw_elems: usize,
        h_v_skel_out: *mut f32,
        coord_start: i32,
        batch_dim: i32,
        n_ao: i32,
        has_tau: i32,
        memory_limit_bytes: usize,
    ) -> i32;
    fn calchem_cuda_direct_recommended_cache_bytes(
        memory_limit_bytes: usize,
        max_cache_cap: usize,
    ) -> usize;
    fn calchem_cuda_direct_upload(
        h_shells: *const DirectShellGpu,
        n_shells: i32,
        h_pairs: *const DirectShellPairGpu,
        n_pairs: i32,
        h_prims: *const DirectPrimPairGpu,
        n_prims: i32,
        h_pair_prefix: *const u64,
        n_prefix: i32,
        n_ao: i32,
        cache_elements: usize,
        valid_slots: usize,
        memory_limit_bytes: usize,
        wl_stride_override: u32,
        direct_id: u64,
    ) -> i32;
    fn calchem_cuda_direct_contract(
        direct_id: u64,
        mode: i32,
        h_p_a: *const f64,
        h_p_b: *const f64,
        h_d_t: *const f64,
        h_d_a: *const f64,
        h_d_b: *const f64,
        active_pairs: i32,
        h_ends: *const i32,
        exx: f64,
        omega: f64,
        has_omega: i32,
        thresh: f64,
        fp32_thresh: f64,
        h_out_a: *mut f64,
        h_out_b: *mut f64,
        out_stats: *mut DirectStatsGpu,
    ) -> i32;
    fn calchem_cuda_direct_td_scratch_bytes(direct_id: u64) -> usize;
    fn calchem_cuda_direct_contract_tddft_batch(
        direct_id: u64,
        b_sym: i32,
        b_anti: i32,
        do_j: i32,
        do_k_sym: i32,
        do_k_anti: i32,
        h_d_sym_packed: *const f64,
        h_d_anti_packed: *const f64,
        h_dj_env: *const f64,
        h_dk_env: *const f64,
        active_pairs: i32,
        h_ends: *const i32,
        j_weight: f64,
        k_weight: f64,
        omega: f64,
        has_omega: i32,
        thresh: f64,
        fp32_thresh: f64,
        h_out_j_packed: *mut f64,
        h_out_ks_packed: *mut f64,
        h_out_ka_packed: *mut f64,
        out_stats: *mut DirectStatsGpu,
    ) -> i32;
    fn calchem_cuda_direct_release(direct_id: u64) -> i32;
    fn calchem_cuda_vxc_grad_force(
        grid_id: u64,
        h_pa: *const f64,
        h_pb: *const f64,
        is_rks: i32,
        h_wxc_in: *const f64,
        h_grad_out: *mut f64,
        n_pts: i32,
        n_ao: i32,
        n_atoms: i32,
        memory_limit_bytes: usize,
    ) -> i32;
    fn calchem_cuda_vxc_grad_force_mgga(
        grid_id: u64,
        h_pa: *const f64,
        h_pb: *const f64,
        is_rks: i32,
        h_wxc_in: *const f64,
        h_grad_out: *mut f64,
        n_pts: i32,
        n_ao: i32,
        n_atoms: i32,
        memory_limit_bytes: usize,
    ) -> i32;
    fn calchem_cuda_rij_grad_v(
        h_aux_shells: *const Grad3cAuxShellGpu,
        n_aux_shells: i32,
        h_aux_prims: *const Grad3cAuxPrimGpu,
        n_aux_prims: i32,
        h_shell_pairs: *const Grad3cShellPairGpu,
        n_shell_pairs: i32,
        h_prim_pairs: *const Grad3cPrimPairGpu,
        n_prim_pairs: i32,
        h_p_mat: *const f64,
        h_v_out: *mut f64,
        n_aux: i32,
        n_ao: i32,
        memory_limit_bytes: usize,
    ) -> i32;
    fn calchem_cuda_rij_grad_3c(
        h_aux_shells: *const Grad3cAuxShellGpu,
        n_aux_shells: i32,
        h_aux_prims: *const Grad3cAuxPrimGpu,
        n_aux_prims: i32,
        h_shell_pairs: *const Grad3cShellPairGpu,
        n_shell_pairs: i32,
        h_prim_pairs: *const Grad3cPrimPairGpu,
        n_prim_pairs: i32,
        h_x_vec: *const f64,
        h_p_mat: *const f64,
        h_grad_out: *mut f64,
        n_aux: i32,
        n_ao: i32,
        n_atoms: i32,
        memory_limit_bytes: usize,
    ) -> i32;
    fn calchem_cuda_grad4c_contract(
        h_shells: *const Grad4cShellGpu,
        n_shells: i32,
        h_pairs: *const Grad4cShellPairGpu,
        n_pairs: i32,
        h_prims: *const Grad4cPrimPairGpu,
        n_prims: i32,
        h_pt: *const f64,
        h_pa: *const f64,
        h_pb: *const f64,
        h_d_tot_max: *const f64,
        h_d_spin_max: *const f64,
        h_ends: *const i32,
        n_ao: i32,
        n_atoms: i32,
        do_coul: i32,
        exx: f64,
        omega: f64,
        has_omega: i32,
        thresh: f64,
        h_grad_out: *mut f64,
        memory_limit_bytes: usize,
    ) -> i32;
    fn calchem_cuda_giao_2e_jk(
        h_shells: *const Grad4cShellGpu,
        n_shells: i32,
        h_bra_pairs: *const Grad4cShellPairGpu,
        n_bra: i32,
        h_ket_pairs: *const Grad4cShellPairGpu,
        n_ket: i32,
        h_prims: *const Grad4cPrimPairGpu,
        n_prims: i32,
        h_p_tot: *const f64,
        h_pair_pmax: *const f64,
        n_ao: i32,
        omega: f64,
        has_omega: i32,
        p_global_max: f64,
        q_thresh: f64,
        h_j_out: *mut f64,
        h_k_half_out: *mut f64,
        memory_limit_bytes: usize,
    ) -> i32;
    fn calchem_cuda_somf_2e_coulomb(
        h_shells: *const Grad4cShellGpu,
        n_shells: i32,
        h_bra_pairs: *const Grad4cShellPairGpu,
        n_bra: i32,
        h_ket_pairs: *const Grad4cShellPairGpu,
        n_ket: i32,
        h_prims: *const Grad4cPrimPairGpu,
        n_prims: i32,
        h_p_tot: *const f64,
        n_ao: i32,
        thresh: f64,
        h_f_so_out: *mut f64,
        memory_limit_bytes: usize,
    ) -> i32;
    fn calchem_cuda_cosx_upload(
        h_pairs: *const CosxShellPairGpu,
        n_pairs: i32,
        h_prims: *const CosxPrimPairGpu,
        n_prims: i32,
        h_hcoeff: *const f64,
        n_hcoeff: usize,
        n_ao: i32,
        cosx_id: u64,
        memory_limit_bytes: usize,
    ) -> i32;
    fn calchem_cuda_cosx_contract(
        cosx_id: u64,
        h_coords: *const f64,
        h_f_in: *const f64,
        h_ao_max: *const f64,
        h_g_out: *mut f64,
        n_pts: i32,
        n_ao: i32,
        n_spin: i32,
        omega: f64,
        has_omega: i32,
        thresh: f64,
    ) -> i32;
    fn calchem_cuda_cosx_contract_batch(
        cosx_id: u64,
        h_coords: *const f64,
        h_f_in: *const f64,
        h_ao_max: *const f64,
        h_g_out: *mut f64,
        n_pts: i32,
        n_ao: i32,
        n_vecs: i32,
        omega: f64,
        has_omega: i32,
        thresh: f64,
    ) -> i32;
    fn calchem_cuda_cosx_contract_batch_f32_io(
        cosx_id: u64,
        h_coords: *const f64,
        h_f_in_f32: *const f32,
        h_ao_max: *const f64,
        h_g_out_f32: *mut f32,
        n_pts: i32,
        n_ao: i32,
        n_vecs: i32,
        omega: f64,
        has_omega: i32,
        thresh: f64,
    ) -> i32;
    fn calchem_cuda_cosx_upload_grid_x(
        cosx_id: u64,
        h_coords: *const f64,
        h_x_f32: *const f32,
        total_pts: i32,
        n_ao: i32,
    ) -> i32;
    fn calchem_cuda_cosx_upload_grid_x_lo(
        cosx_id: u64,
        h_x_lo_f32: *const f32,
        total_pts: i32,
        n_ao: i32,
    ) -> i32;
    fn calchem_cuda_cosx_grad_term_a_create(
        h_pairs: *const CosxGradPairGpu,
        n_pairs: i32,
        h_prims: *const CosxGradPrimGpu,
        n_prims: i32,
        h_hcoeff: *const f64,
        n_hcoeff: usize,
        h_da_hx: *const f64,
        h_da_hy: *const f64,
        h_da_hz: *const f64,
        n_da: usize,
        n_ao: i32,
    ) -> u64;
    fn calchem_cuda_cosx_grad_term_a_free(id: u64);
    fn calchem_cuda_cosx_grad_term_a_run(
        id: u64,
        h_coords: *const f64,
        h_host_atoms: *const i32,
        h_f_spins: *const f64,
        h_ao_max: *const f64,
        eta0: f64,
        eta1: f64,
        n_spins: i32,
        n_pts: i32,
        n_atoms: i32,
        omega: f64,
        has_omega: i32,
        thresh: f64,
        h_grad_out: *mut f64,
    ) -> i32;
    fn calchem_cuda_cosx_hess_term3c_create_mode(
        h_pairs: *const CosxHessPairGpu,
        n_pairs: i32,
        h_prims: *const CosxHessPrimGpu,
        n_prims: i32,
        h_hcoeff: *const f64,
        n_hcoeff: usize,
        h_da: *const f64,
        n_da: usize,
        h_daa: *const f64,
        n_daa: usize,
        n_ao: i32,
        memory_limit_bytes: usize,
        upload_f64: i32,
    ) -> u64;
    fn calchem_cuda_cosx_hess_term3c_free(id: u64);
    fn calchem_cuda_cosx_hess_term3c_run(
        id: u64,
        h_coords: *const f64,
        h_host_atoms: *const i32,
        h_f0: *const f64,
        h_f0_max: *const f64,
        eta: f64,
        n_pts: i32,
        n_atoms: i32,
        omega: f64,
        has_omega: i32,
        thresh: f64,
        h_ga_out: *mut f64,
        h_ha2_out: *mut f64,
        memory_limit_bytes: usize,
    ) -> i32;
    fn calchem_cuda_cosx_hess_term3c_run_f32ga(
        id: u64,
        h_coords: *const f64,
        h_host_atoms: *const i32,
        h_f0: *const f64,
        h_f0_max: *const f64,
        eta: f64,
        n_pts: i32,
        n_atoms: i32,
        omega: f64,
        has_omega: i32,
        thresh: f64,
        h_ga_out_f32: *mut f32,
        h_ha2_out: *mut f64,
        memory_limit_bytes: usize,
    ) -> i32;
    fn calchem_cuda_cosx_build_k_batch(
        cosx_id: u64,
        h_m_eff_packed: *const f64,
        h_khat_packed: *mut f64,
        n_ao: i32,
        n_vecs: i32,
        omega: f64,
        has_omega: i32,
        thresh: f64,
    ) -> i32;
    fn calchem_cuda_cosx_contract_rsh(
        cosx_id: u64,
        h_coords: *const f64,
        h_f_in: *const f64,
        h_ao_max: *const f64,
        h_g_out: *mut f64,
        n_pts: i32,
        n_ao: i32,
        n_spin: i32,
        omega: f64,
        has_omega: i32,
        rsh_alpha: f64,
        rsh_beta: f64,
        thresh: f64,
    ) -> i32;
    fn calchem_cuda_cosx_build_k_batch_rsh(
        cosx_id: u64,
        h_m_eff_packed: *const f64,
        h_khat_packed: *mut f64,
        n_ao: i32,
        n_vecs: i32,
        omega: f64,
        has_omega: i32,
        rsh_alpha: f64,
        rsh_beta: f64,
        thresh: f64,
    ) -> i32;
    fn calchem_cuda_cosx_release(cosx_id: u64) -> i32;
}

/// Hard safety ceiling on device memory allocation (5.0 GiB) to guarantee stability on 8 GB cards.
pub const MAX_GPU_MEMORY_BYTES: usize = 5 * 1024 * 1024 * 1024;

static GPU_ENABLED: AtomicBool = AtomicBool::new(true);

/// Checks whether a functional CUDA device is available and accessible.
pub fn is_cuda_available() -> bool {
    if !GPU_ENABLED.load(Ordering::Relaxed)
        || std::env::var("CALCHEM_DISABLE_GPU").is_ok_and(|v| v == "1")
    {
        return false;
    }
    #[cfg(not(no_cuda))]
    unsafe {
        calchem_cuda_is_available() == 1
    }
    #[cfg(no_cuda)]
    {
        false
    }
}

/// Allows disabling or enabling GPU acceleration dynamically (e.g. forced CPU fallback).
pub fn set_gpu_enabled(enabled: bool) {
    GPU_ENABLED.store(enabled, Ordering::Relaxed);
}

/// Queries free and total device memory in bytes.
pub fn get_cuda_memory_info() -> Result<(usize, usize), CalcError> {
    if !is_cuda_available() {
        return Err(CalcError::UnsupportedMethod(
            "CUDA device unavailable".into(),
        ));
    }
    #[cfg(not(no_cuda))]
    unsafe {
        let mut free = 0usize;
        let mut total = 0usize;
        let ret = calchem_cuda_get_memory_info(&mut free, &mut total);
        if ret == 0 {
            Ok((free, total))
        } else {
            Err(CalcError::Internal(format!(
                "cudaMemGetInfo failed with code {ret}"
            )))
        }
    }
    #[cfg(no_cuda)]
    {
        Err(CalcError::UnsupportedMethod(
            "CUDA not compiled into binary".into(),
        ))
    }
}

/// Returns total device memory currently tracked by `calchem-cuda` across all active allocations.
pub fn total_allocated_gpu_bytes() -> usize {
    #[cfg(not(no_cuda))]
    unsafe {
        calchem_cuda_total_allocated_bytes()
    }
    #[cfg(no_cuda)]
    {
        0
    }
}

/// Resolves the effective GPU memory limit (<= `MAX_GPU_MEMORY_BYTES`).
pub fn resolve_gpu_memory_limit() -> usize {
    std::env::var("CALCHEM_MAX_GPU_MEM_MB")
        .ok()
        .and_then(|v| v.parse::<usize>().ok())
        .and_then(|v| v.checked_mul(1024 * 1024))
        .unwrap_or(MAX_GPU_MEMORY_BYTES)
        .min(MAX_GPU_MEMORY_BYTES)
}

fn validate_rij_contract_inputs(
    b_block: &[f64],
    device_only: bool,
    vec_p_len: usize,
    vec_ao_len: usize,
    n_p: usize,
    n_ao_sq: usize,
) -> bool {
    let Some(b_len) = n_p.checked_mul(n_ao_sq) else {
        return false;
    };
    let b_ok = if device_only {
        b_block.is_empty()
    } else {
        b_block.len() == b_len
    };
    n_p > 0
        && n_ao_sq > 0
        && n_p <= i32::MAX as usize
        && n_ao_sq <= i32::MAX as usize
        && b_ok
        && vec_p_len == n_p
        && vec_ao_len == n_ao_sq
        && is_cuda_available()
}

fn aux_shell_n_funcs(lp: i32) -> Option<usize> {
    match lp {
        0 => Some(1),
        1 => Some(3),
        2 => Some(6),
        3 => Some(10),
        4 => Some(15),
        _ => None,
    }
}

/// An immutable host or device-resident allocation with a unique identity for device-side RI-J reuse.
pub struct ResidentRijTensor {
    data: Vec<f64>,
    id: u64,
    device_only: bool,
}

impl Drop for ResidentRijTensor {
    fn drop(&mut self) {
        if self.id != 0 {
            #[cfg(not(no_cuda))]
            unsafe {
                let _ = calchem_cuda_rij_release(self.id);
            }
        }
    }
}

impl ResidentRijTensor {
    fn next_id() -> u64 {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        NEXT.try_update(Ordering::Relaxed, Ordering::Relaxed, |x| x.checked_add(1))
            .expect("RI-J tensor identifier exhausted")
    }

    pub fn new(data: Vec<f64>) -> Self {
        Self {
            data,
            id: Self::next_id(),
            device_only: false,
        }
    }

    /// Evaluates the packed 3-center RI-J tensor `(P | i j)` directly on the CUDA GPU
    /// (for all `lp <= 3, li <= 2, lj <= 2` shells), caching it in GPU VRAM with a unique
    /// `tensor_id` and copying it back to host RAM.
    pub fn build_eri3c_gpu(
        aux_shells: &[AuxShellGpu],
        aux_prims: &[AuxPrimGpu],
        shell_pairs: &[ShellPair3CGpu],
        prim_pairs: &[PrimPair3CGpu],
        n_aux: usize,
        width: usize,
    ) -> Option<Self> {
        Self::build_eri3c_gpu_impl(
            aux_shells,
            aux_prims,
            shell_pairs,
            prim_pairs,
            n_aux,
            width,
            true,
        )
    }

    /// Evaluates the packed 3-center RI-J tensor `(P | i j)` directly on the CUDA GPU
    /// (for all `lp <= 3, li <= 2, lj <= 2` shells) and keeps it **device-only** in VRAM
    /// with zero host `B` allocation.
    pub fn build_eri3c_gpu_resident(
        aux_shells: &[AuxShellGpu],
        aux_prims: &[AuxPrimGpu],
        shell_pairs: &[ShellPair3CGpu],
        prim_pairs: &[PrimPair3CGpu],
        n_aux: usize,
        width: usize,
    ) -> Option<Self> {
        Self::build_eri3c_gpu_impl(
            aux_shells,
            aux_prims,
            shell_pairs,
            prim_pairs,
            n_aux,
            width,
            false,
        )
    }

    fn build_eri3c_gpu_impl(
        aux_shells: &[AuxShellGpu],
        aux_prims: &[AuxPrimGpu],
        shell_pairs: &[ShellPair3CGpu],
        prim_pairs: &[PrimPair3CGpu],
        n_aux: usize,
        width: usize,
        copy_to_host: bool,
    ) -> Option<Self> {
        if !is_cuda_available()
            || aux_shells.is_empty()
            || aux_prims.is_empty()
            || shell_pairs.is_empty()
            || prim_pairs.is_empty()
            || n_aux == 0
            || width == 0
            || n_aux > i32::MAX as usize
            || width > i32::MAX as usize
        {
            return None;
        }
        for sh in aux_shells {
            let nf = aux_shell_n_funcs(sh.lp)?;
            if sh.ao_offset < 0
                || sh.prim_start < 0
                || sh.n_prims <= 0
                || (sh.ao_offset as usize)
                    .checked_add(nf)
                    .is_none_or(|end| end > n_aux)
                || (sh.prim_start as usize)
                    .checked_add(sh.n_prims as usize)
                    .is_none_or(|end| end > aux_prims.len())
            {
                return None;
            }
        }
        let len = n_aux.checked_mul(width)?;
        let mut data = if copy_to_host {
            vec![0.0f64; len]
        } else {
            Vec::new()
        };
        let id = Self::next_id();

        #[cfg(not(no_cuda))]
        unsafe {
            let h_b_ptr = if copy_to_host {
                data.as_mut_ptr()
            } else {
                std::ptr::null_mut()
            };
            let ret = calchem_cuda_build_eri3c_packed(
                aux_shells.as_ptr(),
                aux_shells.len() as i32,
                aux_prims.as_ptr(),
                aux_prims.len() as i32,
                shell_pairs.as_ptr(),
                shell_pairs.len() as i32,
                prim_pairs.as_ptr(),
                prim_pairs.len() as i32,
                h_b_ptr,
                n_aux as i32,
                width as i32,
                resolve_gpu_memory_limit(),
                id,
            );
            if ret == 0 {
                return Some(Self {
                    data,
                    id,
                    device_only: !copy_to_host,
                });
            }
        }
        let _ = (data, id);
        None
    }

    pub fn is_device_only(&self) -> bool {
        self.device_only
    }

    pub fn view(&self) -> RijTensorView<'_> {
        RijTensorView {
            data: &self.data,
            id: self.id,
            device_only: self.device_only,
        }
    }

    pub fn as_slice(&self) -> &[f64] {
        &self.data
    }
}

#[derive(Copy, Clone)]
pub struct RijTensorView<'a> {
    data: &'a [f64],
    id: u64,
    device_only: bool,
}

impl<'a> From<&'a [f64]> for RijTensorView<'a> {
    fn from(data: &'a [f64]) -> Self {
        Self {
            data,
            id: 0,
            device_only: false,
        }
    }
}

/// Contracts a chunk of auxiliary 3-center integral block `B[p, mu, nu]` with `x[p]`
/// into Coulomb matrix `J[mu, nu]` using GPU acceleration if available, returning `true`
/// if GPU execution succeeded, or `false` to request automatic CPU fallback.
pub fn cuda_rij_contract_coulomb(
    b_block: &[f64],
    x_block: &[f64],
    j_matrix: &mut [f64],
    n_p: usize,
    n_ao_sq: usize,
) -> bool {
    RijTensorView::from(b_block).contract_coulomb(x_block, j_matrix, n_p, n_ao_sq)
}

impl RijTensorView<'_> {
    pub fn contract_coulomb(
        self,
        x_block: &[f64],
        j_matrix: &mut [f64],
        n_p: usize,
        n_ao_sq: usize,
    ) -> bool {
        let b_block = self.data;
        if !validate_rij_contract_inputs(
            b_block,
            self.device_only,
            x_block.len(),
            j_matrix.len(),
            n_p,
            n_ao_sq,
        ) {
            return false;
        }

        #[cfg(not(no_cuda))]
        unsafe {
            let b_ptr = if self.device_only {
                std::ptr::null()
            } else {
                b_block.as_ptr()
            };
            let ret = calchem_cuda_rij_contract_coulomb_tagged(
                b_ptr,
                x_block.as_ptr(),
                j_matrix.as_mut_ptr(),
                n_p as i32,
                n_ao_sq as i32,
                resolve_gpu_memory_limit(),
                self.id,
            );
            ret == 0
        }
        #[cfg(no_cuda)]
        {
            let _ = (b_block, x_block, j_matrix, n_p, n_ao_sq);
            false
        }
    }

    pub fn contract_coulomb_batch(
        self,
        x_batch: &[f64],
        j_batch: &mut [f64],
        k_vecs: usize,
        n_p: usize,
        n_ao_sq: usize,
    ) -> bool {
        let b_block = self.data;
        if k_vecs == 0
            || n_p == 0
            || n_ao_sq == 0
            || (!self.device_only && b_block.len() < n_p.saturating_mul(n_ao_sq))
            || x_batch.len() < k_vecs.saturating_mul(n_p)
            || j_batch.len() < k_vecs.saturating_mul(n_ao_sq)
        {
            return false;
        }
        #[cfg(not(no_cuda))]
        unsafe {
            let b_ptr = if self.device_only {
                std::ptr::null()
            } else {
                b_block.as_ptr()
            };
            let ret = calchem_cuda_rij_contract_coulomb_batch_tagged(
                b_ptr,
                x_batch.as_ptr(),
                j_batch.as_mut_ptr(),
                k_vecs as i32,
                n_p as i32,
                n_ao_sq as i32,
                resolve_gpu_memory_limit(),
                self.id,
            );
            ret == 0
        }
        #[cfg(no_cuda)]
        {
            let _ = (b_block, x_batch, j_batch, k_vecs, n_p, n_ao_sq);
            false
        }
    }
}

/// Contracts auxiliary 3-center tensor `B[p, mu, nu]` with density matrix `P[mu, nu]`
/// into projection vector `v[p] = sum_{mu,nu} B[p, mu, nu] P[mu, nu]` on the GPU.
pub fn cuda_rij_contract_v(
    b_block: &[f64],
    p_matrix: &[f64],
    v_vec: &mut [f64],
    n_p: usize,
    n_ao_sq: usize,
) -> bool {
    RijTensorView::from(b_block).contract_v(p_matrix, v_vec, n_p, n_ao_sq)
}

impl RijTensorView<'_> {
    pub fn contract_v(
        self,
        p_matrix: &[f64],
        v_vec: &mut [f64],
        n_p: usize,
        n_ao_sq: usize,
    ) -> bool {
        let b_block = self.data;
        if !validate_rij_contract_inputs(
            b_block,
            self.device_only,
            v_vec.len(),
            p_matrix.len(),
            n_p,
            n_ao_sq,
        ) {
            return false;
        }

        #[cfg(not(no_cuda))]
        unsafe {
            let b_ptr = if self.device_only {
                std::ptr::null()
            } else {
                b_block.as_ptr()
            };
            let ret = calchem_cuda_rij_contract_v_tagged(
                b_ptr,
                p_matrix.as_ptr(),
                v_vec.as_mut_ptr(),
                n_p as i32,
                n_ao_sq as i32,
                resolve_gpu_memory_limit(),
                self.id,
            );
            ret == 0
        }
        #[cfg(no_cuda)]
        {
            let _ = (b_block, p_matrix, v_vec, n_p, n_ao_sq);
            false
        }
    }

    pub fn contract_v_batch(
        self,
        p_batch: &[f64],
        v_batch: &mut [f64],
        k_vecs: usize,
        n_p: usize,
        n_ao_sq: usize,
    ) -> bool {
        let b_block = self.data;
        if k_vecs == 0
            || n_p == 0
            || n_ao_sq == 0
            || (!self.device_only && b_block.len() < n_p.saturating_mul(n_ao_sq))
            || p_batch.len() < k_vecs.saturating_mul(n_ao_sq)
            || v_batch.len() < k_vecs.saturating_mul(n_p)
        {
            return false;
        }
        #[cfg(not(no_cuda))]
        unsafe {
            let b_ptr = if self.device_only {
                std::ptr::null()
            } else {
                b_block.as_ptr()
            };
            let ret = calchem_cuda_rij_contract_v_batch_tagged(
                b_ptr,
                p_batch.as_ptr(),
                v_batch.as_mut_ptr(),
                k_vecs as i32,
                n_p as i32,
                n_ao_sq as i32,
                resolve_gpu_memory_limit(),
                self.id,
            );
            ret == 0
        }
        #[cfg(no_cuda)]
        {
            let _ = (b_block, p_batch, v_batch, k_vecs, n_p, n_ao_sq);
            false
        }
    }
}

/// Aux-shell-chunked GPU streaming RI-J evaluator for large systems whose full packed `B`
/// tensor exceeds `max_df_bytes` or GPU VRAM headroom.
pub struct GpuRijStreamer {
    stream_id: u64,
    width: usize,
    n_aux_shells: usize,
    max_chunk_n_aux: usize,
    aux_ao_bounds: Vec<(usize, usize)>,
}

impl Drop for GpuRijStreamer {
    fn drop(&mut self) {
        if self.stream_id != 0 {
            #[cfg(not(no_cuda))]
            unsafe {
                let _ = calchem_cuda_rij_stream_release(self.stream_id);
            }
        }
    }
}

impl GpuRijStreamer {
    pub fn upload(
        aux_shells: &[AuxShellGpu],
        aux_prims: &[AuxPrimGpu],
        shell_pairs: &[ShellPair3CGpu],
        prim_pairs: &[PrimPair3CGpu],
        max_chunk_n_aux: usize,
        width: usize,
    ) -> Option<Self> {
        if !is_cuda_available()
            || aux_shells.is_empty()
            || aux_prims.is_empty()
            || shell_pairs.is_empty()
            || prim_pairs.is_empty()
            || max_chunk_n_aux == 0
            || width == 0
            || aux_shells.len() > i32::MAX as usize
            || aux_prims.len() > i32::MAX as usize
            || shell_pairs.len() > i32::MAX as usize
            || prim_pairs.len() > i32::MAX as usize
            || max_chunk_n_aux > i32::MAX as usize
            || width > i32::MAX as usize
        {
            return None;
        }
        let mut aux_ao_bounds = Vec::with_capacity(aux_shells.len());
        let mut max_ao_end = 0usize;
        let mut total_n_aux = 0usize;
        for sh in aux_shells {
            let nf = aux_shell_n_funcs(sh.lp)?;
            if sh.ao_offset < 0
                || sh.prim_start < 0
                || sh.n_prims <= 0
                || (sh.prim_start as usize)
                    .checked_add(sh.n_prims as usize)
                    .is_none_or(|end| end > aux_prims.len())
            {
                return None;
            }
            let off = sh.ao_offset as usize;
            let end = off.checked_add(nf)?;
            if end > i32::MAX as usize {
                return None;
            }
            max_ao_end = max_ao_end.max(end);
            total_n_aux = total_n_aux.checked_add(nf)?;
            aux_ao_bounds.push((off, nf));
        }
        let n_aux = total_n_aux.max(max_ao_end);
        if aux_ao_bounds
            .iter()
            .any(|&(off, nf)| off.checked_add(nf).is_none_or(|end| end > n_aux))
        {
            return None;
        }
        static NEXT_STREAM_ID: AtomicU64 = AtomicU64::new(1);
        let stream_id = NEXT_STREAM_ID
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |x| x.checked_add(1))
            .expect("GPU RI-J stream identifier exhausted");

        #[cfg(not(no_cuda))]
        unsafe {
            let ret = calchem_cuda_rij_stream_upload(
                aux_shells.as_ptr(),
                aux_shells.len() as i32,
                aux_prims.as_ptr(),
                aux_prims.len() as i32,
                shell_pairs.as_ptr(),
                shell_pairs.len() as i32,
                prim_pairs.as_ptr(),
                prim_pairs.len() as i32,
                max_chunk_n_aux as i32,
                width as i32,
                resolve_gpu_memory_limit(),
                stream_id,
            );
            if ret == 0 {
                return Some(Self {
                    stream_id,
                    width,
                    n_aux_shells: aux_shells.len(),
                    max_chunk_n_aux,
                    aux_ao_bounds,
                });
            }
        }
        let _ = (stream_id, aux_ao_bounds);
        None
    }

    pub fn pass1_begin(&self, p_packed: &[f64]) -> bool {
        if p_packed.len() != self.width {
            return false;
        }
        #[cfg(not(no_cuda))]
        unsafe {
            calchem_cuda_rij_stream_pass1_begin(
                self.stream_id,
                p_packed.as_ptr(),
                self.width as i32,
            ) == 0
        }
        #[cfg(no_cuda)]
        {
            false
        }
    }

    fn validate_chunk_bounds(&self, shell_start: usize, chunk_n_shells: usize, ao_start: usize, chunk_n_aux: usize) -> bool {
        if chunk_n_shells == 0
            || chunk_n_aux == 0
            || chunk_n_aux > self.max_chunk_n_aux
            || shell_start > i32::MAX as usize
            || chunk_n_shells > i32::MAX as usize
            || ao_start > i32::MAX as usize
            || chunk_n_aux > i32::MAX as usize
        {
            return false;
        }
        let Some(shell_end) = shell_start.checked_add(chunk_n_shells) else {
            return false;
        };
        if shell_end > self.n_aux_shells {
            return false;
        }
        let Some(ao_end) = ao_start.checked_add(chunk_n_aux) else {
            return false;
        };
        if ao_end > i32::MAX as usize || ao_start != self.aux_ao_bounds[shell_start].0 {
            return false;
        }
        let mut max_end = ao_start;
        let mut sum_nf = 0usize;
        for &(off, nf) in &self.aux_ao_bounds[shell_start..shell_end] {
            let Some(end) = off.checked_add(nf) else {
                return false;
            };
            if off < ao_start || end > ao_end {
                return false;
            }
            if end > max_end {
                max_end = end;
            }
            sum_nf = match sum_nf.checked_add(nf) {
                Some(s) => s,
                None => return false,
            };
        }
        max_end - ao_start == chunk_n_aux && sum_nf == chunk_n_aux
    }

    pub fn pass1_v(
        &self,
        p_packed: &[f64],
        shell_start: usize,
        chunk_n_shells: usize,
        ao_start: usize,
        v_chunk_out: &mut [f64],
    ) -> bool {
        if p_packed.len() != self.width
            || !self.validate_chunk_bounds(shell_start, chunk_n_shells, ao_start, v_chunk_out.len())
        {
            return false;
        }
        #[cfg(not(no_cuda))]
        unsafe {
            calchem_cuda_rij_stream_pass1_v(
                self.stream_id,
                p_packed.as_ptr(),
                self.width as i32,
                shell_start as i32,
                chunk_n_shells as i32,
                ao_start as i32,
                v_chunk_out.len() as i32,
                v_chunk_out.as_mut_ptr(),
            ) == 0
        }
        #[cfg(no_cuda)]
        {
            let _ = (shell_start, ao_start);
            false
        }
    }

    /// Evaluates Pass 1 `v_P` chunk using the density already uploaded by `pass1_begin` without re-uploading `p_packed`.
    pub fn pass1_v_resident(
        &self,
        shell_start: usize,
        chunk_n_shells: usize,
        ao_start: usize,
        v_chunk_out: &mut [f64],
    ) -> bool {
        if !self.validate_chunk_bounds(shell_start, chunk_n_shells, ao_start, v_chunk_out.len()) {
            return false;
        }
        #[cfg(not(no_cuda))]
        unsafe {
            calchem_cuda_rij_stream_pass1_v(
                self.stream_id,
                std::ptr::null(),
                self.width as i32,
                shell_start as i32,
                chunk_n_shells as i32,
                ao_start as i32,
                v_chunk_out.len() as i32,
                v_chunk_out.as_mut_ptr(),
            ) == 0
        }
        #[cfg(no_cuda)]
        {
            let _ = (shell_start, ao_start);
            false
        }
    }

    pub fn pass2_begin(&self) -> bool {
        #[cfg(not(no_cuda))]
        unsafe {
            calchem_cuda_rij_stream_pass2_begin(self.stream_id, self.width as i32) == 0
        }
        #[cfg(no_cuda)]
        {
            false
        }
    }

    pub fn pass2_accum(
        &self,
        x_chunk: &[f64],
        shell_start: usize,
        chunk_n_shells: usize,
        ao_start: usize,
    ) -> bool {
        if !self.validate_chunk_bounds(shell_start, chunk_n_shells, ao_start, x_chunk.len()) {
            return false;
        }
        #[cfg(not(no_cuda))]
        unsafe {
            calchem_cuda_rij_stream_pass2_accum(
                self.stream_id,
                x_chunk.as_ptr(),
                shell_start as i32,
                chunk_n_shells as i32,
                ao_start as i32,
                x_chunk.len() as i32,
                self.width as i32,
            ) == 0
        }
        #[cfg(no_cuda)]
        {
            let _ = (shell_start, ao_start);
            false
        }
    }

    pub fn pass2_finish(&self, j_packed_out: &mut [f64]) -> bool {
        if j_packed_out.len() != self.width {
            return false;
        }
        #[cfg(not(no_cuda))]
        unsafe {
            calchem_cuda_rij_stream_pass2_finish(
                self.stream_id,
                j_packed_out.as_mut_ptr(),
                self.width as i32,
            ) == 0
        }
        #[cfg(no_cuda)]
        {
            false
        }
    }
}

/// GPU-resident spatial-screened DFT quadrature grid and basis metadata for FP64 $V_{\text{xc}}$.
pub struct GpuVxcGrid {
    grid_id: u64,
    n_pts: usize,
    n_ao: usize,
}

impl Drop for GpuVxcGrid {
    fn drop(&mut self) {
        if self.grid_id != 0 {
            #[cfg(not(no_cuda))]
            unsafe {
                let _ = calchem_cuda_vxc_release(self.grid_id);
            }
        }
    }
}

impl GpuVxcGrid {
    #[allow(clippy::too_many_arguments)]
    pub fn upload(
        shells: &[AoShellGpu],
        prims: &[AoPrimGpu],
        comps: &[AoCompGpu],
        pts: &[GridPtGpu],
        cand_offsets: &[i32],
        cand_shells: &[i32],
        n_ao: usize,
    ) -> Option<Self> {
        if !is_cuda_available()
            || shells.is_empty()
            || prims.is_empty()
            || comps.is_empty()
            || pts.is_empty()
            || cand_offsets.len() < 2
            || cand_shells.is_empty()
            || n_ao == 0
            || shells.len() > i32::MAX as usize
            || prims.len() > i32::MAX as usize
            || comps.len() > i32::MAX as usize
            || pts.len() > i32::MAX as usize
            || cand_offsets.len() > i32::MAX as usize
            || cand_shells.len() > i32::MAX as usize
            || n_ao > i32::MAX as usize
            || n_ao.checked_mul(n_ao).is_none()
            || pts.len().checked_mul(8).is_none()
        {
            return None;
        }
        static NEXT_GRID_ID: AtomicU64 = AtomicU64::new(1);
        let grid_id = NEXT_GRID_ID
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |x| x.checked_add(1))
            .expect("GPU Vxc grid identifier exhausted");

        #[cfg(not(no_cuda))]
        unsafe {
            let ret = calchem_cuda_vxc_upload_grid(
                shells.as_ptr(),
                shells.len() as i32,
                prims.as_ptr(),
                prims.len() as i32,
                comps.as_ptr(),
                comps.len() as i32,
                pts.as_ptr(),
                pts.len() as i32,
                cand_offsets.as_ptr(),
                cand_offsets.len() as i32,
                cand_shells.as_ptr(),
                cand_shells.len() as i32,
                n_ao as i32,
                grid_id,
                resolve_gpu_memory_limit(),
            );
            if ret == 0 {
                return Some(Self {
                    grid_id,
                    n_pts: pts.len(),
                    n_ao,
                });
            }
        }
        let _ = grid_id;
        None
    }

    pub fn eval_rho_grad(&self, p_mat: &[f64], rho_grad_out: &mut [f64]) -> bool {
        let (Some(nn), Some(pts4)) = (self.n_ao.checked_mul(self.n_ao), self.n_pts.checked_mul(4)) else {
            return false;
        };
        if p_mat.len() != nn || rho_grad_out.len() != pts4 {
            return false;
        }
        #[cfg(not(no_cuda))]
        unsafe {
            calchem_cuda_vxc_eval_rho(
                self.grid_id,
                p_mat.as_ptr(),
                rho_grad_out.as_mut_ptr(),
                self.n_pts as i32,
                self.n_ao as i32,
            ) == 0
        }
        #[cfg(no_cuda)]
        {
            false
        }
    }

    pub fn eval_rho_grad_tau(
        &self,
        p_mat: &[f64],
        rho_grad_out: &mut [f64],
        tau_out: &mut [f64],
    ) -> bool {
        let (Some(nn), Some(pts4)) = (self.n_ao.checked_mul(self.n_ao), self.n_pts.checked_mul(4)) else {
            return false;
        };
        if p_mat.len() != nn || rho_grad_out.len() != pts4 || tau_out.len() != self.n_pts {
            return false;
        }
        #[cfg(not(no_cuda))]
        unsafe {
            calchem_cuda_vxc_eval_rho_tau(
                self.grid_id,
                p_mat.as_ptr(),
                rho_grad_out.as_mut_ptr(),
                tau_out.as_mut_ptr(),
                self.n_pts as i32,
                self.n_ao as i32,
            ) == 0
        }
        #[cfg(no_cuda)]
        {
            false
        }
    }

    pub fn accumulate_vxc(&self, wv_in: &[f64], vxc_out: &mut [f64]) -> bool {
        let (Some(nn), Some(pts4)) = (self.n_ao.checked_mul(self.n_ao), self.n_pts.checked_mul(4)) else {
            return false;
        };
        if wv_in.len() != pts4 || vxc_out.len() != nn {
            return false;
        }
        #[cfg(not(no_cuda))]
        unsafe {
            calchem_cuda_vxc_accum(
                self.grid_id,
                wv_in.as_ptr(),
                vxc_out.as_mut_ptr(),
                self.n_pts as i32,
                self.n_ao as i32,
            ) == 0
        }
        #[cfg(no_cuda)]
        {
            false
        }
    }

    pub fn accumulate_vxc_tau(
        &self,
        wv_in: &[f64],
        wv_tau_in: &[f64],
        vxc_out: &mut [f64],
    ) -> bool {
        let (Some(nn), Some(pts4)) = (self.n_ao.checked_mul(self.n_ao), self.n_pts.checked_mul(4)) else {
            return false;
        };
        if wv_in.len() != pts4 || wv_tau_in.len() != self.n_pts || vxc_out.len() != nn {
            return false;
        }
        #[cfg(not(no_cuda))]
        unsafe {
            calchem_cuda_vxc_accum_tau(
                self.grid_id,
                wv_in.as_ptr(),
                wv_tau_in.as_ptr(),
                vxc_out.as_mut_ptr(),
                self.n_pts as i32,
                self.n_ao as i32,
            ) == 0
        }
        #[cfg(no_cuda)]
        {
            false
        }
    }

    /// Uploads quadrature weights (`n_pts` doubles) to VRAM for fused GPU-resident RKS Vxc evaluation.
    pub fn upload_weights(&self, weights: &[f64]) -> bool {
        if !is_cuda_available() || weights.len() != self.n_pts {
            return false;
        }
        #[cfg(not(no_cuda))]
        unsafe {
            calchem_cuda_vxc_upload_weights(self.grid_id, weights.as_ptr(), self.n_pts as i32) == 0
        }
        #[cfg(no_cuda)]
        {
            false
        }
    }

    /// Evaluates closed-shell `(E_xc, V_xc)` completely in VRAM (1x AO eval, 0 D2H/H2D of rho/wv).
    /// When `use_fp64 == false`, uses FP32 AO/rho/SYR2K with FP64 local XC & FP64 matrix accumulation.
    pub fn eval_rks_vxc(
        &self,
        p_mat: &[f64],
        func_id: i32,
        is_gga: bool,
        use_fp64: bool,
        vxc_out: &mut [f64],
    ) -> Option<f64> {
        let nn = self.n_ao.checked_mul(self.n_ao)?;
        if !is_cuda_available() || p_mat.len() != nn || vxc_out.len() != nn {
            return None;
        }
        let mut exc = 0.0f64;
        #[cfg(not(no_cuda))]
        let ok = unsafe {
            calchem_cuda_vxc_eval_rks(
                self.grid_id,
                p_mat.as_ptr(),
                func_id,
                if is_gga { 1 } else { 0 },
                if use_fp64 { 1 } else { 0 },
                vxc_out.as_mut_ptr(),
                &mut exc as *mut f64,
                self.n_pts as i32,
                self.n_ao as i32,
            ) == 0
        };
        #[cfg(no_cuda)]
        let ok = {
            let _ = (func_id, is_gga, use_fp64);
            false
        };
        if ok && exc.is_finite() {
            Some(exc)
        } else {
            None
        }
    }

    /// Uploads precomputed TD-DFT adiabatic $f_{\text{xc}}$ singlet and triplet point invariants
    /// (`7` doubles per grid point: `[w*k_rr, w*k_rg, w*k_gg, w*u_iso, gs_x, gs_y, gs_z]`) to VRAM.
    pub fn upload_fxc(&self, fxc_singlet: &[f64], fxc_triplet: &[f64]) -> bool {
        let Some(pts7) = self.n_pts.checked_mul(7) else {
            return false;
        };
        if !is_cuda_available()
            || fxc_singlet.len() != pts7
            || fxc_triplet.len() != pts7
        {
            return false;
        }
        #[cfg(not(no_cuda))]
        unsafe {
            calchem_cuda_vxc_upload_fxc(
                self.grid_id,
                fxc_singlet.as_ptr(),
                fxc_triplet.as_ptr(),
                self.n_pts as i32,
            ) == 0
        }
        #[cfg(no_cuda)]
        {
            false
        }
    }

    /// Uploads precomputed meta-GGA TD-DFT adiabatic $f_{\text{xc}}$ singlet and triplet invariants
    /// (`10` doubles per grid point: `[w*k_rr, w*k_rg, w*k_gg, w*u_iso, gs_x, gs_y, gs_z, w*k_rt, w*k_gt, w*k_tt]`) to VRAM.
    pub fn upload_fxc_mgga(&self, fxc_singlet: &[f64], fxc_triplet: &[f64]) -> bool {
        let Some(pts10) = self.n_pts.checked_mul(10) else {
            return false;
        };
        if !is_cuda_available()
            || fxc_singlet.len() != pts10
            || fxc_triplet.len() != pts10
        {
            return false;
        }
        #[cfg(not(no_cuda))]
        unsafe {
            calchem_cuda_vxc_upload_fxc_mgga(
                self.grid_id,
                fxc_singlet.as_ptr(),
                fxc_triplet.as_ptr(),
                self.n_pts as i32,
            ) == 0
        }
        #[cfg(no_cuda)]
        {
            false
        }
    }

    /// Contracts a batch of `n_vecs` symmetric AO transition densities (`d_sym_packed`: `n_vecs * n_ao * n_ao`)
    /// against the resident GPU $f_{\text{xc}}$ kernel, evaluating AO values & gradients ONCE per chunk.
    /// Outputs lower-triangle symmetrized matrices into `v_out_packed`.
    pub fn contract_fxc_batch(
        &self,
        n_vecs: usize,
        d_sym_packed: &[f64],
        triplet: bool,
        is_gga: bool,
        v_out_packed: &mut [f64],
    ) -> bool {
        self.contract_fxc_batch_ex(n_vecs, d_sym_packed, triplet, is_gga, v_out_packed, false)
    }

    pub fn contract_fxc_batch_ex(
        &self,
        n_vecs: usize,
        d_sym_packed: &[f64],
        triplet: bool,
        is_gga: bool,
        v_out_packed: &mut [f64],
        force_fp64: bool,
    ) -> bool {
        if !is_cuda_available() || n_vecs == 0 || n_vecs > i32::MAX as usize {
            return false;
        }
        let Some(tot_elems) = self
            .n_ao
            .checked_mul(self.n_ao)
            .and_then(|nn| nn.checked_mul(n_vecs))
        else {
            return false;
        };
        if d_sym_packed.len() != tot_elems || v_out_packed.len() != tot_elems {
            return false;
        }
        #[cfg(not(no_cuda))]
        unsafe {
            let ret = if force_fp64 {
                calchem_cuda_fxc_contract_batch_fp64(
                    self.grid_id,
                    n_vecs as i32,
                    d_sym_packed.as_ptr(),
                    if triplet { 1 } else { 0 },
                    if is_gga { 1 } else { 0 },
                    v_out_packed.as_mut_ptr(),
                    self.n_pts as i32,
                    self.n_ao as i32,
                )
            } else {
                calchem_cuda_fxc_contract_batch(
                    self.grid_id,
                    n_vecs as i32,
                    d_sym_packed.as_ptr(),
                    if triplet { 1 } else { 0 },
                    if is_gga { 1 } else { 0 },
                    v_out_packed.as_mut_ptr(),
                    self.n_pts as i32,
                    self.n_ao as i32,
                )
            };
            if ret != 0 && std::env::var_os("CALCHEM_PROFILE").is_some() {
                eprintln!("[cuda_fxc_err] ret={ret} grid={} vecs={n_vecs} pts={} fp64={force_fp64}", self.grid_id, self.n_pts);
            }
            ret == 0
        }
        #[cfg(no_cuda)]
        {
            let _ = (triplet, is_gga, force_fp64);
            false
        }
    }

    pub fn eval_grad_force(
        &self,
        pa: &[f64],
        pb: &[f64],
        is_rks: bool,
        wxc_in: &[f64],
        grad_out: &mut [f64],
    ) -> bool {
        let (Some(nn), Some(pts8)) = (self.n_ao.checked_mul(self.n_ao), self.n_pts.checked_mul(8)) else {
            return false;
        };
        if !is_cuda_available()
            || pa.len() != nn
            || (!is_rks && pb.len() != nn)
            || wxc_in.len() != pts8
            || grad_out.is_empty()
            || !grad_out.len().is_multiple_of(3)
        {
            return false;
        }
        let n_atoms = grad_out.len() / 3;
        if n_atoms > i32::MAX as usize {
            return false;
        }
        #[cfg(not(no_cuda))]
        unsafe {
            calchem_cuda_vxc_grad_force(
                self.grid_id,
                pa.as_ptr(),
                if is_rks { std::ptr::null() } else { pb.as_ptr() },
                if is_rks { 1 } else { 0 },
                wxc_in.as_ptr(),
                grad_out.as_mut_ptr(),
                self.n_pts as i32,
                self.n_ao as i32,
                n_atoms as i32,
                resolve_gpu_memory_limit(),
            ) == 0
        }
        #[cfg(no_cuda)]
        {
            let _ = n_atoms;
            false
        }
    }

    pub fn eval_grad_force_mgga(
        &self,
        pa: &[f64],
        pb: &[f64],
        is_rks: bool,
        wxc_in: &[f64],
        grad_out: &mut [f64],
    ) -> bool {
        let (Some(nn), Some(pts10)) = (self.n_ao.checked_mul(self.n_ao), self.n_pts.checked_mul(10)) else {
            return false;
        };
        if !is_cuda_available()
            || pa.len() != nn
            || (!is_rks && pb.len() != nn)
            || wxc_in.len() != pts10
            || grad_out.is_empty()
            || !grad_out.len().is_multiple_of(3)
        {
            return false;
        }
        let n_atoms = grad_out.len() / 3;
        if n_atoms > i32::MAX as usize {
            return false;
        }
        #[cfg(not(no_cuda))]
        unsafe {
            calchem_cuda_vxc_grad_force_mgga(
                self.grid_id,
                pa.as_ptr(),
                if is_rks { std::ptr::null() } else { pb.as_ptr() },
                if is_rks { 1 } else { 0 },
                wxc_in.as_ptr(),
                grad_out.as_mut_ptr(),
                self.n_pts as i32,
                self.n_ao as i32,
                n_atoms as i32,
                resolve_gpu_memory_limit(),
            ) == 0
        }
        #[cfg(no_cuda)]
        {
            let _ = n_atoms;
            false
        }
    }
}

#[allow(clippy::too_many_arguments)]
pub fn cuda_xc_hess_part_a_f32(
    metas: &[XcHessMetaGpu],
    tiles: &[XcHessTileGpu],
    ao_mu: &[i32],
    phi: &[f32],
    gx: &[f32],
    gy: &[f32],
    gz: &[f32],
    cw_coords: &[i32],
    cw_hw: &[f32],
    cw_wx: &[f32],
    cw_wy: &[f32],
    cw_wz: &[f32],
    cw_tau: Option<&[f32]>,
    v_skel_out: &mut [f32],
    coord_start: usize,
    batch_dim: usize,
    n_ao: usize,
) -> bool {
    if !is_cuda_available()
        || metas.is_empty()
        || tiles.is_empty()
        || ao_mu.is_empty()
        || phi.is_empty()
        || gx.len() != phi.len()
        || gy.len() != phi.len()
        || gz.len() != phi.len()
        || cw_coords.is_empty()
        || cw_hw.is_empty()
        || cw_wx.len() != cw_hw.len()
        || cw_wy.len() != cw_hw.len()
        || cw_wz.len() != cw_hw.len()
        || cw_tau.is_some_and(|t| t.len() != cw_hw.len())
        || batch_dim == 0
        || n_ao == 0
        || v_skel_out.len() != batch_dim * n_ao * n_ao
    {
        return false;
    }
    #[cfg(not(no_cuda))]
    unsafe {
        calchem_cuda_xc_hess_part_a_f32(
            metas.as_ptr(),
            metas.len() as i32,
            tiles.as_ptr(),
            tiles.len() as i32,
            ao_mu.as_ptr(),
            ao_mu.len() as i32,
            phi.as_ptr(),
            gx.as_ptr(),
            gy.as_ptr(),
            gz.as_ptr(),
            phi.len(),
            cw_coords.as_ptr(),
            cw_coords.len() as i32,
            cw_hw.as_ptr(),
            cw_wx.as_ptr(),
            cw_wy.as_ptr(),
            cw_wz.as_ptr(),
            cw_tau.map_or(std::ptr::null(), |t| t.as_ptr()),
            cw_hw.len(),
            v_skel_out.as_mut_ptr(),
            coord_start as i32,
            batch_dim as i32,
            n_ao as i32,
            if cw_tau.is_some() { 1 } else { 0 },
            resolve_gpu_memory_limit(),
        ) == 0
    }
    #[cfg(no_cuda)]
    {
        false
    }
}

/// Persistent GPU 3c1e shell-pair Hermite tables for COSX semi-numerical exchange.
pub struct GpuCosxContext {
    cosx_id: u64,
    n_ao: usize,
}

impl Drop for GpuCosxContext {
    fn drop(&mut self) {
        if self.cosx_id != 0 {
            #[cfg(not(no_cuda))]
            unsafe {
                let _ = calchem_cuda_cosx_release(self.cosx_id);
            }
        }
    }
}

impl GpuCosxContext {
    pub fn upload(
        pairs: &[CosxShellPairGpu],
        prims: &[CosxPrimPairGpu],
        hcoeff: &[f64],
        n_ao: usize,
    ) -> Option<Self> {
        if !is_cuda_available()
            || pairs.is_empty()
            || prims.is_empty()
            || hcoeff.is_empty()
            || n_ao == 0
            || pairs.len() > i32::MAX as usize
            || prims.len() > i32::MAX as usize
            || n_ao > i32::MAX as usize
        {
            return None;
        }
        static NEXT_COSX_ID: AtomicU64 = AtomicU64::new(1);
        let cosx_id = NEXT_COSX_ID
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |x| x.checked_add(1))
            .expect("GPU COSX identifier exhausted");

        #[cfg(not(no_cuda))]
        unsafe {
            let ret = calchem_cuda_cosx_upload(
                pairs.as_ptr(),
                pairs.len() as i32,
                prims.as_ptr(),
                prims.len() as i32,
                hcoeff.as_ptr(),
                hcoeff.len(),
                n_ao as i32,
                cosx_id,
                resolve_gpu_memory_limit(),
            );
            if ret == 0 {
                return Some(Self { cosx_id, n_ao });
            }
        }
        let _ = cosx_id;
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub fn contract_chunk(
        &self,
        coords: &[f64],
        f_in: &[f64],
        ao_max: &[f64],
        g_out: &mut [f64],
        n_pts: usize,
        omega: Option<f64>,
        thresh: f64,
    ) -> bool {
        self.contract_chunk_spins(coords, f_in, ao_max, g_out, n_pts, 1, omega, thresh)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn contract_chunk_pair(
        &self,
        coords: &[f64],
        f_ab_in: &[f64],
        ao_max: &[f64],
        g_ab_out: &mut [f64],
        n_pts: usize,
        omega: Option<f64>,
        thresh: f64,
    ) -> bool {
        self.contract_chunk_spins(coords, f_ab_in, ao_max, g_ab_out, n_pts, 2, omega, thresh)
    }

    /// Uploads full COSX quadrature coordinates (`total_pts * 3`) and dense FP32 AO grid matrix
    /// `X_f32` (`n_ao * total_pts`) to VRAM for zero-PCIe end-to-end GPU COSX contractions.
    pub fn upload_grid_x(&self, coords: &[f64], x_f32: &[f32], total_pts: usize) -> bool {
        if total_pts == 0 || total_pts > i32::MAX as usize {
            return false;
        }
        let (Some(c_len), Some(x_len)) = (total_pts.checked_mul(3), self.n_ao.checked_mul(total_pts)) else {
            return false;
        };
        if coords.len() != c_len || x_f32.len() != x_len {
            return false;
        }
        #[cfg(not(no_cuda))]
        unsafe {
            calchem_cuda_cosx_upload_grid_x(
                self.cosx_id,
                coords.as_ptr(),
                x_f32.as_ptr(),
                total_pts as i32,
                self.n_ao as i32,
            ) == 0
        }
        #[cfg(no_cuda)]
        {
            false
        }
    }

    /// Uploads low-order FP32 residual `X_lo = (f32)(X_f64 - (f64)X_f32)` to enable
    /// 48-bit double-float GPU-resident COSX GEMMs at FP32 throughput.
    pub fn upload_grid_x_lo(&self, x_lo_f32: &[f32], total_pts: usize) -> bool {
        if total_pts == 0 || total_pts > i32::MAX as usize {
            return false;
        }
        let Some(x_len) = self.n_ao.checked_mul(total_pts) else {
            return false;
        };
        if x_lo_f32.len() != x_len {
            return false;
        }
        #[cfg(not(no_cuda))]
        unsafe {
            calchem_cuda_cosx_upload_grid_x_lo(
                self.cosx_id,
                x_lo_f32.as_ptr(),
                total_pts as i32,
                self.n_ao as i32,
            ) == 0
        }
        #[cfg(no_cuda)]
        {
            let _ = (x_lo_f32, total_pts);
            false
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn contract_chunk_rsh(
        &self,
        coords: &[f64],
        f_in: &[f64],
        ao_max: &[f64],
        g_out: &mut [f64],
        n_pts: usize,
        n_spin: usize,
        omega: f64,
        rsh_alpha: f64,
        rsh_beta: f64,
        thresh: f64,
    ) -> bool {
        if n_pts == 0 || n_pts > i32::MAX as usize || (n_spin != 1 && n_spin != 2) {
            return false;
        }
        let (Some(c_len), Some(fg_len)) = (
            n_pts.checked_mul(3),
            self.n_ao
                .checked_mul(n_pts)
                .and_then(|v| v.checked_mul(n_spin)),
        ) else {
            return false;
        };
        if coords.len() != c_len
            || f_in.len() != fg_len
            || g_out.len() != fg_len
            || ao_max.len() != self.n_ao
        {
            return false;
        }
        let has_omega = if omega.abs() > 1e-12 { 1i32 } else { 0i32 };
        #[cfg(not(no_cuda))]
        unsafe {
            calchem_cuda_cosx_contract_rsh(
                self.cosx_id,
                coords.as_ptr(),
                f_in.as_ptr(),
                ao_max.as_ptr(),
                g_out.as_mut_ptr(),
                n_pts as i32,
                self.n_ao as i32,
                n_spin as i32,
                omega,
                has_omega,
                rsh_alpha,
                rsh_beta,
                thresh,
            ) == 0
        }
        #[cfg(no_cuda)]
        {
            let _ = (omega, has_omega, rsh_alpha, rsh_beta, thresh);
            false
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn build_k_batch_rsh(
        &self,
        m_eff_packed: &[f64],
        khat_packed: &mut [f64],
        n_vecs: usize,
        omega: f64,
        rsh_alpha: f64,
        rsh_beta: f64,
        thresh: f64,
    ) -> bool {
        if n_vecs == 0 || n_vecs > i32::MAX as usize {
            return false;
        }
        let Some(tot_elems) = self
            .n_ao
            .checked_mul(self.n_ao)
            .and_then(|nn| nn.checked_mul(n_vecs))
        else {
            return false;
        };
        if m_eff_packed.len() != tot_elems || khat_packed.len() != tot_elems {
            return false;
        }
        let has_omega = if omega.abs() > 1e-12 { 1i32 } else { 0i32 };
        #[cfg(not(no_cuda))]
        unsafe {
            calchem_cuda_cosx_build_k_batch_rsh(
                self.cosx_id,
                m_eff_packed.as_ptr(),
                khat_packed.as_mut_ptr(),
                self.n_ao as i32,
                n_vecs as i32,
                omega,
                has_omega,
                rsh_alpha,
                rsh_beta,
                thresh,
            ) == 0
        }
        #[cfg(no_cuda)]
        {
            let _ = (omega, has_omega, rsh_alpha, rsh_beta, thresh);
            false
        }
    }

    /// Executes full end-to-end GPU COSX (`F = M_eff * X`, `G = A * F`, `K_hat = G * X^T`)
    /// directly in VRAM using resident `X_f32`, eliminating host CPU GEMMs and F/G PCIe copies.
    pub fn build_k_batch(
        &self,
        m_eff_packed: &[f64],
        khat_packed: &mut [f64],
        n_vecs: usize,
        omega: Option<f64>,
        thresh: f64,
    ) -> bool {
        if n_vecs == 0 || n_vecs > i32::MAX as usize {
            return false;
        }
        let Some(tot_elems) = self
            .n_ao
            .checked_mul(self.n_ao)
            .and_then(|nn| nn.checked_mul(n_vecs))
        else {
            return false;
        };
        if m_eff_packed.len() != tot_elems || khat_packed.len() != tot_elems {
            return false;
        }
        let (has_omega, omega_val) = match omega {
            Some(w) if w.abs() > 1e-12 => (1i32, w),
            _ => (0i32, 0.0f64),
        };
        #[cfg(not(no_cuda))]
        unsafe {
            calchem_cuda_cosx_build_k_batch(
                self.cosx_id,
                m_eff_packed.as_ptr(),
                khat_packed.as_mut_ptr(),
                self.n_ao as i32,
                n_vecs as i32,
                omega_val,
                has_omega,
                thresh,
            ) == 0
        }
        #[cfg(no_cuda)]
        {
            let _ = (omega_val, has_omega, thresh);
            false
        }
    }

    /// Batched GPU 3c1e COSX contraction across arbitrary `n_vecs >= 1` vectors sharing one grid chunk.
    /// `f_in` and `g_out` have shape `[n_vecs, n_ao, n_pts]`.
    #[allow(clippy::too_many_arguments)]
    pub fn contract_chunk_batch(
        &self,
        coords: &[f64],
        f_in: &[f64],
        ao_max: &[f64],
        g_out: &mut [f64],
        n_pts: usize,
        n_vecs: usize,
        omega: Option<f64>,
        thresh: f64,
    ) -> bool {
        if n_pts == 0
            || n_vecs == 0
            || n_pts > i32::MAX as usize
            || n_vecs > i32::MAX as usize
        {
            return false;
        }
        let Some(fg_len) = self
            .n_ao
            .checked_mul(n_pts)
            .and_then(|v| v.checked_mul(n_vecs))
        else {
            return false;
        };
        let Some(coords_len) = n_pts.checked_mul(3) else {
            return false;
        };
        if coords.len() != coords_len
            || f_in.len() != fg_len
            || ao_max.len() != self.n_ao
            || g_out.len() != fg_len
        {
            return false;
        }
        let (has_omega, omega_val) = match omega {
            Some(w) if w.abs() > 1e-12 => (1i32, w),
            _ => (0i32, 0.0f64),
        };
        #[cfg(not(no_cuda))]
        unsafe {
            calchem_cuda_cosx_contract_batch(
                self.cosx_id,
                coords.as_ptr(),
                f_in.as_ptr(),
                ao_max.as_ptr(),
                g_out.as_mut_ptr(),
                n_pts as i32,
                self.n_ao as i32,
                n_vecs as i32,
                omega_val,
                has_omega,
                thresh,
            ) == 0
        }
        #[cfg(no_cuda)]
        {
            let _ = (omega_val, has_omega, thresh);
            false
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn contract_chunk_batch_f32_io(
        &self,
        coords: &[f64],
        f_in_f32: &[f32],
        ao_max: &[f64],
        g_out_f32: &mut [f32],
        n_pts: usize,
        n_vecs: usize,
        omega: Option<f64>,
        thresh: f64,
    ) -> bool {
        if n_pts == 0
            || n_vecs == 0
            || n_pts > i32::MAX as usize
            || n_vecs > i32::MAX as usize
        {
            return false;
        }
        let Some(fg_len) = self
            .n_ao
            .checked_mul(n_pts)
            .and_then(|v| v.checked_mul(n_vecs))
        else {
            return false;
        };
        let Some(coords_len) = n_pts.checked_mul(3) else {
            return false;
        };
        if coords.len() != coords_len
            || f_in_f32.len() != fg_len
            || ao_max.len() != self.n_ao
            || g_out_f32.len() != fg_len
        {
            return false;
        }
        let (has_omega, omega_val) = match omega {
            Some(w) if w.abs() > 1e-12 => (1i32, w),
            _ => (0i32, 0.0f64),
        };
        #[cfg(not(no_cuda))]
        unsafe {
            calchem_cuda_cosx_contract_batch_f32_io(
                self.cosx_id,
                coords.as_ptr(),
                f_in_f32.as_ptr(),
                ao_max.as_ptr(),
                g_out_f32.as_mut_ptr(),
                n_pts as i32,
                self.n_ao as i32,
                n_vecs as i32,
                omega_val,
                has_omega,
                thresh,
            ) == 0
        }
        #[cfg(no_cuda)]
        {
            let _ = (omega_val, has_omega, thresh);
            false
        }
    }

    #[allow(clippy::too_many_arguments)]
    fn contract_chunk_spins(
        &self,
        coords: &[f64],
        f_in: &[f64],
        ao_max: &[f64],
        g_out: &mut [f64],
        n_pts: usize,
        n_spin: usize,
        omega: Option<f64>,
        thresh: f64,
    ) -> bool {
        if n_pts == 0 || n_pts > i32::MAX as usize || (n_spin != 1 && n_spin != 2) {
            return false;
        }
        let Some(fg_len) = self.n_ao.checked_mul(n_pts).and_then(|v| v.checked_mul(n_spin)) else {
            return false;
        };
        if coords.len() != n_pts * 3
            || f_in.len() != fg_len
            || ao_max.len() != self.n_ao
            || g_out.len() != fg_len
        {
            return false;
        }
        let (has_omega, omega_val) = match omega {
            Some(w) if w.abs() > 1e-12 => (1i32, w),
            _ => (0i32, 0.0f64),
        };
        #[cfg(not(no_cuda))]
        unsafe {
            calchem_cuda_cosx_contract(
                self.cosx_id,
                coords.as_ptr(),
                f_in.as_ptr(),
                ao_max.as_ptr(),
                g_out.as_mut_ptr(),
                n_pts as i32,
                self.n_ao as i32,
                n_spin as i32,
                omega_val,
                has_omega,
                thresh,
            ) == 0
        }
        #[cfg(no_cuda)]
        {
            let _ = (omega_val, has_omega, thresh);
            false
        }
    }
}

/// GPU Direct-JK / Direct-K engine with resident VRAM 4-center quartet cache,
/// two-stage Schwarz screening, L2-cached Boys tables, and precision-bounded FP64/FP32 evaluation.
#[derive(Debug)]
pub struct GpuDirectEngine {
    direct_id: u64,
    n_ao: usize,
    n_shells: usize,
    n_pairs: usize,
}

impl Drop for GpuDirectEngine {
    fn drop(&mut self) {
        if self.direct_id != 0 {
            #[cfg(not(no_cuda))]
            unsafe {
                let _ = calchem_cuda_direct_release(self.direct_id);
            }
        }
    }
}

impl GpuDirectEngine {
    pub fn recommended_cache_bytes(max_cache_cap: usize) -> usize {
        if !is_cuda_available() || max_cache_cap == 0 {
            return 0;
        }
        #[cfg(not(no_cuda))]
        unsafe {
            calchem_cuda_direct_recommended_cache_bytes(
                resolve_gpu_memory_limit(),
                max_cache_cap,
            )
        }
        #[cfg(no_cuda)]
        {
            0
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload(
        shells: &[DirectShellGpu],
        pairs: &[DirectShellPairGpu],
        prims: &[DirectPrimPairGpu],
        pair_prefix: &[u64],
        n_ao: usize,
        cache_elements: usize,
        valid_slots: usize,
    ) -> Option<Self> {
        if !is_cuda_available()
            || shells.is_empty()
            || pairs.is_empty()
            || prims.is_empty()
            || pair_prefix.len() != pairs.len() + 1
            || n_ao == 0
            || shells.len() > i32::MAX as usize
            || pairs.len() > i32::MAX as usize
            || prims.len() > i32::MAX as usize
            || pair_prefix.len() > i32::MAX as usize
            || n_ao > i32::MAX as usize
            || n_ao
                .checked_mul(n_ao)
                .and_then(|nn| nn.checked_mul(4 * std::mem::size_of::<f64>()))
                .is_none()
            || shells
                .len()
                .checked_mul(shells.len())
                .and_then(|ss| ss.checked_mul(3 * std::mem::size_of::<f64>()))
                .is_none()
            || cache_elements
                .checked_mul(std::mem::size_of::<f64>())
                .is_none()
            || valid_slots
                .checked_mul(std::mem::size_of::<u8>())
                .is_none()
        {
            return None;
        }
        static NEXT_DIRECT_ID: AtomicU64 = AtomicU64::new(1);
        let direct_id = NEXT_DIRECT_ID
            .try_update(Ordering::Relaxed, Ordering::Relaxed, |x| x.checked_add(1))
            .expect("GPU Direct identifier exhausted");

        let wl_stride_override = std::env::var("CALCHEM_GPU_DIR_WL_STRIDE")
            .ok()
            .and_then(|v| v.parse::<u32>().ok())
            .filter(|&v| v > 0)
            .map(|v| v.min(2_000_000))
            .unwrap_or(0);

        #[cfg(not(no_cuda))]
        unsafe {
            let ret = calchem_cuda_direct_upload(
                shells.as_ptr(),
                shells.len() as i32,
                pairs.as_ptr(),
                pairs.len() as i32,
                prims.as_ptr(),
                prims.len() as i32,
                pair_prefix.as_ptr(),
                pair_prefix.len() as i32,
                n_ao as i32,
                cache_elements,
                valid_slots,
                resolve_gpu_memory_limit(),
                wl_stride_override,
                direct_id,
            );
            if ret == 0 {
                return Some(Self {
                    direct_id,
                    n_ao,
                    n_shells: shells.len(),
                    n_pairs: pairs.len(),
                });
            }
        }
        let _ = direct_id;
        None
    }

    fn valid_ends(&self, active_pairs: usize, ends: &[i32]) -> bool {
        active_pairs > 0
            && active_pairs <= self.n_pairs
            && active_pairs <= i32::MAX as usize
            && ends.len() == active_pairs
            && ends.iter().all(|&e| e >= 0 && (e as usize) <= self.n_pairs)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn contract_rks(
        &self,
        p: &[f64],
        d_l1: &[f64],
        active_pairs: usize,
        ends: &[i32],
        exx: f64,
        thresh: f64,
        fp32_thresh: f64,
        out_g: &mut [f64],
    ) -> Option<DirectStatsGpu> {
        let nn = self.n_ao.checked_mul(self.n_ao)?;
        let ss = self.n_shells.checked_mul(self.n_shells)?;
        if p.len() != nn
            || out_g.len() != nn
            || d_l1.len() != ss
            || !self.valid_ends(active_pairs, ends)
        {
            return None;
        }
        let mut stats = DirectStatsGpu::default();
        #[cfg(not(no_cuda))]
        unsafe {
            let ret = calchem_cuda_direct_contract(
                self.direct_id,
                0,
                p.as_ptr(),
                std::ptr::null(),
                d_l1.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                active_pairs as i32,
                ends.as_ptr(),
                exx,
                0.0,
                0,
                thresh,
                fp32_thresh,
                out_g.as_mut_ptr(),
                std::ptr::null_mut(),
                &mut stats,
            );
            if ret == 0 {
                return Some(stats);
            }
        }
        let _ = stats;
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub fn contract_uks(
        &self,
        pa: &[f64],
        pb: &[f64],
        dt_l1: &[f64],
        da_l1: &[f64],
        db_l1: &[f64],
        active_pairs: usize,
        ends: &[i32],
        exx: f64,
        thresh: f64,
        fp32_thresh: f64,
        out_ga: &mut [f64],
        out_gb: &mut [f64],
    ) -> Option<DirectStatsGpu> {
        let nn = self.n_ao.checked_mul(self.n_ao)?;
        let ss = self.n_shells.checked_mul(self.n_shells)?;
        if pa.len() != nn
            || pb.len() != nn
            || out_ga.len() != nn
            || out_gb.len() != nn
            || dt_l1.len() != ss
            || da_l1.len() != ss
            || db_l1.len() != ss
            || !self.valid_ends(active_pairs, ends)
        {
            return None;
        }
        let mut stats = DirectStatsGpu::default();
        #[cfg(not(no_cuda))]
        unsafe {
            let ret = calchem_cuda_direct_contract(
                self.direct_id,
                3,
                pa.as_ptr(),
                pb.as_ptr(),
                dt_l1.as_ptr(),
                da_l1.as_ptr(),
                db_l1.as_ptr(),
                active_pairs as i32,
                ends.as_ptr(),
                exx,
                0.0,
                0,
                thresh,
                fp32_thresh,
                out_ga.as_mut_ptr(),
                out_gb.as_mut_ptr(),
                &mut stats,
            );
            if ret == 0 {
                return Some(stats);
            }
        }
        let _ = stats;
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub fn contract_k_only(
        &self,
        p: &[f64],
        d_l1: &[f64],
        active_pairs: usize,
        ends: &[i32],
        omega: Option<f64>,
        thresh: f64,
        fp32_thresh: f64,
        out_k: &mut [f64],
    ) -> Option<DirectStatsGpu> {
        let nn = self.n_ao.checked_mul(self.n_ao)?;
        let ss = self.n_shells.checked_mul(self.n_shells)?;
        if p.len() != nn
            || out_k.len() != nn
            || d_l1.len() != ss
            || !self.valid_ends(active_pairs, ends)
        {
            return None;
        }
        let mut stats = DirectStatsGpu::default();
        #[cfg(not(no_cuda))]
        unsafe {
            let (has_omega, omega_val) = match omega {
                Some(w) => (1, w),
                None => (0, 0.0),
            };
            let ret = calchem_cuda_direct_contract(
                self.direct_id,
                1,
                p.as_ptr(),
                std::ptr::null(),
                std::ptr::null(),
                d_l1.as_ptr(),
                std::ptr::null(),
                active_pairs as i32,
                ends.as_ptr(),
                1.0,
                omega_val,
                has_omega,
                thresh,
                fp32_thresh,
                out_k.as_mut_ptr(),
                std::ptr::null_mut(),
                &mut stats,
            );
            if ret == 0 {
                return Some(stats);
            }
        }
        let _ = stats;
        None
    }

    #[allow(clippy::too_many_arguments)]
    pub fn contract_k_pair(
        &self,
        pa: &[f64],
        pb: &[f64],
        da_l1: &[f64],
        db_l1: &[f64],
        active_pairs: usize,
        ends: &[i32],
        omega: Option<f64>,
        thresh: f64,
        fp32_thresh: f64,
        out_ka: &mut [f64],
        out_kb: &mut [f64],
    ) -> Option<DirectStatsGpu> {
        let nn = self.n_ao.checked_mul(self.n_ao)?;
        let ss = self.n_shells.checked_mul(self.n_shells)?;
        if pa.len() != nn
            || pb.len() != nn
            || out_ka.len() != nn
            || out_kb.len() != nn
            || da_l1.len() != ss
            || db_l1.len() != ss
            || !self.valid_ends(active_pairs, ends)
        {
            return None;
        }
        let mut stats = DirectStatsGpu::default();
        #[cfg(not(no_cuda))]
        unsafe {
            let (has_omega, omega_val) = match omega {
                Some(w) => (1, w),
                None => (0, 0.0),
            };
            let ret = calchem_cuda_direct_contract(
                self.direct_id,
                2,
                pa.as_ptr(),
                pb.as_ptr(),
                std::ptr::null(),
                da_l1.as_ptr(),
                db_l1.as_ptr(),
                active_pairs as i32,
                ends.as_ptr(),
                1.0,
                omega_val,
                has_omega,
                thresh,
                fp32_thresh,
                out_ka.as_mut_ptr(),
                out_kb.as_mut_ptr(),
                &mut stats,
            );
            if ret == 0 {
                return Some(stats);
            }
        }
        let _ = stats;
        None
    }

    pub fn td_scratch_bytes(&self) -> usize {
        #[cfg(not(no_cuda))]
        unsafe {
            calchem_cuda_direct_td_scratch_bytes(self.direct_id)
        }
        #[cfg(no_cuda)]
        {
            0
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn contract_tddft_batch_with_code(
        &self,
        b_sym: usize,
        b_anti: usize,
        do_j: bool,
        do_k_sym: bool,
        do_k_anti: bool,
        d_sym_packed: &[f64],
        d_anti_packed: &[f64],
        dj_env: &[f64],
        dk_env: &[f64],
        active_pairs: usize,
        ends: &[i32],
        j_weight: f64,
        k_weight: f64,
        omega: Option<f64>,
        thresh: f64,
        fp32_thresh: f64,
        out_j_packed: &mut [f64],
        out_ks_packed: &mut [f64],
        out_ka_packed: &mut [f64],
    ) -> Result<DirectStatsGpu, i32> {
        let nn = self.n_ao.checked_mul(self.n_ao).ok_or(-1)?;
        let ss = self.n_shells.checked_mul(self.n_shells).ok_or(-1)?;
        let eff_j = do_j && b_sym > 0;
        let eff_ks = do_k_sym && b_sym > 0;
        let eff_ka = do_k_anti && b_anti > 0;
        if !self.valid_ends(active_pairs, ends) {
            return Err(-1);
        }
        if !eff_j && !eff_ks && !eff_ka {
            return Ok(DirectStatsGpu::default());
        }
        let b_sym_nn = b_sym.checked_mul(nn).ok_or(-1)?;
        let b_anti_nn = b_anti.checked_mul(nn).ok_or(-1)?;
        if (eff_j || eff_ks) && d_sym_packed.len() != b_sym_nn {
            return Err(-1);
        }
        if eff_ka && d_anti_packed.len() != b_anti_nn {
            return Err(-1);
        }
        if eff_j && (dj_env.len() != ss || out_j_packed.len() != b_sym_nn) {
            return Err(-1);
        }
        if eff_ks && (dk_env.len() != ss || out_ks_packed.len() != b_sym_nn) {
            return Err(-1);
        }
        if eff_ka && (dk_env.len() != ss || out_ka_packed.len() != b_anti_nn) {
            return Err(-1);
        }
        if b_sym > i32::MAX as usize || b_anti > i32::MAX as usize {
            return Err(-1);
        }

        let mut stats = DirectStatsGpu::default();
        #[cfg(not(no_cuda))]
        unsafe {
            let (has_omega, omega_val) = match omega {
                Some(w) => (1, w),
                None => (0, 0.0),
            };
            let ret = calchem_cuda_direct_contract_tddft_batch(
                self.direct_id,
                b_sym as i32,
                b_anti as i32,
                if eff_j { 1 } else { 0 },
                if eff_ks { 1 } else { 0 },
                if eff_ka { 1 } else { 0 },
                if eff_j || eff_ks { d_sym_packed.as_ptr() } else { std::ptr::null() },
                if eff_ka { d_anti_packed.as_ptr() } else { std::ptr::null() },
                if eff_j { dj_env.as_ptr() } else { std::ptr::null() },
                if eff_ks || eff_ka { dk_env.as_ptr() } else { std::ptr::null() },
                active_pairs as i32,
                ends.as_ptr(),
                j_weight,
                k_weight,
                omega_val,
                has_omega,
                thresh,
                fp32_thresh,
                if eff_j { out_j_packed.as_mut_ptr() } else { std::ptr::null_mut() },
                if eff_ks { out_ks_packed.as_mut_ptr() } else { std::ptr::null_mut() },
                if eff_ka { out_ka_packed.as_mut_ptr() } else { std::ptr::null_mut() },
                &mut stats,
            );
            if ret == 0 {
                return Ok(stats);
            }
            Err(ret)
        }
        #[cfg(no_cuda)]
        {
            let _ = (j_weight, k_weight, omega, thresh, fp32_thresh, &mut stats);
            Err(-5)
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn contract_tddft_batch(
        &self,
        b_sym: usize,
        b_anti: usize,
        do_j: bool,
        do_k_sym: bool,
        do_k_anti: bool,
        d_sym_packed: &[f64],
        d_anti_packed: &[f64],
        dj_env: &[f64],
        dk_env: &[f64],
        active_pairs: usize,
        ends: &[i32],
        j_weight: f64,
        k_weight: f64,
        omega: Option<f64>,
        thresh: f64,
        fp32_thresh: f64,
        out_j_packed: &mut [f64],
        out_ks_packed: &mut [f64],
        out_ka_packed: &mut [f64],
    ) -> Option<DirectStatsGpu> {
        self.contract_tddft_batch_with_code(
            b_sym,
            b_anti,
            do_j,
            do_k_sym,
            do_k_anti,
            d_sym_packed,
            d_anti_packed,
            dj_env,
            dk_env,
            active_pairs,
            ends,
            j_weight,
            k_weight,
            omega,
            thresh,
            fp32_thresh,
            out_j_packed,
            out_ks_packed,
            out_ka_packed,
        )
        .ok()
    }
}

/// Evaluates `v_P = sum_{mu,nu} (P|mu nu) P_{mu,nu}` on GPU without allocating packed `B`.
#[allow(clippy::too_many_arguments)]
pub fn cuda_rij_grad_v(
    aux_shells: &[Grad3cAuxShellGpu],
    aux_prims: &[Grad3cAuxPrimGpu],
    shell_pairs: &[Grad3cShellPairGpu],
    prim_pairs: &[Grad3cPrimPairGpu],
    p_mat: &[f64],
    v_out: &mut [f64],
    n_ao: usize,
) -> bool {
    let Some(nn) = n_ao.checked_mul(n_ao) else {
        return false;
    };
    if !is_cuda_available()
        || aux_shells.is_empty()
        || aux_prims.is_empty()
        || shell_pairs.is_empty()
        || prim_pairs.is_empty()
        || n_ao == 0
        || aux_shells.len() > i32::MAX as usize
        || aux_prims.len() > i32::MAX as usize
        || shell_pairs.len() > i32::MAX as usize
        || prim_pairs.len() > i32::MAX as usize
        || v_out.len() > i32::MAX as usize
        || n_ao > i32::MAX as usize
        || p_mat.len() != nn
        || v_out.is_empty()
    {
        return false;
    }
    #[cfg(not(no_cuda))]
    unsafe {
        calchem_cuda_rij_grad_v(
            aux_shells.as_ptr(),
            aux_shells.len() as i32,
            aux_prims.as_ptr(),
            aux_prims.len() as i32,
            shell_pairs.as_ptr(),
            shell_pairs.len() as i32,
            prim_pairs.as_ptr(),
            prim_pairs.len() as i32,
            p_mat.as_ptr(),
            v_out.as_mut_ptr(),
            v_out.len() as i32,
            n_ao as i32,
            resolve_gpu_memory_limit(),
        ) == 0
    }
    #[cfg(no_cuda)]
    {
        false
    }
}

/// Evaluates the 3-center RI-J nuclear gradient `sum_{P,mu,nu} x_P P_{mu,nu} d(P|mu nu)/dR` on GPU.
#[allow(clippy::too_many_arguments)]
pub fn cuda_rij_grad_3c(
    aux_shells: &[Grad3cAuxShellGpu],
    aux_prims: &[Grad3cAuxPrimGpu],
    shell_pairs: &[Grad3cShellPairGpu],
    prim_pairs: &[Grad3cPrimPairGpu],
    x_vec: &[f64],
    p_mat: &[f64],
    grad_out: &mut [f64],
    n_ao: usize,
) -> bool {
    let Some(nn) = n_ao.checked_mul(n_ao) else {
        return false;
    };
    if !is_cuda_available()
        || aux_shells.is_empty()
        || aux_prims.is_empty()
        || shell_pairs.is_empty()
        || prim_pairs.is_empty()
        || n_ao == 0
        || aux_shells.len() > i32::MAX as usize
        || aux_prims.len() > i32::MAX as usize
        || shell_pairs.len() > i32::MAX as usize
        || prim_pairs.len() > i32::MAX as usize
        || x_vec.len() > i32::MAX as usize
        || n_ao > i32::MAX as usize
        || p_mat.len() != nn
        || x_vec.is_empty()
        || grad_out.is_empty()
        || !grad_out.len().is_multiple_of(3)
    {
        return false;
    }
    let n_atoms = grad_out.len() / 3;
    if n_atoms > i32::MAX as usize {
        return false;
    }
    #[cfg(not(no_cuda))]
    unsafe {
        calchem_cuda_rij_grad_3c(
            aux_shells.as_ptr(),
            aux_shells.len() as i32,
            aux_prims.as_ptr(),
            aux_prims.len() as i32,
            shell_pairs.as_ptr(),
            shell_pairs.len() as i32,
            prim_pairs.as_ptr(),
            prim_pairs.len() as i32,
            x_vec.as_ptr(),
            p_mat.as_ptr(),
            grad_out.as_mut_ptr(),
            x_vec.len() as i32,
            n_ao as i32,
            n_atoms as i32,
            resolve_gpu_memory_limit(),
        ) == 0
    }
    #[cfg(no_cuda)]
    {
        let _ = n_atoms;
        false
    }
}

/// Evaluates and contracts 4-center ERI nuclear derivatives in FP64 on CUDA GPU.
#[allow(clippy::too_many_arguments)]
pub fn cuda_grad4c_contract(
    shells: &[Grad4cShellGpu],
    pairs: &[Grad4cShellPairGpu],
    prims: &[Grad4cPrimPairGpu],
    pt: &[f64],
    pa: &[f64],
    pb: &[f64],
    d_tot_max: &[f64],
    d_spin_max: &[f64],
    ends: &[i32],
    n_ao: usize,
    do_coul: bool,
    exx: f64,
    omega: Option<f64>,
    thresh: f64,
    grad_out: &mut [f64],
) -> bool {
    let (Some(nn), Some(ss)) = (n_ao.checked_mul(n_ao), shells.len().checked_mul(shells.len())) else {
        return false;
    };
    if !is_cuda_available()
        || shells.is_empty()
        || pairs.is_empty()
        || prims.is_empty()
        || n_ao == 0
        || shells.len() > i32::MAX as usize
        || pairs.len() > i32::MAX as usize
        || prims.len() > i32::MAX as usize
        || n_ao > i32::MAX as usize
        || pt.len() != nn
        || pa.len() != nn
        || pb.len() != nn
        || d_tot_max.len() != ss
        || d_spin_max.len() != ss
        || ends.len() != pairs.len()
        || ends.iter().any(|&e| e < 0 || (e as usize) > pairs.len())
        || grad_out.is_empty()
        || !grad_out.len().is_multiple_of(3)
    {
        return false;
    }
    let n_atoms = grad_out.len() / 3;
    if n_atoms > i32::MAX as usize {
        return false;
    }
    let (has_omega, omega_val) = match omega {
        Some(w) => (1, w),
        None => (0, 0.0),
    };
    #[cfg(not(no_cuda))]
    unsafe {
        calchem_cuda_grad4c_contract(
            shells.as_ptr(),
            shells.len() as i32,
            pairs.as_ptr(),
            pairs.len() as i32,
            prims.as_ptr(),
            prims.len() as i32,
            pt.as_ptr(),
            pa.as_ptr(),
            pb.as_ptr(),
            d_tot_max.as_ptr(),
            d_spin_max.as_ptr(),
            ends.as_ptr(),
            n_ao as i32,
            n_atoms as i32,
            if do_coul { 1 } else { 0 },
            exx,
            omega_val,
            has_omega,
            thresh,
            grad_out.as_mut_ptr(),
            resolve_gpu_memory_limit(),
        ) == 0
    }
    #[cfg(no_cuda)]
    {
        let _ = (do_coul, exx, omega_val, has_omega, thresh, n_atoms);
        false
    }
}

/// Evaluates 2e GIAO skeleton Coulomb (upper bra) and half-exchange matrices on GPU
/// (supports primary L <= 3 and optional range-separation omega).
#[allow(clippy::too_many_arguments)]
pub fn cuda_giao_2e_jk(
    shells: &[Grad4cShellGpu],
    bra_pairs: &[Grad4cShellPairGpu],
    ket_pairs: &[Grad4cShellPairGpu],
    prims: &[Grad4cPrimPairGpu],
    p_tot: &[f64],
    pair_pmax: &[f64],
    n_ao: usize,
    omega: Option<f64>,
    p_global_max: f64,
    q_thresh: f64,
    j_out: &mut [f64],
    k_half_out: &mut [f64],
) -> bool {
    let (Some(nn), Some(ss)) = (n_ao.checked_mul(n_ao), shells.len().checked_mul(shells.len())) else {
        return false;
    };
    let Some(out3) = nn.checked_mul(3) else {
        return false;
    };
    if !is_cuda_available()
        || shells.is_empty()
        || bra_pairs.is_empty()
        || ket_pairs.is_empty()
        || prims.is_empty()
        || n_ao == 0
        || shells.len() > i32::MAX as usize
        || bra_pairs.len() > i32::MAX as usize
        || ket_pairs.len() > i32::MAX as usize
        || prims.len() > i32::MAX as usize
        || n_ao > i32::MAX as usize
        || p_tot.len() != nn
        || pair_pmax.len() != ss
        || j_out.len() != out3
        || k_half_out.len() != out3
    {
        return false;
    }
    let (has_omega, omega_val) = match omega {
        Some(w) => (1, w),
        None => (0, 0.0),
    };
    #[cfg(not(no_cuda))]
    unsafe {
        calchem_cuda_giao_2e_jk(
            shells.as_ptr(),
            shells.len() as i32,
            bra_pairs.as_ptr(),
            bra_pairs.len() as i32,
            ket_pairs.as_ptr(),
            ket_pairs.len() as i32,
            prims.as_ptr(),
            prims.len() as i32,
            p_tot.as_ptr(),
            pair_pmax.as_ptr(),
            n_ao as i32,
            omega_val,
            has_omega,
            p_global_max,
            q_thresh,
            j_out.as_mut_ptr(),
            k_half_out.as_mut_ptr(),
            resolve_gpu_memory_limit(),
        ) == 0
    }
    #[cfg(no_cuda)]
    {
        let _ = (omega_val, has_omega, p_global_max, q_thresh);
        false
    }
}

/// Evaluates SOMF(1X) Part 2 multi-center 2e Coulomb spin-orbit screening on GPU
/// (supports primary L <= 2; returns false for L >= 3 so caller falls back cleanly).
#[allow(clippy::too_many_arguments)]
pub fn cuda_somf_2e_coulomb(
    shells: &[Grad4cShellGpu],
    bra_pairs: &[Grad4cShellPairGpu],
    ket_pairs: &[Grad4cShellPairGpu],
    prims: &[Grad4cPrimPairGpu],
    p_tot: &[f64],
    n_ao: usize,
    thresh: f64,
    f_so_out: &mut [f64],
) -> bool {
    let Some(nn) = n_ao.checked_mul(n_ao) else {
        return false;
    };
    let Some(out3) = nn.checked_mul(3) else {
        return false;
    };
    if !is_cuda_available()
        || shells.is_empty()
        || bra_pairs.is_empty()
        || ket_pairs.is_empty()
        || prims.is_empty()
        || n_ao == 0
        || shells.len() > i32::MAX as usize
        || bra_pairs.len() > i32::MAX as usize
        || ket_pairs.len() > i32::MAX as usize
        || prims.len() > i32::MAX as usize
        || n_ao > i32::MAX as usize
        || p_tot.len() != nn
        || f_so_out.len() != out3
    {
        return false;
    }
    #[cfg(not(no_cuda))]
    unsafe {
        calchem_cuda_somf_2e_coulomb(
            shells.as_ptr(),
            shells.len() as i32,
            bra_pairs.as_ptr(),
            bra_pairs.len() as i32,
            ket_pairs.as_ptr(),
            ket_pairs.len() as i32,
            prims.as_ptr(),
            prims.len() as i32,
            p_tot.as_ptr(),
            n_ao as i32,
            thresh,
            f_so_out.as_mut_ptr(),
            resolve_gpu_memory_limit(),
        ) == 0
    }
    #[cfg(no_cuda)]
    {
        let _ = thresh;
        false
    }
}


/// Transient GPU context holding shell-pair derivative Hermite tables for COSX gradient Term A.
pub struct GpuCosxGradTermACtx {
    id: u64,
    n_ao: usize,
}

impl GpuCosxGradTermACtx {
    #[allow(clippy::too_many_arguments)]
    pub fn upload(
        pairs: &[CosxGradPairGpu],
        prims: &[CosxGradPrimGpu],
        h_coeff: &[f64],
        da_hx: &[f64],
        da_hy: &[f64],
        da_hz: &[f64],
        n_ao: usize,
    ) -> Option<Self> {
        if pairs.is_empty() || prims.is_empty() || h_coeff.is_empty() || n_ao == 0 {
            return None;
        }
        #[cfg(not(no_cuda))]
        unsafe {
            let n_da = da_hx.len();
            let id = calchem_cuda_cosx_grad_term_a_create(
                pairs.as_ptr(),
                pairs.len() as i32,
                prims.as_ptr(),
                prims.len() as i32,
                h_coeff.as_ptr(),
                h_coeff.len(),
                if n_da > 0 { da_hx.as_ptr() } else { std::ptr::null() },
                if n_da > 0 { da_hy.as_ptr() } else { std::ptr::null() },
                if n_da > 0 { da_hz.as_ptr() } else { std::ptr::null() },
                n_da,
                n_ao as i32,
            );
            if id != 0 {
                Some(Self { id, n_ao })
            } else {
                None
            }
        }
        #[cfg(no_cuda)]
        {
            let _ = (pairs, prims, h_coeff, da_hx, da_hy, da_hz, n_ao);
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_chunk(
        &self,
        coords: &[f64],
        host_atoms: &[i32],
        f_spins: &[f64],
        ao_max: &[f64],
        eta0: f64,
        eta1: f64,
        n_spins: usize,
        n_pts: usize,
        n_atoms: usize,
        omega: Option<f64>,
        thresh: f64,
        grad_out: &mut [f64],
    ) -> bool {
        if n_pts == 0 || n_atoms == 0 || n_spins == 0 || n_spins > 2 {
            return false;
        }
        if coords.len() != n_pts * 3
            || host_atoms.len() != n_pts
            || f_spins.len() != n_spins * self.n_ao * n_pts
            || ao_max.len() != self.n_ao
            || grad_out.len() != n_atoms * 3
        {
            return false;
        }
        let (has_omega, omega_val) = match omega {
            Some(w) if w.abs() > 1e-12 => (1i32, w),
            _ => (0i32, 0.0f64),
        };
        #[cfg(not(no_cuda))]
        unsafe {
            calchem_cuda_cosx_grad_term_a_run(
                self.id,
                coords.as_ptr(),
                host_atoms.as_ptr(),
                f_spins.as_ptr(),
                ao_max.as_ptr(),
                eta0,
                eta1,
                n_spins as i32,
                n_pts as i32,
                n_atoms as i32,
                omega_val,
                has_omega,
                thresh,
                grad_out.as_mut_ptr(),
            ) == 0
        }
        #[cfg(no_cuda)]
        {
            let _ = (coords, host_atoms, f_spins, ao_max, eta0, eta1, n_spins, n_pts, n_atoms, omega_val, has_omega, thresh, grad_out);
            false
        }
    }
}

impl Drop for GpuCosxGradTermACtx {
    fn drop(&mut self) {
        #[cfg(not(no_cuda))]
        unsafe {
            if self.id != 0 {
                calchem_cuda_cosx_grad_term_a_free(self.id);
            }
        }
    }
}

/// Transient GPU context holding shell-pair 1st/2nd derivative Hermite tables for COSX Hessian Term 3c.
pub struct GpuCosxHessTerm3cCtx {
    id: u64,
    n_ao: usize,
}

impl GpuCosxHessTerm3cCtx {
    #[allow(clippy::too_many_arguments)]
    pub fn upload(
        pairs: &[CosxHessPairGpu],
        prims: &[CosxHessPrimGpu],
        h_coeff: &[f64],
        da_flat: &[f64],
        daa_flat: &[f64],
        n_ao: usize,
    ) -> Option<Self> {
        Self::upload_with_mode(pairs, prims, h_coeff, da_flat, daa_flat, n_ao, true)
    }

    #[allow(clippy::too_many_arguments)]
    pub fn upload_with_mode(
        pairs: &[CosxHessPairGpu],
        prims: &[CosxHessPrimGpu],
        h_coeff: &[f64],
        da_flat: &[f64],
        daa_flat: &[f64],
        n_ao: usize,
        upload_f64: bool,
    ) -> Option<Self> {
        if pairs.is_empty() || prims.is_empty() || h_coeff.is_empty() || n_ao == 0 {
            return None;
        }
        #[cfg(not(no_cuda))]
        unsafe {
            let n_da = da_flat.len();
            let n_daa = daa_flat.len();
            let id = calchem_cuda_cosx_hess_term3c_create_mode(
                pairs.as_ptr(),
                pairs.len() as i32,
                prims.as_ptr(),
                prims.len() as i32,
                h_coeff.as_ptr(),
                h_coeff.len(),
                if n_da > 0 { da_flat.as_ptr() } else { std::ptr::null() },
                n_da,
                if n_daa > 0 { daa_flat.as_ptr() } else { std::ptr::null() },
                n_daa,
                n_ao as i32,
                resolve_gpu_memory_limit(),
                if upload_f64 { 1 } else { 0 },
            );
            if id != 0 {
                Some(Self { id, n_ao })
            } else {
                None
            }
        }
        #[cfg(no_cuda)]
        {
            let _ = (pairs, prims, h_coeff, da_flat, daa_flat, n_ao, upload_f64);
            None
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_chunk(
        &self,
        coords: &[f64],
        host_atoms: &[i32],
        f0_flat: &[f64],
        f0_max: &[f64],
        eta: f64,
        n_pts: usize,
        n_atoms: usize,
        omega: Option<f64>,
        thresh: f64,
        ga_out: &mut [f64],
        ha2_out: &mut [f64],
    ) -> bool {
        let dim = n_atoms * 3;
        if n_pts == 0
            || n_atoms == 0
            || coords.len() != n_pts * 3
            || host_atoms.len() != n_pts
            || f0_flat.len() != self.n_ao * n_pts
            || f0_max.len() != self.n_ao
            || ga_out.len() != dim * self.n_ao * n_pts
            || ha2_out.len() != dim * dim
        {
            return false;
        }
        let (has_omega, omega_val) = match omega {
            Some(w) if w.abs() > 1e-12 => (1i32, w),
            _ => (0i32, 0.0f64),
        };
        #[cfg(not(no_cuda))]
        unsafe {
            let ret = calchem_cuda_cosx_hess_term3c_run(
                self.id,
                coords.as_ptr(),
                host_atoms.as_ptr(),
                f0_flat.as_ptr(),
                f0_max.as_ptr(),
                eta,
                n_pts as i32,
                n_atoms as i32,
                omega_val,
                has_omega,
                thresh,
                ga_out.as_mut_ptr(),
                ha2_out.as_mut_ptr(),
                resolve_gpu_memory_limit(),
            );
            if ret != 0 && std::env::var_os("CALCHEM_PROFILE").is_some() {
                eprintln!("[cuda_3c_run_err] f32ga=false ret={ret} n_pts={n_pts} dim={dim}");
            }
            ret == 0
        }
        #[cfg(no_cuda)]
        {
            let _ = (coords, host_atoms, f0_flat, f0_max, eta, n_pts, n_atoms, omega_val, has_omega, thresh, ga_out, ha2_out);
            false
        }
    }

    #[allow(clippy::too_many_arguments)]
    pub fn run_chunk_f32ga(
        &self,
        coords: &[f64],
        host_atoms: &[i32],
        f0_flat: &[f64],
        f0_max: &[f64],
        eta: f64,
        n_pts: usize,
        n_atoms: usize,
        omega: Option<f64>,
        thresh: f64,
        ga_out_f32: &mut [f32],
        ha2_out: &mut [f64],
    ) -> bool {
        let dim = n_atoms * 3;
        if n_pts == 0
            || n_atoms == 0
            || coords.len() != n_pts * 3
            || host_atoms.len() != n_pts
            || f0_flat.len() != self.n_ao * n_pts
            || f0_max.len() != self.n_ao
            || ga_out_f32.len() != dim * self.n_ao * n_pts
            || ha2_out.len() != dim * dim
        {
            return false;
        }
        let (has_omega, omega_val) = match omega {
            Some(w) if w.abs() > 1e-12 => (1i32, w),
            _ => (0i32, 0.0f64),
        };
        #[cfg(not(no_cuda))]
        unsafe {
            let ret = calchem_cuda_cosx_hess_term3c_run_f32ga(
                self.id,
                coords.as_ptr(),
                host_atoms.as_ptr(),
                f0_flat.as_ptr(),
                f0_max.as_ptr(),
                eta,
                n_pts as i32,
                n_atoms as i32,
                omega_val,
                has_omega,
                thresh,
                ga_out_f32.as_mut_ptr(),
                ha2_out.as_mut_ptr(),
                resolve_gpu_memory_limit(),
            );
            if ret != 0 && std::env::var_os("CALCHEM_PROFILE").is_some() {
                eprintln!("[cuda_3c_run_err] f32ga=true ret={ret} n_pts={n_pts} dim={dim}");
            }
            ret == 0
        }
        #[cfg(no_cuda)]
        {
            let _ = (coords, host_atoms, f0_flat, f0_max, eta, n_pts, n_atoms, omega_val, has_omega, thresh, ga_out_f32, ha2_out);
            false
        }
    }
}

impl Drop for GpuCosxHessTerm3cCtx {
    fn drop(&mut self) {
        #[cfg(not(no_cuda))]
        unsafe {
            if self.id != 0 {
                calchem_cuda_cosx_hess_term3c_free(self.id);
            }
        }
    }
}

/// Transposes a 3D GPU-resident `f64` tensor `(d0, d1, d2)` -> `(d1, d0, d2)`.
pub fn adc2_transpose_01_dev(
    src: &linalg::GpuBuf,
    dst: &linalg::GpuBuf,
    d0: usize,
    d1: usize,
    d2: usize,
) -> bool {
    if !is_cuda_available() || d0 == 0 || d1 == 0 || d2 == 0 {
        return false;
    }
    let Some(total) = d0.checked_mul(d1).and_then(|v| v.checked_mul(d2)) else {
        return false;
    };
    if src.len() < total || dst.len() < total {
        return false;
    }
    #[cfg(not(no_cuda))]
    unsafe {
        calchem_cuda_adc2_transpose_01(
            src.as_dev_ptr(),
            dst.as_dev_ptr(),
            d0 as i32,
            d1 as i32,
            d2 as i32,
        ) == 0
    }
    #[cfg(no_cuda)]
    {
        false
    }
}

/// GPU-resident `RI-ADC(2)` / `SOS-ADC(2)` doubles denominator scaling kernel.
/// Returns `Some(tile_d2_norm_sq)` on success, or `None` if unavailable/failed.
#[allow(clippy::too_many_arguments)]
pub fn adc2_y_slice_dev(
    w_ij: &linalg::GpuBuf,
    w_ji: Option<&linalg::GpuBuf>,
    eps_occ: &linalg::GpuBuf,
    eps_vir: &linalg::GpuBuf,
    i0: usize,
    j0: usize,
    len_i: usize,
    len_j: usize,
    n_vir: usize,
    is_diag_tile: bool,
    omega: f64,
    c_os: f64,
    c_ss: f64,
    os_sign: f64,
    y_out: &linalg::GpuBuf,
) -> Option<f64> {
    if !is_cuda_available() || len_i == 0 || len_j == 0 || n_vir == 0 {
        return None;
    }
    let m_ij = len_i.checked_mul(len_j)?.checked_mul(n_vir)?.checked_mul(n_vir)?;
    if w_ij.len() < m_ij || y_out.len() < m_ij {
        return None;
    }
    let wji_ptr = if is_diag_tile {
        w_ij.as_dev_ptr()
    } else {
        let wji = w_ji?;
        if wji.len() < m_ij {
            return None;
        }
        wji.as_dev_ptr()
    };
    if eps_occ.len() < i0.saturating_add(len_i).max(j0.saturating_add(len_j))
        || eps_vir.len() < n_vir
    {
        return None;
    }
    #[cfg(not(no_cuda))]
    unsafe {
        let mut d2_out = 0.0f64;
        let rc = calchem_cuda_adc2_y_slice(
            w_ij.as_dev_ptr(),
            wji_ptr,
            eps_occ.as_dev_ptr(),
            eps_vir.as_dev_ptr(),
            i0 as i32,
            j0 as i32,
            len_i as i32,
            len_j as i32,
            n_vir as i32,
            if is_diag_tile { 1 } else { 0 },
            omega,
            c_os,
            c_ss,
            os_sign,
            y_out.as_dev_ptr(),
            &mut d2_out,
        );
        if rc == 0 { Some(d2_out) } else { None }
    }
    #[cfg(no_cuda)]
    {
        let _ = (wji_ptr, omega, c_os, c_ss, os_sign);
        None
    }
}

/// Transposes a 3D GPU-resident `f32` tensor `(d0, d1, d2)` -> `(d1, d0, d2)`.
pub fn adc2_transpose_01_f32_dev(
    src: &linalg::GpuBufF32,
    dst: &linalg::GpuBufF32,
    d0: usize,
    d1: usize,
    d2: usize,
) -> bool {
    if !is_cuda_available() || d0 == 0 || d1 == 0 || d2 == 0 {
        return false;
    }
    let Some(total) = d0.checked_mul(d1).and_then(|v| v.checked_mul(d2)) else {
        return false;
    };
    if src.len() < total || dst.len() < total {
        return false;
    }
    #[cfg(not(no_cuda))]
    unsafe {
        calchem_cuda_adc2_transpose_01_f32(
            src.as_dev_ptr(),
            dst.as_dev_ptr(),
            d0 as i32,
            d1 as i32,
            d2 as i32,
        ) == 0
    }
    #[cfg(no_cuda)]
    {
        false
    }
}

/// GPU-resident FP32-storage `RI-ADC(2)` / `SOS-ADC(2)` doubles denominator scaling kernel.
/// Keeps orbital energies in `f64` for exact denominator precision and returns `Some(tile_d2_norm_sq)`.
#[allow(clippy::too_many_arguments)]
pub fn adc2_y_slice_f32_dev(
    w_ij: &linalg::GpuBufF32,
    w_ji: Option<&linalg::GpuBufF32>,
    eps_occ: &linalg::GpuBuf,
    eps_vir: &linalg::GpuBuf,
    i0: usize,
    j0: usize,
    len_i: usize,
    len_j: usize,
    n_vir: usize,
    is_diag_tile: bool,
    omega: f64,
    c_os: f64,
    c_ss: f64,
    os_sign: f64,
    y_out: &linalg::GpuBufF32,
) -> Option<f64> {
    if !is_cuda_available() || len_i == 0 || len_j == 0 || n_vir == 0 {
        return None;
    }
    let m_ij = len_i.checked_mul(len_j)?.checked_mul(n_vir)?.checked_mul(n_vir)?;
    if w_ij.len() < m_ij || y_out.len() < m_ij {
        return None;
    }
    let wji_ptr = if is_diag_tile {
        w_ij.as_dev_ptr()
    } else {
        let wji = w_ji?;
        if wji.len() < m_ij {
            return None;
        }
        wji.as_dev_ptr()
    };
    if eps_occ.len() < i0.saturating_add(len_i).max(j0.saturating_add(len_j))
        || eps_vir.len() < n_vir
    {
        return None;
    }
    #[cfg(not(no_cuda))]
    unsafe {
        let mut d2_out = 0.0f64;
        let rc = calchem_cuda_adc2_y_slice_f32(
            w_ij.as_dev_ptr(),
            wji_ptr,
            eps_occ.as_dev_ptr(),
            eps_vir.as_dev_ptr(),
            i0 as i32,
            j0 as i32,
            len_i as i32,
            len_j as i32,
            n_vir as i32,
            if is_diag_tile { 1 } else { 0 },
            omega,
            c_os,
            c_ss,
            os_sign,
            y_out.as_dev_ptr(),
            &mut d2_out,
        );
        if rc == 0 { Some(d2_out) } else { None }
    }
    #[cfg(no_cuda)]
    {
        let _ = (wji_ptr, omega, c_os, c_ss, os_sign);
        None
    }
}

/// Computes the exact antisymmetric GIAO XC phase derivative matrix triple on GPU
/// for LDA/GGA/Hybrid/RSH functionals (`func_id` in `0..=8`).
/// Returns `true` on success, `false` if unavailable, overflowing `MAX_ACT=512`, or over VRAM budget.
#[allow(clippy::too_many_arguments)]
pub fn compute_giao_vxc_rks_gpu(
    shells: &[AoShellGpu],
    prims: &[AoPrimGpu],
    comps: &[AoCompGpu],
    ao_centers: &[f64],
    pt_coords: &[f64],
    pt_weights: &[f64],
    p_tot: &[f64],
    n_ao: usize,
    func_id: i32,
    vxc_out: &mut [f64],
) -> bool {
    let n_pts = pt_weights.len();
    let Some(nn) = n_ao.checked_mul(n_ao) else {
        return false;
    };
    let Some(nn3) = nn.checked_mul(3) else {
        return false;
    };
    if !is_cuda_available()
        || shells.is_empty()
        || prims.is_empty()
        || comps.is_empty()
        || n_pts == 0
        || n_ao == 0
        || !(0..=8).contains(&func_id)
        || ao_centers.len() != n_ao * 3
        || pt_coords.len() != n_pts * 3
        || p_tot.len() != nn
        || vxc_out.len() != nn3
    {
        return false;
    }
    #[cfg(not(no_cuda))]
    unsafe {
        calchem_cuda_giao_vxc_rks(
            shells.as_ptr(),
            shells.len() as i32,
            prims.as_ptr(),
            prims.len() as i32,
            comps.as_ptr(),
            comps.len() as i32,
            ao_centers.as_ptr(),
            pt_coords.as_ptr(),
            pt_weights.as_ptr(),
            n_pts as i32,
            p_tot.as_ptr(),
            n_ao as i32,
            func_id,
            vxc_out.as_mut_ptr(),
            resolve_gpu_memory_limit(),
        ) == 0
    }
    #[cfg(no_cuda)]
    {
        false
    }
}
