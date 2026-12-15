#include <cuda_runtime.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <stdint.h>
#include <string.h>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <mutex>
#include <unordered_map>
#include <vector>

struct AuxShellGpu {
    double center[3];
    double bound;
    int lp;
    int ao_offset;
    int prim_start;
    int n_prims;
};

struct AuxPrimGpu {
    double gamma_p;
    double cp_norm[10];
};

struct ShellPair3CGpu {
    double q_ij;
    int li;
    int lj;
    int same_shell;
    int col_offset;
    int prim_start;
    int n_prims;
};

struct PrimPair3CGpu {
    double q;
    double p_center[3];
    double qc[3];
    double qd[3];
    double two_pi25_kab_over_q;
    double ci_norm[6];
    double cj_norm[6];
};

struct AoShellGpu {
    double center[3];
    double r2_cutoff;
    int ao_offset;
    int n_funcs;
    int prim_start;
    int n_prims;
    int comp_start;
    int atom_index;
};

struct AoPrimGpu {
    double exponent;
    double weighted_norm;
};

struct AoCompGpu {
    double scale;
    int lx;
    int ly;
    int lz;
    int _pad;
};

struct GridPtGpu {
    double x;
    double y;
    double z;
    int batch_id;
    int host_atom;
};

struct Grad3cAuxShellGpu {
    double center[3];
    double bound;
    double comp_scales[10];
    int lp;
    int ao_offset;
    int prim_start;
    int n_prims;
    int atom_index;
    int _pad;
};

struct Grad3cAuxPrimGpu {
    double gamma_p;
    double cp_lead;
};

struct Grad3cShellPairGpu {
    double q_ij;
    double ab_vec[3];
    double comp_scales_i[6];
    double comp_scales_j[6];
    int li;
    int lj;
    int same_shell;
    int atom_i;
    int atom_j;
    int ao_off_i;
    int ao_off_j;
    int prim_start;
    int n_prims;
    int _pad;
};

struct Grad3cPrimPairGpu {
    double q;
    double alpha;
    double beta;
    double two_pi25_kab_w_over_q;
    double p_center[3];
    double qc[3];
};

struct Grad4cShellGpu {
    double center[3];
    double comp_scales[10];
    int l;
    int ao_offset;
    int n_funcs;
    int atom_index;
};

struct Grad4cShellPairGpu {
    int shell_i;
    int shell_j;
    double bound;
    int prim_pair_start;
    int n_prim_pairs;
};

struct Grad4cPrimPairGpu {
    double gamma;
    double kab_w;
    double alpha;
    double beta;
    double p[3];
    double pa[3];
};

struct DirectShellGpu {
    double center[3];
    double comp_scales[10];
    int l;
    int ao_offset;
    int n_funcs;
    int _pad;
};

struct DirectShellPairGpu {
    int shell_i;
    int shell_j;
    double bound;
    int prim_pair_start;
    int n_prim_pairs;
    int cached_kets;
    int cache_valid_offset;
    uint64_t cache_data_offset;
};

struct DirectPrimPairGpu {
    double gamma;
    double kab_w;
    double p[3];
    double pa[3];
};

struct DirectStatsGpu {
    uint64_t computed_quartets;
    uint64_t skipped_quartets;
    uint64_t cache_hits;
    uint64_t cache_misses;
    uint64_t fp64_quartets;
    uint64_t fp32_quartets;
};

struct VxcBatchAccumMeta {
    int pt_start;
    int pt_count;
    int c_start;
    int c_end;
    int m_ao;
    int ao_offset;
    uint64_t mat_offset;
};

struct VxcTileItem {
    int cb;
    int i0;
    int j0;
};

struct CosxShellPairGpu {
    double pair_bound;
    double p_center[3];
    double p_radius;
    double q_multipole[7];
    int ao_off_a;
    int ao_off_b;
    int na;
    int nb;
    int l_sum;
    int prim_start;
    int n_prims;
    int n_herm;
};

struct CosxPrimPairGpu {
    double gamma;
    double p[3];
    double prefac;
    uint64_t h_offset;
};

struct Comp6 {
    signed char x, y, z, L;
    signed char axis, n_k, idx1, idx2;
    signed char sub[3];
    signed char add[3];
};

__device__ __forceinline__ void pow_d0_d1_dev(double x, int l, double& p, double& dp) {
    if (l == 0) {
        p = 1.0; dp = 0.0;
    } else if (l == 1) {
        p = x; dp = 1.0;
    } else if (l == 2) {
        p = x * x; dp = 2.0 * x;
    } else if (l == 3) {
        double x2 = x * x;
        p = x2 * x; dp = 3.0 * x2;
    } else {
        double xm1 = pow(x, (double)(l - 1));
        p = xm1 * x; dp = (double)l * xm1;
    }
}

__device__ __forceinline__ void pow_d0_d1_d2_dev(double x, int l, double& p, double& dp, double& d2p) {
    if (l == 0) {
        p = 1.0; dp = 0.0; d2p = 0.0;
    } else if (l == 1) {
        p = x; dp = 1.0; d2p = 0.0;
    } else if (l == 2) {
        p = x * x; dp = 2.0 * x; d2p = 2.0;
    } else if (l == 3) {
        double x2 = x * x;
        p = x2 * x; dp = 3.0 * x2; d2p = 6.0 * x;
    } else {
        double xm2 = pow(x, (double)(l - 2));
        double xm1 = xm2 * x;
        p = xm1 * x;
        dp = (double)l * xm1;
        d2p = (double)(l * (l - 1)) * xm2;
    }
}

extern "C" __global__ void zero_doubles_kernel(double* __restrict__ buf, size_t len) {
    size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx < len) buf[idx] = 0.0;
}

__device__ __forceinline__ int cosx_tuv_idx_dev(int t, int u, int v) {
    int s = u + v;
    int d = t + s;
    return (d * (d + 1) * (d + 2)) / 6 + (s * (s + 1)) / 2 + v;
}

__device__ __forceinline__ void cosx_boys_batch_dev(
    int max_m,
    double gamma,
    double pc2,
    double omega,
    int has_omega,
    const double* __restrict__ boys_table_f64,
    double* out
) {
    double t;
    double theta = 1.0;
    if (has_omega) {
        theta = omega / hypot(omega, sqrt(gamma));
        t = gamma * theta * theta * pc2;
    } else {
        t = gamma * pc2;
    }
    if (boys_table_f64 != nullptr && max_m <= 16 && t >= 1e-14 && t <= 50.0) {
        int i = (int)llrint(8.0 * t);
        double h = (double)i * 0.125 - t;
        const double* row = boys_table_f64 + i * 26;
        double weights[10];
        weights[0] = 1.0;
        for (int k = 1; k < 10; ++k) {
            weights[k] = weights[k - 1] * h / (double)k;
        }
        for (int m = 0; m <= max_m; ++m) {
            double v = 0.0;
            for (int k = 9; k >= 0; --k) {
                v += weights[k] * __ldg(&row[m + k]);
            }
            out[m] = v;
        }
    } else {
        if (t < 1e-10) {
            for (int m = 0; m <= max_m; ++m) {
                double dm = (double)(2 * m);
                out[m] = 1.0 / (dm + 1.0) - t / (dm + 3.0) + 0.5 * t * t / (dm + 5.0);
            }
        } else if (t >= 35.0) {
            const double inv_2t = 0.5 / t;
            out[0] = 0.5 * sqrt(3.14159265358979323846 / t);
            for (int m = 1; m <= max_m; ++m) {
                out[m] = (double)(2 * m - 1) * out[m - 1] * inv_2t;
            }
        } else if (t >= 4.0) {
            const double inv_2t = 0.5 / t;
            const double exp_mt = exp(-t);
            out[0] = 0.5 * sqrt(3.14159265358979323846 / t) * erf(sqrt(t));
            for (int m = 1; m <= max_m; ++m) {
                out[m] = ((double)(2 * m - 1) * out[m - 1] - exp_mt) * inv_2t;
            }
        } else {
            const double exp_mt = exp(-t);
            const double two_t = 2.0 * t;
            const int m_top = max_m + 34;
            double fm = 0.0;
            for (int m = m_top; m > max_m; --m) {
                fm = (two_t * fm + exp_mt) / (double)(2 * m - 1);
            }
            out[max_m] = fm;
            for (int m = max_m; m >= 1; --m) {
                fm = (two_t * fm + exp_mt) / (double)(2 * m - 1);
                out[m - 1] = fm;
            }
        }
    }
    if (has_omega) {
        double curr = theta;
        double theta2 = theta * theta;
        for (int m = 0; m <= max_m; ++m) {
            out[m] *= curr;
            curr *= theta2;
        }
    }
}

__device__ __forceinline__ void cosx_boys_batch_f32_dev(
    int max_m,
    float gamma,
    float pc2,
    float omega,
    int has_omega,
    const float* __restrict__ boys_table_f32,
    float* out
) {
    float t;
    float theta = 1.0f;
    if (has_omega) {
        theta = omega / hypotf(omega, sqrtf(gamma));
        t = gamma * theta * theta * pc2;
    } else {
        t = gamma * pc2;
    }
    if (t < 1e-6f) {
        for (int m = 0; m <= max_m; ++m) {
            float dm = (float)(2 * m);
            out[m] = 1.0f / (dm + 1.0f) - t / (dm + 3.0f);
        }
    } else if (boys_table_f32 != nullptr && max_m <= 16 && t <= 50.0f) {
        int i = __float2int_rn(8.0f * t);
        if (i < 0) i = 0;
        if (i > 400) i = 400;
        float h = (float)i * 0.125f - t;
        const float* row = boys_table_f32 + i * 26;
        const float h2 = h * h * 0.5f;
        const float h3 = h2 * h * (1.0f / 3.0f);
        const float h4 = h3 * h * 0.25f;
        for (int m = 0; m <= max_m; ++m) {
            float v = __ldg(&row[m + 4]) * h4;
            v = fmaf(__ldg(&row[m + 3]), h3, v);
            v = fmaf(__ldg(&row[m + 2]), h2, v);
            v = fmaf(__ldg(&row[m + 1]), h, v);
            out[m] = v + __ldg(&row[m]);
        }
    } else {
        const float inv_2t = 0.5f / t;
        out[0] = 0.5f * sqrtf(3.14159265358979323846f / t);
        for (int m = 1; m <= max_m; ++m) {
            out[m] = (float)(2 * m - 1) * out[m - 1] * inv_2t;
        }
    }
    if (has_omega) {
        float curr = theta;
        float theta2 = theta * theta;
        for (int m = 0; m <= max_m; ++m) {
            out[m] *= curr;
            curr *= theta2;
        }
    }
}

__device__ __forceinline__ void df_fma(
    float ah, float al, float bh, float bl, float &sh, float &sl
) {
    const float ph = __fmul_rn(ah, bh);
    const float pe = __fmaf_rn(ah, bh, -ph);
    const float pl = __fmaf_rn(ah, bl, __fmaf_rn(al, bh, pe));
    const float t1 = __fadd_rn(sh, ph);
    const float e  = __fsub_rn(t1, sh);
    const float t2 = __fadd_rn(__fadd_rn(__fsub_rn(ph, e), __fsub_rn(sh, __fsub_rn(t1, e))), __fadd_rn(sl, pl));
    sh = __fadd_rn(t1, t2);
    sl = __fsub_rn(t2, __fsub_rn(sh, t1));
}

__device__ __forceinline__ void cosx_eval_md_r0_dev(
    int l_sum,
    double gamma,
    double prefac,
    double pcx,
    double pcy,
    double pcz,
    const double* __restrict__ boys,
    double* r
) {
    const double scale = -2.0 * gamma;
    double pwr = prefac;
    double r_base[7];
    for (int m = 0; m <= l_sum; ++m) {
        r_base[m] = pwr * boys[m];
        pwr *= scale;
    }
    r[0] = r_base[l_sum];
    for (int step = 1; step <= l_sum; ++step) {
        int m = l_sum - step;
        for (int d = step; d >= 1; --d) {
            int d_off = (d * (d + 1) * (d + 2)) / 6;
            for (int s = 0; s <= d; ++s) {
                int t = d - s;
                int s_off = d_off + (s * (s + 1)) / 2;
                for (int v = 0; v <= s; ++v) {
                    int u = s - v;
                    double val;
                    if (t > 0) {
                        val = pcx * r[cosx_tuv_idx_dev(t - 1, u, v)];
                        if (t > 1) val += (double)(t - 1) * r[cosx_tuv_idx_dev(t - 2, u, v)];
                    } else if (u > 0) {
                        val = pcy * r[cosx_tuv_idx_dev(0, u - 1, v)];
                        if (u > 1) val += (double)(u - 1) * r[cosx_tuv_idx_dev(0, u - 2, v)];
                    } else {
                        val = pcz * r[cosx_tuv_idx_dev(0, 0, v - 1)];
                        if (v > 1) val += (double)(v - 1) * r[cosx_tuv_idx_dev(0, 0, v - 2)];
                    }
                    r[s_off + v] = val;
                }
            }
        }
        r[0] = r_base[m];
    }
}

__device__ __forceinline__ void cosx_eval_md_r0_f32_dev(
    int l_sum,
    float gamma,
    float prefac,
    float pcx,
    float pcy,
    float pcz,
    const float* __restrict__ boys,
    float* r
) {
    const float scale = -2.0f * gamma;
    float pwr = prefac;
    float r_base[7];
    for (int m = 0; m <= l_sum; ++m) {
        r_base[m] = pwr * boys[m];
        pwr *= scale;
    }
    r[0] = r_base[l_sum];
    for (int step = 1; step <= l_sum; ++step) {
        int m = l_sum - step;
        for (int d = step; d >= 1; --d) {
            int d_off = (d * (d + 1) * (d + 2)) / 6;
            for (int s = 0; s <= d; ++s) {
                int t = d - s;
                int s_off = d_off + (s * (s + 1)) / 2;
                for (int v = 0; v <= s; ++v) {
                    int u = s - v;
                    float val;
                    if (t > 0) {
                        val = pcx * r[cosx_tuv_idx_dev(t - 1, u, v)];
                        if (t > 1) val += (float)(t - 1) * r[cosx_tuv_idx_dev(t - 2, u, v)];
                    } else if (u > 0) {
                        val = pcy * r[cosx_tuv_idx_dev(0, u - 1, v)];
                        if (u > 1) val += (float)(u - 1) * r[cosx_tuv_idx_dev(0, u - 2, v)];
                    } else {
                        val = pcz * r[cosx_tuv_idx_dev(0, 0, v - 1)];
                        if (v > 1) val += (float)(v - 1) * r[cosx_tuv_idx_dev(0, 0, v - 2)];
                    }
                    r[s_off + v] = val;
                }
            }
        }
        r[0] = r_base[m];
    }
}

__device__ __forceinline__ double cosx_effective_bound_pt(
    const CosxShellPairGpu& sp,
    double px,
    double py,
    double pz,
    float extra_rad = 0.0f
) {
    const float dx = (float)sp.p_center[0] - (float)px;
    const float dy = (float)sp.p_center[1] - (float)py;
    const float dz = (float)sp.p_center[2] - (float)pz;
    const float d2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
    const float reach = (float)sp.p_radius + extra_rad;
    if (d2 <= reach * reach || sp.l_sum > 6) {
        return sp.pair_bound;
    }
    const float d_box = sqrtf(d2) - reach;
    if (d_box <= 1e-4f) {
        return sp.pair_bound;
    }
    const float inv_d = __fdividef(1.0f, d_box);
    float pwr = inv_d;
    float mult_bound = 0.0f;
    for (int k = 0; k <= sp.l_sum; ++k) {
        mult_bound = fmaf((float)sp.q_multipole[k], pwr, mult_bound);
        pwr *= inv_d;
    }
    return fmin((double)(mult_bound * 1.01f), sp.pair_bound);
}

__device__ __forceinline__ void cosx_boys_rsh_f32_dev(
    int l_sum,
    float gamma,
    float pc2,
    float omega,
    int has_omega,
    float rsh_alpha,
    float rsh_beta,
    const float* __restrict__ boys_table_f32,
    float* boys_out
) {
    if (!has_omega) {
        cosx_boys_batch_f32_dev(l_sum, gamma, pc2, 0.0f, 0, boys_table_f32, boys_out);
        if (rsh_alpha != 1.0f) {
            for (int m = 0; m <= l_sum; ++m) boys_out[m] *= rsh_alpha;
        }
    } else if (rsh_alpha == 0.0f) {
        cosx_boys_batch_f32_dev(l_sum, gamma, pc2, omega, 1, boys_table_f32, boys_out);
        if (rsh_beta != 1.0f) {
            for (int m = 0; m <= l_sum; ++m) boys_out[m] *= rsh_beta;
        }
    } else {
        float b_lr[9];
        cosx_boys_batch_f32_dev(l_sum, gamma, pc2, 0.0f, 0, boys_table_f32, boys_out);
        cosx_boys_batch_f32_dev(l_sum, gamma, pc2, omega, 1, boys_table_f32, b_lr);
        for (int m = 0; m <= l_sum; ++m) {
            boys_out[m] = fmaf(rsh_beta, b_lr[m], rsh_alpha * boys_out[m]);
        }
    }
}

__device__ __forceinline__ void cosx_boys_rsh_dev(
    int l_sum,
    double gamma,
    double pc2,
    double omega,
    int has_omega,
    double rsh_alpha,
    double rsh_beta,
    const double* __restrict__ boys_table_f64,
    double* boys_out
) {
    if (!has_omega) {
        cosx_boys_batch_dev(l_sum, gamma, pc2, 0.0, 0, boys_table_f64, boys_out);
        if (rsh_alpha != 1.0) {
            for (int m = 0; m <= l_sum; ++m) boys_out[m] *= rsh_alpha;
        }
    } else if (rsh_alpha == 0.0) {
        cosx_boys_batch_dev(l_sum, gamma, pc2, omega, 1, boys_table_f64, boys_out);
        if (rsh_beta != 1.0) {
            for (int m = 0; m <= l_sum; ++m) boys_out[m] *= rsh_beta;
        }
    } else {
        double b_lr[9];
        cosx_boys_batch_dev(l_sum, gamma, pc2, 0.0, 0, boys_table_f64, boys_out);
        cosx_boys_batch_dev(l_sum, gamma, pc2, omega, 1, boys_table_f64, b_lr);
        for (int m = 0; m <= l_sum; ++m) {
            boys_out[m] = rsh_alpha * boys_out[m] + rsh_beta * b_lr[m];
        }
    }
}

template <int MAX_L, int MAX_NF, int MAX_HERM, bool USE_SMEM, int SMEM_LEN, int N_SPIN>
__device__ __forceinline__ void cosx_contract_impl(
    const CosxShellPairGpu* __restrict__ pairs,
    const CosxPrimPairGpu* __restrict__ prims,
    const double* __restrict__ h_coeff,
    const float* __restrict__ h_coeff_f32,
    const double* __restrict__ pts_coords,
    const double* __restrict__ f_in,
    const double* __restrict__ ao_max,
    double* __restrict__ g_out,
    const double* __restrict__ boys_table_f64,
    const float* __restrict__ boys_table_f32,
    int pair_offset,
    int bucket_count,
    int n_pts,
    int n_ao,
    double omega,
    int has_omega,
    double rsh_alpha,
    double rsh_beta,
    double thresh,
    const float4* __restrict__ tile_bounds,
    int pt_offset
) {
    const int local_pid = (int)blockIdx.x;
    if (local_pid >= bucket_count) return;
    const CosxShellPairGpu sp = pairs[pair_offset + local_pid];
    const int off_a = sp.ao_off_a;
    const int off_b = sp.ao_off_b;
    const int na = sp.na;
    const int nb = sp.nb;
    const int l_sum = sp.l_sum;
    const int prim_start = sp.prim_start;
    const int n_prims = sp.n_prims;
    const int n_herm = sp.n_herm;
    const bool off_diag = (off_a != off_b);

    double blk_fmax = 0.0;
    for (int ia = 0; ia < na; ++ia) {
        blk_fmax = fmax(blk_fmax, ao_max[off_a + ia]);
    }
    if (off_diag) {
        for (int ib = 0; ib < nb; ++ib) {
            blk_fmax = fmax(blk_fmax, ao_max[off_b + ib]);
        }
    }
    const double rsh_scale = fabs(rsh_alpha) + (has_omega ? fabs(rsh_beta) : 0.0);
    if (rsh_scale * sp.pair_bound * blk_fmax < thresh) return;

    __shared__ double sh_hc[USE_SMEM ? SMEM_LEN : 1];
    __shared__ float sh_hc_f32[USE_SMEM ? SMEM_LEN : 1];

    const size_t spin_stride = (size_t)n_ao * (size_t)n_pts;
    const double f32_cut = (thresh >= 1e-10) ? 1e2 : ((thresh >= 5e-12) ? 1e-2 : 5e-6);
    const int n_tiles = (n_pts + (int)blockDim.x - 1) / (int)blockDim.x;

    for (int t_step = 0; t_step < n_tiles; ++t_step) {
        const int tile_idx = (t_step + local_pid) % n_tiles;
        const int g_base = tile_idx * (int)blockDim.x;

        const int g = g_base + (int)threadIdx.x;

        double fa[MAX_NF];
        double fb[MAX_NF];
        double ga[MAX_NF];
        double gb[MAX_NF];
        double fa1[N_SPIN == 2 ? MAX_NF : 1];
        double fb1[N_SPIN == 2 ? MAX_NF : 1];
        double ga1[N_SPIN == 2 ? MAX_NF : 1];
        double gb1[N_SPIN == 2 ? MAX_NF : 1];
        double px = 0.0, py = 0.0, pz = 0.0;
        bool active_g = false;
        bool need_f64_pt = false;
        if (g < n_pts) {
            px = pts_coords[(size_t)g * 3];
            py = pts_coords[(size_t)g * 3 + 1];
            pz = pts_coords[(size_t)g * 3 + 2];
            const double eff_b = rsh_scale * cosx_effective_bound_pt(sp, px, py, pz);
            if (eff_b * blk_fmax >= thresh) {
                double f_max = 0.0;
                for (int ia = 0; ia < na; ++ia) {
                    const size_t base_row = (size_t)(off_a + ia) * (size_t)n_pts + (size_t)g;
                    const double v0 = f_in[base_row];
                    fa[ia] = v0;
                    f_max = fmax(f_max, fabs(v0));
                    if constexpr (N_SPIN == 2) {
                        const double v1 = f_in[spin_stride + base_row];
                        fa1[ia] = v1;
                        f_max = fmax(f_max, fabs(v1));
                    }
                }
                if (off_diag) {
                    for (int ib = 0; ib < nb; ++ib) {
                        const size_t base_row = (size_t)(off_b + ib) * (size_t)n_pts + (size_t)g;
                        const double v0 = f_in[base_row];
                        fb[ib] = v0;
                        f_max = fmax(f_max, fabs(v0));
                        if constexpr (N_SPIN == 2) {
                            const double v1 = f_in[spin_stride + base_row];
                            fb1[ib] = v1;
                            f_max = fmax(f_max, fabs(v1));
                        }
                    }
                }
                const double contrib_est = eff_b * f_max;
                active_g = (contrib_est >= thresh);
                need_f64_pt = active_g && (MAX_L > 4 || contrib_est >= f32_cut);
            }
        }
        if (__syncthreads_or(active_g) == 0) continue;
        const bool tile_need_f64 = (MAX_L > 4) || (__syncthreads_or(need_f64_pt) != 0);
        const bool warp_need_f64 = (MAX_L > 4) || (__any_sync(0xffffffffu, need_f64_pt) != 0);

        for (int i = 0; i < na; ++i) {
            ga[i] = 0.0;
            if constexpr (N_SPIN == 2) ga1[i] = 0.0;
        }
        for (int i = 0; i < nb; ++i) {
            gb[i] = 0.0;
            if constexpr (N_SPIN == 2) gb1[i] = 0.0;
        }

        if (l_sum == 0) {
            if (active_g) {
                const bool use_f32_warp = (MAX_L <= 4) && !warp_need_f64;
                for (int pp = 0; pp < n_prims; ++pp) {
                    const CosxPrimPairGpu& pr = prims[prim_start + pp];
                    if (use_f32_warp && pr.gamma < 500.0) {
                        const float pcx = (float)(pr.p[0] - px);
                        const float pcy = (float)(pr.p[1] - py);
                        const float pcz = (float)(pr.p[2] - pz);
                        const float pc2 = pcx * pcx + pcy * pcy + pcz * pcz;
                        float b0[1];
                        cosx_boys_rsh_f32_dev(0, (float)pr.gamma, pc2, (float)omega, has_omega, (float)rsh_alpha, (float)rsh_beta, boys_table_f32, b0);
                        const double val = (double)((float)pr.prefac * b0[0] * __ldg(&h_coeff_f32[pr.h_offset]));
                        ga[0] += val * (off_diag ? fb[0] : fa[0]);
                        if (off_diag) gb[0] += val * fa[0];
                        if constexpr (N_SPIN == 2) {
                            ga1[0] += val * (off_diag ? fb1[0] : fa1[0]);
                            if (off_diag) gb1[0] += val * fa1[0];
                        }
                    } else {
                        const double pcx = pr.p[0] - px;
                        const double pcy = pr.p[1] - py;
                        const double pcz = pr.p[2] - pz;
                        const double pc2 = pcx * pcx + pcy * pcy + pcz * pcz;
                        double b0[1];
                        cosx_boys_rsh_dev(0, pr.gamma, pc2, omega, has_omega, rsh_alpha, rsh_beta, boys_table_f64, b0);
                        const double val = pr.prefac * b0[0] * __ldg(&h_coeff[pr.h_offset]);
                        ga[0] += val * (off_diag ? fb[0] : fa[0]);
                        if (off_diag) gb[0] += val * fa[0];
                        if constexpr (N_SPIN == 2) {
                            ga1[0] += val * (off_diag ? fb1[0] : fa1[0]);
                            if (off_diag) gb1[0] += val * fa1[0];
                        }
                    }
                }
            }
        } else {
            for (int pp = 0; pp < n_prims; ++pp) {
                const CosxPrimPairGpu& pr = prims[prim_start + pp];
                const double* hc_src = h_coeff + pr.h_offset;
                const float* hc_src_f32 = h_coeff_f32 + pr.h_offset;
                const double* hc_ptr = hc_src;
                const float* hc_ptr_f32 = hc_src_f32;
                const bool need_f64_prim = tile_need_f64 || (pr.gamma >= 500.0);
                if constexpr (USE_SMEM) {
                    const int hc_len = na * nb * n_herm;
                    for (int idx = (int)threadIdx.x; idx < hc_len; idx += (int)blockDim.x) {
                        sh_hc_f32[idx] = hc_src_f32[idx];
                        if (need_f64_prim) {
                            sh_hc[idx] = hc_src[idx];
                        }
                    }
                    __syncthreads();
                    hc_ptr = sh_hc;
                    hc_ptr_f32 = sh_hc_f32;
                } else {
                    (void)sh_hc;
                    (void)sh_hc_f32;
                    (void)need_f64_prim;
                }
                if (active_g) {
                    if (MAX_L <= 4 && !warp_need_f64 && pr.gamma < 500.0) {
                        const float pcx = (float)(pr.p[0] - px);
                        const float pcy = (float)(pr.p[1] - py);
                        const float pcz = (float)(pr.p[2] - pz);
                        const float pc2 = pcx * pcx + pcy * pcy + pcz * pcz;
                        float boys[MAX_L + 1];
                        cosx_boys_rsh_f32_dev(l_sum, (float)pr.gamma, pc2, (float)omega, has_omega, (float)rsh_alpha, (float)rsh_beta, boys_table_f32, boys);
                        float r_md[MAX_HERM];
                        cosx_eval_md_r0_f32_dev(l_sum, (float)pr.gamma, (float)pr.prefac, pcx, pcy, pcz, boys, r_md);
                        float fa_f[MAX_NF], fb_f[MAX_NF], gb_f[MAX_NF];
                        float fa1_f[N_SPIN == 2 ? MAX_NF : 1], fb1_f[N_SPIN == 2 ? MAX_NF : 1], gb1_f[N_SPIN == 2 ? MAX_NF : 1];
                        for (int ia = 0; ia < na; ++ia) {
                            fa_f[ia] = (float)fa[ia];
                            if constexpr (N_SPIN == 2) fa1_f[ia] = (float)fa1[ia];
                        }
                        if (off_diag) {
                            for (int ib = 0; ib < nb; ++ib) {
                                fb_f[ib] = (float)fb[ib];
                                gb_f[ib] = 0.0f;
                                if constexpr (N_SPIN == 2) {
                                    fb1_f[ib] = (float)fb1[ib];
                                    gb1_f[ib] = 0.0f;
                                }
                            }
                        }
                        for (int ia = 0; ia < na; ++ia) {
                            float acc_a0 = 0.0f;
                            const float fai0 = fa_f[ia];
                            float acc_a1 = 0.0f;
                            const float fai1 = (N_SPIN == 2) ? fa1_f[ia] : 0.0f;
                            for (int ib = 0; ib < nb; ++ib) {
                                const float* hc = hc_ptr_f32 + (size_t)(ia * nb + ib) * (size_t)n_herm;
                                float vf = 0.0f;
                                for (int u = 0; u < n_herm; ++u) {
                                    vf = fmaf(hc[u], r_md[u], vf);
                                }
                                acc_a0 = fmaf(vf, off_diag ? fb_f[ib] : fa_f[ib], acc_a0);
                                if (off_diag) gb_f[ib] = fmaf(vf, fai0, gb_f[ib]);
                                if constexpr (N_SPIN == 2) {
                                    acc_a1 = fmaf(vf, off_diag ? fb1_f[ib] : fa1_f[ib], acc_a1);
                                    if (off_diag) gb1_f[ib] = fmaf(vf, fai1, gb1_f[ib]);
                                }
                            }
                            ga[ia] += (double)acc_a0;
                            if constexpr (N_SPIN == 2) ga1[ia] += (double)acc_a1;
                        }
                        if (off_diag) {
                            for (int ib = 0; ib < nb; ++ib) {
                                gb[ib] += (double)gb_f[ib];
                                if constexpr (N_SPIN == 2) gb1[ib] += (double)gb1_f[ib];
                            }
                        }
                    } else {
                        const double pcx = pr.p[0] - px;
                        const double pcy = pr.p[1] - py;
                        const double pcz = pr.p[2] - pz;
                        const double pc2 = pcx * pcx + pcy * pcy + pcz * pcz;
                        double boys[MAX_L + 1];
                        cosx_boys_rsh_dev(l_sum, pr.gamma, pc2, omega, has_omega, rsh_alpha, rsh_beta, boys_table_f64, boys);
                        double r_md[MAX_HERM];
                        cosx_eval_md_r0_dev(l_sum, pr.gamma, pr.prefac, pcx, pcy, pcz, boys, r_md);
                        for (int ia = 0; ia < na; ++ia) {
                            double acc_a0 = 0.0;
                            const double fai0 = fa[ia];
                            double acc_a1 = 0.0;
                            const double fai1 = (N_SPIN == 2) ? fa1[ia] : 0.0;
                            for (int ib = 0; ib < nb; ++ib) {
                                const double* hc = hc_ptr + (size_t)(ia * nb + ib) * (size_t)n_herm;
                                double v = 0.0;
                                for (int u = 0; u < n_herm; ++u) {
                                    v += hc[u] * r_md[u];
                                }
                                acc_a0 += v * (off_diag ? fb[ib] : fa[ib]);
                                if (off_diag) gb[ib] += v * fai0;
                                if constexpr (N_SPIN == 2) {
                                    acc_a1 += v * (off_diag ? fb1[ib] : fa1[ib]);
                                    if (off_diag) gb1[ib] += v * fai1;
                                }
                            }
                            ga[ia] += acc_a0;
                            if constexpr (N_SPIN == 2) ga1[ia] += acc_a1;
                        }
                    }
                }
                if constexpr (USE_SMEM) {
                    __syncthreads();
                }
            }
        }

        if (active_g) {
            for (int ia = 0; ia < na; ++ia) {
                const size_t base_row = (size_t)(off_a + ia) * (size_t)n_pts + (size_t)g;
                if (ga[ia] != 0.0) {
                    atomicAdd(&g_out[base_row], ga[ia]);
                }
                if constexpr (N_SPIN == 2) {
                    if (ga1[ia] != 0.0) {
                        atomicAdd(&g_out[spin_stride + base_row], ga1[ia]);
                    }
                }
            }
            if (off_diag) {
                for (int ib = 0; ib < nb; ++ib) {
                    const size_t base_row = (size_t)(off_b + ib) * (size_t)n_pts + (size_t)g;
                    if (gb[ib] != 0.0) {
                        atomicAdd(&g_out[base_row], gb[ib]);
                    }
                    if constexpr (N_SPIN == 2) {
                        if (gb1[ib] != 0.0) {
                            atomicAdd(&g_out[spin_stride + base_row], gb1[ib]);
                        }
                    }
                }
            }
        }
    }
}

extern "C" __global__ void cosx_contract_sp_kernel(
    const CosxShellPairGpu* __restrict__ pairs,
    const CosxPrimPairGpu* __restrict__ prims,
    const double* __restrict__ h_coeff,
    const float* __restrict__ h_coeff_f32,
    const double* __restrict__ pts_coords,
    const double* __restrict__ f_in,
    const double* __restrict__ ao_max,
    double* __restrict__ g_out,
    const double* __restrict__ boys_table_f64,
    const float* __restrict__ boys_table_f32,
    int pair_offset,
    int bucket_count,
    int n_pts,
    int n_ao,
    double omega,
    int has_omega,
    double rsh_alpha,
    double rsh_beta,
    double thresh,
    const float4* __restrict__ tile_bounds,
    int pt_offset
) {
    cosx_contract_impl<2, 3, 10, true, 128, 1>(
        pairs, prims, h_coeff, h_coeff_f32, pts_coords, f_in, ao_max, g_out,
        boys_table_f64, boys_table_f32, pair_offset, bucket_count, n_pts, n_ao,
        omega, has_omega, rsh_alpha, rsh_beta, thresh, tile_bounds, pt_offset
    );
}

extern "C" __global__ void cosx_contract_d_kernel(
    const CosxShellPairGpu* __restrict__ pairs,
    const CosxPrimPairGpu* __restrict__ prims,
    const double* __restrict__ h_coeff,
    const float* __restrict__ h_coeff_f32,
    const double* __restrict__ pts_coords,
    const double* __restrict__ f_in,
    const double* __restrict__ ao_max,
    double* __restrict__ g_out,
    const double* __restrict__ boys_table_f64,
    const float* __restrict__ boys_table_f32,
    int pair_offset,
    int bucket_count,
    int n_pts,
    int n_ao,
    double omega,
    int has_omega,
    double rsh_alpha,
    double rsh_beta,
    double thresh,
    const float4* __restrict__ tile_bounds,
    int pt_offset
) {
    cosx_contract_impl<4, 6, 35, true, 1280, 1>(
        pairs, prims, h_coeff, h_coeff_f32, pts_coords, f_in, ao_max, g_out,
        boys_table_f64, boys_table_f32, pair_offset, bucket_count, n_pts, n_ao,
        omega, has_omega, rsh_alpha, rsh_beta, thresh, tile_bounds, pt_offset
    );
}

extern "C" __global__ void cosx_contract_f_kernel(
    const CosxShellPairGpu* __restrict__ pairs,
    const CosxPrimPairGpu* __restrict__ prims,
    const double* __restrict__ h_coeff,
    const float* __restrict__ h_coeff_f32,
    const double* __restrict__ pts_coords,
    const double* __restrict__ f_in,
    const double* __restrict__ ao_max,
    double* __restrict__ g_out,
    const double* __restrict__ boys_table_f64,
    const float* __restrict__ boys_table_f32,
    int pair_offset,
    int bucket_count,
    int n_pts,
    int n_ao,
    double omega,
    int has_omega,
    double rsh_alpha,
    double rsh_beta,
    double thresh,
    const float4* __restrict__ tile_bounds,
    int pt_offset
) {
    cosx_contract_impl<6, 10, 84, false, 1, 1>(
        pairs, prims, h_coeff, h_coeff_f32, pts_coords, f_in, ao_max, g_out,
        boys_table_f64, boys_table_f32, pair_offset, bucket_count, n_pts, n_ao,
        omega, has_omega, rsh_alpha, rsh_beta, thresh, tile_bounds, pt_offset
    );
}

extern "C" __global__ void cosx_contract_sp_pair_kernel(
    const CosxShellPairGpu* __restrict__ pairs,
    const CosxPrimPairGpu* __restrict__ prims,
    const double* __restrict__ h_coeff,
    const float* __restrict__ h_coeff_f32,
    const double* __restrict__ pts_coords,
    const double* __restrict__ f_in,
    const double* __restrict__ ao_max,
    double* __restrict__ g_out,
    const double* __restrict__ boys_table_f64,
    const float* __restrict__ boys_table_f32,
    int pair_offset,
    int bucket_count,
    int n_pts,
    int n_ao,
    double omega,
    int has_omega,
    double rsh_alpha,
    double rsh_beta,
    double thresh,
    const float4* __restrict__ tile_bounds,
    int pt_offset
) {
    cosx_contract_impl<2, 3, 10, true, 128, 2>(
        pairs, prims, h_coeff, h_coeff_f32, pts_coords, f_in, ao_max, g_out,
        boys_table_f64, boys_table_f32, pair_offset, bucket_count, n_pts, n_ao,
        omega, has_omega, rsh_alpha, rsh_beta, thresh, tile_bounds, pt_offset
    );
}

extern "C" __global__ void cosx_contract_d_pair_kernel(
    const CosxShellPairGpu* __restrict__ pairs,
    const CosxPrimPairGpu* __restrict__ prims,
    const double* __restrict__ h_coeff,
    const float* __restrict__ h_coeff_f32,
    const double* __restrict__ pts_coords,
    const double* __restrict__ f_in,
    const double* __restrict__ ao_max,
    double* __restrict__ g_out,
    const double* __restrict__ boys_table_f64,
    const float* __restrict__ boys_table_f32,
    int pair_offset,
    int bucket_count,
    int n_pts,
    int n_ao,
    double omega,
    int has_omega,
    double rsh_alpha,
    double rsh_beta,
    double thresh,
    const float4* __restrict__ tile_bounds,
    int pt_offset
) {
    cosx_contract_impl<4, 6, 35, true, 1280, 2>(
        pairs, prims, h_coeff, h_coeff_f32, pts_coords, f_in, ao_max, g_out,
        boys_table_f64, boys_table_f32, pair_offset, bucket_count, n_pts, n_ao,
        omega, has_omega, rsh_alpha, rsh_beta, thresh, tile_bounds, pt_offset
    );
}

// Batched COSX 3c1e contraction for arbitrary n_vecs >= 1 (e.g., TD-DFT symmetric & antisymmetric response):
// evaluates each shell pair's 3c1e integral block A_ab(r_g) ONCE across all primitives, then contracts all n_vecs.
template <int MAX_L, int MAX_NF, int MAX_HERM, bool USE_SMEM, int SMEM_LEN>
__device__ __forceinline__ void cosx_contract_batch_impl(
    const CosxShellPairGpu* __restrict__ pairs,
    const CosxPrimPairGpu* __restrict__ prims,
    const double* __restrict__ h_coeff,
    const float* __restrict__ h_coeff_f32,
    const double* __restrict__ pts_coords,
    const double* __restrict__ f_in,
    const double* __restrict__ ao_max,
    double* __restrict__ g_out,
    const double* __restrict__ boys_table_f64,
    const float* __restrict__ boys_table_f32,
    int pair_offset,
    int bucket_count,
    int n_pts,
    int n_ao,
    int n_vecs,
    double omega,
    int has_omega,
    double rsh_alpha,
    double rsh_beta,
    double thresh
) {
    const int local_pid = (int)blockIdx.x;
    if (local_pid >= bucket_count || n_vecs <= 0) return;
    const CosxShellPairGpu sp = pairs[pair_offset + local_pid];
    const int off_a = sp.ao_off_a;
    const int off_b = sp.ao_off_b;
    const int na = sp.na;
    const int nb = sp.nb;
    const int l_sum = sp.l_sum;
    const int prim_start = sp.prim_start;
    const int n_prims = sp.n_prims;
    const int n_herm = sp.n_herm;
    const bool off_diag = (off_a != off_b);

    double blk_fmax = 0.0;
    for (int ia = 0; ia < na; ++ia) {
        blk_fmax = fmax(blk_fmax, ao_max[off_a + ia]);
    }
    if (off_diag) {
        for (int ib = 0; ib < nb; ++ib) {
            blk_fmax = fmax(blk_fmax, ao_max[off_b + ib]);
        }
    }
    const double rsh_scale = fabs(rsh_alpha) + (has_omega ? fabs(rsh_beta) : 0.0);
    if (rsh_scale * sp.pair_bound * blk_fmax < thresh) return;

    __shared__ double sh_hc[USE_SMEM ? SMEM_LEN : 1];
    __shared__ float sh_hc_f32[USE_SMEM ? SMEM_LEN : 1];

    const size_t vec_stride = (size_t)n_ao * (size_t)n_pts;
    const double f32_cut = (thresh >= 5e-12) ? 1e2 : fmin(thresh * 1e6, 5e-3);
    const int n_tiles = (n_pts + (int)blockDim.x - 1) / (int)blockDim.x;

    for (int t_step = 0; t_step < n_tiles; ++t_step) {
        const int tile_idx = (t_step + local_pid) % n_tiles;
        const int g_base = tile_idx * (int)blockDim.x;
        const int g = g_base + (int)threadIdx.x;

        bool active_g = false;
        bool need_f64_pt = false;
        if (g < n_pts) {
            const double px_c = pts_coords[(size_t)g * 3];
            const double py_c = pts_coords[(size_t)g * 3 + 1];
            const double pz_c = pts_coords[(size_t)g * 3 + 2];
            const double eff_b = rsh_scale * cosx_effective_bound_pt(sp, px_c, py_c, pz_c);
            if (eff_b * blk_fmax >= thresh) {
                double f_max = 0.0;
                for (int v = 0; v < n_vecs; ++v) {
                    const size_t v_base = (size_t)v * vec_stride + (size_t)g;
                    for (int ia = 0; ia < na; ++ia) {
                        f_max = fmax(f_max, fabs(f_in[v_base + (size_t)(off_a + ia) * (size_t)n_pts]));
                    }
                    if (off_diag) {
                        for (int ib = 0; ib < nb; ++ib) {
                            f_max = fmax(f_max, fabs(f_in[v_base + (size_t)(off_b + ib) * (size_t)n_pts]));
                        }
                    }
                }
                const double contrib_est = eff_b * f_max;
                active_g = (contrib_est >= thresh);
                need_f64_pt = active_g && (MAX_L > 4 || contrib_est >= f32_cut);
            }
        }
        if (__syncthreads_or(active_g) == 0) continue;
        const bool tile_need_f64 = (MAX_L > 4) || (__syncthreads_or(need_f64_pt) != 0);
        const bool warp_need_f64 = (MAX_L > 4) || (__any_sync(0xffffffffu, need_f64_pt) != 0);

        double px = 0.0, py = 0.0, pz = 0.0;
        if (active_g) {
            px = pts_coords[(size_t)g * 3];
            py = pts_coords[(size_t)g * 3 + 1];
            pz = pts_coords[(size_t)g * 3 + 2];
        }

        if (l_sum == 0) {
            double a00 = 0.0;
            if (active_g) {
                const bool use_f32_warp = (MAX_L <= 4) && !warp_need_f64;
                for (int pp = 0; pp < n_prims; ++pp) {
                    const CosxPrimPairGpu& pr = prims[prim_start + pp];
                    if (use_f32_warp && pr.gamma < 500.0) {
                        const float pcx = (float)(pr.p[0] - px);
                        const float pcy = (float)(pr.p[1] - py);
                        const float pcz = (float)(pr.p[2] - pz);
                        const float pc2 = pcx * pcx + pcy * pcy + pcz * pcz;
                        float b0[1];
                        cosx_boys_rsh_f32_dev(0, (float)pr.gamma, pc2, (float)omega, has_omega, (float)rsh_alpha, (float)rsh_beta, boys_table_f32, b0);
                        a00 += (double)((float)pr.prefac * b0[0] * __ldg(&h_coeff_f32[pr.h_offset]));
                    } else {
                        const double pcx = pr.p[0] - px;
                        const double pcy = pr.p[1] - py;
                        const double pcz = pr.p[2] - pz;
                        const double pc2 = pcx * pcx + pcy * pcy + pcz * pcz;
                        double b0[1];
                        cosx_boys_rsh_dev(0, pr.gamma, pc2, omega, has_omega, rsh_alpha, rsh_beta, boys_table_f64, b0);
                        a00 += pr.prefac * b0[0] * __ldg(&h_coeff[pr.h_offset]);
                    }
                }
                if (a00 != 0.0) {
                    for (int v = 0; v < n_vecs; ++v) {
                        const size_t v_base = (size_t)v * vec_stride + (size_t)g;
                        const size_t row_a = v_base + (size_t)off_a * (size_t)n_pts;
                        const double fa0 = f_in[row_a];
                        if (off_diag) {
                            const size_t row_b = v_base + (size_t)off_b * (size_t)n_pts;
                            const double fb0 = f_in[row_b];
                            if (fb0 != 0.0) atomicAdd(&g_out[row_a], a00 * fb0);
                            if (fa0 != 0.0) atomicAdd(&g_out[row_b], a00 * fa0);
                        } else if (fa0 != 0.0) {
                            atomicAdd(&g_out[row_a], a00 * fa0);
                        }
                    }
                }
            }
            continue;
        }

        double a_mat[MAX_NF * MAX_NF];
        const int nab = na * nb;
        if (active_g) {
            for (int k = 0; k < nab; ++k) a_mat[k] = 0.0;
        }

        for (int pp = 0; pp < n_prims; ++pp) {
            const CosxPrimPairGpu& pr = prims[prim_start + pp];
            const double* hc_src = h_coeff + pr.h_offset;
            const float* hc_src_f32 = h_coeff_f32 + pr.h_offset;
            const double* hc_ptr = hc_src;
            const float* hc_ptr_f32 = hc_src_f32;
            const bool need_f64_prim = tile_need_f64 || (pr.gamma >= 500.0);
            if constexpr (USE_SMEM) {
                const int hc_len = nab * n_herm;
                for (int idx = (int)threadIdx.x; idx < hc_len; idx += (int)blockDim.x) {
                    sh_hc_f32[idx] = hc_src_f32[idx];
                    if (need_f64_prim) {
                        sh_hc[idx] = hc_src[idx];
                    }
                }
                __syncthreads();
                hc_ptr = sh_hc;
                hc_ptr_f32 = sh_hc_f32;
            }
            if (active_g) {
                if (MAX_L <= 4 && !warp_need_f64 && pr.gamma < 500.0) {
                    const float pcx = (float)(pr.p[0] - px);
                    const float pcy = (float)(pr.p[1] - py);
                    const float pcz = (float)(pr.p[2] - pz);
                    const float pc2 = pcx * pcx + pcy * pcy + pcz * pcz;
                    float boys[MAX_L + 1];
                    cosx_boys_rsh_f32_dev(l_sum, (float)pr.gamma, pc2, (float)omega, has_omega, (float)rsh_alpha, (float)rsh_beta, boys_table_f32, boys);
                    float r_md[MAX_HERM];
                    cosx_eval_md_r0_f32_dev(l_sum, (float)pr.gamma, (float)pr.prefac, pcx, pcy, pcz, boys, r_md);
                    for (int k = 0; k < nab; ++k) {
                        const float* hc = hc_ptr_f32 + (size_t)k * (size_t)n_herm;
                        float vf = 0.0f;
                        for (int u = 0; u < n_herm; ++u) {
                            vf = fmaf(hc[u], r_md[u], vf);
                        }
                        a_mat[k] += (double)vf;
                    }
                } else {
                    const double pcx = pr.p[0] - px;
                    const double pcy = pr.p[1] - py;
                    const double pcz = pr.p[2] - pz;
                    const double pc2 = pcx * pcx + pcy * pcy + pcz * pcz;
                    double boys[MAX_L + 1];
                    cosx_boys_rsh_dev(l_sum, pr.gamma, pc2, omega, has_omega, rsh_alpha, rsh_beta, boys_table_f64, boys);
                    double r_md[MAX_HERM];
                    cosx_eval_md_r0_dev(l_sum, pr.gamma, pr.prefac, pcx, pcy, pcz, boys, r_md);
                    for (int k = 0; k < nab; ++k) {
                        const double* hc = hc_ptr + (size_t)k * (size_t)n_herm;
                        double vd = 0.0;
                        for (int u = 0; u < n_herm; ++u) {
                            vd += hc[u] * r_md[u];
                        }
                        a_mat[k] += vd;
                    }
                }
            }
            if constexpr (USE_SMEM) {
                __syncthreads();
            }
        }

        if (active_g) {
            for (int v = 0; v < n_vecs; ++v) {
                const size_t v_base = (size_t)v * vec_stride + (size_t)g;
                double fa[MAX_NF];
                double fb[MAX_NF];
                double gb[MAX_NF];
                for (int ia = 0; ia < na; ++ia) {
                    fa[ia] = f_in[v_base + (size_t)(off_a + ia) * (size_t)n_pts];
                }
                if (off_diag) {
                    for (int ib = 0; ib < nb; ++ib) {
                        fb[ib] = f_in[v_base + (size_t)(off_b + ib) * (size_t)n_pts];
                        gb[ib] = 0.0;
                    }
                }
                for (int ia = 0; ia < na; ++ia) {
                    double acc_a = 0.0;
                    const double fai = fa[ia];
                    const int row_k = ia * nb;
                    for (int ib = 0; ib < nb; ++ib) {
                        const double aval = a_mat[row_k + ib];
                        acc_a += aval * (off_diag ? fb[ib] : fa[ib]);
                        if (off_diag) gb[ib] += aval * fai;
                    }
                    if (acc_a != 0.0) {
                        atomicAdd(&g_out[v_base + (size_t)(off_a + ia) * (size_t)n_pts], acc_a);
                    }
                }
                if (off_diag) {
                    for (int ib = 0; ib < nb; ++ib) {
                        if (gb[ib] != 0.0) {
                            atomicAdd(&g_out[v_base + (size_t)(off_b + ib) * (size_t)n_pts], gb[ib]);
                        }
                    }
                }
            }
        }
    }
}

extern "C" __global__ void cosx_contract_batch_sp_kernel(
    const CosxShellPairGpu* __restrict__ pairs,
    const CosxPrimPairGpu* __restrict__ prims,
    const double* __restrict__ h_coeff,
    const float* __restrict__ h_coeff_f32,
    const double* __restrict__ pts_coords,
    const double* __restrict__ f_in,
    const double* __restrict__ ao_max,
    double* __restrict__ g_out,
    const double* __restrict__ boys_table_f64,
    const float* __restrict__ boys_table_f32,
    int pair_offset,
    int bucket_count,
    int n_pts,
    int n_ao,
    int n_vecs,
    double omega,
    int has_omega,
    double rsh_alpha,
    double rsh_beta,
    double thresh
) {
    cosx_contract_batch_impl<2, 3, 10, true, 128>(
        pairs, prims, h_coeff, h_coeff_f32, pts_coords, f_in, ao_max, g_out,
        boys_table_f64, boys_table_f32, pair_offset, bucket_count, n_pts, n_ao, n_vecs,
        omega, has_omega, rsh_alpha, rsh_beta, thresh
    );
}

extern "C" __global__ void cosx_contract_batch_d_kernel(
    const CosxShellPairGpu* __restrict__ pairs,
    const CosxPrimPairGpu* __restrict__ prims,
    const double* __restrict__ h_coeff,
    const float* __restrict__ h_coeff_f32,
    const double* __restrict__ pts_coords,
    const double* __restrict__ f_in,
    const double* __restrict__ ao_max,
    double* __restrict__ g_out,
    const double* __restrict__ boys_table_f64,
    const float* __restrict__ boys_table_f32,
    int pair_offset,
    int bucket_count,
    int n_pts,
    int n_ao,
    int n_vecs,
    double omega,
    int has_omega,
    double rsh_alpha,
    double rsh_beta,
    double thresh
) {
    cosx_contract_batch_impl<4, 6, 35, true, 1280>(
        pairs, prims, h_coeff, h_coeff_f32, pts_coords, f_in, ao_max, g_out,
        boys_table_f64, boys_table_f32, pair_offset, bucket_count, n_pts, n_ao, n_vecs,
        omega, has_omega, rsh_alpha, rsh_beta, thresh
    );
}

#define VXC_MAX_ACTIVE_AO 512

extern "C" __global__ void vxc_rho_grad_kernel(
    const AoShellGpu* __restrict__ shells,
    const AoPrimGpu* __restrict__ prims,
    const AoCompGpu* __restrict__ comps,
    const GridPtGpu* __restrict__ pts,
    const int* __restrict__ cand_offsets,
    const int* __restrict__ cand_shells,
    const double* __restrict__ p_mat,
    double* __restrict__ rho_grad_out,
    int* __restrict__ overflow_flag,
    int n_pts,
    int n_ao
) {
    (void)overflow_flag;
    int g = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= n_pts) return;

    const GridPtGpu& pt = pts[g];
    const int c_start = cand_offsets[pt.batch_id];
    const int c_end = cand_offsets[pt.batch_id + 1];

    int act_mu[VXC_MAX_ACTIVE_AO];
    double act_phi[VXC_MAX_ACTIVE_AO];
    int n_act = 0;
    bool overflow = false;

    // Pass 1: collect active AOs (mu, phi) up to fast-path cap
    for (int ci = c_start; ci < c_end && !overflow; ++ci) {
        const AoShellGpu& sh = shells[cand_shells[ci]];
        const double dx = pt.x - sh.center[0];
        const double dy = pt.y - sh.center[1];
        const double dz = pt.z - sh.center[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > sh.r2_cutoff) continue;

        double r0 = 0.0, r1 = 0.0;
        for (int pi = 0; pi < sh.n_prims; ++pi) {
            const AoPrimGpu& pr = prims[sh.prim_start + pi];
            const double e = pr.weighted_norm * exp(-pr.exponent * r2);
            r0 += e;
            r1 -= 2.0 * pr.exponent * e;
        }
        if (fabs(r0) < 1e-18 && fabs(r1) < 1e-18) continue;

        for (int ic = 0; ic < sh.n_funcs; ++ic) {
            const AoCompGpu cp = comps[sh.comp_start + ic];
            double px, dpx, py, dpy, pz, dpz;
            pow_d0_d1_dev(dx, cp.lx, px, dpx);
            pow_d0_d1_dev(dy, cp.ly, py, dpy);
            pow_d0_d1_dev(dz, cp.lz, pz, dpz);
            const double m = px * py * pz;
            const double val = cp.scale * m * r0;
            const double gx = cp.scale * (dpx * py * pz * r0 + m * dx * r1);
            const double gy = cp.scale * (px * dpy * pz * r0 + m * dy * r1);
            const double gz = cp.scale * (px * py * dpz * r0 + m * dz * r1);
            if (fabs(val) > 1e-16 || fabs(gx) > 1e-16 || fabs(gy) > 1e-16 || fabs(gz) > 1e-16) {
                if (n_act >= VXC_MAX_ACTIVE_AO) {
                    overflow = true;
                    break;
                }
                act_mu[n_act] = sh.ao_offset + ic;
                act_phi[n_act] = val;
                n_act++;
            }
        }
    }

    if (n_act == 0 && !overflow) {
        size_t o = (size_t)g * 4;
        rho_grad_out[o] = 0.0;
        rho_grad_out[o + 1] = 0.0;
        rho_grad_out[o + 2] = 0.0;
        rho_grad_out[o + 3] = 0.0;
        return;
    }

    // Pass 2: evaluate gradients and contract with P * phi
    double rho_t = 0.0, grx = 0.0, gry = 0.0, grz = 0.0;
    for (int ci = c_start; ci < c_end; ++ci) {
        const AoShellGpu& sh = shells[cand_shells[ci]];
        const double dx = pt.x - sh.center[0];
        const double dy = pt.y - sh.center[1];
        const double dz = pt.z - sh.center[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > sh.r2_cutoff) continue;

        double r0 = 0.0, r1 = 0.0;
        for (int pi = 0; pi < sh.n_prims; ++pi) {
            const AoPrimGpu& pr = prims[sh.prim_start + pi];
            const double e = pr.weighted_norm * exp(-pr.exponent * r2);
            r0 += e;
            r1 -= 2.0 * pr.exponent * e;
        }
        if (fabs(r0) < 1e-18 && fabs(r1) < 1e-18) continue;

        for (int ic = 0; ic < sh.n_funcs; ++ic) {
            const AoCompGpu& cp = comps[sh.comp_start + ic];
            double px, dpx, py, dpy, pz, dpz;
            pow_d0_d1_dev(dx, cp.lx, px, dpx);
            pow_d0_d1_dev(dy, cp.ly, py, dpy);
            pow_d0_d1_dev(dz, cp.lz, pz, dpz);
            const double m = px * py * pz;
            const double val = cp.scale * m * r0;
            const double gx = cp.scale * (dpx * py * pz * r0 + m * dx * r1);
            const double gy = cp.scale * (px * dpy * pz * r0 + m * dy * r1);
            const double gz = cp.scale * (px * py * dpz * r0 + m * dz * r1);
            if (fabs(val) > 1e-16 || fabs(gx) > 1e-16 || fabs(gy) > 1e-16 || fabs(gz) > 1e-16) {
                const int mu = sh.ao_offset + ic;
                const double* p_row = p_mat + (size_t)mu * (size_t)n_ao;
                double s = 0.0;
                if (!overflow) {
                    for (int j = 0; j < n_act; ++j) {
                        s += p_row[act_mu[j]] * act_phi[j];
                    }
                } else {
                    for (int cj = c_start; cj < c_end; ++cj) {
                        const AoShellGpu& sh_j = shells[cand_shells[cj]];
                        const double jdx = pt.x - sh_j.center[0];
                        const double jdy = pt.y - sh_j.center[1];
                        const double jdz = pt.z - sh_j.center[2];
                        const double jr2 = jdx * jdx + jdy * jdy + jdz * jdz;
                        if (jr2 > sh_j.r2_cutoff) continue;
                        double jr0 = 0.0, jr1 = 0.0;
                        for (int pi = 0; pi < sh_j.n_prims; ++pi) {
                            const AoPrimGpu& pr = prims[sh_j.prim_start + pi];
                            const double e = pr.weighted_norm * exp(-pr.exponent * jr2);
                            jr0 += e;
                            jr1 -= 2.0 * pr.exponent * e;
                        }
                        if (fabs(jr0) < 1e-18 && fabs(jr1) < 1e-18) continue;
                        for (int jc = 0; jc < sh_j.n_funcs; ++jc) {
                            const AoCompGpu& jcp = comps[sh_j.comp_start + jc];
                            double jpx, jdpx, jpy, jdpy, jpz, jdpz;
                            pow_d0_d1_dev(jdx, jcp.lx, jpx, jdpx);
                            pow_d0_d1_dev(jdy, jcp.ly, jpy, jdpy);
                            pow_d0_d1_dev(jdz, jcp.lz, jpz, jdpz);
                            const double jm = jpx * jpy * jpz;
                            const double jval = jcp.scale * jm * jr0;
                            const double jgx = jcp.scale * (jdpx * jpy * jpz * jr0 + jm * jdx * jr1);
                            const double jgy = jcp.scale * (jpx * jdpy * jpz * jr0 + jm * jdy * jr1);
                            const double jgz = jcp.scale * (jpx * jpy * jdpz * jr0 + jm * jdz * jr1);
                            if (fabs(jval) > 1e-16 || fabs(jgx) > 1e-16 || fabs(jgy) > 1e-16 || fabs(jgz) > 1e-16) {
                                s += p_row[sh_j.ao_offset + jc] * jval;
                            }
                        }
                    }
                }
                rho_t += val * s;
                grx += 2.0 * gx * s;
                gry += 2.0 * gy * s;
                grz += 2.0 * gz * s;
            }
        }
    }

    size_t o = (size_t)g * 4;
    rho_grad_out[o] = rho_t;
    rho_grad_out[o + 1] = grx;
    rho_grad_out[o + 2] = gry;
    rho_grad_out[o + 3] = grz;
}

extern "C" __global__ void vxc_accum_kernel(
    const AoShellGpu* __restrict__ shells,
    const AoPrimGpu* __restrict__ prims,
    const AoCompGpu* __restrict__ comps,
    const GridPtGpu* __restrict__ pts,
    const int* __restrict__ cand_offsets,
    const int* __restrict__ cand_shells,
    const double* __restrict__ wv_in,
    double* __restrict__ v_xc_out,
    int* __restrict__ overflow_flag,
    int n_pts,
    int n_ao
) {
    (void)overflow_flag;
    int g = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= n_pts) return;

    size_t o = (size_t)g * 4;
    const double w_vrho = wv_in[o];
    const double wu_x = wv_in[o + 1];
    const double wu_y = wv_in[o + 2];
    const double wu_z = wv_in[o + 3];
    if (w_vrho == 0.0 && wu_x == 0.0 && wu_y == 0.0 && wu_z == 0.0) return;

    const GridPtGpu& pt = pts[g];
    const int c_start = cand_offsets[pt.batch_id];
    const int c_end = cand_offsets[pt.batch_id + 1];

    int act_mu[VXC_MAX_ACTIVE_AO];
    double act_phi[VXC_MAX_ACTIVE_AO];
    double act_z[VXC_MAX_ACTIVE_AO];
    int n_act = 0;
    bool overflow = false;

    for (int ci = c_start; ci < c_end && !overflow; ++ci) {
        const AoShellGpu& sh = shells[cand_shells[ci]];
        const double dx = pt.x - sh.center[0];
        const double dy = pt.y - sh.center[1];
        const double dz = pt.z - sh.center[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > sh.r2_cutoff) continue;

        double r0 = 0.0, r1 = 0.0;
        for (int pi = 0; pi < sh.n_prims; ++pi) {
            const AoPrimGpu& pr = prims[sh.prim_start + pi];
            const double e = pr.weighted_norm * exp(-pr.exponent * r2);
            r0 += e;
            r1 -= 2.0 * pr.exponent * e;
        }
        if (fabs(r0) < 1e-18 && fabs(r1) < 1e-18) continue;

        for (int ic = 0; ic < sh.n_funcs; ++ic) {
            const AoCompGpu& cp = comps[sh.comp_start + ic];
            double px, dpx, py, dpy, pz, dpz;
            pow_d0_d1_dev(dx, cp.lx, px, dpx);
            pow_d0_d1_dev(dy, cp.ly, py, dpy);
            pow_d0_d1_dev(dz, cp.lz, pz, dpz);
            const double m = px * py * pz;
            const double val = cp.scale * m * r0;
            const double gx = cp.scale * (dpx * py * pz * r0 + m * dx * r1);
            const double gy = cp.scale * (px * dpy * pz * r0 + m * dy * r1);
            const double gz = cp.scale * (px * py * dpz * r0 + m * dz * r1);
            if (fabs(val) > 1e-16 || fabs(gx) > 1e-16 || fabs(gy) > 1e-16 || fabs(gz) > 1e-16) {
                if (n_act >= VXC_MAX_ACTIVE_AO) {
                    overflow = true;
                    break;
                }
                act_mu[n_act] = sh.ao_offset + ic;
                act_phi[n_act] = val;
                act_z[n_act] = w_vrho * val + wu_x * gx + wu_y * gy + wu_z * gz;
                n_act++;
            }
        }
    }

    if (!overflow) {
        for (int i = 0; i < n_act; ++i) {
            const int mu_i = act_mu[i];
            const double phi_i = act_phi[i];
            const double z_i = act_z[i];
            for (int j = 0; j <= i; ++j) {
                const int mu_j = act_mu[j];
                const double contrib = z_i * act_phi[j] + phi_i * act_z[j];
                const int r = (mu_i >= mu_j) ? mu_i : mu_j;
                const int c = (mu_i >= mu_j) ? mu_j : mu_i;
                atomicAdd(&v_xc_out[(size_t)r * (size_t)n_ao + (size_t)c], contrib);
            }
        }
    } else {
        for (int ci_i = c_start; ci_i < c_end; ++ci_i) {
            const AoShellGpu& sh_i = shells[cand_shells[ci_i]];
            const double idx = pt.x - sh_i.center[0];
            const double idy = pt.y - sh_i.center[1];
            const double idz = pt.z - sh_i.center[2];
            const double ir2 = idx * idx + idy * idy + idz * idz;
            if (ir2 > sh_i.r2_cutoff) continue;
            double ir0 = 0.0, ir1 = 0.0;
            for (int pi = 0; pi < sh_i.n_prims; ++pi) {
                const AoPrimGpu& pr = prims[sh_i.prim_start + pi];
                const double e = pr.weighted_norm * exp(-pr.exponent * ir2);
                ir0 += e;
                ir1 -= 2.0 * pr.exponent * e;
            }
            if (fabs(ir0) < 1e-18 && fabs(ir1) < 1e-18) continue;

            for (int ic_i = 0; ic_i < sh_i.n_funcs; ++ic_i) {
                const AoCompGpu& cp_i = comps[sh_i.comp_start + ic_i];
                double ipx, idpx, ipy, idpy, ipz, idpz;
                pow_d0_d1_dev(idx, cp_i.lx, ipx, idpx);
                pow_d0_d1_dev(idy, cp_i.ly, ipy, idpy);
                pow_d0_d1_dev(idz, cp_i.lz, ipz, idpz);
                const double im = ipx * ipy * ipz;
                const double phi_i = cp_i.scale * im * ir0;
                const double igx = cp_i.scale * (idpx * ipy * ipz * ir0 + im * idx * ir1);
                const double igy = cp_i.scale * (ipx * idpy * ipz * ir0 + im * idy * ir1);
                const double igz = cp_i.scale * (ipx * ipy * idpz * ir0 + im * idz * ir1);
                if (fabs(phi_i) <= 1e-16 && fabs(igx) <= 1e-16 && fabs(igy) <= 1e-16 && fabs(igz) <= 1e-16) {
                    continue;
                }
                const int mu_i = sh_i.ao_offset + ic_i;
                const double z_i = w_vrho * phi_i + wu_x * igx + wu_y * igy + wu_z * igz;

                for (int ci_j = c_start; ci_j <= ci_i; ++ci_j) {
                    const AoShellGpu& sh_j = shells[cand_shells[ci_j]];
                    const double jdx = pt.x - sh_j.center[0];
                    const double jdy = pt.y - sh_j.center[1];
                    const double jdz = pt.z - sh_j.center[2];
                    const double jr2 = jdx * jdx + jdy * jdy + jdz * jdz;
                    if (jr2 > sh_j.r2_cutoff) continue;
                    double jr0 = 0.0, jr1 = 0.0;
                    for (int pi = 0; pi < sh_j.n_prims; ++pi) {
                        const AoPrimGpu& pr = prims[sh_j.prim_start + pi];
                        const double e = pr.weighted_norm * exp(-pr.exponent * jr2);
                        jr0 += e;
                        jr1 -= 2.0 * pr.exponent * e;
                    }
                    if (fabs(jr0) < 1e-18 && fabs(jr1) < 1e-18) continue;

                    const int max_jc = (ci_j == ci_i) ? ic_i : (sh_j.n_funcs - 1);
                    for (int ic_j = 0; ic_j <= max_jc; ++ic_j) {
                        const AoCompGpu& cp_j = comps[sh_j.comp_start + ic_j];
                        double jpx, jdpx, jpy, jdpy, jpz, jdpz;
                        pow_d0_d1_dev(jdx, cp_j.lx, jpx, jdpx);
                        pow_d0_d1_dev(jdy, cp_j.ly, jpy, jdpy);
                        pow_d0_d1_dev(jdz, cp_j.lz, jpz, jdpz);
                        const double jm = jpx * jpy * jpz;
                        const double phi_j = cp_j.scale * jm * jr0;
                        const double jgx = cp_j.scale * (jdpx * jpy * jpz * jr0 + jm * jdx * jr1);
                        const double jgy = cp_j.scale * (jpx * jdpy * jpz * jr0 + jm * jdy * jr1);
                        const double jgz = cp_j.scale * (jpx * jpy * jdpz * jr0 + jm * jdz * jr1);
                        if (fabs(phi_j) <= 1e-16 && fabs(jgx) <= 1e-16 && fabs(jgy) <= 1e-16 && fabs(jgz) <= 1e-16) {
                            continue;
                        }
                        const int mu_j = sh_j.ao_offset + ic_j;
                        const double z_j = w_vrho * phi_j + wu_x * jgx + wu_y * jgy + wu_z * jgz;
                        const double contrib = z_i * phi_j + phi_i * z_j;
                        const int r = (mu_i >= mu_j) ? mu_i : mu_j;
                        const int c = (mu_i >= mu_j) ? mu_j : mu_i;
                        atomicAdd(&v_xc_out[(size_t)r * (size_t)n_ao + (size_t)c], contrib);
                    }
                }
            }
        }
    }
}

#define VXC_TAU_MAX_ACTIVE_AO 256

extern "C" __global__ void vxc_rho_grad_tau_kernel(
    const AoShellGpu* __restrict__ shells,
    const AoPrimGpu* __restrict__ prims,
    const AoCompGpu* __restrict__ comps,
    const GridPtGpu* __restrict__ pts,
    const int* __restrict__ cand_offsets,
    const int* __restrict__ cand_shells,
    const double* __restrict__ p_mat,
    double* __restrict__ rho_grad_out,
    double* __restrict__ tau_out,
    int* __restrict__ overflow_flag,
    int n_pts,
    int n_ao
) {
    (void)overflow_flag;
    int g = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= n_pts) return;

    const GridPtGpu& pt = pts[g];
    const int c_start = cand_offsets[pt.batch_id];
    const int c_end = cand_offsets[pt.batch_id + 1];

    int act_mu[VXC_TAU_MAX_ACTIVE_AO];
    double act_phi[VXC_TAU_MAX_ACTIVE_AO];
    double act_gx[VXC_TAU_MAX_ACTIVE_AO];
    double act_gy[VXC_TAU_MAX_ACTIVE_AO];
    double act_gz[VXC_TAU_MAX_ACTIVE_AO];
    int n_act = 0;
    bool overflow = false;

    for (int ci = c_start; ci < c_end && !overflow; ++ci) {
        const AoShellGpu& sh = shells[cand_shells[ci]];
        const double dx = pt.x - sh.center[0];
        const double dy = pt.y - sh.center[1];
        const double dz = pt.z - sh.center[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > sh.r2_cutoff) continue;
        double r0 = 0.0, r1 = 0.0;
        for (int pi = 0; pi < sh.n_prims; ++pi) {
            const AoPrimGpu& pr = prims[sh.prim_start + pi];
            const double e = pr.weighted_norm * exp(-pr.exponent * r2);
            r0 += e;
            r1 -= 2.0 * pr.exponent * e;
        }
        if (fabs(r0) < 1e-18 && fabs(r1) < 1e-18) continue;
        for (int ic = 0; ic < sh.n_funcs; ++ic) {
            const AoCompGpu& cp = comps[sh.comp_start + ic];
            double px, dpx, py, dpy, pz, dpz;
            pow_d0_d1_dev(dx, cp.lx, px, dpx);
            pow_d0_d1_dev(dy, cp.ly, py, dpy);
            pow_d0_d1_dev(dz, cp.lz, pz, dpz);
            const double m = px * py * pz;
            const double val = cp.scale * m * r0;
            const double gx = cp.scale * (dpx * py * pz * r0 + m * dx * r1);
            const double gy = cp.scale * (px * dpy * pz * r0 + m * dy * r1);
            const double gz = cp.scale * (px * py * dpz * r0 + m * dz * r1);
            if (fabs(val) > 1e-16 || fabs(gx) > 1e-16 || fabs(gy) > 1e-16 || fabs(gz) > 1e-16) {
                if (n_act >= VXC_TAU_MAX_ACTIVE_AO) {
                    overflow = true;
                    break;
                }
                act_mu[n_act] = sh.ao_offset + ic;
                act_phi[n_act] = val;
                act_gx[n_act] = gx;
                act_gy[n_act] = gy;
                act_gz[n_act] = gz;
                n_act++;
            }
        }
    }

    if (n_act == 0 && !overflow) {
        size_t o = (size_t)g * 4;
        rho_grad_out[o] = 0.0;
        rho_grad_out[o + 1] = 0.0;
        rho_grad_out[o + 2] = 0.0;
        rho_grad_out[o + 3] = 0.0;
        tau_out[g] = 0.0;
        return;
    }

    double rho_t = 0.0, grx = 0.0, gry = 0.0, grz = 0.0, tau_t = 0.0;
    for (int ci = c_start; ci < c_end; ++ci) {
        const AoShellGpu& sh = shells[cand_shells[ci]];
        const double dx = pt.x - sh.center[0];
        const double dy = pt.y - sh.center[1];
        const double dz = pt.z - sh.center[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > sh.r2_cutoff) continue;
        double r0 = 0.0, r1 = 0.0;
        for (int pi = 0; pi < sh.n_prims; ++pi) {
            const AoPrimGpu& pr = prims[sh.prim_start + pi];
            const double e = pr.weighted_norm * exp(-pr.exponent * r2);
            r0 += e;
            r1 -= 2.0 * pr.exponent * e;
        }
        if (fabs(r0) < 1e-18 && fabs(r1) < 1e-18) continue;
        for (int ic = 0; ic < sh.n_funcs; ++ic) {
            const AoCompGpu& cp = comps[sh.comp_start + ic];
            double px, dpx, py, dpy, pz, dpz;
            pow_d0_d1_dev(dx, cp.lx, px, dpx);
            pow_d0_d1_dev(dy, cp.ly, py, dpy);
            pow_d0_d1_dev(dz, cp.lz, pz, dpz);
            const double m = px * py * pz;
            const double val = cp.scale * m * r0;
            const double gx = cp.scale * (dpx * py * pz * r0 + m * dx * r1);
            const double gy = cp.scale * (px * dpy * pz * r0 + m * dy * r1);
            const double gz = cp.scale * (px * py * dpz * r0 + m * dz * r1);
            if (fabs(val) > 1e-16 || fabs(gx) > 1e-16 || fabs(gy) > 1e-16 || fabs(gz) > 1e-16) {
                const int mu = sh.ao_offset + ic;
                const double* p_row = p_mat + (size_t)mu * (size_t)n_ao;
                double s = 0.0, sx = 0.0, sy = 0.0, sz = 0.0;
                if (!overflow) {
                    for (int j = 0; j < n_act; ++j) {
                        const double pv = p_row[act_mu[j]];
                        s += pv * act_phi[j];
                        sx += pv * act_gx[j];
                        sy += pv * act_gy[j];
                        sz += pv * act_gz[j];
                    }
                } else {
                    for (int cj = c_start; cj < c_end; ++cj) {
                        const AoShellGpu& sh_j = shells[cand_shells[cj]];
                        const double jdx = pt.x - sh_j.center[0];
                        const double jdy = pt.y - sh_j.center[1];
                        const double jdz = pt.z - sh_j.center[2];
                        const double jr2 = jdx * jdx + jdy * jdy + jdz * jdz;
                        if (jr2 > sh_j.r2_cutoff) continue;
                        double jr0 = 0.0, jr1 = 0.0;
                        for (int pi = 0; pi < sh_j.n_prims; ++pi) {
                            const AoPrimGpu& pr = prims[sh_j.prim_start + pi];
                            const double e = pr.weighted_norm * exp(-pr.exponent * jr2);
                            jr0 += e;
                            jr1 -= 2.0 * pr.exponent * e;
                        }
                        if (fabs(jr0) < 1e-18 && fabs(jr1) < 1e-18) continue;
                        for (int jc = 0; jc < sh_j.n_funcs; ++jc) {
                            const AoCompGpu& jcp = comps[sh_j.comp_start + jc];
                            double jpx, jdpx, jpy, jdpy, jpz, jdpz;
                            pow_d0_d1_dev(jdx, jcp.lx, jpx, jdpx);
                            pow_d0_d1_dev(jdy, jcp.ly, jpy, jdpy);
                            pow_d0_d1_dev(jdz, jcp.lz, jpz, jdpz);
                            const double jm = jpx * jpy * jpz;
                            const double jval = jcp.scale * jm * jr0;
                            const double jgx = jcp.scale * (jdpx * jpy * jpz * jr0 + jm * jdx * jr1);
                            const double jgy = jcp.scale * (jpx * jdpy * jpz * jr0 + jm * jdy * jr1);
                            const double jgz = jcp.scale * (jpx * jpy * jdpz * jr0 + jm * jdz * jr1);
                            if (fabs(jval) > 1e-16 || fabs(jgx) > 1e-16 || fabs(jgy) > 1e-16 || fabs(jgz) > 1e-16) {
                                const double pv = p_row[sh_j.ao_offset + jc];
                                s += pv * jval;
                                sx += pv * jgx;
                                sy += pv * jgy;
                                sz += pv * jgz;
                            }
                        }
                    }
                }
                rho_t += val * s;
                grx += 2.0 * gx * s;
                gry += 2.0 * gy * s;
                grz += 2.0 * gz * s;
                tau_t += 0.5 * (gx * sx + gy * sy + gz * sz);
            }
        }
    }

    size_t o = (size_t)g * 4;
    rho_grad_out[o] = rho_t;
    rho_grad_out[o + 1] = grx;
    rho_grad_out[o + 2] = gry;
    rho_grad_out[o + 3] = grz;
    tau_out[g] = tau_t;
}

extern "C" __global__ void vxc_accum_tau_kernel(
    const AoShellGpu* __restrict__ shells,
    const AoPrimGpu* __restrict__ prims,
    const AoCompGpu* __restrict__ comps,
    const GridPtGpu* __restrict__ pts,
    const int* __restrict__ cand_offsets,
    const int* __restrict__ cand_shells,
    const double* __restrict__ wv_in,
    const double* __restrict__ wv_tau_in,
    double* __restrict__ v_xc_out,
    int* __restrict__ overflow_flag,
    int n_pts,
    int n_ao
) {
    (void)overflow_flag;
    int g = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= n_pts) return;

    size_t o = (size_t)g * 4;
    const double w_vrho = wv_in[o];
    const double wu_x = wv_in[o + 1];
    const double wu_y = wv_in[o + 2];
    const double wu_z = wv_in[o + 3];
    const double w_vtau = wv_tau_in[g];
    if (w_vrho == 0.0 && wu_x == 0.0 && wu_y == 0.0 && wu_z == 0.0 && w_vtau == 0.0) return;

    const GridPtGpu& pt = pts[g];
    const int c_start = cand_offsets[pt.batch_id];
    const int c_end = cand_offsets[pt.batch_id + 1];

    int act_mu[VXC_TAU_MAX_ACTIVE_AO];
    double act_phi[VXC_TAU_MAX_ACTIVE_AO];
    double act_z[VXC_TAU_MAX_ACTIVE_AO];
    double act_gx[VXC_TAU_MAX_ACTIVE_AO];
    double act_gy[VXC_TAU_MAX_ACTIVE_AO];
    double act_gz[VXC_TAU_MAX_ACTIVE_AO];
    int n_act = 0;
    bool overflow = false;

    for (int ci = c_start; ci < c_end && !overflow; ++ci) {
        const AoShellGpu& sh = shells[cand_shells[ci]];
        const double dx = pt.x - sh.center[0];
        const double dy = pt.y - sh.center[1];
        const double dz = pt.z - sh.center[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > sh.r2_cutoff) continue;
        double r0 = 0.0, r1 = 0.0;
        for (int pi = 0; pi < sh.n_prims; ++pi) {
            const AoPrimGpu& pr = prims[sh.prim_start + pi];
            const double e = pr.weighted_norm * exp(-pr.exponent * r2);
            r0 += e;
            r1 -= 2.0 * pr.exponent * e;
        }
        if (fabs(r0) < 1e-18 && fabs(r1) < 1e-18) continue;
        for (int ic = 0; ic < sh.n_funcs; ++ic) {
            const AoCompGpu& cp = comps[sh.comp_start + ic];
            double px, dpx, py, dpy, pz, dpz;
            pow_d0_d1_dev(dx, cp.lx, px, dpx);
            pow_d0_d1_dev(dy, cp.ly, py, dpy);
            pow_d0_d1_dev(dz, cp.lz, pz, dpz);
            const double m = px * py * pz;
            const double val = cp.scale * m * r0;
            const double gx = cp.scale * (dpx * py * pz * r0 + m * dx * r1);
            const double gy = cp.scale * (px * dpy * pz * r0 + m * dy * r1);
            const double gz = cp.scale * (px * py * dpz * r0 + m * dz * r1);
            if (fabs(val) > 1e-16 || fabs(gx) > 1e-16 || fabs(gy) > 1e-16 || fabs(gz) > 1e-16) {
                if (n_act >= VXC_TAU_MAX_ACTIVE_AO) {
                    overflow = true;
                    break;
                }
                act_mu[n_act] = sh.ao_offset + ic;
                act_phi[n_act] = val;
                act_z[n_act] = w_vrho * val + wu_x * gx + wu_y * gy + wu_z * gz;
                act_gx[n_act] = gx;
                act_gy[n_act] = gy;
                act_gz[n_act] = gz;
                n_act++;
            }
        }
    }

    if (!overflow) {
        for (int i = 0; i < n_act; ++i) {
            const int mu_i = act_mu[i];
            const double phi_i = act_phi[i];
            const double z_i = act_z[i];
            const double gxi = act_gx[i], gyi = act_gy[i], gzi = act_gz[i];
            for (int j = 0; j <= i; ++j) {
                const int mu_j = act_mu[j];
                const double contrib = z_i * act_phi[j] + phi_i * act_z[j]
                    + w_vtau * (gxi * act_gx[j] + gyi * act_gy[j] + gzi * act_gz[j]);
                const int r = (mu_i >= mu_j) ? mu_i : mu_j;
                const int c = (mu_i >= mu_j) ? mu_j : mu_i;
                atomicAdd(&v_xc_out[(size_t)r * (size_t)n_ao + (size_t)c], contrib);
            }
        }
    } else {
        for (int ci_i = c_start; ci_i < c_end; ++ci_i) {
            const AoShellGpu& sh_i = shells[cand_shells[ci_i]];
            const double idx = pt.x - sh_i.center[0];
            const double idy = pt.y - sh_i.center[1];
            const double idz = pt.z - sh_i.center[2];
            const double ir2 = idx * idx + idy * idy + idz * idz;
            if (ir2 > sh_i.r2_cutoff) continue;
            double ir0 = 0.0, ir1 = 0.0;
            for (int pi = 0; pi < sh_i.n_prims; ++pi) {
                const AoPrimGpu& pr = prims[sh_i.prim_start + pi];
                const double e = pr.weighted_norm * exp(-pr.exponent * ir2);
                ir0 += e;
                ir1 -= 2.0 * pr.exponent * e;
            }
            if (fabs(ir0) < 1e-18 && fabs(ir1) < 1e-18) continue;
            for (int ic_i = 0; ic_i < sh_i.n_funcs; ++ic_i) {
                const AoCompGpu& cp_i = comps[sh_i.comp_start + ic_i];
                double ipx, idpx, ipy, idpy, ipz, idpz;
                pow_d0_d1_dev(idx, cp_i.lx, ipx, idpx);
                pow_d0_d1_dev(idy, cp_i.ly, ipy, idpy);
                pow_d0_d1_dev(idz, cp_i.lz, ipz, idpz);
                const double im = ipx * ipy * ipz;
                const double phi_i = cp_i.scale * im * ir0;
                const double igx = cp_i.scale * (idpx * ipy * ipz * ir0 + im * idx * ir1);
                const double igy = cp_i.scale * (ipx * idpy * ipz * ir0 + im * idy * ir1);
                const double igz = cp_i.scale * (ipx * ipy * idpz * ir0 + im * idz * ir1);
                if (fabs(phi_i) <= 1e-16 && fabs(igx) <= 1e-16 && fabs(igy) <= 1e-16 && fabs(igz) <= 1e-16) {
                    continue;
                }
                const int mu_i = sh_i.ao_offset + ic_i;
                const double z_i = w_vrho * phi_i + wu_x * igx + wu_y * igy + wu_z * igz;
                for (int ci_j = c_start; ci_j <= ci_i; ++ci_j) {
                    const AoShellGpu& sh_j = shells[cand_shells[ci_j]];
                    const double jdx = pt.x - sh_j.center[0];
                    const double jdy = pt.y - sh_j.center[1];
                    const double jdz = pt.z - sh_j.center[2];
                    const double jr2 = jdx * jdx + jdy * jdy + jdz * jdz;
                    if (jr2 > sh_j.r2_cutoff) continue;
                    double jr0 = 0.0, jr1 = 0.0;
                    for (int pi = 0; pi < sh_j.n_prims; ++pi) {
                        const AoPrimGpu& pr = prims[sh_j.prim_start + pi];
                        const double e = pr.weighted_norm * exp(-pr.exponent * jr2);
                        jr0 += e;
                        jr1 -= 2.0 * pr.exponent * e;
                    }
                    if (fabs(jr0) < 1e-18 && fabs(jr1) < 1e-18) continue;
                    const int max_jc = (ci_j == ci_i) ? ic_i : (sh_j.n_funcs - 1);
                    for (int ic_j = 0; ic_j <= max_jc; ++ic_j) {
                        const AoCompGpu& cp_j = comps[sh_j.comp_start + ic_j];
                        double jpx, jdpx, jpy, jdpy, jpz, jdpz;
                        pow_d0_d1_dev(jdx, cp_j.lx, jpx, jdpx);
                        pow_d0_d1_dev(jdy, cp_j.ly, jpy, jdpy);
                        pow_d0_d1_dev(jdz, cp_j.lz, jpz, jdpz);
                        const double jm = jpx * jpy * jpz;
                        const double phi_j = cp_j.scale * jm * jr0;
                        const double jgx = cp_j.scale * (jdpx * jpy * jpz * jr0 + jm * jdx * jr1);
                        const double jgy = cp_j.scale * (jpx * jdpy * jpz * jr0 + jm * jdy * jr1);
                        const double jgz = cp_j.scale * (jpx * jpy * jdpz * jr0 + jm * jdz * jr1);
                        if (fabs(phi_j) <= 1e-16 && fabs(jgx) <= 1e-16 && fabs(jgy) <= 1e-16 && fabs(jgz) <= 1e-16) {
                            continue;
                        }
                        const int mu_j = sh_j.ao_offset + ic_j;
                        const double z_j = w_vrho * phi_j + wu_x * jgx + wu_y * jgy + wu_z * jgz;
                        const double contrib = z_i * phi_j + phi_i * z_j
                            + w_vtau * (igx * jgx + igy * jgy + igz * jgz);
                        const int r = (mu_i >= mu_j) ? mu_i : mu_j;
                        const int c = (mu_i >= mu_j) ? mu_j : mu_i;
                        atomicAdd(&v_xc_out[(size_t)r * (size_t)n_ao + (size_t)c], contrib);
                    }
                }
            }
        }
    }
}

extern "C" __global__ void vxc_eval_batch_phi_z_kernel(
    const AoShellGpu* __restrict__ shells,
    const AoPrimGpu* __restrict__ prims,
    const AoCompGpu* __restrict__ comps,
    const GridPtGpu* __restrict__ pts,
    const int* __restrict__ cand_shells,
    const double* __restrict__ wv_in,
    const VxcBatchAccumMeta* __restrict__ metas,
    int* __restrict__ ao_mu_buf,
    double* __restrict__ phi_buf,
    double* __restrict__ z_buf
) {
    const int cb = (int)blockIdx.x;
    const int lg = (int)threadIdx.x;
    const VxcBatchAccumMeta meta = metas[cb];
    const int B = meta.pt_count;
    const bool active = (lg < B);

    double px_x = 0.0, px_y = 0.0, px_z = 0.0;
    double w_vrho = 0.0, wu_x = 0.0, wu_y = 0.0, wu_z = 0.0;
    bool pt_zero = true;
    if (active) {
        const int g = meta.pt_start + lg;
        const GridPtGpu& pt = pts[g];
        px_x = pt.x; px_y = pt.y; px_z = pt.z;
        const size_t o = (size_t)g * 4;
        w_vrho = wv_in[o];
        wu_x = wv_in[o + 1];
        wu_y = wv_in[o + 2];
        wu_z = wv_in[o + 3];
        pt_zero = (w_vrho == 0.0 && wu_x == 0.0 && wu_y == 0.0 && wu_z == 0.0);
    }

    int local_a = 0;
    for (int ci = meta.c_start; ci < meta.c_end; ++ci) {
        const AoShellGpu& sh = shells[cand_shells[ci]];
        const int n_funcs = sh.n_funcs;
        if (lg == 0) {
            for (int ic = 0; ic < n_funcs; ++ic) {
                ao_mu_buf[(size_t)meta.ao_offset + (size_t)(local_a + ic)] = sh.ao_offset + ic;
            }
        }
        if (active) {
            const double dx = px_x - sh.center[0];
            const double dy = px_y - sh.center[1];
            const double dz = px_z - sh.center[2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            bool eval_sh = (!pt_zero && r2 <= sh.r2_cutoff);
            double r0 = 0.0, r1 = 0.0;
            if (eval_sh) {
                for (int pi = 0; pi < sh.n_prims; ++pi) {
                    const AoPrimGpu& pr = prims[sh.prim_start + pi];
                    const double e = pr.weighted_norm * exp(-pr.exponent * r2);
                    r0 += e;
                    r1 -= 2.0 * pr.exponent * e;
                }
                if (fabs(r0) < 1e-18 && fabs(r1) < 1e-18) eval_sh = false;
            }
            for (int ic = 0; ic < n_funcs; ++ic) {
                double out_phi = 0.0;
                double out_z = 0.0;
                if (eval_sh) {
                    const AoCompGpu& cp = comps[sh.comp_start + ic];
                    double px, dpx, py, dpy, pz, dpz;
                    pow_d0_d1_dev(dx, cp.lx, px, dpx);
                    pow_d0_d1_dev(dy, cp.ly, py, dpy);
                    pow_d0_d1_dev(dz, cp.lz, pz, dpz);
                    const double m = px * py * pz;
                    const double val = cp.scale * m * r0;
                    const double gx = cp.scale * (dpx * py * pz * r0 + m * dx * r1);
                    const double gy = cp.scale * (px * dpy * pz * r0 + m * dy * r1);
                    const double gz = cp.scale * (px * py * dpz * r0 + m * dz * r1);
                    if (fabs(val) > 1e-16 || fabs(gx) > 1e-16 || fabs(gy) > 1e-16 || fabs(gz) > 1e-16) {
                        out_phi = val;
                        out_z = w_vrho * val + wu_x * gx + wu_y * gy + wu_z * gz;
                    }
                }
                size_t idx = meta.mat_offset + (size_t)(local_a + ic) * (size_t)B + (size_t)lg;
                phi_buf[idx] = out_phi;
                z_buf[idx] = out_z;
            }
        }
        local_a += n_funcs;
    }
}


extern "C" __global__ void vxc_accum_batch_syr2k_kernel(
    const VxcBatchAccumMeta* __restrict__ metas,
    const VxcTileItem* __restrict__ tiles,
    const int* __restrict__ ao_mu_buf,
    const double* __restrict__ phi_buf,
    const double* __restrict__ z_buf,
    double* __restrict__ v_xc_out,
    int n_tiles,
    int n_ao
) {
    const int tid_blk = (int)blockIdx.x;
    if (tid_blk >= n_tiles) return;
    const VxcTileItem tile = tiles[tid_blk];
    const VxcBatchAccumMeta meta = metas[tile.cb];
    const int M = meta.m_ao;
    const int B = meta.pt_count;
    const int i0 = tile.i0;
    const int j0 = tile.j0;
    const int tx = (int)threadIdx.x;
    const int ty = (int)threadIdx.y;

    __shared__ int s_mui[16];
    __shared__ int s_muj[16];
    __shared__ float s_phi_ih[16][33];
    __shared__ float s_phi_il[16][33];
    __shared__ float s_z_ih[16][33];
    __shared__ float s_z_il[16][33];
    __shared__ float s_phi_jh[16][33];
    __shared__ float s_phi_jl[16][33];
    __shared__ float s_z_jh[16][33];
    __shared__ float s_z_jl[16][33];

    if (ty == 0) {
        s_mui[tx] = (i0 + tx < M) ? ao_mu_buf[(size_t)meta.ao_offset + (size_t)(i0 + tx)] : -1;
    }
    if (ty == 1) {
        s_muj[tx] = (j0 + tx < M) ? ao_mu_buf[(size_t)meta.ao_offset + (size_t)(j0 + tx)] : -1;
    }

    const double* phi_b = phi_buf + meta.mat_offset;
    const double* z_b = z_buf + meta.mat_offset;
    double acc = 0.0;
    const bool diag_tile = (i0 == j0);

    for (int g0 = 0; g0 < B; g0 += 32) {
        const int gi = i0 + ty;
        const int k1 = g0 + tx;
        const int k2 = k1 + 16;
        if (gi < M) {
            const double* p_row = phi_b + (size_t)gi * (size_t)B;
            const double* z_row = z_b + (size_t)gi * (size_t)B;
            const double p1 = (k1 < B) ? p_row[k1] : 0.0;
            const double p2 = (k2 < B) ? p_row[k2] : 0.0;
            const double z1 = (k1 < B) ? z_row[k1] : 0.0;
            const double z2 = (k2 < B) ? z_row[k2] : 0.0;
            const float p1h = (float)p1, p2h = (float)p2, z1h = (float)z1, z2h = (float)z2;
            s_phi_ih[ty][tx] = p1h; s_phi_il[ty][tx] = (float)(p1 - (double)p1h);
            s_phi_ih[ty][tx + 16] = p2h; s_phi_il[ty][tx + 16] = (float)(p2 - (double)p2h);
            s_z_ih[ty][tx] = z1h; s_z_il[ty][tx] = (float)(z1 - (double)z1h);
            s_z_ih[ty][tx + 16] = z2h; s_z_il[ty][tx + 16] = (float)(z2 - (double)z2h);
        } else {
            s_phi_ih[ty][tx] = 0.0f; s_phi_il[ty][tx] = 0.0f;
            s_phi_ih[ty][tx + 16] = 0.0f; s_phi_il[ty][tx + 16] = 0.0f;
            s_z_ih[ty][tx] = 0.0f; s_z_il[ty][tx] = 0.0f;
            s_z_ih[ty][tx + 16] = 0.0f; s_z_il[ty][tx + 16] = 0.0f;
        }
        if (!diag_tile) {
            const int gj = j0 + ty;
            if (gj < M) {
                const double* p_row = phi_b + (size_t)gj * (size_t)B;
                const double* z_row = z_b + (size_t)gj * (size_t)B;
                const double p1 = (k1 < B) ? p_row[k1] : 0.0;
                const double p2 = (k2 < B) ? p_row[k2] : 0.0;
                const double z1 = (k1 < B) ? z_row[k1] : 0.0;
                const double z2 = (k2 < B) ? z_row[k2] : 0.0;
                const float p1h = (float)p1, p2h = (float)p2, z1h = (float)z1, z2h = (float)z2;
                s_phi_jh[ty][tx] = p1h; s_phi_jl[ty][tx] = (float)(p1 - (double)p1h);
                s_phi_jh[ty][tx + 16] = p2h; s_phi_jl[ty][tx + 16] = (float)(p2 - (double)p2h);
                s_z_jh[ty][tx] = z1h; s_z_jl[ty][tx] = (float)(z1 - (double)z1h);
                s_z_jh[ty][tx + 16] = z2h; s_z_jl[ty][tx + 16] = (float)(z2 - (double)z2h);
            } else {
                s_phi_jh[ty][tx] = 0.0f; s_phi_jl[ty][tx] = 0.0f;
                s_phi_jh[ty][tx + 16] = 0.0f; s_phi_jl[ty][tx + 16] = 0.0f;
                s_z_jh[ty][tx] = 0.0f; s_z_jl[ty][tx] = 0.0f;
                s_z_jh[ty][tx + 16] = 0.0f; s_z_jl[ty][tx + 16] = 0.0f;
            }
        }
        __syncthreads();

        const int li = i0 + ty;
        const int lj = j0 + tx;
        if (li < M && lj <= li) {
            const int k_end = (B - g0 < 32) ? (B - g0) : 32;
            const float* pih = &s_phi_ih[ty][0];
            const float* pil = &s_phi_il[ty][0];
            const float* zih = &s_z_ih[ty][0];
            const float* zil = &s_z_il[ty][0];
            const float* pjh = diag_tile ? &s_phi_ih[tx][0] : &s_phi_jh[tx][0];
            const float* pjl = diag_tile ? &s_phi_il[tx][0] : &s_phi_jl[tx][0];
            const float* zjh = diag_tile ? &s_z_ih[tx][0] : &s_z_jh[tx][0];
            const float* zjl = diag_tile ? &s_z_il[tx][0] : &s_z_jl[tx][0];
            float ah = 0.0f, al = 0.0f;
            for (int k = 0; k < k_end; ++k) {
                df_fma(zih[k], zil[k], pjh[k], pjl[k], ah, al);
                df_fma(pih[k], pil[k], zjh[k], zjl[k], ah, al);
            }
            acc += (double)ah + (double)al;
        }
        __syncthreads();
    }

    const int li = i0 + ty;
    const int lj = j0 + tx;
    if (li < M && lj <= li && acc != 0.0) {
        const int mu_i = s_mui[ty];
        const int mu_j = s_muj[tx];
        if (mu_i >= 0 && mu_j >= 0) {
            const int r = (mu_i >= mu_j) ? mu_i : mu_j;
            const int c = (mu_i >= mu_j) ? mu_j : mu_i;
            atomicAdd(&v_xc_out[(size_t)r * (size_t)n_ao + (size_t)c], acc);
        }
    }
}

extern "C" __global__ void vxc_accum_batch_tau_kernel(
    const VxcBatchAccumMeta* __restrict__ metas,
    const VxcTileItem* __restrict__ tiles,
    const int* __restrict__ ao_mu_buf,
    const double* __restrict__ gx_buf,
    const double* __restrict__ gy_buf,
    const double* __restrict__ gz_buf,
    const double* __restrict__ wv_tau_in,
    double* __restrict__ v_xc_out,
    int n_tiles,
    int n_ao
) {
    const int tid_blk = (int)blockIdx.x;
    if (tid_blk >= n_tiles) return;
    const VxcTileItem tile = tiles[tid_blk];
    const VxcBatchAccumMeta meta = metas[tile.cb];
    const int M = meta.m_ao;
    const int B = meta.pt_count;
    const int i0 = tile.i0;
    const int j0 = tile.j0;
    const int tx = (int)threadIdx.x;
    const int ty = (int)threadIdx.y;

    __shared__ int s_mui[16];
    __shared__ int s_muj[16];
    __shared__ double s_w[32];
    __shared__ double s_gi[16][33];
    __shared__ double s_gj[16][33];

    if (ty == 0) s_mui[tx] = (i0 + tx < M) ? ao_mu_buf[(size_t)meta.ao_offset + (size_t)(i0 + tx)] : -1;
    if (ty == 1) s_muj[tx] = (j0 + tx < M) ? ao_mu_buf[(size_t)meta.ao_offset + (size_t)(j0 + tx)] : -1;

    const double* bases[3] = {
        gx_buf + meta.mat_offset,
        gy_buf + meta.mat_offset,
        gz_buf + meta.mat_offset
    };
    double acc = 0.0;
    const bool diag_tile = (i0 == j0);
    const int gi = i0 + ty;
    const int gj = j0 + ty;

    for (int g0 = 0; g0 < B; g0 += 32) {
        const int k1 = g0 + tx;
        const int k2 = k1 + 16;
        if (ty == 0) {
            s_w[tx]      = (k1 < B) ? wv_tau_in[(size_t)(meta.pt_start + k1)] : 0.0;
            s_w[tx + 16] = (k2 < B) ? wv_tau_in[(size_t)(meta.pt_start + k2)] : 0.0;
        }
        const int k_end = (B - g0 < 32) ? (B - g0) : 32;
        for (int axis = 0; axis < 3; ++axis) {
            const double* ax_b = bases[axis];
            if (gi < M) {
                const double* row_i = ax_b + (size_t)gi * (size_t)B;
                s_gi[ty][tx]      = (k1 < B) ? row_i[k1] : 0.0;
                s_gi[ty][tx + 16] = (k2 < B) ? row_i[k2] : 0.0;
            } else {
                s_gi[ty][tx] = 0.0; s_gi[ty][tx + 16] = 0.0;
            }
            if (!diag_tile) {
                if (gj < M) {
                    const double* row_j = ax_b + (size_t)gj * (size_t)B;
                    s_gj[ty][tx]      = (k1 < B) ? row_j[k1] : 0.0;
                    s_gj[ty][tx + 16] = (k2 < B) ? row_j[k2] : 0.0;
                } else {
                    s_gj[ty][tx] = 0.0; s_gj[ty][tx + 16] = 0.0;
                }
            }
            __syncthreads();
            if (i0 + ty < M && j0 + tx < M && (!diag_tile || tx <= ty)) {
                const double* ri = &s_gi[ty][0];
                const double* rj = diag_tile ? &s_gi[tx][0] : &s_gj[tx][0];
                for (int k = 0; k < k_end; ++k) {
                    acc += s_w[k] * ri[k] * rj[k];
                }
            }
            __syncthreads();
        }
    }

    const int li = i0 + ty;
    const int lj = j0 + tx;
    if (li < M && lj <= li && acc != 0.0) {
        const int mu_i = s_mui[ty];
        const int mu_j = s_muj[tx];
        if (mu_i >= 0 && mu_j >= 0) {
            const int r = (mu_i >= mu_j) ? mu_i : mu_j;
            const int c = (mu_i >= mu_j) ? mu_j : mu_i;
            atomicAdd(&v_xc_out[(size_t)r * (size_t)n_ao + (size_t)c], acc);
        }
    }
}

extern "C" __global__ void vxc_accum_batch_tau_f32_kernel(
    const VxcBatchAccumMeta* __restrict__ metas,
    const VxcTileItem* __restrict__ tiles,
    const int* __restrict__ ao_mu_buf,
    const float* __restrict__ gx_buf,
    const float* __restrict__ gy_buf,
    const float* __restrict__ gz_buf,
    const double* __restrict__ wv_tau_in,
    double* __restrict__ v_xc_out,
    int n_tiles,
    int n_ao
) {
    const int tid_blk = (int)blockIdx.x;
    if (tid_blk >= n_tiles) return;
    const VxcTileItem tile = tiles[tid_blk];
    const VxcBatchAccumMeta meta = metas[tile.cb];
    const int M = meta.m_ao;
    const int B = meta.pt_count;
    const int i0 = tile.i0;
    const int j0 = tile.j0;
    const int tx = (int)threadIdx.x;
    const int ty = (int)threadIdx.y;

    __shared__ int s_mui[16];
    __shared__ int s_muj[16];
    __shared__ double s_w[32];
    __shared__ float s_gi[16][33];
    __shared__ float s_gj[16][33];

    if (ty == 0) s_mui[tx] = (i0 + tx < M) ? ao_mu_buf[(size_t)meta.ao_offset + (size_t)(i0 + tx)] : -1;
    if (ty == 1) s_muj[tx] = (j0 + tx < M) ? ao_mu_buf[(size_t)meta.ao_offset + (size_t)(j0 + tx)] : -1;

    const float* bases[3] = {
        gx_buf + meta.mat_offset,
        gy_buf + meta.mat_offset,
        gz_buf + meta.mat_offset
    };
    double acc = 0.0;
    const bool diag_tile = (i0 == j0);
    const int gi = i0 + ty;
    const int gj = j0 + ty;

    for (int g0 = 0; g0 < B; g0 += 32) {
        const int k1 = g0 + tx;
        const int k2 = k1 + 16;
        if (ty == 0) {
            s_w[tx]      = (k1 < B) ? wv_tau_in[(size_t)(meta.pt_start + k1)] : 0.0;
            s_w[tx + 16] = (k2 < B) ? wv_tau_in[(size_t)(meta.pt_start + k2)] : 0.0;
        }
        const int k_end = (B - g0 < 32) ? (B - g0) : 32;
        for (int axis = 0; axis < 3; ++axis) {
            const float* ax_b = bases[axis];
            if (gi < M) {
                const float* row_i = ax_b + (size_t)gi * (size_t)B;
                s_gi[ty][tx]      = (k1 < B) ? row_i[k1] : 0.0f;
                s_gi[ty][tx + 16] = (k2 < B) ? row_i[k2] : 0.0f;
            } else {
                s_gi[ty][tx] = 0.0f; s_gi[ty][tx + 16] = 0.0f;
            }
            if (!diag_tile) {
                if (gj < M) {
                    const float* row_j = ax_b + (size_t)gj * (size_t)B;
                    s_gj[ty][tx]      = (k1 < B) ? row_j[k1] : 0.0f;
                    s_gj[ty][tx + 16] = (k2 < B) ? row_j[k2] : 0.0f;
                } else {
                    s_gj[ty][tx] = 0.0f; s_gj[ty][tx + 16] = 0.0f;
                }
            }
            __syncthreads();
            if (i0 + ty < M && j0 + tx < M && (!diag_tile || tx <= ty)) {
                const float* ri = &s_gi[ty][0];
                const float* rj = diag_tile ? &s_gi[tx][0] : &s_gj[tx][0];
                for (int k = 0; k < k_end; ++k) {
                    acc += s_w[k] * (double)ri[k] * (double)rj[k];
                }
            }
            __syncthreads();
        }
    }

    const int li = i0 + ty;
    const int lj = j0 + tx;
    if (li < M && lj <= li && acc != 0.0) {
        const int mu_i = s_mui[ty];
        const int mu_j = s_muj[tx];
        if (mu_i >= 0 && mu_j >= 0) {
            const int r = (mu_i >= mu_j) ? mu_i : mu_j;
            const int c = (mu_i >= mu_j) ? mu_j : mu_i;
            atomicAdd(&v_xc_out[(size_t)r * (size_t)n_ao + (size_t)c], acc);
        }
    }
}

// Builds Z(m x B) directly from precomputed AO values/gradients (phi, gx, gy, gz)
// and TD-DFT adiabatic f_xc invariants [wk_rr, wk_rg, wk_gg, wu_iso, gs_x, gs_y, gs_z] per point.
extern "C" __global__ void fxc_build_z_from_ao_kernel(
    const VxcBatchAccumMeta* __restrict__ metas,
    const double* __restrict__ rg_in,
    const double* __restrict__ fxc_inv,
    const double* __restrict__ phi_buf,
    const double* __restrict__ gx_buf,
    const double* __restrict__ gy_buf,
    const double* __restrict__ gz_buf,
    double* __restrict__ z_buf,
    int is_gga
) {
    const int cb = (int)blockIdx.x;
    const int lg = (int)threadIdx.x;
    const VxcBatchAccumMeta meta = metas[cb];
    const int B = meta.pt_count;
    if (lg >= B) return;

    const int g = meta.pt_start + lg;
    const size_t rg_o = (size_t)g * 4;
    const size_t inv_o = (size_t)g * 7;
    const double eta = rg_in[rg_o];
    const double wk_rr = fxc_inv[inv_o];

    double half_wdv = 0.0;
    double wu_x = 0.0, wu_y = 0.0, wu_z = 0.0;
    if (is_gga) {
        const double xi_x = rg_in[rg_o + 1];
        const double xi_y = rg_in[rg_o + 2];
        const double xi_z = rg_in[rg_o + 3];
        const double wk_rg = fxc_inv[inv_o + 1];
        const double wk_gg = fxc_inv[inv_o + 2];
        const double wu_iso = fxc_inv[inv_o + 3];
        const double gsx = fxc_inv[inv_o + 4];
        const double gsy = fxc_inv[inv_o + 5];
        const double gsz = fxc_inv[inv_o + 6];
        const double sigma = gsx * xi_x + gsy * xi_y + gsz * xi_z;
        half_wdv = 0.5 * (wk_rr * eta + wk_rg * sigma);
        const double g_coeff = wk_rg * eta + wk_gg * sigma;
        wu_x = wu_iso * xi_x + g_coeff * gsx;
        wu_y = wu_iso * xi_y + g_coeff * gsy;
        wu_z = wu_iso * xi_z + g_coeff * gsz;
    } else {
        half_wdv = 0.5 * wk_rr * eta;
    }

    const int M = meta.m_ao;
    const size_t base = meta.mat_offset + (size_t)lg;
    for (int i = 0; i < M; ++i) {
        const size_t idx = base + (size_t)i * (size_t)B;
        if (is_gga) {
            z_buf[idx] = half_wdv * phi_buf[idx]
                       + wu_x * gx_buf[idx]
                       + wu_y * gy_buf[idx]
                       + wu_z * gz_buf[idx];
        } else {
            z_buf[idx] = half_wdv * phi_buf[idx];
        }
    }
}

__device__ __forceinline__ void fxc_eval_mgga_weights_dev(
    const int g,
    const double* __restrict__ rg_in,
    const double* __restrict__ tau_in,
    const double* __restrict__ fxc_inv,
    double& half_wdv,
    double& wu_x,
    double& wu_y,
    double& wu_z,
    double& half_wdv_tau
) {
    const size_t rg_o = (size_t)g * 4;
    const size_t inv_o = (size_t)g * 10;
    const double eta = rg_in[rg_o];
    const double xi_x = rg_in[rg_o + 1];
    const double xi_y = rg_in[rg_o + 2];
    const double xi_z = rg_in[rg_o + 3];
    const double theta = tau_in[g];
    const double wk_rr = fxc_inv[inv_o];
    const double wk_rg = fxc_inv[inv_o + 1];
    const double wk_gg = fxc_inv[inv_o + 2];
    const double wu_iso = fxc_inv[inv_o + 3];
    const double gsx = fxc_inv[inv_o + 4];
    const double gsy = fxc_inv[inv_o + 5];
    const double gsz = fxc_inv[inv_o + 6];
    const double wk_rt = fxc_inv[inv_o + 7];
    const double wk_gt = fxc_inv[inv_o + 8];
    const double wk_tt = fxc_inv[inv_o + 9];
    const double sigma = gsx * xi_x + gsy * xi_y + gsz * xi_z;
    half_wdv = 0.5 * (wk_rr * eta + wk_rg * sigma + wk_rt * theta);
    const double g_coeff = wk_rg * eta + wk_gg * sigma + wk_gt * theta;
    wu_x = wu_iso * xi_x + g_coeff * gsx;
    wu_y = wu_iso * xi_y + g_coeff * gsy;
    wu_z = wu_iso * xi_z + g_coeff * gsz;
    half_wdv_tau = 0.5 * (wk_rt * eta + wk_gt * sigma + wk_tt * theta);
}

extern "C" __global__ void fxc_build_z_mgga_from_ao_kernel(
    const VxcBatchAccumMeta* __restrict__ metas,
    const double* __restrict__ rg_in,
    const double* __restrict__ tau_in,
    const double* __restrict__ fxc_inv,
    const double* __restrict__ phi_buf,
    const double* __restrict__ gx_buf,
    const double* __restrict__ gy_buf,
    const double* __restrict__ gz_buf,
    double* __restrict__ z_buf,
    double* __restrict__ wv_tau_out
) {
    const int cb = (int)blockIdx.x;
    const int lg = (int)threadIdx.x;
    const VxcBatchAccumMeta meta = metas[cb];
    const int B = meta.pt_count;
    if (lg >= B) return;

    const int g = meta.pt_start + lg;
    double half_wdv, wu_x, wu_y, wu_z, half_wdv_tau;
    fxc_eval_mgga_weights_dev(g, rg_in, tau_in, fxc_inv, half_wdv, wu_x, wu_y, wu_z, half_wdv_tau);
    wv_tau_out[g] = half_wdv_tau;

    const int M = meta.m_ao;
    const size_t base = meta.mat_offset + (size_t)lg;
    for (int i = 0; i < M; ++i) {
        const size_t idx = base + (size_t)i * (size_t)B;
        z_buf[idx] = half_wdv * phi_buf[idx]
                   + wu_x * gx_buf[idx]
                   + wu_y * gy_buf[idx]
                   + wu_z * gz_buf[idx];
    }
}

// FP32-storage / FP64-accumulate variants for TD-DFT f_xc batch contraction (64x FP32 throughput on consumer GPUs).

// ============================================================================
// GPU-resident RKS local XC functional evaluator (all 9 XcFunctional variants)
// Matches crates/calchem-dft/src/xc.rs in FP64, eliminating D2H/H2D round-trips.
// ============================================================================

struct XcPointDev {
    double f_xc;
    double v_rho_a;
    double v_gamma_aa;
    double v_gamma_ab;
};

__device__ __forceinline__ void xc_slater_one_dev(double rho_s, double& f, double& v) {
    if (rho_s < 1e-18) { f = 0.0; v = 0.0; return; }
    const double cx = 0.75 * cbrt(6.0 / 3.14159265358979323846);
    const double r13 = cbrt(rho_s);
    f = -cx * rho_s * r13;
    v = -(4.0 / 3.0) * cx * r13;
}

__device__ __forceinline__ void xc_vwn_channel_dev(double x, double a, double x0, double b, double c, double& eps, double& rs_deps) {
    const double xx = x * x + b * x + c;
    const double xx0 = x0 * x0 + b * x0 + c;
    const double q = sqrt(4.0 * c - b * b);
    const double atan_term = atan(q / (2.0 * x + b));
    const double xm = x - x0;
    eps = a * (log(x * x / xx) + (2.0 * b / q) * atan_term
        - (b * x0 / xx0) * (log(xm * xm / xx) + (2.0 * (b + 2.0 * x0) / q) * atan_term));
    rs_deps = a * (c * xm - b * x * x0) / (xm * xx);
}

__device__ __forceinline__ void xc_vwn_rks_dev(double rho_s, bool rpa, double& f_xc, double& v_rho) {
    const double rho = 2.0 * rho_s;
    if (rho < 1e-18) { f_xc = 0.0; v_rho = 0.0; return; }
    const double rs = cbrt(3.0 / (4.0 * 3.14159265358979323846 * rho));
    const double x = sqrt(rs);
    double ep, rs_dep;
    if (rpa) {
        xc_vwn_channel_dev(x, 0.0310907, -0.409286, 13.0720, 42.7198, ep, rs_dep);
    } else {
        xc_vwn_channel_dev(x, 0.0310907, -0.10498, 3.72744, 12.9352, ep, rs_dep);
    }
    f_xc = rho * ep;
    v_rho = ep - (1.0 / 3.0) * rs_dep;
}

__device__ __forceinline__ void xc_b88_delta_one_dev(double rho_s, double g_ss, double& f, double& vr, double& vg) {
    if (rho_s < 1e-18) { f = 0.0; vr = 0.0; vg = 0.0; return; }
    const double BETA = 0.0042;
    const double r13 = cbrt(rho_s);
    const double r43 = rho_s * r13;
    const double s2 = fmax(g_ss, 0.0) / (r43 * r43);
    const double s = sqrt(s2);
    const double asinh_s = asinh(s);
    const double denom = 1.0 + 6.0 * BETA * s * asinh_s;
    const double g = -BETA * s2 / denom;
    const double h = -BETA * (2.0 + 6.0 * BETA * s * asinh_s - 6.0 * BETA * s2 / sqrt(1.0 + s2)) / (denom * denom);
    f = r43 * g;
    vr = (4.0 / 3.0) * r13 * (g - s2 * h);
    vg = 0.5 * h / r43;
}

__device__ __forceinline__ void xc_lyp_rks_dev(double r, double g, double& f_xc, double& vr, double& vgaa, double& vgab) {
    const double rho = 2.0 * r;
    if (rho < 1e-18) { f_xc = 0.0; vr = 0.0; vgaa = 0.0; vgab = 0.0; return; }
    const double A = 0.04918, B = 0.132, C = 0.2533, D = 0.349;
    const double r13 = 1.0 / cbrt(rho);
    const double den = 1.0 + D * r13;
    const double g0 = -4.0 * A / (rho * den);
    const double dg0 = -g0 * (1.0 + (2.0 / 3.0) * D * r13) / (rho * den);
    const double t0 = g0 * r * r;
    const double dt0 = dg0 * r * r + g0 * r;
    if (C * r13 > 500.0) {
        f_xc = t0; vr = dt0; vgaa = 0.0; vgab = 0.0; return;
    }
    const double rho2 = rho * rho;
    const double omega = exp(-C * r13) / den * (r13 * r13) / (rho2 * rho);
    const double delta = C * r13 + D * r13 / den;
    const double domega = omega * (delta - 11.0) / (3.0 * rho);
    const double ddelta = -(1.0 / 3.0) * (r13 / rho) * (C + D / (den * den));

    const double K0 = 36.46239897876477;
    const double rc = cbrt(r);
    const double r83 = (r * r) * (rc * rc);
    const double s_tf = 2.0 * K0 * r * r * r83;
    const double ds_tf = K0 * ((14.0 / 3.0) * r * r83);

    const double c_gam = r * r * (47.0 - 7.0 * delta) / 18.0 - (2.0 / 3.0) * rho2;
    const double dc_gam = r * (47.0 - 7.0 * delta) / 18.0 + r * r * (-7.0 * ddelta) / 18.0 - (4.0 / 3.0) * rho;

    const double q = r * r * r / rho;
    const double dq_aa = (2.0 * r * r * rho - r * r * r) / rho2;
    const double dq_bb = (r * r * rho - r * r * r) / rho2;
    const double e_same = -r * r * (2.5 - delta / 18.0) - ((delta - 11.0) / 9.0) * q + ((2.0 / 3.0) * rho2 - r * r);
    const double de_aa = -r * (2.5 - delta / 18.0) + r * r * (ddelta / 18.0) - (ddelta / 9.0) * q - ((delta - 11.0) / 9.0) * dq_aa + (4.0 / 3.0) * rho;
    const double de_bb = -r * (2.5 - delta / 18.0) + r * r * (ddelta / 18.0) - (ddelta / 9.0) * q - ((delta - 11.0) / 9.0) * dq_bb + (4.0 / 3.0) * rho - 2.0 * r;

    const double a_aa = c_gam + e_same;
    const double a_ab = 2.0 * c_gam;
    const double s = s_tf + (2.0 * a_aa + a_ab) * g;
    const double ds_dr = ds_tf + (4.0 * dc_gam + de_aa + de_bb) * g;

    const double ab = A * B;
    f_xc = t0 - ab * omega * s;
    vr = dt0 - ab * (domega * s + omega * ds_dr);
    vgaa = -ab * omega * a_aa;
    vgab = -ab * omega * a_ab;
}

__device__ __forceinline__ void xc_pw92_g_dev(double rs, double a, double alpha1, double b1, double b2, double b3, double b4, double& g, double& dg) {
    const double x = sqrt(rs);
    const double x2 = rs, x3 = x2 * x, x4 = x2 * x2;
    const double q0 = -2.0 * a * (1.0 + alpha1 * rs);
    const double q1 = 2.0 * a * (b1 * x + b2 * x2 + b3 * x3 + b4 * x4);
    const double dq1 = a * (b1 / x + 2.0 * b2 + 3.0 * b3 * x + 4.0 * b4 * x2);
    const double ln_t = log(1.0 + 1.0 / q1);
    g = q0 * ln_t;
    dg = -2.0 * a * alpha1 * ln_t - q0 * dq1 / (q1 * (q1 + 1.0));
}

__device__ __forceinline__ void xc_pbe_x_one_dev(double rho_s, double g_ss, double& f, double& vr, double& vg) {
    if (rho_s < 1e-18) { f = 0.0; vr = 0.0; vg = 0.0; return; }
    const double PI = 3.14159265358979323846;
    const double kappa = 0.804, mu = 0.2195149727645171;
    const double rho_u = 2.0 * rho_s;
    const double gam_u = 4.0 * fmax(g_ss, 0.0);
    const double cx_u = -0.75 * cbrt(3.0 / PI);
    const double r13 = cbrt(rho_u);
    const double r43 = rho_u * r13;
    const double ex_lda = cx_u * r43;
    const double kf = cbrt(3.0 * PI * PI * rho_u);
    const double denom_s2 = 4.0 * kf * kf * rho_u * rho_u;
    const double s2 = gam_u / denom_s2;
    const double one_p_ms = 1.0 + (mu / kappa) * s2;
    const double fx = 1.0 + kappa - kappa / one_p_ms;
    const double dfx = mu / (one_p_ms * one_p_ms);
    f = 0.5 * ex_lda * fx;
    vr = (4.0 / 3.0) * cx_u * r13 * fx + ex_lda * dfx * (-(8.0 / 3.0) * s2 / rho_u);
    vg = 2.0 * ex_lda * dfx / denom_s2;
}

__device__ __forceinline__ void xc_pbe_c_rks_dev(double rho_s, double g_ss, double& f_xc, double& vr, double& vgaa, double& vgab) {
    const double rho = 2.0 * rho_s;
    if (rho < 1e-18) { f_xc = 0.0; vr = 0.0; vgaa = 0.0; vgab = 0.0; return; }
    const double PI = 3.14159265358979323846;
    const double gamma_tot = fmax(4.0 * g_ss, 0.0);
    const double rs = cbrt(3.0 / (4.0 * PI * rho));
    const double drs_drho = -rs / (3.0 * rho);
    double e0, de0_drs;
    xc_pw92_g_dev(rs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294, e0, de0_drs);
    const double dec_drho = de0_drs * drs_drho;
    if (gamma_tot < 1e-36) {
        f_xc = rho * e0; vr = e0 + rho * dec_drho; vgaa = 0.0; vgab = 0.0; return;
    }
    const double beta_pbe = 0.06672455060314922;
    const double gamma_pbe = 0.0310906908696549;
    const double b0 = beta_pbe / gamma_pbe;
    const double c_t = (16.0 / PI) * cbrt(3.0 * PI * PI);
    const double rho73 = rho * rho * cbrt(rho);
    const double denom_t2 = c_t * rho73;
    const double t2 = gamma_tot / denom_t2;
    const double w = -e0 / gamma_pbe;
    double a_func = 0.0, da_dw = 0.0;
    if (w <= 100.0) {
        const double em1 = expm1(w);
        const double ew = exp(w);
        a_func = b0 / em1;
        da_dw = -a_func * ew / em1;
    }
    const double u = a_func * t2;
    const double d_poly = 1.0 + u + u * u;
    const double z_arg = 1.0 + b0 * t2 * (1.0 + u) / d_poly;
    const double ln_z = log(z_arg);
    const double h = gamma_pbe * ln_z;
    const double dz_dt2 = b0 * (1.0 + 2.0 * u) / (d_poly * d_poly);
    const double dz_da = -b0 * t2 * t2 * u * (2.0 + u) / (d_poly * d_poly);
    const double dh_dt2 = gamma_pbe * dz_dt2 / z_arg;
    const double dh_dw = gamma_pbe * (dz_da * da_dw) / z_arg;
    const double dh_drho = dh_dt2 * (-(7.0 / 3.0) * t2 / rho) + dh_dw * (-dec_drho / gamma_pbe);
    f_xc = rho * (e0 + h);
    vr = (e0 + h) + rho * (dec_drho + dh_drho);
    const double vg_tot = rho * dh_dt2 / denom_t2;
    vgaa = vg_tot;
    vgab = 2.0 * vg_tot;
}

__device__ __forceinline__ void xc_cam_atten_dev(double a, double& f_out, double& df_out) {
    const double sqrt_pi = 1.7724538509055160273;
    if (a < 1e-5) {
        double f = 1.0 - (8.0 / 3.0) * a * sqrt_pi + 8.0 * a * a;
        f_out = fmin(fmax(f, 0.0), 1.0);
        df_out = -(8.0 / 3.0) * sqrt_pi + 16.0 * a;
        return;
    }
    if (a >= 2.0) {
        const double z = 1.0 / (a * a);
        const double c[6] = {
            1.0 / 36.0, -1.0 / 960.0, 1.0 / 26880.0,
            -1.0 / 829440.0, 1.0 / 28385280.0, -1.0 / 1073479680.0
        };
        double f = 0.0, df = 0.0, pwr = z;
        for (int k = 0; k < 6; ++k) {
            f += c[k] * pwr;
            df -= (double)(2 * (k + 1)) * c[k] * pwr / a;
            pwr *= z;
        }
        f_out = f; df_out = df; return;
    }
    const double a2 = a * a, a3 = a2 * a;
    const double erf_val = erf(0.5 / a);
    const double exp_val = exp(-0.25 / a2);
    const double bracket = sqrt_pi * erf_val + (2.0 * a - 4.0 * a3) * exp_val - 3.0 * a + 4.0 * a3;
    const double f_atten = 1.0 - (8.0 / 3.0) * a * bracket;
    const double d_bracket = -3.0 + 12.0 * a2 * (1.0 - exp_val);
    f_out = fmin(fmax(f_atten, 0.0), 1.0);
    df_out = -(8.0 / 3.0) * (bracket + a * d_bracket);
}

__device__ __forceinline__ void xc_b97_poly_dev(double gp, const double c[5], double x2, double& g, double& dg) {
    const double gx2 = gp * fmax(x2, 0.0);
    const double denom = 1.0 + gx2;
    const double u = gx2 / denom;
    const double du = gp / (denom * denom);
    g = c[0] + u * (c[1] + u * (c[2] + u * (c[3] + u * c[4])));
    const double dg_du = c[1] + u * (2.0 * c[2] + u * (3.0 * c[3] + 4.0 * u * c[4]));
    dg = dg_du * du;
}

__device__ __forceinline__ void xc_pw92_lsda_c_dev(double ra, double rb, double& f_out, double& vra, double& vrb) {
    const double rho = ra + rb;
    if (rho < 1e-18) { f_out = 0.0; vra = 0.0; vrb = 0.0; return; }
    const double PI = 3.14159265358979323846;
    const double rs = cbrt(3.0 / (4.0 * PI * rho));
    const double drs_drho = -rs / (3.0 * rho);
    const double zeta = fmin(fmax((ra - rb) / rho, -1.0), 1.0);
    double e0, de0, e1, de1, mac, dmac;
    xc_pw92_g_dev(rs, 0.0310907, 0.21370, 7.5957, 3.5876, 1.6382, 0.49294, e0, de0);
    xc_pw92_g_dev(rs, 0.01554535, 0.20548, 14.1189, 6.1977, 3.3662, 0.62517, e1, de1);
    xc_pw92_g_dev(rs, 0.0168869, 0.11125, 10.357, 3.6231, 0.88026, 0.49671, mac, dmac);
    const double ac = -mac, dac = -dmac;
    const double cbrt2_m1 = cbrt(2.0) - 1.0;
    const double denom = 2.0 * cbrt2_m1;
    const double fdd0 = 4.0 / (9.0 * cbrt2_m1);
    const double zp = fmax(1.0 + zeta, 0.0), zm = fmax(1.0 - zeta, 0.0);
    const double zp13 = cbrt(zp), zm13 = cbrt(zm);
    const double fz = (zp * zp13 + zm * zm13 - 2.0) / denom;
    const double dfz = (4.0 / (3.0 * denom)) * (zp13 - zm13);
    const double z2 = zeta * zeta, z3 = z2 * zeta, z4 = z2 * z2, omz4 = 1.0 - z4;
    const double inv_fdd0 = 1.0 / fdd0;
    const double ec = e0 + ac * fz * inv_fdd0 * omz4 + (e1 - e0) * fz * z4;
    const double dec_drs = de0 + dac * fz * inv_fdd0 * omz4 + (de1 - de0) * fz * z4;
    const double dec_drho = dec_drs * drs_drho;
    const double dec_dzeta = ac * inv_fdd0 * (dfz * omz4 - 4.0 * z3 * fz) + (e1 - e0) * (dfz * z4 + 4.0 * z3 * fz);
    f_out = rho * ec;
    vra = ec + rho * dec_drho + (1.0 - zeta) * dec_dzeta;
    vrb = ec + rho * dec_drho - (1.0 + zeta) * dec_dzeta;
}

__device__ __forceinline__ XcPointDev eval_xc_rks_dev(int func_id, double rho_s, double g_ss) {
    XcPointDev out{0.0, 0.0, 0.0, 0.0};
    if (2.0 * rho_s < 1e-18) return out;
    const double PI = 3.14159265358979323846;

    if (func_id == 0) { // Svwn5
        double fs, vs, fc, vc;
        xc_slater_one_dev(rho_s, fs, vs);
        xc_vwn_rks_dev(rho_s, false, fc, vc);
        out.f_xc = 2.0 * fs + fc;
        out.v_rho_a = vs + vc;
    } else if (func_id == 1) { // Blyp
        double fs, vs, fb, vrb, vgb, fc, vrc, vgaa_c, vgab_c;
        xc_slater_one_dev(rho_s, fs, vs);
        xc_b88_delta_one_dev(rho_s, g_ss, fb, vrb, vgb);
        xc_lyp_rks_dev(rho_s, g_ss, fc, vrc, vgaa_c, vgab_c);
        out.f_xc = 2.0 * (fs + fb) + fc;
        out.v_rho_a = vs + vrb + vrc;
        out.v_gamma_aa = vgb + vgaa_c;
        out.v_gamma_ab = vgab_c;
    } else if (func_id == 2 || func_id == 5) { // Pbe (2) or Pbe0 (5)
        const double x_sc = (func_id == 5) ? 0.75 : 1.0;
        double fx, vrx, vgx, fc, vrc, vgaa_c, vgab_c;
        xc_pbe_x_one_dev(rho_s, g_ss, fx, vrx, vgx);
        xc_pbe_c_rks_dev(rho_s, g_ss, fc, vrc, vgaa_c, vgab_c);
        out.f_xc = x_sc * 2.0 * fx + fc;
        out.v_rho_a = x_sc * vrx + vrc;
        out.v_gamma_aa = x_sc * vgx + vgaa_c;
        out.v_gamma_ab = vgab_c;
    } else if (func_id == 3 || func_id == 4) { // B3lyp (3, RPA) or B3lyp5 (4, VWN5)
        double fs, vs, fb, vrb, vgb, fv, vv, fl, vl, vgaa_l, vgab_l;
        xc_slater_one_dev(rho_s, fs, vs);
        xc_b88_delta_one_dev(rho_s, g_ss, fb, vrb, vgb);
        xc_vwn_rks_dev(rho_s, func_id == 3, fv, vv);
        xc_lyp_rks_dev(rho_s, g_ss, fl, vl, vgaa_l, vgab_l);
        out.f_xc = 0.80 * 2.0 * fs + 0.72 * 2.0 * fb + 0.19 * fv + 0.81 * fl;
        out.v_rho_a = 0.80 * vs + 0.72 * vrb + 0.19 * vv + 0.81 * vl;
        out.v_gamma_aa = 0.72 * vgb + 0.81 * vgaa_l;
        out.v_gamma_ab = 0.81 * vgab_l;
    } else if (func_id == 6) { // CamB3lyp
        double fs, vs, fb, vrb, vgb;
        xc_slater_one_dev(rho_s, fs, vs);
        xc_b88_delta_one_dev(rho_s, g_ss, fb, vrb, vgb);
        const double fx_tot = fs + fb;
        const double vr_tot = vs + vrb;
        const double vg_tot = vgb;
        const double r13 = cbrt(rho_s);
        const double r43 = rho_s * r13;
        const double k_b88 = -fx_tot / r43;
        double fx = 0.0, vrx = 0.0, vgx = 0.0;
        if (k_b88 > 1e-30 && fx_tot < -1e-30 && isfinite(k_b88)) {
            const double k_f = sqrt(9.0 * PI / (2.0 * k_b88)) * r13;
            const double a = 0.33 / (2.0 * k_f);
            double f_at, df_at;
            xc_cam_atten_dev(a, f_at, df_at);
            const double w = 0.35 + 0.46 * f_at;
            const double dw_da = 0.46 * df_at;
            const double da_dr = a * (0.5 * vr_tot / fx_tot - 1.0 / rho_s);
            const double da_dg = 0.5 * a * vg_tot / fx_tot;
            fx = w * fx_tot;
            vrx = w * vr_tot + dw_da * da_dr * fx_tot;
            vgx = w * vg_tot + dw_da * da_dg * fx_tot;
        }
        double fv, vv, fl, vl, vgaa_l, vgab_l;
        xc_vwn_rks_dev(rho_s, false, fv, vv);
        xc_lyp_rks_dev(rho_s, g_ss, fl, vl, vgaa_l, vgab_l);
        out.f_xc = 2.0 * fx + 0.19 * fv + 0.81 * fl;
        out.v_rho_a = vrx + 0.19 * vv + 0.81 * vl;
        out.v_gamma_aa = vgx + 0.81 * vgaa_l;
        out.v_gamma_ab = 0.81 * vgab_l;
    } else if (func_id == 7 || func_id == 8) { // Wb97x (7) or Wb97xd (8)
        const double omega = (func_id == 7) ? 0.30 : 0.20;
        const double c_ex_7[5] = {0.842294, 0.726479, 1.04760, -5.70635, 13.2794};
        const double c_ss_7[5] = {1.0, -4.33879, 18.2308, -31.7430, 17.2901};
        const double c_os_7[5] = {1.0, 2.37031, -11.3995, 6.58405, -3.78132};
        const double c_ex_8[5] = {0.777964, 0.661160, 0.574541, -5.25671, 11.6386};
        const double c_ss_8[5] = {1.0, -6.90539, 31.3343, -51.0533, 26.4423};
        const double c_os_8[5] = {1.0, 1.79413, -12.0477, 14.0847, -8.50809};
        const double* c_ex = (func_id == 7) ? c_ex_7 : c_ex_8;
        const double* c_ss = (func_id == 7) ? c_ss_7 : c_ss_8;
        const double* c_os = (func_id == 7) ? c_os_7 : c_os_8;

        double fs, vs;
        xc_slater_one_dev(rho_s, fs, vs);
        const double r13 = cbrt(rho_s);
        const double r43 = rho_s * r13;
        const double r83 = r43 * r43;
        const double k_f = cbrt(6.0 * PI * PI * rho_s);
        const double a = omega / (2.0 * k_f);
        double f_at, df_at;
        xc_cam_atten_dev(a, f_at, df_at);
        const double f_sr = fs * f_at;
        const double v_sr = vs * f_at + fs * df_at * (-a / (3.0 * rho_s));
        const double x2 = fmax(g_ss, 0.0) / r83;
        const double dx2_dr = -(8.0 / 3.0) * x2 / rho_s;
        const double dx2_dg = 1.0 / r83;
        double gx, dgx;
        xc_b97_poly_dev(0.004, c_ex, x2, gx, dgx);
        const double fx = f_sr * gx;
        const double vrx = v_sr * gx + f_sr * dgx * dx2_dr;
        const double vgx = f_sr * dgx * dx2_dg;

        double fc_tot, vt_a, vt_b, fc_pa, v_pa, _unused;
        xc_pw92_lsda_c_dev(rho_s, rho_s, fc_tot, vt_a, vt_b);
        xc_pw92_lsda_c_dev(rho_s, 0.0, fc_pa, v_pa, _unused);
        const double fc_perp = fc_tot - 2.0 * fc_pa;
        const double v_perp = vt_a - v_pa;
        double g_ss_p, dg_ss_p, g_ab_p, dg_ab_p;
        xc_b97_poly_dev(0.2, c_ss, x2, g_ss_p, dg_ss_p);
        xc_b97_poly_dev(0.006, c_os, x2, g_ab_p, dg_ab_p);
        const double fc = 2.0 * fc_pa * g_ss_p + fc_perp * g_ab_p;
        const double vrc = v_pa * g_ss_p + fc_pa * dg_ss_p * dx2_dr + v_perp * g_ab_p + fc_perp * dg_ab_p * 0.5 * dx2_dr;
        const double vgc = fc_pa * dg_ss_p * dx2_dg + fc_perp * dg_ab_p * 0.5 * dx2_dg;
        out.f_xc = 2.0 * fx + fc;
        out.v_rho_a = vrx + vrc;
        out.v_gamma_aa = vgx + vgc;
        out.v_gamma_ab = 0.0;
    }
    return out;
}

extern "C" __global__ void vxc_eval_local_xc_rks_kernel(
    const double* __restrict__ rg_in,
    const double* __restrict__ weights,
    double* __restrict__ wv_out,
    double* __restrict__ d_exc_out,
    int pt0,
    int pt_cnt,
    int func_id
) {
    __shared__ double s_e[256];
    const int tid = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    double e_pt = 0.0;
    if (tid < pt_cnt) {
        const int g = pt0 + tid;
        const size_t o = (size_t)g * 4;
        const double rt = rg_in[o];
        if (rt < 1e-18) {
            wv_out[o] = 0.0;
            wv_out[o + 1] = 0.0;
            wv_out[o + 2] = 0.0;
            wv_out[o + 3] = 0.0;
        } else {
            const double w = weights[g];
            const double gx = rg_in[o + 1];
            const double gy = rg_in[o + 2];
            const double gz = rg_in[o + 3];
            const double rho_s = 0.5 * rt;
            const double g_ss = 0.25 * (gx * gx + gy * gy + gz * gz);
            const XcPointDev xc = eval_xc_rks_dev(func_id, rho_s, g_ss);
            const double ep = w * xc.f_xc;
            const double v0 = 0.5 * w * xc.v_rho_a;
            const double wu = w * (xc.v_gamma_aa + 0.5 * xc.v_gamma_ab);
            const double vx = wu * gx;
            const double vy = wu * gy;
            const double vz = wu * gz;
            if (isfinite(ep) && isfinite(v0) && isfinite(vx) && isfinite(vy) && isfinite(vz)) {
                e_pt = ep;
                wv_out[o] = v0;
                wv_out[o + 1] = vx;
                wv_out[o + 2] = vy;
                wv_out[o + 3] = vz;
            } else {
                wv_out[o] = 0.0;
                wv_out[o + 1] = 0.0;
                wv_out[o + 2] = 0.0;
                wv_out[o + 3] = 0.0;
            }
        }
    }
    s_e[threadIdx.x] = e_pt;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if ((int)threadIdx.x < stride) {
            s_e[threadIdx.x] += s_e[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0 && s_e[0] != 0.0) {
        atomicAdd(d_exc_out, s_e[0]);
    }
}

// ============================================================================
// GPU-resident RKS Meta-GGA (func_id 9=r2SCAN, 10=M06-2X, 11=TPSS, 12=TPSSh)
// Stack-allocated 3-variable 1-jet (Jet3) matching crates/calchem-dft/src/mgga.rs
// ============================================================================

struct Jet3 {
    double f;
    double g0;
    double g1;
    double g2;
};

__device__ __forceinline__ Jet3 j3_const(double v) { return Jet3{v, 0.0, 0.0, 0.0}; }
__device__ __forceinline__ Jet3 j3_var(double v, int idx) {
    return Jet3{v, idx == 0 ? 1.0 : 0.0, idx == 1 ? 1.0 : 0.0, idx == 2 ? 1.0 : 0.0};
}
__device__ __forceinline__ Jet3 operator+(const Jet3& a, const Jet3& b) {
    return Jet3{a.f + b.f, a.g0 + b.g0, a.g1 + b.g1, a.g2 + b.g2};
}
__device__ __forceinline__ Jet3 operator-(const Jet3& a, const Jet3& b) {
    return Jet3{a.f - b.f, a.g0 - b.g0, a.g1 - b.g1, a.g2 - b.g2};
}
__device__ __forceinline__ Jet3 operator-(const Jet3& a) {
    return Jet3{-a.f, -a.g0, -a.g1, -a.g2};
}
__device__ __forceinline__ Jet3 operator*(const Jet3& a, const Jet3& b) {
    return Jet3{
        a.f * b.f,
        a.f * b.g0 + a.g0 * b.f,
        a.f * b.g1 + a.g1 * b.f,
        a.f * b.g2 + a.g2 * b.f
    };
}
__device__ __forceinline__ Jet3 j3_scale(const Jet3& a, double s) {
    return Jet3{a.f * s, a.g0 * s, a.g1 * s, a.g2 * s};
}
__device__ __forceinline__ Jet3 j3_add_const(const Jet3& a, double c) {
    return Jet3{a.f + c, a.g0, a.g1, a.g2};
}
__device__ __forceinline__ Jet3 j3_chain(const Jet3& a, double d0, double d1) {
    return Jet3{d0, d1 * a.g0, d1 * a.g1, d1 * a.g2};
}
__device__ __forceinline__ Jet3 j3_recip(const Jet3& a) {
    const double inv = 1.0 / a.f;
    return j3_chain(a, inv, -inv * inv);
}
__device__ __forceinline__ Jet3 operator/(const Jet3& a, const Jet3& b) {
    return a * j3_recip(b);
}
__device__ __forceinline__ Jet3 j3_sqrt(const Jet3& a) {
    const double r = sqrt(a.f);
    return j3_chain(a, r, 0.5 / r);
}
__device__ __forceinline__ Jet3 j3_cbrt(const Jet3& a) {
    const double c = cbrt(a.f);
    return j3_chain(a, c, 1.0 / (3.0 * c * c));
}
__device__ __forceinline__ Jet3 j3_pow_43(const Jet3& a) { return a * j3_cbrt(a); }
__device__ __forceinline__ Jet3 j3_pow_53(const Jet3& a) {
    const Jet3 c = j3_cbrt(a);
    return a * c * c;
}
__device__ __forceinline__ Jet3 j3_pow_83(const Jet3& a) {
    const Jet3 p = j3_pow_43(a);
    return p * p;
}
__device__ __forceinline__ Jet3 j3_exp(const Jet3& a) {
    const double e = exp(a.f);
    return j3_chain(a, e, e);
}
__device__ __forceinline__ Jet3 j3_expm1(const Jet3& a) {
    const double e = exp(a.f);
    return j3_chain(a, expm1(a.f), e);
}
__device__ __forceinline__ Jet3 j3_ln(const Jet3& a) {
    return j3_chain(a, log(a.f), 1.0 / a.f);
}
__device__ __forceinline__ Jet3 j3_ln_1p(const Jet3& a) {
    return j3_chain(a, log1p(a.f), 1.0 / (1.0 + a.f));
}

__device__ __forceinline__ Jet3 j3_pw92_g(const Jet3& rs, bool polarized) {
    const double a = polarized ? 0.01554535 : 0.0310907;
    const double alpha1 = polarized ? 0.20548 : 0.21370;
    const double b1 = polarized ? 14.1189 : 7.5957;
    const double b2 = polarized ? 6.1977 : 3.5876;
    const double b3 = polarized ? 3.3662 : 1.6382;
    const double b4 = polarized ? 0.62517 : 0.49294;
    const Jet3 x = j3_sqrt(rs);
    const Jet3 x2 = rs;
    const Jet3 x3 = x2 * x;
    const Jet3 x4 = x2 * x2;
    const Jet3 q0 = j3_scale(j3_add_const(j3_scale(rs, alpha1), 1.0), -2.0 * a);
    const Jet3 q1 = j3_scale(j3_scale(x, b1) + j3_scale(x2, b2) + j3_scale(x3, b3) + j3_scale(x4, b4), 2.0 * a);
    return q0 * j3_ln(j3_add_const(j3_recip(q1), 1.0));
}

__device__ __forceinline__ void j3_pw92_g_and_drs(const Jet3& rs, Jet3& g_out, Jet3& dg_out) {
    const double a = 0.0310907, alpha1 = 0.21370, b1 = 7.5957, b2 = 3.5876, b3 = 1.6382, b4 = 0.49294;
    const Jet3 x = j3_sqrt(rs);
    const Jet3 x2 = rs, x3 = x2 * x, x4 = x2 * x2;
    const Jet3 q0 = j3_scale(j3_add_const(j3_scale(rs, alpha1), 1.0), -2.0 * a);
    const Jet3 q1 = j3_scale(j3_scale(x, b1) + j3_scale(x2, b2) + j3_scale(x3, b3) + j3_scale(x4, b4), 2.0 * a);
    const Jet3 dq1 = j3_scale(j3_scale(j3_recip(x), b1) + j3_const(2.0 * b2) + j3_scale(x, 3.0 * b3) + j3_scale(x2, 4.0 * b4), a);
    const Jet3 ln_term = j3_ln(j3_add_const(j3_recip(q1), 1.0));
    g_out = q0 * ln_term;
    dg_out = j3_scale(ln_term, -2.0 * a * alpha1) - (q0 * dq1) / (q1 * j3_add_const(q1, 1.0));
}

__device__ __forceinline__ Jet3 j3_pbe_x_one_spin(const Jet3& rho_s, const Jet3& gamma_ss) {
    const double PI = 3.14159265358979323846;
    const double kappa = 0.804, mu = 0.2195149727645171;
    const Jet3 n = j3_scale(rho_s, 2.0);
    const Jet3 gam_n = j3_scale(gamma_ss, 4.0);
    const double cx_u = -0.75 * cbrt(3.0 / PI);
    const Jet3 ex_lda = j3_scale(j3_pow_43(n), cx_u);
    const double c_k = pow(3.0 * PI * PI, 2.0 / 3.0);
    const Jet3 s2 = gam_n / j3_scale(j3_pow_83(n), 4.0 * c_k);
    const Jet3 fx = j3_add_const(j3_scale(s2 / j3_add_const(s2, kappa / mu), kappa), 1.0);
    return j3_scale(ex_lda * fx, 0.5);
}

__device__ __forceinline__ Jet3 j3_pbe_c_cs(const Jet3& rho_s, const Jet3& gamma_ss) {
    const double PI = 3.14159265358979323846;
    const Jet3 rho = j3_scale(rho_s, 2.0);
    if (rho.f < 1e-18) return j3_const(0.0);
    const double BETA_PBE = 0.06672455060314922, GAMMA_PBE = 0.0310906908696549;
    const double b0 = BETA_PBE / GAMMA_PBE;
    const Jet3 gamma_tot = j3_scale(gamma_ss, 4.0);
    const Jet3 rs = j3_cbrt(j3_recip(j3_scale(rho, 4.0 * PI / 3.0)));
    const Jet3 ec_lsda = j3_pw92_g(rs, false);
    const double c_t = (16.0 / PI) * cbrt(3.0 * PI * PI);
    const Jet3 rho73 = rho * rho * j3_cbrt(rho);
    const Jet3 t2 = gamma_tot / j3_scale(rho73, c_t);
    const Jet3 w = j3_scale(ec_lsda, -1.0 / GAMMA_PBE);
    const Jet3 a_func = (w.f > 100.0) ? j3_const(0.0) : j3_scale(j3_recip(j3_expm1(w)), b0);
    const Jet3 u = a_func * t2;
    const Jet3 q_rat = j3_add_const(u, 1.0) / j3_add_const(u + u * u, 1.0);
    const Jet3 h = j3_scale(j3_ln(j3_add_const(j3_scale(t2 * q_rat, b0), 1.0)), GAMMA_PBE);
    return rho * (ec_lsda + h);
}

__device__ __forceinline__ Jet3 j3_pbe_c_pol_one_spin(const Jet3& ra, const Jet3& gaa) {
    const double PI = 3.14159265358979323846;
    if (ra.f < 1e-18) return j3_const(0.0);
    const double BETA_PBE = 0.06672455060314922, GAMMA_PBE = 0.0310906908696549;
    const double b0 = BETA_PBE / GAMMA_PBE;
    const Jet3 rs = j3_cbrt(j3_recip(j3_scale(ra, 4.0 * PI / 3.0)));
    const Jet3 ec_lsda = j3_pw92_g(rs, true);
    const double phi = 0.5 * cbrt(4.0); // zeta = 1: 0.5 * 2^(2/3)
    const double phi2 = phi * phi, phi3 = phi2 * phi;
    const double c_t = (16.0 / PI) * cbrt(3.0 * PI * PI);
    const Jet3 rho73 = ra * ra * j3_cbrt(ra);
    const Jet3 t2 = gaa / j3_scale(rho73, phi2 * c_t);
    const Jet3 w = j3_scale(ec_lsda, -1.0 / (phi3 * GAMMA_PBE));
    const Jet3 a_func = (w.f > 100.0) ? j3_const(0.0) : j3_scale(j3_recip(j3_expm1(w)), b0);
    const Jet3 u = a_func * t2;
    const Jet3 q_rat = j3_add_const(u, 1.0) / j3_add_const(u + u * u, 1.0);
    const Jet3 h = j3_scale(j3_ln(j3_add_const(j3_scale(t2 * q_rat, b0), 1.0)), phi3 * GAMMA_PBE);
    return ra * (ec_lsda + h);
}

__device__ __forceinline__ Jet3 r2scan_f_alpha_j3(const Jet3& a, const double poly[8], double c2, double d) {
    if (a.f <= 2.5) {
        Jet3 p = j3_const(poly[7]);
        for (int k = 6; k >= 0; --k) {
            p = p * a + j3_const(poly[k]);
        }
        return p;
    } else {
        const Jet3 one_m_a = j3_add_const(-a, 1.0);
        return j3_scale(j3_exp(j3_scale(j3_recip(one_m_a), c2)), -d);
    }
}

__device__ __forceinline__ Jet3 r2scan_cs_j3(const Jet3& rs, const Jet3& gs, const Jet3& ts) {
    const double PI = 3.14159265358979323846;
    const double R2SCAN_FX_POLY[8] = {
        1.0, -0.667, -0.4445555, -0.663086601049, 1.451297044490, -0.887998041597, 0.234528941479, -0.023185843322
    };
    const double R2SCAN_FC_POLY[8] = {
        1.0, -0.64, -0.4352, -1.535685604548744, 3.061560252174614, -1.915710236205904, 0.516884468372177, -0.051848879792144
    };
    const double ETA = 0.001, DP2 = 0.361, K1 = 0.065, K0 = 0.174, A1 = 4.9479;
    const double C2X = 0.800, DX = 1.240, C2C = 1.5, DC = 0.7;
    const double dp2_4 = DP2 * DP2 * DP2 * DP2;
    const double c_k = pow(3.0 * PI * PI, 2.0 / 3.0);

    // Exchange (one spin * 2)
    Jet3 fx_tot = j3_const(0.0);
    if (rs.f >= 1e-18) {
        const Jet3 n = j3_scale(rs, 2.0);
        const Jet3 gam_n = j3_scale(gs, 4.0);
        const Jet3 tau_n = j3_scale(ts, 2.0);
        const double cx_u = -0.75 * cbrt(3.0 / PI);
        const Jet3 ex_lda = j3_scale(j3_pow_43(n), cx_u);
        const Jet3 p = gam_n / j3_scale(j3_pow_83(n), 4.0 * c_k);
        const Jet3 tau_w = gam_n / j3_scale(n, 8.0);
        const Jet3 tau_unif = j3_scale(j3_pow_53(n), 0.3 * c_k);
        const Jet3 alpha_bar = (tau_n - tau_w) / (tau_unif + j3_scale(tau_w, ETA));
        double dfx1 = 0.0;
        for (int k = 1; k < 8; ++k) dfx1 += (double)k * R2SCAN_FX_POLY[k];
        const double cn = 20.0 / 27.0 + ETA * (5.0 / 3.0);
        const double c2 = dfx1 * K0;
        const double mu_ge = 10.0 / 81.0;
        const Jet3 x = p * j3_add_const(j3_scale(j3_exp(j3_scale(p * p, -1.0 / dp2_4)), cn * c2), mu_ge);
        const Jet3 h1x = j3_add_const(j3_scale(x / j3_add_const(x, K1), K1), 1.0);
        const Jet3 f_a = r2scan_f_alpha_j3(alpha_bar, R2SCAN_FX_POLY, C2X, DX);
        const Jet3 fx_no_g = h1x + f_a * (j3_const(1.0 + K0) - h1x);
        const Jet3 gx = (p.f < 1e-18) ? j3_const(1.0) : -j3_expm1(j3_scale(j3_recip(j3_sqrt(j3_sqrt(p))), -A1));
        fx_tot = ex_lda * fx_no_g * gx; // 2 * (0.5 * ...) = 1 * ex_lda * ...
    }

    // Correlation (closed-shell)
    const Jet3 rho = j3_scale(rs, 2.0);
    if (rho.f < 1e-18) return fx_tot;
    const double GAMMA_PBE = 0.0310906908696549, B1C = 0.0285764, B2C = 0.0889, B3C = 0.125541, CHI_INF = 0.12802585262625815;
    const Jet3 gamma_tot = j3_scale(gs, 4.0);
    const Jet3 tau_tot = j3_scale(ts, 2.0);
    const Jet3 rs_w = j3_cbrt(j3_recip(j3_scale(rho, 4.0 * PI / 3.0)));
    const Jet3 sqrt_rs = j3_sqrt(rs_w);
    const Jet3 den0 = j3_const(1.0) + j3_scale(sqrt_rs, B2C) + j3_scale(rs_w, B3C);
    const Jet3 elsda0 = j3_scale(j3_recip(den0), -B1C);
    const Jet3 d_den0 = j3_add_const(j3_scale(j3_recip(sqrt_rs), 0.5 * B2C), B3C);
    const Jet3 d_elsda0 = j3_scale(d_den0 / (den0 * den0), B1C);
    Jet3 elsda1, d_elsda1;
    j3_pw92_g_and_drs(rs_w, elsda1, d_elsda1);
    const Jet3 s2 = gamma_tot / j3_scale(j3_pow_83(rho), 4.0 * c_k);
    const double c_t = (16.0 / PI) * cbrt(3.0 * PI * PI);
    const Jet3 rho73 = rho * rho * j3_cbrt(rho);
    const Jet3 t2 = gamma_tot / j3_scale(rho73, c_t);
    const Jet3 tau_w = gamma_tot / j3_scale(rho, 8.0);
    const Jet3 tau_unif = j3_scale(j3_pow_53(rho), 0.3 * c_k);
    const Jet3 alpha_bar = (tau_tot - tau_w) / (tau_unif + j3_scale(tau_w, ETA));
    const Jet3 one_m_ginf = -j3_expm1(j3_scale(j3_ln_1p(j3_scale(s2, 4.0 * CHI_INF)), -0.25));
    const Jet3 h0 = j3_scale(j3_ln_1p(j3_expm1(j3_scale(elsda0, -1.0 / B1C)) * one_m_ginf), B1C);
    const Jet3 ec0 = elsda0 + h0;
    const Jet3 beta_rs = j3_scale(j3_add_const(j3_scale(rs_w, 0.1), 1.0) / j3_add_const(j3_scale(rs_w, 0.1778), 1.0), 0.06672455060314922);
    const Jet3 pbe_e = j3_expm1(j3_scale(elsda1, -1.0 / GAMMA_PBE));
    double dfc1 = 0.0;
    for (int k = 1; k < 8; ++k) dfc1 += (double)k * R2SCAN_FC_POLY[k];
    const Jet3 y = (beta_rs * t2) / j3_scale(pbe_e, GAMMA_PBE);
    const Jet3 dy_pref = j3_scale(rs_w * (d_elsda0 - d_elsda1), 20.0) - j3_scale(elsda0 - elsda1, 45.0 * ETA);
    const Jet3 dy = j3_scale((dy_pref * s2 * j3_exp(j3_scale(s2 * s2, -1.0 / dp2_4))) / j3_scale(pbe_e, 27.0 * GAMMA_PBE), dfc1);
    const Jet3 arg_raw = j3_scale(y - dy, 4.0);
    const Jet3 arg_safe = (arg_raw.f < -0.999999) ? j3_const(-0.999999) : arg_raw;
    const Jet3 one_m_g = -j3_expm1(j3_scale(j3_ln_1p(arg_safe), -0.25));
    const Jet3 ec1 = elsda1 + j3_scale(j3_ln_1p(pbe_e * one_m_g), GAMMA_PBE);
    const Jet3 fc = r2scan_f_alpha_j3(alpha_bar, R2SCAN_FC_POLY, C2C, DC);
    return fx_tot + rho * (ec1 + fc * (ec0 - ec1));
}

__device__ __forceinline__ Jet3 m06_series_w_j3(const double a[12], const Jet3& tau_ueg, const Jet3& tau_s) {
    const Jet3 denom = tau_ueg + tau_s;
    const Jet3 one_plus_w = j3_scale(tau_ueg / denom, 2.0);
    if (one_plus_w.f < 0.2) {
        Jet3 res = j3_const(0.0);
        Jet3 v_pow = j3_const(1.0);
        for (int k = 0; k < 12; ++k) {
            double bk = 0.0, c_ik = 1.0;
            for (int i = k; i < 12;) {
                double sign = ((i - k) % 2 == 0) ? 1.0 : -1.0;
                bk += a[i] * c_ik * sign;
                i++;
                c_ik *= (double)i / (double)(i - k);
            }
            res = res + j3_scale(v_pow, bk);
            v_pow = v_pow * one_plus_w;
        }
        return res;
    } else {
        const Jet3 w = (tau_ueg - tau_s) / denom;
        Jet3 p = j3_const(a[11]);
        for (int i = 10; i >= 0; --i) {
            p = p * w + j3_const(a[i]);
        }
        return p;
    }
}

__device__ __forceinline__ Jet3 m062x_gvt4_j3(double alpha, const double d[6], const Jet3& x2, const Jet3& z) {
    const Jet3 inv = j3_recip(j3_add_const(j3_scale(x2 + z, alpha), 1.0));
    const Jet3 inv2 = inv * inv;
    const Jet3 inv3 = inv2 * inv;
    return j3_scale(inv, d[0])
        + (j3_scale(x2, d[1]) + j3_scale(z, d[2])) * inv2
        + (j3_scale(x2 * x2, d[3]) + j3_scale(x2 * z, d[4]) + j3_scale(z * z, d[5])) * inv3;
}

__device__ __forceinline__ Jet3 m062x_poly4_u_j3(const double c[5], const Jet3& u) {
    Jet3 p = j3_add_const(j3_scale(u, c[4]), c[3]);
    p = p * u + j3_const(c[2]);
    p = p * u + j3_const(c[1]);
    return p * u + j3_const(c[0]);
}

__device__ __forceinline__ Jet3 m062x_cs_j3(const Jet3& rs, const Jet3& gs, const Jet3& ts) {
    const double PI = 3.14159265358979323846;
    const double A_COEFF[12] = {
        4.600000e-01, -2.206052e-01, -9.431788e-02, 2.164494e+00, -2.556466e+00, -1.422133e+01,
        1.555044e+01, 3.598078e+01, -2.722754e+01, -3.924093e+01, 1.522808e+01, 1.522227e+01
    };
    const double DSS[6] = {6.902145e-01, 9.847204e-02, 2.214797e-01, -1.968264e-03, -6.775479e-03, 0.0};
    const double DAB[6] = {1.166404e-01, -9.120847e-02, -6.726189e-02, 6.720580e-05, 8.448011e-04, 0.0};
    const double SSS[5] = {3.097855e-01, -5.528642e+00, 1.347420e+01, -3.213623e+01, 2.846742e+01};
    const double SOPP[5] = {8.833596e-01, 3.357972e+01, -7.043548e+01, 4.978271e+01, -1.852891e+01};
    if (rs.f < 1e-18) return j3_const(0.0);

    const double k_fc = 0.3 * pow(6.0 * PI * PI, 2.0 / 3.0);
    const Jet3 r53 = j3_pow_53(rs);
    const Jet3 fx = j3_scale(j3_pbe_x_one_spin(rs, gs) * m06_series_w_j3(A_COEFF, j3_scale(r53, k_fc), ts), 2.0);

    const Jet3 rs_p = j3_cbrt(j3_recip(j3_scale(rs, 4.0 * PI / 3.0)));
    const Jet3 e_ueg = rs * j3_pw92_g(rs_p, true);
    const Jet3 r83 = r53 * rs;
    const Jet3 chi = gs / r83;
    const Jet3 z_vs = j3_add_const(j3_scale(ts, 2.0) / r53, -2.0 * k_fc);
    const Jet3 d_fac = (ts.f > 1e-24) ? j3_add_const(-(gs / j3_scale(rs, 8.0)) / ts, 1.0) : j3_const(0.0);
    const Jet3 u_ss = j3_scale(chi, 0.06) / j3_add_const(j3_scale(chi, 0.06), 1.0);
    const Jet3 f_ss = d_fac * e_ueg * (m062x_gvt4_j3(0.00515088, DSS, chi, z_vs) + m062x_poly4_u_j3(SSS, u_ss));

    const Jet3 rho = j3_scale(rs, 2.0);
    const Jet3 rs_tot = j3_cbrt(j3_recip(j3_scale(rho, 4.0 * PI / 3.0)));
    const Jet3 e_perp = rho * j3_pw92_g(rs_tot, false) - j3_scale(e_ueg, 2.0);
    const Jet3 xab = j3_scale(chi, 2.0), zab = j3_scale(z_vs, 2.0);
    const Jet3 u_opp = j3_scale(xab, 0.0031) / j3_add_const(j3_scale(xab, 0.0031), 1.0);
    const Jet3 fc = j3_scale(f_ss, 2.0) + e_perp * (m062x_gvt4_j3(0.00304966, DAB, xab, zab) + m062x_poly4_u_j3(SOPP, u_opp));
    return fx + fc;
}

__device__ __forceinline__ Jet3 tpss_cs_j3(const Jet3& rs, const Jet3& gs, const Jet3& ts, double x_scale) {
    const double PI = 3.14159265358979323846;
    if (rs.f < 1e-18) return j3_const(0.0);
    const double B = 0.40, C = 1.59096, E = 1.537, KAPPA = 0.804, MU_TPSS = 0.21951, MU_GE = 10.0 / 81.0;

    // Exchange
    const Jet3 n = j3_scale(rs, 2.0), gam_n = j3_scale(gs, 4.0), tau_n = j3_scale(ts, 2.0);
    const double cx_u = -0.75 * cbrt(3.0 / PI);
    const Jet3 ex_lda = j3_scale(j3_pow_43(n), cx_u);
    const double c_k = pow(3.0 * PI * PI, 2.0 / 3.0);
    const Jet3 p = gam_n / j3_scale(j3_pow_83(n), 4.0 * c_k);
    const Jet3 tau_w = gam_n / j3_scale(n, 8.0);
    const Jet3 tau_unif = j3_scale(j3_pow_53(n), 0.3 * c_k);
    const Jet3 t_spin = ts / j3_pow_53(rs);
    Jet3 z, alpha, zproot;
    if (tau_n.f > 1e-24) {
        z = tau_w / tau_n;
        alpha = (tau_n - tau_w) / tau_unif;
        const double x2s = 0.5 / cbrt(6.0 * PI * PI);
        const double x2s4 = x2s * x2s * x2s * x2s;
        const double coeff = 9.0 / (1600.0 * x2s4);
        const Jet3 rf = j3_sqrt(j3_scale(j3_add_const(j3_scale(j3_recip(t_spin * t_spin), coeff), 1.0), 0.5));
        zproot = p * rf;
    } else {
        z = j3_const(1.0);
        alpha = j3_const(0.0);
        zproot = p * j3_sqrt(j3_add_const(j3_scale(p * p, 0.5), 0.5 * (9.0 / 25.0)) / j3_add_const(p * p, 1e-30));
    }
    Jet3 qb_sat;
    if (alpha.f <= 1.0) {
        const Jet3 am1 = j3_add_const(alpha, -1.0);
        qb_sat = am1 / j3_sqrt(j3_add_const(j3_scale(alpha * am1, B), 1.0));
    } else {
        const Jet3 w = j3_recip(alpha);
        const Jet3 omw = j3_add_const(-w, 1.0);
        qb_sat = omw / j3_sqrt(w * w + j3_scale(omw, B));
    }
    const Jet3 qb = j3_scale(qb_sat, 9.0 / 20.0) + j3_scale(p, 2.0 / 3.0);
    const Jet3 z2 = z * z, one_p_z2 = j3_add_const(z2, 1.0);
    const double sqrt_e = sqrt(E);
    const Jet3 num = j3_add_const(j3_scale(z2 / (one_p_z2 * one_p_z2), C), MU_GE) * p
        + j3_scale(qb * qb, 146.0 / 2025.0)
        - j3_scale(qb * zproot, 73.0 / 405.0)
        + j3_scale(p * p, MU_GE * MU_GE / KAPPA)
        + j3_scale(z2, 2.0 * sqrt_e * MU_GE * (9.0 / 25.0))
        + j3_scale(p * p * p, E * MU_TPSS);
    const Jet3 den_x = j3_add_const(j3_scale(p, sqrt_e), 1.0);
    const Jet3 x = num / (den_x * den_x);
    const Jet3 fx = ex_lda * j3_add_const(j3_scale(x / j3_add_const(x, KAPPA), KAPPA), 1.0);

    // Correlation
    const Jet3 rho = n;
    const Jet3 gamma_tot = gam_n;
    const Jet3 tau_tot = tau_n;
    const Jet3 tau_wc = gamma_tot / j3_scale(rho, 8.0);
    Jet3 aux = j3_const(1.0);
    if (tau_tot.f > 1e-24) {
        const Jet3 ratio = tau_wc / tau_tot;
        if (ratio.f < 1.0) aux = ratio;
    }
    const Jet3 aux2 = aux * aux, aux3 = aux2 * aux;
    const Jet3 eps_tot = j3_pbe_c_cs(rs, gs) / rho;
    const Jet3 eps_a = j3_pbe_c_pol_one_spin(rs, gs) / rs;
    const Jet3 m_a = (eps_a.f >= eps_tot.f) ? eps_a : eps_tot;
    const double c0 = 0.53, d_tpss = 2.8;
    const Jet3 rev_pkzb = eps_tot * j3_add_const(j3_scale(aux2, c0), 1.0) - m_a * j3_scale(aux2, 1.0 + c0);
    const Jet3 fc = rho * rev_pkzb * j3_add_const(j3_scale(rev_pkzb * aux3, d_tpss), 1.0);
    return j3_scale(fx, x_scale) + fc;
}

extern "C" __global__ void vxc_eval_local_xc_mgga_rks_kernel(
    const double* __restrict__ rg_in,
    const double* __restrict__ tau_in,
    const double* __restrict__ weights,
    double* __restrict__ wv_out,
    double* __restrict__ wv_tau_out,
    double* __restrict__ d_exc_out,
    int pt0,
    int pt_cnt,
    int func_id
) {
    __shared__ double s_e[256];
    const int tid = (int)blockIdx.x * (int)blockDim.x + (int)threadIdx.x;
    double e_pt = 0.0;
    if (tid < pt_cnt) {
        const int g = pt0 + tid;
        const size_t o = (size_t)g * 4;
        const double rt = rg_in[o];
        if (rt < 1e-18) {
            wv_out[o] = 0.0;
            wv_out[o + 1] = 0.0;
            wv_out[o + 2] = 0.0;
            wv_out[o + 3] = 0.0;
            wv_tau_out[g] = 0.0;
        } else {
            const double w = weights[g];
            const double gx = rg_in[o + 1], gy = rg_in[o + 2], gz = rg_in[o + 3];
            const double rho_s = 0.5 * rt;
            const double g_ss = 0.25 * (gx * gx + gy * gy + gz * gz);
            const double tau_s = 0.5 * fmax(tau_in[g], 0.0);
            const Jet3 jrs = j3_var(rho_s, 0);
            const Jet3 jgs = j3_var(g_ss, 1);
            const Jet3 jts = j3_var(tau_s, 2);
            Jet3 res = j3_const(0.0);
            if (func_id == 9) {
                res = r2scan_cs_j3(jrs, jgs, jts);
            } else if (func_id == 10) {
                res = m062x_cs_j3(jrs, jgs, jts);
            } else if (func_id == 11) {
                res = tpss_cs_j3(jrs, jgs, jts, 1.0);
            } else if (func_id == 12) {
                res = tpss_cs_j3(jrs, jgs, jts, 0.90);
            }
            const double ep = w * res.f;
            const double v0 = 0.25 * w * res.g0;
            const double wu = 0.5 * w * res.g1;
            const double wt = 0.25 * w * res.g2; // 0.5 * w * (0.5 * res.g2)
            const double vx = wu * gx, vy = wu * gy, vz = wu * gz;
            if (isfinite(ep) && isfinite(v0) && isfinite(vx) && isfinite(vy) && isfinite(vz) && isfinite(wt)) {
                e_pt = ep;
                wv_out[o] = v0;
                wv_out[o + 1] = vx;
                wv_out[o + 2] = vy;
                wv_out[o + 3] = vz;
                wv_tau_out[g] = wt;
            } else {
                wv_out[o] = 0.0; wv_out[o + 1] = 0.0; wv_out[o + 2] = 0.0; wv_out[o + 3] = 0.0;
                wv_tau_out[g] = 0.0;
            }
        }
    }
    s_e[threadIdx.x] = e_pt;
    __syncthreads();
    for (int stride = 128; stride > 0; stride >>= 1) {
        if ((int)threadIdx.x < stride) {
            s_e[threadIdx.x] += s_e[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0 && s_e[0] != 0.0) {
        atomicAdd(d_exc_out, s_e[0]);
    }
}

extern "C" __global__ void vxc_build_z_from_wv_kernel(
    const VxcBatchAccumMeta* __restrict__ metas,
    const double* __restrict__ wv_in,
    const double* __restrict__ phi_buf,
    const double* __restrict__ gx_buf,
    const double* __restrict__ gy_buf,
    const double* __restrict__ gz_buf,
    double* __restrict__ z_buf,
    int is_gga
) {
    const int cb = (int)blockIdx.x;
    const int lg = (int)threadIdx.x;
    const VxcBatchAccumMeta meta = metas[cb];
    const int B = meta.pt_count;
    if (lg >= B) return;
    const int g = meta.pt_start + lg;
    const size_t o = (size_t)g * 4;
    const double w0 = wv_in[o];
    const double wx = is_gga ? wv_in[o + 1] : 0.0;
    const double wy = is_gga ? wv_in[o + 2] : 0.0;
    const double wz = is_gga ? wv_in[o + 3] : 0.0;
    const int M = meta.m_ao;
    const size_t base = meta.mat_offset + (size_t)lg;
    for (int i = 0; i < M; ++i) {
        const size_t idx = base + (size_t)i * (size_t)B;
        if (is_gga) {
            z_buf[idx] = w0 * phi_buf[idx] + wx * gx_buf[idx] + wy * gy_buf[idx] + wz * gz_buf[idx];
        } else {
            z_buf[idx] = w0 * phi_buf[idx];
        }
    }
}

extern "C" __global__ void vxc_build_z_from_wv_f32_kernel(
    const VxcBatchAccumMeta* __restrict__ metas,
    const double* __restrict__ wv_in,
    const float* __restrict__ phi_buf,
    const float* __restrict__ gx_buf,
    const float* __restrict__ gy_buf,
    const float* __restrict__ gz_buf,
    float* __restrict__ z_buf,
    int is_gga
) {
    const int cb = (int)blockIdx.x;
    const int lg = (int)threadIdx.x;
    const VxcBatchAccumMeta meta = metas[cb];
    const int B = meta.pt_count;
    if (lg >= B) return;
    const int g = meta.pt_start + lg;
    const size_t o = (size_t)g * 4;
    float w0 = (float)wv_in[o];
    float wx = is_gga ? (float)wv_in[o + 1] : 0.0f;
    float wy = is_gga ? (float)wv_in[o + 2] : 0.0f;
    float wz = is_gga ? (float)wv_in[o + 3] : 0.0f;
    if (!isfinite(w0) || fabsf(w0) > 1e18f) w0 = 0.0f;
    if (!isfinite(wx) || fabsf(wx) > 1e18f) wx = 0.0f;
    if (!isfinite(wy) || fabsf(wy) > 1e18f) wy = 0.0f;
    if (!isfinite(wz) || fabsf(wz) > 1e18f) wz = 0.0f;
    const int M = meta.m_ao;
    const size_t base = meta.mat_offset + (size_t)lg;
    for (int i = 0; i < M; ++i) {
        const size_t idx = base + (size_t)i * (size_t)B;
        if (is_gga) {
            z_buf[idx] = fmaf(w0, phi_buf[idx], fmaf(wx, gx_buf[idx], fmaf(wy, gy_buf[idx], wz * gz_buf[idx])));
        } else {
            z_buf[idx] = w0 * phi_buf[idx];
        }
    }
}

extern "C" __global__ void vxc_eval_batch_ao_grad_f32_kernel(
    const AoShellGpu* __restrict__ shells,
    const AoPrimGpu* __restrict__ prims,
    const AoCompGpu* __restrict__ comps,
    const GridPtGpu* __restrict__ pts,
    const int* __restrict__ cand_shells,
    const VxcBatchAccumMeta* __restrict__ metas,
    int* __restrict__ ao_mu_buf,
    float* __restrict__ phi_buf,
    float* __restrict__ gx_buf,
    float* __restrict__ gy_buf,
    float* __restrict__ gz_buf
) {
    const int cb = (int)blockIdx.x;
    const int lg = (int)threadIdx.x;
    const VxcBatchAccumMeta meta = metas[cb];
    const int B = meta.pt_count;
    const bool active = (lg < B);

    double px_x = 0.0, px_y = 0.0, px_z = 0.0;
    if (active) {
        const int g = meta.pt_start + lg;
        const GridPtGpu& pt = pts[g];
        px_x = pt.x; px_y = pt.y; px_z = pt.z;
    }

    int local_a = 0;
    for (int ci = meta.c_start; ci < meta.c_end; ++ci) {
        const AoShellGpu& sh = shells[cand_shells[ci]];
        const int n_funcs = sh.n_funcs;
        if (lg == 0) {
            for (int ic = 0; ic < n_funcs; ++ic) {
                ao_mu_buf[(size_t)meta.ao_offset + (size_t)(local_a + ic)] = sh.ao_offset + ic;
            }
        }
        if (active) {
            const double dx = px_x - sh.center[0];
            const double dy = px_y - sh.center[1];
            const double dz = px_z - sh.center[2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            bool eval_sh = (r2 <= sh.r2_cutoff);
            double r0 = 0.0, r1 = 0.0;
            if (eval_sh) {
                for (int pi = 0; pi < sh.n_prims; ++pi) {
                    const AoPrimGpu& pr = prims[sh.prim_start + pi];
                    const double e = pr.weighted_norm * exp(-pr.exponent * r2);
                    r0 += e;
                    r1 -= 2.0 * pr.exponent * e;
                }
                if (fabs(r0) < 1e-18 && fabs(r1) < 1e-18) eval_sh = false;
            }
            for (int ic = 0; ic < n_funcs; ++ic) {
                float out_phi = 0.0f, out_gx = 0.0f, out_gy = 0.0f, out_gz = 0.0f;
                if (eval_sh) {
                    const AoCompGpu& cp = comps[sh.comp_start + ic];
                    double px, dpx, py, dpy, pz, dpz;
                    pow_d0_d1_dev(dx, cp.lx, px, dpx);
                    pow_d0_d1_dev(dy, cp.ly, py, dpy);
                    pow_d0_d1_dev(dz, cp.lz, pz, dpz);
                    const double m = px * py * pz;
                    const double val = cp.scale * m * r0;
                    const double gx = cp.scale * (dpx * py * pz * r0 + m * dx * r1);
                    const double gy = cp.scale * (px * dpy * pz * r0 + m * dy * r1);
                    const double gz = cp.scale * (px * py * dpz * r0 + m * dz * r1);
                    if (fabs(val) > 1e-16 || fabs(gx) > 1e-16 || fabs(gy) > 1e-16 || fabs(gz) > 1e-16) {
                        out_phi = (float)val;
                        out_gx = (float)gx;
                        out_gy = (float)gy;
                        out_gz = (float)gz;
                    }
                }
                const size_t idx = meta.mat_offset + (size_t)(local_a + ic) * (size_t)B + (size_t)lg;
                phi_buf[idx] = out_phi;
                gx_buf[idx] = out_gx;
                gy_buf[idx] = out_gy;
                gz_buf[idx] = out_gz;
            }
        }
        local_a += n_funcs;
    }
}

extern "C" __global__ void vxc_contract_batch_rho_grad_f32_kernel(
    const VxcBatchAccumMeta* __restrict__ metas,
    const VxcTileItem* __restrict__ tiles,
    const int* __restrict__ ao_mu_buf,
    const float* __restrict__ p_mat,
    const float* __restrict__ phi_buf,
    const float* __restrict__ gx_buf,
    const float* __restrict__ gy_buf,
    const float* __restrict__ gz_buf,
    double* __restrict__ rho_grad_out,
    int n_tiles,
    int n_ao
) {
    const int tid_blk = (int)blockIdx.x;
    if (tid_blk >= n_tiles) return;
    const VxcTileItem tile = tiles[tid_blk];
    const VxcBatchAccumMeta meta = metas[tile.cb];
    const int M = meta.m_ao;
    const int B = meta.pt_count;
    const int i0 = tile.i0;
    const int tx = (int)threadIdx.x;
    const int ty = (int)threadIdx.y;

    __shared__ int s_mui[16];
    __shared__ int s_muj[16];
    __shared__ float s_p[16][17];
    __shared__ float s_phi[16][65];
    __shared__ float s_red[4][16][17];

    if (ty == 0) {
        s_mui[tx] = (i0 + tx < M) ? ao_mu_buf[(size_t)meta.ao_offset + (size_t)(i0 + tx)] : -1;
    }
    __syncthreads();

    const int mui = s_mui[ty];
    const float* p_row = (mui >= 0) ? (p_mat + (size_t)mui * (size_t)n_ao) : nullptr;
    const float* phi_b = phi_buf + meta.mat_offset;
    const float* gx_b = gx_buf + meta.mat_offset;
    const float* gy_b = gy_buf + meta.mat_offset;
    const float* gz_b = gz_buf + meta.mat_offset;
    const int gi = i0 + ty;

    for (int g0 = 0; g0 < B; g0 += 64) {
        float t0 = 0.0f, t1 = 0.0f, t2 = 0.0f, t3 = 0.0f;
        const int k0 = g0 + tx;
        const int k1 = k0 + 16;
        const int k2 = k0 + 32;
        const int k3 = k0 + 48;

        for (int j0 = 0; j0 < M; j0 += 16) {
            if (ty == 0) {
                s_muj[tx] = (j0 + tx < M) ? ao_mu_buf[(size_t)meta.ao_offset + (size_t)(j0 + tx)] : -1;
            }
            __syncthreads();

            const int muj = s_muj[tx];
            s_p[ty][tx] = (p_row != nullptr && muj >= 0) ? p_row[muj] : 0.0f;

            const int gj = j0 + ty;
            if (gj < M) {
                const float* phi_row = phi_b + (size_t)gj * (size_t)B;
                s_phi[ty][tx]      = (k0 < B) ? phi_row[k0] : 0.0f;
                s_phi[ty][tx + 16] = (k1 < B) ? phi_row[k1] : 0.0f;
                s_phi[ty][tx + 32] = (k2 < B) ? phi_row[k2] : 0.0f;
                s_phi[ty][tx + 48] = (k3 < B) ? phi_row[k3] : 0.0f;
            } else {
                s_phi[ty][tx] = 0.0f; s_phi[ty][tx + 16] = 0.0f;
                s_phi[ty][tx + 32] = 0.0f; s_phi[ty][tx + 48] = 0.0f;
            }
            __syncthreads();

            if (mui >= 0) {
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const float pv = s_p[ty][k];
                    t0 = fmaf(pv, s_phi[k][tx], t0);
                    t1 = fmaf(pv, s_phi[k][tx + 16], t1);
                    t2 = fmaf(pv, s_phi[k][tx + 32], t2);
                    t3 = fmaf(pv, s_phi[k][tx + 48], t3);
                }
            }
            __syncthreads();
        }

        for (int q = 0; q < 4; ++q) {
            if (g0 + q * 16 >= B) break;
            const int kg = g0 + q * 16 + tx;
            const float tv = (q == 0) ? t0 : ((q == 1) ? t1 : ((q == 2) ? t2 : t3));
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;
            if (gi < M && kg < B) {
                const size_t idx = (size_t)gi * (size_t)B + (size_t)kg;
                c0 = tv * phi_b[idx];
                const float two_t = 2.0f * tv;
                c1 = two_t * gx_b[idx];
                c2 = two_t * gy_b[idx];
                c3 = two_t * gz_b[idx];
            }
            s_red[0][ty][tx] = c0;
            s_red[1][ty][tx] = c1;
            s_red[2][ty][tx] = c2;
            s_red[3][ty][tx] = c3;
            __syncthreads();

            if (ty < 4 && kg < B) {
                float sum = 0.0f;
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    sum += s_red[ty][r][tx];
                }
                if (sum != 0.0f) {
                    atomicAdd(&rho_grad_out[(size_t)(meta.pt_start + kg) * 4 + (size_t)ty], (double)sum);
                }
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ void vxc_contract_batch_rho_grad_tau_f32_kernel(
    const VxcBatchAccumMeta* __restrict__ metas,
    const VxcTileItem* __restrict__ tiles,
    const int* __restrict__ ao_mu_buf,
    const float* __restrict__ p_mat,
    const float* __restrict__ phi_buf,
    const float* __restrict__ gx_buf,
    const float* __restrict__ gy_buf,
    const float* __restrict__ gz_buf,
    double* __restrict__ rho_grad_out,
    double* __restrict__ tau_out,
    int n_tiles,
    int n_ao
) {
    const int tid_blk = (int)blockIdx.x;
    if (tid_blk >= n_tiles) return;
    const VxcTileItem tile = tiles[tid_blk];
    const VxcBatchAccumMeta meta = metas[tile.cb];
    const int M = meta.m_ao;
    const int B = meta.pt_count;
    const int i0 = tile.i0;
    const int tx = (int)threadIdx.x;
    const int ty = (int)threadIdx.y;

    __shared__ int s_mui[16];
    __shared__ int s_muj[16];
    __shared__ float s_p[16][17];
    __shared__ float s_buf[16][65];
    __shared__ float s_red[5][16][17];

    if (ty == 0) {
        s_mui[tx] = (i0 + tx < M) ? ao_mu_buf[(size_t)meta.ao_offset + (size_t)(i0 + tx)] : -1;
    }
    __syncthreads();

    const int mui = s_mui[ty];
    const float* p_row = (mui >= 0) ? (p_mat + (size_t)mui * (size_t)n_ao) : nullptr;
    const float* phi_b = phi_buf + meta.mat_offset;
    const float* gx_b = gx_buf + meta.mat_offset;
    const float* gy_b = gy_buf + meta.mat_offset;
    const float* gz_b = gz_buf + meta.mat_offset;
    const float* srcs[4] = {phi_b, gx_b, gy_b, gz_b};
    const int gi = i0 + ty;

    for (int g0 = 0; g0 < B; g0 += 64) {
        float acc[4][4] = {};
        const int k0 = g0 + tx;
        const int k1 = k0 + 16;
        const int k2 = k0 + 32;
        const int k3 = k0 + 48;

        for (int j0 = 0; j0 < M; j0 += 16) {
            if (ty == 0) {
                s_muj[tx] = (j0 + tx < M) ? ao_mu_buf[(size_t)meta.ao_offset + (size_t)(j0 + tx)] : -1;
            }
            __syncthreads();
            const int muj = s_muj[tx];
            s_p[ty][tx] = (p_row != nullptr && muj >= 0) ? p_row[muj] : 0.0f;
            const int gj = j0 + ty;
            for (int ax = 0; ax < 4; ++ax) {
                if (gj < M) {
                    const float* row = srcs[ax] + (size_t)gj * (size_t)B;
                    s_buf[ty][tx]      = (k0 < B) ? row[k0] : 0.0f;
                    s_buf[ty][tx + 16] = (k1 < B) ? row[k1] : 0.0f;
                    s_buf[ty][tx + 32] = (k2 < B) ? row[k2] : 0.0f;
                    s_buf[ty][tx + 48] = (k3 < B) ? row[k3] : 0.0f;
                } else {
                    s_buf[ty][tx] = 0.0f; s_buf[ty][tx + 16] = 0.0f;
                    s_buf[ty][tx + 32] = 0.0f; s_buf[ty][tx + 48] = 0.0f;
                }
                __syncthreads();
                if (mui >= 0) {
#pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        const float pv = s_p[ty][k];
                        acc[ax][0] = fmaf(pv, s_buf[k][tx], acc[ax][0]);
                        acc[ax][1] = fmaf(pv, s_buf[k][tx + 16], acc[ax][1]);
                        acc[ax][2] = fmaf(pv, s_buf[k][tx + 32], acc[ax][2]);
                        acc[ax][3] = fmaf(pv, s_buf[k][tx + 48], acc[ax][3]);
                    }
                }
                __syncthreads();
            }
        }

        for (int q = 0; q < 4; ++q) {
            if (g0 + q * 16 >= B) break;
            const int kg = g0 + q * 16 + tx;
            float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f, c4 = 0.0f;
            if (gi < M && kg < B) {
                const size_t idx = (size_t)gi * (size_t)B + (size_t)kg;
                const float t0 = acc[0][q], txv = acc[1][q], tyv = acc[2][q], tzv = acc[3][q];
                const float gxv = gx_b[idx], gyv = gy_b[idx], gzv = gz_b[idx];
                c0 = t0 * phi_b[idx];
                const float two_t = 2.0f * t0;
                c1 = two_t * gxv;
                c2 = two_t * gyv;
                c3 = two_t * gzv;
                c4 = 0.5f * (txv * gxv + tyv * gyv + tzv * gzv);
            }
            s_red[0][ty][tx] = c0;
            s_red[1][ty][tx] = c1;
            s_red[2][ty][tx] = c2;
            s_red[3][ty][tx] = c3;
            s_red[4][ty][tx] = c4;
            __syncthreads();

            if (ty < 5 && kg < B) {
                float sum = 0.0f;
#pragma unroll
                for (int r = 0; r < 16; ++r) sum += s_red[ty][r][tx];
                if (sum != 0.0f) {
                    if (ty < 4) {
                        atomicAdd(&rho_grad_out[(size_t)(meta.pt_start + kg) * 4 + (size_t)ty], (double)sum);
                    } else {
                        atomicAdd(&tau_out[(size_t)(meta.pt_start + kg)], (double)sum);
                    }
                }
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ void fxc_build_z_from_ao_f32_kernel(
    const VxcBatchAccumMeta* __restrict__ metas,
    const double* __restrict__ rg_in,
    const double* __restrict__ fxc_inv,
    const float* __restrict__ phi_buf,
    const float* __restrict__ gx_buf,
    const float* __restrict__ gy_buf,
    const float* __restrict__ gz_buf,
    float* __restrict__ z_buf,
    int is_gga
) {
    const int cb = (int)blockIdx.x;
    const int lg = (int)threadIdx.x;
    const VxcBatchAccumMeta meta = metas[cb];
    const int B = meta.pt_count;
    if (lg >= B) return;

    const int g = meta.pt_start + lg;
    const size_t rg_o = (size_t)g * 4;
    const size_t inv_o = (size_t)g * 7;
    const double eta = rg_in[rg_o];
    const double wk_rr = fxc_inv[inv_o];

    double half_wdv = 0.0;
    double wu_x = 0.0, wu_y = 0.0, wu_z = 0.0;
    if (is_gga) {
        const double xi_x = rg_in[rg_o + 1];
        const double xi_y = rg_in[rg_o + 2];
        const double xi_z = rg_in[rg_o + 3];
        const double wk_rg = fxc_inv[inv_o + 1];
        const double wk_gg = fxc_inv[inv_o + 2];
        const double wu_iso = fxc_inv[inv_o + 3];
        const double gsx = fxc_inv[inv_o + 4];
        const double gsy = fxc_inv[inv_o + 5];
        const double gsz = fxc_inv[inv_o + 6];
        const double sigma = gsx * xi_x + gsy * xi_y + gsz * xi_z;
        half_wdv = 0.5 * (wk_rr * eta + wk_rg * sigma);
        const double g_coeff = wk_rg * eta + wk_gg * sigma;
        wu_x = wu_iso * xi_x + g_coeff * gsx;
        wu_y = wu_iso * xi_y + g_coeff * gsy;
        wu_z = wu_iso * xi_z + g_coeff * gsz;
    } else {
        half_wdv = 0.5 * wk_rr * eta;
    }
    const float hw = (float)half_wdv;
    const float wx = (float)wu_x;
    const float wy = (float)wu_y;
    const float wz = (float)wu_z;

    const int M = meta.m_ao;
    const size_t base = meta.mat_offset + (size_t)lg;
    for (int i = 0; i < M; ++i) {
        const size_t idx = base + (size_t)i * (size_t)B;
        if (is_gga) {
            z_buf[idx] = fmaf(hw, phi_buf[idx], fmaf(wx, gx_buf[idx], fmaf(wy, gy_buf[idx], wz * gz_buf[idx])));
        } else {
            z_buf[idx] = hw * phi_buf[idx];
        }
    }
}

extern "C" __global__ void fxc_build_z_mgga_from_ao_f32_kernel(
    const VxcBatchAccumMeta* __restrict__ metas,
    const double* __restrict__ rg_in,
    const double* __restrict__ tau_in,
    const double* __restrict__ fxc_inv,
    const float* __restrict__ phi_buf,
    const float* __restrict__ gx_buf,
    const float* __restrict__ gy_buf,
    const float* __restrict__ gz_buf,
    float* __restrict__ z_buf,
    double* __restrict__ wv_tau_out
) {
    const int cb = (int)blockIdx.x;
    const int lg = (int)threadIdx.x;
    const VxcBatchAccumMeta meta = metas[cb];
    const int B = meta.pt_count;
    if (lg >= B) return;

    const int g = meta.pt_start + lg;
    double half_wdv, wu_x, wu_y, wu_z, half_wdv_tau;
    fxc_eval_mgga_weights_dev(g, rg_in, tau_in, fxc_inv, half_wdv, wu_x, wu_y, wu_z, half_wdv_tau);
    wv_tau_out[g] = half_wdv_tau;

    const float hw = (float)half_wdv;
    const float wx = (float)wu_x;
    const float wy = (float)wu_y;
    const float wz = (float)wu_z;

    const int M = meta.m_ao;
    const size_t base = meta.mat_offset + (size_t)lg;
    for (int i = 0; i < M; ++i) {
        const size_t idx = base + (size_t)i * (size_t)B;
        z_buf[idx] = fmaf(hw, phi_buf[idx], fmaf(wx, gx_buf[idx], fmaf(wy, gy_buf[idx], wz * gz_buf[idx])));
    }
}

extern "C" __global__ void vxc_accum_batch_syr2k_f32_kernel(
    const VxcBatchAccumMeta* __restrict__ metas,
    const VxcTileItem* __restrict__ tiles,
    const int* __restrict__ ao_mu_buf,
    const float* __restrict__ phi_buf,
    const float* __restrict__ z_buf,
    double* __restrict__ v_xc_out,
    int n_tiles,
    int n_ao
) {
    const int tid_blk = (int)blockIdx.x;
    if (tid_blk >= n_tiles) return;
    const VxcTileItem tile = tiles[tid_blk];
    const VxcBatchAccumMeta meta = metas[tile.cb];
    const int M = meta.m_ao;
    const int B = meta.pt_count;
    const int i0 = tile.i0;
    const int j0 = tile.j0;
    const int tx = (int)threadIdx.x;
    const int ty = (int)threadIdx.y;

    __shared__ int s_mui[16];
    __shared__ int s_muj[16];
    __shared__ float s_phi_i[16][33];
    __shared__ float s_z_i[16][33];
    __shared__ float s_phi_j[16][33];
    __shared__ float s_z_j[16][33];

    if (ty == 0) {
        s_mui[tx] = (i0 + tx < M) ? ao_mu_buf[(size_t)meta.ao_offset + (size_t)(i0 + tx)] : -1;
    }
    if (ty == 1) {
        s_muj[tx] = (j0 + tx < M) ? ao_mu_buf[(size_t)meta.ao_offset + (size_t)(j0 + tx)] : -1;
    }

    const float* phi_b = phi_buf + meta.mat_offset;
    const float* z_b = z_buf + meta.mat_offset;
    float acc = 0.0f;
    const bool diag_tile = (i0 == j0);

    for (int g0 = 0; g0 < B; g0 += 32) {
        const int gi = i0 + ty;
        const int k1 = g0 + tx;
        const int k2 = k1 + 16;
        if (gi < M) {
            const float* p_row = phi_b + (size_t)gi * (size_t)B;
            const float* z_row = z_b + (size_t)gi * (size_t)B;
            s_phi_i[ty][tx]      = (k1 < B) ? p_row[k1] : 0.0f;
            s_phi_i[ty][tx + 16] = (k2 < B) ? p_row[k2] : 0.0f;
            s_z_i[ty][tx]        = (k1 < B) ? z_row[k1] : 0.0f;
            s_z_i[ty][tx + 16]   = (k2 < B) ? z_row[k2] : 0.0f;
        } else {
            s_phi_i[ty][tx] = 0.0f; s_phi_i[ty][tx + 16] = 0.0f;
            s_z_i[ty][tx]   = 0.0f; s_z_i[ty][tx + 16]   = 0.0f;
        }
        if (!diag_tile) {
            const int gj = j0 + ty;
            if (gj < M) {
                const float* p_row = phi_b + (size_t)gj * (size_t)B;
                const float* z_row = z_b + (size_t)gj * (size_t)B;
                s_phi_j[ty][tx]      = (k1 < B) ? p_row[k1] : 0.0f;
                s_phi_j[ty][tx + 16] = (k2 < B) ? p_row[k2] : 0.0f;
                s_z_j[ty][tx]        = (k1 < B) ? z_row[k1] : 0.0f;
                s_z_j[ty][tx + 16]   = (k2 < B) ? z_row[k2] : 0.0f;
            } else {
                s_phi_j[ty][tx] = 0.0f; s_phi_j[ty][tx + 16] = 0.0f;
                s_z_j[ty][tx]   = 0.0f; s_z_j[ty][tx + 16]   = 0.0f;
            }
        }
        __syncthreads();

        const int li = i0 + ty;
        const int lj = j0 + tx;
        if (li < M && lj <= li) {
            const int k_end = (B - g0 < 32) ? (B - g0) : 32;
            const float* pi = &s_phi_i[ty][0];
            const float* zi = &s_z_i[ty][0];
            const float* pj = diag_tile ? &s_phi_i[tx][0] : &s_phi_j[tx][0];
            const float* zj = diag_tile ? &s_z_i[tx][0] : &s_z_j[tx][0];
            for (int k = 0; k < k_end; ++k) {
                acc = fmaf(zi[k], pj[k], fmaf(pi[k], zj[k], acc));
            }
        }
        __syncthreads();
    }

    const int li = i0 + ty;
    const int lj = j0 + tx;
    if (li < M && lj <= li && acc != 0.0f) {
        const int mu_i = s_mui[ty];
        const int mu_j = s_muj[tx];
        if (mu_i >= 0 && mu_j >= 0) {
            const int r = (mu_i >= mu_j) ? mu_i : mu_j;
            const int c = (mu_i >= mu_j) ? mu_j : mu_i;
            atomicAdd(&v_xc_out[(size_t)r * (size_t)n_ao + (size_t)c], (double)acc);
        }
    }
}

// GPU-resident COSX GEMM kernels: eliminate host CPU GEMM and F/G PCIe transfers completely.
// F_out[v, mu, g] = sum_nu M_eff_f32[v, mu, nu] * X_f32[nu, pt_offset + g]

struct CosxGradPairGpu {
    double pair_bound;
    double p_center[3];
    double p_radius;
    double q_grad[8];
    int atom_a;
    int atom_b;
    int ao_off_a;
    int ao_off_b;
    int na;
    int nb;
    int l_sum;
    int prim_start;
    int n_prims;
    int n_herm;
    int n_herm_g;
    int _pad;
};

struct CosxGradPrimGpu {
    double gamma;
    double p[3];
    double prefac;
    uint64_t h_offset;
    uint64_t da_offset;
};

__device__ __forceinline__ double cosx_grad_eff_bound_pt(
    const CosxGradPairGpu& sp,
    double px,
    double py,
    double pz
) {
    const float dx = (float)sp.p_center[0] - (float)px;
    const float dy = (float)sp.p_center[1] - (float)py;
    const float dz = (float)sp.p_center[2] - (float)pz;
    const float d2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
    const float reach = (float)sp.p_radius;
    if (d2 <= reach * reach || sp.l_sum > 5) {
        return sp.pair_bound;
    }
    const float d_box = sqrtf(d2) - reach;
    if (d_box <= 1e-4f) {
        return sp.pair_bound;
    }
    const float inv_d = __fdividef(1.0f, d_box);
    float pwr = inv_d;
    float mb = 0.0f;
    for (int k = 0; k <= sp.l_sum + 1; ++k) {
        mb = fmaf((float)sp.q_grad[k], pwr, mb);
        pwr *= inv_d;
    }
    return fmin((double)(mb * 1.02f), sp.pair_bound);
}

extern "C" __global__ void cosx_grad_term_a_kernel(
    const CosxGradPairGpu* __restrict__ pairs,
    const CosxGradPrimGpu* __restrict__ prims,
    const double* __restrict__ h_coeff,
    const double* __restrict__ da_hx,
    const double* __restrict__ da_hy,
    const double* __restrict__ da_hz,
    const double* __restrict__ pts_coords,
    const int* __restrict__ host_atoms,
    const double* __restrict__ f_spins,
    const double* __restrict__ ao_max,
    double eta0,
    double eta1,
    int n_spins,
    int n_pairs,
    int n_pts,
    int n_ao,
    double omega,
    int has_omega,
    double thresh,
    const double* __restrict__ boys_table_f64,
    const float* __restrict__ boys_table_f32,
    double* __restrict__ grad_out
) {
    const int pid = (int)blockIdx.x;
    if (pid >= n_pairs) return;
    const CosxGradPairGpu sp = pairs[pid];
    const int off_a = sp.ao_off_a;
    const int off_b = sp.ao_off_b;
    const int na = sp.na;
    const int nb = sp.nb;
    const int nab = na * nb;
    const int l_sum = sp.l_sum;
    const int n_herm = sp.n_herm;
    const int n_herm_g = sp.n_herm_g;
    const bool same_ab = (sp.atom_a == sp.atom_b);
    const double mult_ab = (off_a != off_b) ? 2.0 : 1.0;

    double max_fa = 0.0, max_fb = 0.0;
    for (int ia = 0; ia < na; ++ia) max_fa = fmax(max_fa, ao_max[off_a + ia]);
    for (int ib = 0; ib < nb; ++ib) max_fb = fmax(max_fb, ao_max[off_b + ib]);
    const double sum_eta = fabs(eta0) + ((n_spins > 1) ? fabs(eta1) : 0.0);
    if (sum_eta * mult_ab * max_fa * max_fb * sp.pair_bound < thresh) return;

    __shared__ int s_sx[35];
    __shared__ int s_sy[35];
    __shared__ int s_sz[35];
    if (threadIdx.x == 0) {
        for (int d = 0; d <= l_sum; ++d) {
            for (int s = 0; s <= d; ++s) {
                const int t = d - s;
                for (int v = 0; v <= s; ++v) {
                    const int u = s - v;
                    const int h = cosx_tuv_idx_dev(t, u, v);
                    s_sx[h] = cosx_tuv_idx_dev(t + 1, u, v);
                    s_sy[h] = cosx_tuv_idx_dev(t, u + 1, v);
                    s_sz[h] = cosx_tuv_idx_dev(t, u, v + 1);
                }
            }
        }
    }
    __syncthreads();

    const size_t spin_stride = (size_t)n_ao * (size_t)n_pts;
    const int n_tiles = (n_pts + (int)blockDim.x - 1) / (int)blockDim.x;
    double ga_acc[3] = {0.0, 0.0, 0.0};
    double gb_acc[3] = {0.0, 0.0, 0.0};

    for (int t_step = 0; t_step < n_tiles; ++t_step) {
        const int g = t_step * (int)blockDim.x + (int)threadIdx.x;
        double px = 0.0, py = 0.0, pz = 0.0;
        int h_atom = 0;
        bool active_g = false;
        bool need_f64_pt = false;
        double fa0[6], fb0[6], fa1[6], fb1[6];
        const double w0 = eta0 * mult_ab;
        const double w1 = eta1 * mult_ab;

        if (g < n_pts) {
            h_atom = host_atoms[g];
            if (!(same_ab && sp.atom_a == h_atom)) {
                px = pts_coords[(size_t)g * 3];
                py = pts_coords[(size_t)g * 3 + 1];
                pz = pts_coords[(size_t)g * 3 + 2];
                const double eff_b = cosx_grad_eff_bound_pt(sp, px, py, pz);
                if (sum_eta * mult_ab * max_fa * max_fb * eff_b >= thresh * 0.01) {
                    double max_fa_pt = 0.0, max_fb_pt = 0.0;
                    for (int ia = 0; ia < na; ++ia) {
                        const size_t r = (size_t)(off_a + ia) * (size_t)n_pts + (size_t)g;
                        const double v0 = f_spins[r];
                        fa0[ia] = v0;
                        max_fa_pt = fmax(max_fa_pt, fabs(w0 * v0));
                        if (n_spins > 1) {
                            const double v1 = f_spins[spin_stride + r];
                            fa1[ia] = v1;
                            max_fa_pt = fmax(max_fa_pt, fabs(w1 * v1));
                        }
                    }
                    for (int ib = 0; ib < nb; ++ib) {
                        const size_t r = (size_t)(off_b + ib) * (size_t)n_pts + (size_t)g;
                        const double v0 = f_spins[r];
                        fb0[ib] = v0;
                        max_fb_pt = fmax(max_fb_pt, fabs(v0));
                        if (n_spins > 1) {
                            const double v1 = f_spins[spin_stride + r];
                            fb1[ib] = v1;
                            max_fb_pt = fmax(max_fb_pt, fabs(v1));
                        }
                    }
                    const double max_d = max_fa_pt * max_fb_pt * ((n_spins > 1) ? 2.0 : 1.0);
                    const double est = eff_b * max_d;
                    if (sp.pair_bound * max_d >= thresh * 0.01 && est >= thresh * 0.01) {
                        active_g = true;
                        need_f64_pt = (est >= 1e-6);
                    }
                }
            }
        }
        if (__syncthreads_or(active_g) == 0) continue;
        const bool warp_need_f64 = (__any_sync(0xffffffffu, need_f64_pt) != 0);

        double gr_t[3] = {0.0, 0.0, 0.0};
        if (active_g) {
            double ga_t[3] = {0.0, 0.0, 0.0};
            for (int pp = 0; pp < sp.n_prims; ++pp) {
                const CosxGradPrimGpu& pr = prims[sp.prim_start + pp];
                const double* hc_base = h_coeff + pr.h_offset;
                const bool do_da = (!same_ab && pr.da_offset != UINT64_MAX);
                const double* hx_base = do_da ? (da_hx + pr.da_offset) : nullptr;
                const double* hy_base = do_da ? (da_hy + pr.da_offset) : nullptr;
                const double* hz_base = do_da ? (da_hz + pr.da_offset) : nullptr;

                if (!warp_need_f64 && pr.gamma < 500.0) {
                    const float pcx = (float)(pr.p[0] - px);
                    const float pcy = (float)(pr.p[1] - py);
                    const float pcz = (float)(pr.p[2] - pz);
                    const float pc2 = pcx * pcx + pcy * pcy + pcz * pcz;
                    float boys_f[6];
                    cosx_boys_rsh_f32_dev(l_sum + 1, (float)pr.gamma, pc2, (float)omega, has_omega, has_omega ? 0.0f : 1.0f, has_omega ? 1.0f : 0.0f, boys_table_f32, boys_f);
                    float r_md[56];
                    cosx_eval_md_r0_f32_dev(l_sum + 1, (float)pr.gamma, (float)pr.prefac, pcx, pcy, pcz, boys_f, r_md);
                    float gr0 = 0.0f, gr1 = 0.0f, gr2 = 0.0f;
                    float ga0 = 0.0f, ga1 = 0.0f, ga2 = 0.0f;
                    for (int ia = 0; ia < na; ++ia) {
                        const float f0a = (float)(w0 * fa0[ia]);
                        const float f1a = (n_spins > 1) ? (float)(w1 * fa1[ia]) : 0.0f;
                        for (int ib = 0; ib < nb; ++ib) {
                            float dv = f0a * (float)fb0[ib];
                            if (n_spins > 1) dv = fmaf(f1a, (float)fb1[ib], dv);
                            if (dv == 0.0f) continue;
                            const int ab = ia * nb + ib;
                            const double* hc = hc_base + (size_t)ab * (size_t)n_herm;
                            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;
                            for (int h = 0; h < n_herm; ++h) {
                                const float w = (float)__ldg(&hc[h]);
                                s0 = fmaf(w, r_md[s_sx[h]], s0);
                                s1 = fmaf(w, r_md[s_sy[h]], s1);
                                s2 = fmaf(w, r_md[s_sz[h]], s2);
                            }
                            gr0 = fmaf(-dv, s0, gr0);
                            gr1 = fmaf(-dv, s1, gr1);
                            gr2 = fmaf(-dv, s2, gr2);
                            if (do_da) {
                                const size_t doff = (size_t)ab * (size_t)n_herm_g;
                                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
                                for (int h = 0; h < n_herm_g; ++h) {
                                    const float rv = r_md[h];
                                    a0 = fmaf((float)__ldg(&hx_base[doff + h]), rv, a0);
                                    a1 = fmaf((float)__ldg(&hy_base[doff + h]), rv, a1);
                                    a2 = fmaf((float)__ldg(&hz_base[doff + h]), rv, a2);
                                }
                                ga0 = fmaf(dv, a0, ga0);
                                ga1 = fmaf(dv, a1, ga1);
                                ga2 = fmaf(dv, a2, ga2);
                            }
                        }
                    }
                    gr_t[0] += (double)gr0; gr_t[1] += (double)gr1; gr_t[2] += (double)gr2;
                    ga_t[0] += (double)ga0; ga_t[1] += (double)ga1; ga_t[2] += (double)ga2;
                } else {
                    const double pcx = pr.p[0] - px;
                    const double pcy = pr.p[1] - py;
                    const double pcz = pr.p[2] - pz;
                    const double pc2 = pcx * pcx + pcy * pcy + pcz * pcz;
                    double boys_d[6];
                    cosx_boys_rsh_dev(l_sum + 1, pr.gamma, pc2, omega, has_omega, has_omega ? 0.0 : 1.0, has_omega ? 1.0 : 0.0, boys_table_f64, boys_d);
                    double r_md[56];
                    cosx_eval_md_r0_dev(l_sum + 1, pr.gamma, pr.prefac, pcx, pcy, pcz, boys_d, r_md);
                    for (int ia = 0; ia < na; ++ia) {
                        const double f0a = w0 * fa0[ia];
                        const double f1a = (n_spins > 1) ? (w1 * fa1[ia]) : 0.0;
                        for (int ib = 0; ib < nb; ++ib) {
                            double dv = f0a * fb0[ib];
                            if (n_spins > 1) dv += f1a * fb1[ib];
                            if (dv == 0.0) continue;
                            const int ab = ia * nb + ib;
                            const double* hc = hc_base + (size_t)ab * (size_t)n_herm;
                            double s0 = 0.0, s1 = 0.0, s2 = 0.0;
                            for (int h = 0; h < n_herm; ++h) {
                                const double w = __ldg(&hc[h]);
                                s0 += w * r_md[s_sx[h]];
                                s1 += w * r_md[s_sy[h]];
                                s2 += w * r_md[s_sz[h]];
                            }
                            gr_t[0] -= dv * s0;
                            gr_t[1] -= dv * s1;
                            gr_t[2] -= dv * s2;
                            if (do_da) {
                                const size_t doff = (size_t)ab * (size_t)n_herm_g;
                                double a0 = 0.0, a1 = 0.0, a2 = 0.0;
                                for (int h = 0; h < n_herm_g; ++h) {
                                    const double rv = r_md[h];
                                    a0 += __ldg(&hx_base[doff + h]) * rv;
                                    a1 += __ldg(&hy_base[doff + h]) * rv;
                                    a2 += __ldg(&hz_base[doff + h]) * rv;
                                }
                                ga_t[0] += dv * a0;
                                ga_t[1] += dv * a1;
                                ga_t[2] += dv * a2;
                            }
                        }
                    }
                }
            }
            for (int q = 0; q < 3; ++q) {
                if (same_ab) {
                    ga_acc[q] -= gr_t[q];
                } else {
                    ga_acc[q] += ga_t[q];
                    gb_acc[q] -= (ga_t[q] + gr_t[q]);
                }
            }
        }
        const int lane = (int)threadIdx.x & 31;
        const unsigned int act_mask = __ballot_sync(0xffffffffu, active_g);
        if (act_mask != 0) {
            const int first_lane = __ffs(act_mask) - 1;
            const int first_ha = __shfl_sync(0xffffffffu, h_atom, first_lane);
            const bool same_ha = (__all_sync(0xffffffffu, !active_g || h_atom == first_ha) != 0);
            if (same_ha) {
                for (int q = 0; q < 3; ++q) {
                    double v = gr_t[q];
                    for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(0xffffffffu, v, off);
                    if (lane == 0 && v != 0.0) atomicAdd(&grad_out[(size_t)first_ha * 3 + q], v);
                }
            } else if (active_g) {
                for (int q = 0; q < 3; ++q) {
                    if (gr_t[q] != 0.0) atomicAdd(&grad_out[(size_t)h_atom * 3 + q], gr_t[q]);
                }
            }
        }
    }

    const int lane = (int)threadIdx.x & 31;
    for (int q = 0; q < 3; ++q) {
        double va = ga_acc[q];
        double vb = gb_acc[q];
        for (int off = 16; off > 0; off >>= 1) {
            va += __shfl_down_sync(0xffffffffu, va, off);
            vb += __shfl_down_sync(0xffffffffu, vb, off);
        }
        if (lane == 0) {
            if (va != 0.0) atomicAdd(&grad_out[(size_t)sp.atom_a * 3 + q], va);
            if (!same_ab && vb != 0.0) atomicAdd(&grad_out[(size_t)sp.atom_b * 3 + q], vb);
        }
    }
}

extern "C" __global__ void cosx_gemm_f_df_kernel(
    const float* __restrict__ m_hi,
    const float* __restrict__ m_lo,
    const float* __restrict__ x_hi,
    const float* __restrict__ x_lo,
    double* __restrict__ f_out,
    int n_ao,
    int chunk_pts,
    int total_pts,
    int pt_offset,
    int n_vecs
) {
    const int v = (int)blockIdx.z;
    if (v >= n_vecs) return;
    const int tx = (int)threadIdx.x;
    const int ty = (int)threadIdx.y;
    const int mu_base = (int)blockIdx.y * 64;
    const int g_base = (int)blockIdx.x * 64;

    __shared__ float s_mh[64][17];
    __shared__ float s_ml[64][17];
    __shared__ float s_xh[16][65];
    __shared__ float s_xl[16][65];
    const size_t m_off = (size_t)v * (size_t)n_ao * (size_t)n_ao;
    const float* mh_v = m_hi + m_off;
    const float* ml_v = m_lo + m_off;

    float acc_h[4][4];
    float acc_l[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc_h[i][j] = 0.0f;
            acc_l[i][j] = 0.0f;
        }
    }

    for (int k0 = 0; k0 < n_ao; k0 += 16) {
        const int kn = k0 + tx;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = ty + i * 16;
            const int mu = mu_base + r;
            const bool ok = (mu < n_ao && kn < n_ao);
            const size_t idx = (size_t)mu * (size_t)n_ao + (size_t)kn;
            s_mh[r][tx] = ok ? mh_v[idx] : 0.0f;
            s_ml[r][tx] = ok ? ml_v[idx] : 0.0f;
        }
        const int km = k0 + ty;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = tx + j * 16;
            const int g = g_base + c;
            const bool ok = (km < n_ao && g < chunk_pts);
            const size_t idx = (size_t)km * (size_t)total_pts + (size_t)(pt_offset + g);
            s_xh[ty][c] = ok ? x_hi[idx] : 0.0f;
            s_xl[ty][c] = ok ? x_lo[idx] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            float ah[4], al[4], bh[4], bl[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ah[i] = s_mh[ty + i * 16][k];
                al[i] = s_ml[ty + i * 16][k];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                bh[j] = s_xh[k][tx + j * 16];
                bl[j] = s_xl[k][tx + j * 16];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    df_fma(ah[i], al[i], bh[j], bl[j], acc_h[i][j], acc_l[i][j]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int mu = mu_base + ty + i * 16;
        if (mu < n_ao) {
            double* row_out = f_out + ((size_t)v * (size_t)n_ao + (size_t)mu) * (size_t)chunk_pts;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int g = g_base + tx + j * 16;
                if (g < chunk_pts) {
                    row_out[g] = (double)acc_h[i][j] + (double)acc_l[i][j];
                }
            }
        }
    }
}

extern "C" __global__ void cosx_gemm_khat_df_kernel(
    const double* __restrict__ g_in,
    const float* __restrict__ x_hi,
    const float* __restrict__ x_lo,
    double* __restrict__ khat_out,
    int n_ao,
    int chunk_pts,
    int total_pts,
    int pt_offset,
    int n_vecs
) {
    const int v = (int)blockIdx.z;
    if (v >= n_vecs) return;
    const int tx = (int)threadIdx.x;
    const int ty = (int)threadIdx.y;
    const int mu_base = (int)blockIdx.y * 64;
    const int nu_base = (int)blockIdx.x * 64;

    __shared__ float s_gh[64][17];
    __shared__ float s_gl[64][17];
    __shared__ float s_xh[16][65];
    __shared__ float s_xl[16][65];
    const double* g_v = g_in + (size_t)v * (size_t)n_ao * (size_t)chunk_pts;

    float acc_h[4][4];
    float acc_l[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc_h[i][j] = 0.0f;
            acc_l[i][j] = 0.0f;
        }
    }

    for (int g0 = 0; g0 < chunk_pts; g0 += 16) {
        const int gx = g0 + tx;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = ty + i * 16;
            const int mu = mu_base + r;
            const double gv = (mu < n_ao && gx < chunk_pts) ? g_v[(size_t)mu * (size_t)chunk_pts + (size_t)gx] : 0.0;
            const float gh = (float)gv;
            s_gh[r][tx] = gh;
            s_gl[r][tx] = (float)(gv - (double)gh);
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = ty + j * 16;
            const int nu = nu_base + c;
            const bool ok = (nu < n_ao && gx < chunk_pts);
            const size_t idx = (size_t)nu * (size_t)total_pts + (size_t)(pt_offset + gx);
            s_xh[tx][c] = ok ? x_hi[idx] : 0.0f;
            s_xl[tx][c] = ok ? x_lo[idx] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            float ah[4], al[4], bh[4], bl[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
                ah[i] = s_gh[ty + i * 16][k];
                al[i] = s_gl[ty + i * 16][k];
            }
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                bh[j] = s_xh[k][tx + j * 16];
                bl[j] = s_xl[k][tx + j * 16];
            }
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    df_fma(ah[i], al[i], bh[j], bl[j], acc_h[i][j], acc_l[i][j]);
                }
            }
        }
        __syncthreads();
    }

    double* khat_v = khat_out + (size_t)v * (size_t)n_ao * (size_t)n_ao;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int mu = mu_base + ty + i * 16;
        if (mu < n_ao) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int nu = nu_base + tx + j * 16;
                if (nu < n_ao) {
                    khat_v[(size_t)mu * (size_t)n_ao + (size_t)nu] += (double)acc_h[i][j] + (double)acc_l[i][j];
                }
            }
        }
    }
}


__device__ __forceinline__ float cosx_effective_bound_f32(
    const CosxShellPairGpu& sp,
    float px,
    float py,
    float pz,
    float extra_rad
) {
    const float dx = (float)sp.p_center[0] - px;
    const float dy = (float)sp.p_center[1] - py;
    const float dz = (float)sp.p_center[2] - pz;
    const float d2 = fmaf(dx, dx, fmaf(dy, dy, dz * dz));
    const float reach = (float)sp.p_radius + extra_rad;
    if (d2 <= reach * reach || sp.l_sum > 6) {
        return (float)sp.pair_bound;
    }
    const float d_box = sqrtf(d2) - reach;
    if (d_box <= 1e-4f) {
        return (float)sp.pair_bound;
    }
    const float inv_d = __fdividef(1.0f, d_box);
    float pwr = inv_d;
    float mult_bound = 0.0f;
    for (int k = 0; k <= sp.l_sum; ++k) {
        mult_bound = fmaf((float)sp.q_multipole[k], pwr, mult_bound);
        pwr *= inv_d;
    }
    return fminf(mult_bound * 1.01f, (float)sp.pair_bound);
}

template <int MAX_L, int MAX_NF, int MAX_HERM, int SMEM_LEN>
__device__ __forceinline__ void cosx_contract_f32_impl(
    const CosxShellPairGpu* __restrict__ pairs,
    const CosxPrimPairGpu* __restrict__ prims,
    const float* __restrict__ h_coeff_f32,
    const float* __restrict__ grid_cx,
    const float* __restrict__ grid_cy,
    const float* __restrict__ grid_cz,
    const float4* __restrict__ tile_bounds,
    const float* __restrict__ f_in_f32,
    const float* __restrict__ ao_max_f32,
    float* __restrict__ g_out_f32,
    const float* __restrict__ boys_table_f32,
    int pair_offset,
    int bucket_count,
    int n_pts,
    int pt_offset,
    int n_ao,
    float omega,
    int has_omega,
    float rsh_alpha,
    float rsh_beta,
    float thresh
) {
    const int local_pid = (int)blockIdx.x;
    if (local_pid >= bucket_count) return;
    const CosxShellPairGpu sp = pairs[pair_offset + local_pid];
    const int off_a = sp.ao_off_a;
    const int off_b = sp.ao_off_b;
    const int na = sp.na;
    const int nb = sp.nb;
    const int l_sum = sp.l_sum;
    const int prim_start = sp.prim_start;
    const int n_prims = sp.n_prims;
    const int n_herm = sp.n_herm;
    const bool off_diag = (off_a != off_b);

    float blk_fmax = 0.0f;
    for (int ia = 0; ia < na; ++ia) blk_fmax = fmaxf(blk_fmax, ao_max_f32[off_a + ia]);
    if (off_diag) {
        for (int ib = 0; ib < nb; ++ib) blk_fmax = fmaxf(blk_fmax, ao_max_f32[off_b + ib]);
    }
    const float rsh_scale = fabsf(rsh_alpha) + (has_omega ? fabsf(rsh_beta) : 0.0f);
    if (rsh_scale * (float)sp.pair_bound * blk_fmax < thresh) return;

    __shared__ float sh_hc_f32[SMEM_LEN];
    const int n_tiles = (n_pts + (int)blockDim.x - 1) / (int)blockDim.x;

    for (int t_step = 0; t_step < n_tiles; ++t_step) {
        const int tile_idx = (t_step + local_pid) % n_tiles;
        const int g_base = tile_idx * (int)blockDim.x;

        // Tile-level bounding-sphere skip (1 check for entire 128/256-pt tile!)
        const float4 tb = tile_bounds[(pt_offset + g_base) >> 8];
        if (rsh_scale * cosx_effective_bound_f32(sp, tb.x, tb.y, tb.z, tb.w) * blk_fmax < thresh) {
            continue;
        }

        const int g = g_base + (int)threadIdx.x;
        float fa[MAX_NF], fb[MAX_NF], ga[MAX_NF], gb[MAX_NF];
        float px = 0.0f, py = 0.0f, pz = 0.0f;
        bool active_g = false;
        if (g < n_pts) {
            const int gg = pt_offset + g;
            px = grid_cx[gg];
            py = grid_cy[gg];
            pz = grid_cz[gg];
            const float eff_b = rsh_scale * cosx_effective_bound_f32(sp, px, py, pz, 0.0f);
            if (eff_b * blk_fmax >= thresh) {
                float f_max = 0.0f;
                for (int ia = 0; ia < na; ++ia) {
                    const float v0 = f_in_f32[(size_t)(off_a + ia) * (size_t)n_pts + (size_t)g];
                    fa[ia] = v0;
                    f_max = fmaxf(f_max, fabsf(v0));
                }
                if (off_diag) {
                    for (int ib = 0; ib < nb; ++ib) {
                        const float v0 = f_in_f32[(size_t)(off_b + ib) * (size_t)n_pts + (size_t)g];
                        fb[ib] = v0;
                        f_max = fmaxf(f_max, fabsf(v0));
                    }
                }
                active_g = (eff_b * f_max >= thresh);
            }
        }
        if (__syncthreads_or(active_g) == 0) continue;

        for (int i = 0; i < na; ++i) ga[i] = 0.0f;
        for (int i = 0; i < nb; ++i) gb[i] = 0.0f;

        if (l_sum == 0) {
            if (active_g) {
                const float fa0 = fa[0];
                const float fb0 = off_diag ? fb[0] : fa0;
                float acc_a = 0.0f;
                float acc_b = 0.0f;
                for (int pp = 0; pp < n_prims; ++pp) {
                    const CosxPrimPairGpu& pr = prims[prim_start + pp];
                    const float pcx = (float)pr.p[0] - px;
                    const float pcy = (float)pr.p[1] - py;
                    const float pcz = (float)pr.p[2] - pz;
                    const float pc2 = fmaf(pcx, pcx, fmaf(pcy, pcy, pcz * pcz));
                    float b0[1];
                    cosx_boys_rsh_f32_dev(0, (float)pr.gamma, pc2, omega, has_omega, rsh_alpha, rsh_beta, boys_table_f32, b0);
                    const float val = (float)pr.prefac * b0[0] * __ldg(&h_coeff_f32[pr.h_offset]);
                    acc_a = fmaf(val, fb0, acc_a);
                    if (off_diag) acc_b = fmaf(val, fa0, acc_b);
                }
                ga[0] = acc_a;
                if (off_diag) gb[0] = acc_b;
            }
        } else {
            for (int pp = 0; pp < n_prims; ++pp) {
                const CosxPrimPairGpu& pr = prims[prim_start + pp];
                const float* hc_src_f32 = h_coeff_f32 + pr.h_offset;
                const int hc_len = na * nb * n_herm;
                for (int idx = (int)threadIdx.x; idx < hc_len; idx += (int)blockDim.x) {
                    sh_hc_f32[idx] = hc_src_f32[idx];
                }
                __syncthreads();
                if (active_g) {
                    const float pcx = (float)pr.p[0] - px;
                    const float pcy = (float)pr.p[1] - py;
                    const float pcz = (float)pr.p[2] - pz;
                    const float pc2 = fmaf(pcx, pcx, fmaf(pcy, pcy, pcz * pcz));
                    float boys[MAX_L + 1];
                    cosx_boys_rsh_f32_dev(l_sum, (float)pr.gamma, pc2, omega, has_omega, rsh_alpha, rsh_beta, boys_table_f32, boys);
                    float r_md[MAX_HERM];
                    cosx_eval_md_r0_f32_dev(l_sum, (float)pr.gamma, (float)pr.prefac, pcx, pcy, pcz, boys, r_md);
                    for (int ia = 0; ia < na; ++ia) {
                        float acc_a = ga[ia];
                        const float fai = fa[ia];
                        for (int ib = 0; ib < nb; ++ib) {
                            const float* hc = sh_hc_f32 + (size_t)(ia * nb + ib) * (size_t)n_herm;
                            float vf = 0.0f;
                            for (int u = 0; u < n_herm; ++u) {
                                vf = fmaf(hc[u], r_md[u], vf);
                            }
                            acc_a = fmaf(vf, off_diag ? fb[ib] : fa[ib], acc_a);
                            if (off_diag) gb[ib] = fmaf(vf, fai, gb[ib]);
                        }
                        ga[ia] = acc_a;
                    }
                }
                __syncthreads();
            }
        }

        if (active_g) {
            for (int ia = 0; ia < na; ++ia) {
                if (ga[ia] != 0.0f) {
                    atomicAdd(&g_out_f32[(size_t)(off_a + ia) * (size_t)n_pts + (size_t)g], ga[ia]);
                }
            }
            if (off_diag) {
                for (int ib = 0; ib < nb; ++ib) {
                    if (gb[ib] != 0.0f) {
                        atomicAdd(&g_out_f32[(size_t)(off_b + ib) * (size_t)n_pts + (size_t)g], gb[ib]);
                    }
                }
            }
        }
    }
}

extern "C" __global__ void cosx_contract_sp_f32_kernel(
    const CosxShellPairGpu* __restrict__ pairs,
    const CosxPrimPairGpu* __restrict__ prims,
    const float* __restrict__ h_coeff_f32,
    const float* __restrict__ grid_cx,
    const float* __restrict__ grid_cy,
    const float* __restrict__ grid_cz,
    const float4* __restrict__ tile_bounds,
    const float* __restrict__ f_in_f32,
    const float* __restrict__ ao_max_f32,
    float* __restrict__ g_out_f32,
    const float* __restrict__ boys_table_f32,
    int pair_offset,
    int bucket_count,
    int n_pts,
    int pt_offset,
    int n_ao,
    float omega,
    int has_omega,
    float rsh_alpha,
    float rsh_beta,
    float thresh
) {
    cosx_contract_f32_impl<2, 3, 10, 128>(
        pairs, prims, h_coeff_f32, grid_cx, grid_cy, grid_cz, tile_bounds,
        f_in_f32, ao_max_f32, g_out_f32, boys_table_f32,
        pair_offset, bucket_count, n_pts, pt_offset, n_ao,
        omega, has_omega, rsh_alpha, rsh_beta, thresh
    );
}

extern "C" __global__ void cosx_contract_d_f32_kernel(
    const CosxShellPairGpu* __restrict__ pairs,
    const CosxPrimPairGpu* __restrict__ prims,
    const float* __restrict__ h_coeff_f32,
    const float* __restrict__ grid_cx,
    const float* __restrict__ grid_cy,
    const float* __restrict__ grid_cz,
    const float4* __restrict__ tile_bounds,
    const float* __restrict__ f_in_f32,
    const float* __restrict__ ao_max_f32,
    float* __restrict__ g_out_f32,
    const float* __restrict__ boys_table_f32,
    int pair_offset,
    int bucket_count,
    int n_pts,
    int pt_offset,
    int n_ao,
    float omega,
    int has_omega,
    float rsh_alpha,
    float rsh_beta,
    float thresh
) {
    cosx_contract_f32_impl<4, 6, 35, 1280>(
        pairs, prims, h_coeff_f32, grid_cx, grid_cy, grid_cz, tile_bounds,
        f_in_f32, ao_max_f32, g_out_f32, boys_table_f32,
        pair_offset, bucket_count, n_pts, pt_offset, n_ao,
        omega, has_omega, rsh_alpha, rsh_beta, thresh
    );
}

extern "C" __global__ void zero_floats_kernel(float* dst, size_t n) {
    const size_t idx = (size_t)blockIdx.x * (size_t)blockDim.x + (size_t)threadIdx.x;
    if (idx < n) dst[idx] = 0.0f;
}

extern "C" __global__ void cosx_gemm_f_f32_out_f32_kernel(
    const float* __restrict__ m_eff_f32,
    const float* __restrict__ x_f32,
    float* __restrict__ f_out_f32,
    int n_ao,
    int chunk_pts,
    int total_pts,
    int pt_offset,
    int n_vecs
) {
    const int v = (int)blockIdx.z;
    if (v >= n_vecs) return;
    const int tx = (int)threadIdx.x;
    const int ty = (int)threadIdx.y;
    const int mu_base = (int)blockIdx.y * 64;
    const int g_base = (int)blockIdx.x * 64;

    __shared__ float s_m[64][17];
    __shared__ float s_x[16][65];
    const float* m_v = m_eff_f32 + (size_t)v * (size_t)n_ao * (size_t)n_ao;

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    }

    for (int k0 = 0; k0 < n_ao; k0 += 16) {
        const int kn = k0 + tx;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = ty + i * 16;
            const int mu = mu_base + r;
            s_m[r][tx] = (mu < n_ao && kn < n_ao) ? m_v[(size_t)mu * (size_t)n_ao + (size_t)kn] : 0.0f;
        }
        const int km = k0 + ty;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = tx + j * 16;
            const int g = g_base + c;
            s_x[ty][c] = (km < n_ao && g < chunk_pts) ? x_f32[(size_t)km * (size_t)total_pts + (size_t)(pt_offset + g)] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = s_m[ty + i * 16][k];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = s_x[k][tx + j * 16];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int mu = mu_base + ty + i * 16;
        if (mu < n_ao) {
            float* row_out = f_out_f32 + ((size_t)v * (size_t)n_ao + (size_t)mu) * (size_t)chunk_pts;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int g = g_base + tx + j * 16;
                if (g < chunk_pts) row_out[g] = acc[i][j];
            }
        }
    }
}

extern "C" __global__ void cosx_ao_max_f32_kernel(
    const float* __restrict__ f_in_f32,
    float* __restrict__ ao_max_out,
    int n_ao,
    int chunk_pts,
    int n_vecs
) {
    const int mu = (int)blockIdx.x;
    if (mu >= n_ao) return;
    __shared__ float s_max[256];
    const size_t vec_stride = (size_t)n_ao * (size_t)chunk_pts;
    float mx = 0.0f;
    for (int v = 0; v < n_vecs; ++v) {
        const float* row = f_in_f32 + (size_t)v * vec_stride + (size_t)mu * (size_t)chunk_pts;
        for (int g = (int)threadIdx.x; g < chunk_pts; g += (int)blockDim.x) {
            mx = fmaxf(mx, fabsf(row[g]));
        }
    }
    s_max[threadIdx.x] = mx;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) s_max[threadIdx.x] = fmaxf(s_max[threadIdx.x], s_max[threadIdx.x + s]);
        __syncthreads();
    }
    if (threadIdx.x == 0) ao_max_out[mu] = s_max[0];
}

extern "C" __global__ void cosx_gemm_khat_f32_in_f32_kernel(
    const float* __restrict__ g_in_f32,
    const float* __restrict__ x_f32,
    double* __restrict__ khat_out,
    int n_ao,
    int chunk_pts,
    int total_pts,
    int pt_offset,
    int n_vecs
) {
    const int v = (int)blockIdx.z;
    if (v >= n_vecs) return;
    const int tx = (int)threadIdx.x;
    const int ty = (int)threadIdx.y;
    const int mu_base = (int)blockIdx.y * 64;
    const int nu_base = (int)blockIdx.x * 64;

    __shared__ float s_g[64][17];
    __shared__ float s_x[16][65];
    const float* g_v = g_in_f32 + (size_t)v * (size_t)n_ao * (size_t)chunk_pts;

    double acc_d[4][4];
    float acc_blk[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc_d[i][j] = 0.0;
            acc_blk[i][j] = 0.0f;
        }
    }

    int blk_steps = 0;
    for (int g0 = 0; g0 < chunk_pts; g0 += 16) {
        const int gx = g0 + tx;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = ty + i * 16;
            const int mu = mu_base + r;
            s_g[r][tx] = (mu < n_ao && gx < chunk_pts) ? g_v[(size_t)mu * (size_t)chunk_pts + (size_t)gx] : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = ty + j * 16;
            const int nu = nu_base + c;
            s_x[tx][c] = (nu < n_ao && gx < chunk_pts) ? x_f32[(size_t)nu * (size_t)total_pts + (size_t)(pt_offset + gx)] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            float a[4], b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = s_g[ty + i * 16][k];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = s_x[k][tx + j * 16];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) acc_blk[i][j] = fmaf(a[i], b[j], acc_blk[i][j]);
            }
        }
        __syncthreads();
        ++blk_steps;
        if (blk_steps == 16) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc_d[i][j] += (double)acc_blk[i][j];
                    acc_blk[i][j] = 0.0f;
                }
            }
            blk_steps = 0;
        }
    }
    double* khat_v = khat_out + (size_t)v * (size_t)n_ao * (size_t)n_ao;
#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int mu = mu_base + ty + i * 16;
        if (mu < n_ao) {
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int nu = nu_base + tx + j * 16;
                if (nu < n_ao) {
                    khat_v[(size_t)mu * (size_t)n_ao + (size_t)nu] += acc_d[i][j] + (double)acc_blk[i][j];
                }
            }
        }
    }
}

extern "C" __global__ void cosx_gemm_f_f32_kernel(
    const float* __restrict__ m_eff_f32,
    const float* __restrict__ x_f32,
    double* __restrict__ f_out,
    int n_ao,
    int chunk_pts,
    int total_pts,
    int pt_offset,
    int n_vecs
) {
    const int v = (int)blockIdx.z;
    if (v >= n_vecs) return;
    const int tx = (int)threadIdx.x;
    const int ty = (int)threadIdx.y;
    const int mu_base = (int)blockIdx.y * 64;
    const int g_base = (int)blockIdx.x * 64;

    __shared__ float s_m[64][17];
    __shared__ float s_x[16][65];
    const float* m_v = m_eff_f32 + (size_t)v * (size_t)n_ao * (size_t)n_ao;

    float acc[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) acc[i][j] = 0.0f;
    }

    for (int k0 = 0; k0 < n_ao; k0 += 16) {
        const int kn = k0 + tx;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = ty + i * 16;
            const int mu = mu_base + r;
            s_m[r][tx] = (mu < n_ao && kn < n_ao) ? m_v[(size_t)mu * (size_t)n_ao + (size_t)kn] : 0.0f;
        }
        const int km = k0 + ty;
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = tx + j * 16;
            const int g = g_base + c;
            s_x[ty][c] = (km < n_ao && g < chunk_pts) ? x_f32[(size_t)km * (size_t)total_pts + (size_t)(pt_offset + g)] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            float a[4];
            float b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = s_m[ty + i * 16][k];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = s_x[k][tx + j * 16];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc[i][j] = fmaf(a[i], b[j], acc[i][j]);
                }
            }
        }
        __syncthreads();
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int mu = mu_base + ty + i * 16;
        if (mu < n_ao) {
            double* row_out = f_out + ((size_t)v * (size_t)n_ao + (size_t)mu) * (size_t)chunk_pts;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int g = g_base + tx + j * 16;
                if (g < chunk_pts) {
                    row_out[g] = (double)acc[i][j];
                }
            }
        }
    }
}

extern "C" __global__ void cosx_ao_max_kernel(
    const double* __restrict__ f_in,
    double* __restrict__ ao_max_out,
    int n_ao,
    int chunk_pts,
    int n_vecs
) {
    const int mu = (int)blockIdx.x;
    if (mu >= n_ao) return;
    __shared__ double s_max[256];
    const size_t vec_stride = (size_t)n_ao * (size_t)chunk_pts;
    double mx = 0.0;
    for (int v = 0; v < n_vecs; ++v) {
        const double* row = f_in + (size_t)v * vec_stride + (size_t)mu * (size_t)chunk_pts;
        for (int g = (int)threadIdx.x; g < chunk_pts; g += (int)blockDim.x) {
            mx = fmax(mx, fabs(row[g]));
        }
    }
    s_max[threadIdx.x] = mx;
    __syncthreads();
    for (int s = 128; s > 0; s >>= 1) {
        if ((int)threadIdx.x < s) {
            s_max[threadIdx.x] = fmax(s_max[threadIdx.x], s_max[threadIdx.x + s]);
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        ao_max_out[mu] = s_max[0];
    }
}

// Khat[v, mu, nu] += sum_{g=0..chunk_pts} (float)G[v, mu, g] * X_f32[nu, pt_offset + g]
extern "C" __global__ void cosx_gemm_khat_f32_kernel(
    const double* __restrict__ g_in,
    const float* __restrict__ x_f32,
    double* __restrict__ khat_out,
    int n_ao,
    int chunk_pts,
    int total_pts,
    int pt_offset,
    int n_vecs
) {
    const int v = (int)blockIdx.z;
    if (v >= n_vecs) return;
    const int tx = (int)threadIdx.x;
    const int ty = (int)threadIdx.y;
    const int mu_base = (int)blockIdx.y * 64;
    const int nu_base = (int)blockIdx.x * 64;

    __shared__ float s_g[64][17];
    __shared__ float s_x[16][65];
    const double* g_v = g_in + (size_t)v * (size_t)n_ao * (size_t)chunk_pts;

    double acc_d[4][4];
    float acc_blk[4][4];
#pragma unroll
    for (int i = 0; i < 4; ++i) {
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            acc_d[i][j] = 0.0;
            acc_blk[i][j] = 0.0f;
        }
    }

    int blk_steps = 0;
    for (int g0 = 0; g0 < chunk_pts; g0 += 16) {
        const int gx = g0 + tx;
#pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int r = ty + i * 16;
            const int mu = mu_base + r;
            s_g[r][tx] = (mu < n_ao && gx < chunk_pts) ? (float)g_v[(size_t)mu * (size_t)chunk_pts + (size_t)gx] : 0.0f;
        }
#pragma unroll
        for (int j = 0; j < 4; ++j) {
            const int c = ty + j * 16;
            const int nu = nu_base + c;
            s_x[tx][c] = (nu < n_ao && gx < chunk_pts) ? x_f32[(size_t)nu * (size_t)total_pts + (size_t)(pt_offset + gx)] : 0.0f;
        }
        __syncthreads();
#pragma unroll
        for (int k = 0; k < 16; ++k) {
            float a[4];
            float b[4];
#pragma unroll
            for (int i = 0; i < 4; ++i) a[i] = s_g[ty + i * 16][k];
#pragma unroll
            for (int j = 0; j < 4; ++j) b[j] = s_x[k][tx + j * 16];
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc_blk[i][j] = fmaf(a[i], b[j], acc_blk[i][j]);
                }
            }
        }
        __syncthreads();
        if (++blk_steps == 16) {
#pragma unroll
            for (int i = 0; i < 4; ++i) {
#pragma unroll
                for (int j = 0; j < 4; ++j) {
                    acc_d[i][j] += (double)acc_blk[i][j];
                    acc_blk[i][j] = 0.0f;
                }
            }
            blk_steps = 0;
        }
    }

#pragma unroll
    for (int i = 0; i < 4; ++i) {
        const int mu = mu_base + ty + i * 16;
        if (mu < n_ao) {
            double* row_k = khat_out + ((size_t)v * (size_t)n_ao + (size_t)mu) * (size_t)n_ao;
#pragma unroll
            for (int j = 0; j < 4; ++j) {
                const int nu = nu_base + tx + j * 16;
                if (nu < n_ao) {
                    row_k[nu] += acc_d[i][j] + (double)acc_blk[i][j];
                }
            }
        }
    }
}

extern "C" __global__ void vxc_eval_batch_ao_grad_kernel(
    const AoShellGpu* __restrict__ shells,
    const AoPrimGpu* __restrict__ prims,
    const AoCompGpu* __restrict__ comps,
    const GridPtGpu* __restrict__ pts,
    const int* __restrict__ cand_shells,
    const VxcBatchAccumMeta* __restrict__ metas,
    int* __restrict__ ao_mu_buf,
    double* __restrict__ phi_buf,
    double* __restrict__ gx_buf,
    double* __restrict__ gy_buf,
    double* __restrict__ gz_buf
) {
    const int cb = (int)blockIdx.x;
    const int lg = (int)threadIdx.x;
    const VxcBatchAccumMeta meta = metas[cb];
    const int B = meta.pt_count;
    const bool active = (lg < B);

    double px_x = 0.0, px_y = 0.0, px_z = 0.0;
    if (active) {
        const int g = meta.pt_start + lg;
        const GridPtGpu& pt = pts[g];
        px_x = pt.x; px_y = pt.y; px_z = pt.z;
    }

    int local_a = 0;
    for (int ci = meta.c_start; ci < meta.c_end; ++ci) {
        const AoShellGpu& sh = shells[cand_shells[ci]];
        const int n_funcs = sh.n_funcs;
        if (lg == 0) {
            for (int ic = 0; ic < n_funcs; ++ic) {
                ao_mu_buf[(size_t)meta.ao_offset + (size_t)(local_a + ic)] = sh.ao_offset + ic;
            }
        }
        if (active) {
            const double dx = px_x - sh.center[0];
            const double dy = px_y - sh.center[1];
            const double dz = px_z - sh.center[2];
            const double r2 = dx * dx + dy * dy + dz * dz;
            bool eval_sh = (r2 <= sh.r2_cutoff);
            double r0 = 0.0, r1 = 0.0;
            if (eval_sh) {
                for (int pi = 0; pi < sh.n_prims; ++pi) {
                    const AoPrimGpu& pr = prims[sh.prim_start + pi];
                    const double e = pr.weighted_norm * exp(-pr.exponent * r2);
                    r0 += e;
                    r1 -= 2.0 * pr.exponent * e;
                }
                if (fabs(r0) < 1e-18 && fabs(r1) < 1e-18) eval_sh = false;
            }
            for (int ic = 0; ic < n_funcs; ++ic) {
                double out_phi = 0.0;
                double out_gx = 0.0;
                double out_gy = 0.0;
                double out_gz = 0.0;
                if (eval_sh) {
                    const AoCompGpu& cp = comps[sh.comp_start + ic];
                    double px, dpx, py, dpy, pz, dpz;
                    pow_d0_d1_dev(dx, cp.lx, px, dpx);
                    pow_d0_d1_dev(dy, cp.ly, py, dpy);
                    pow_d0_d1_dev(dz, cp.lz, pz, dpz);
                    const double m = px * py * pz;
                    const double val = cp.scale * m * r0;
                    const double gx = cp.scale * (dpx * py * pz * r0 + m * dx * r1);
                    const double gy = cp.scale * (px * dpy * pz * r0 + m * dy * r1);
                    const double gz = cp.scale * (px * py * dpz * r0 + m * dz * r1);
                    if (fabs(val) > 1e-16 || fabs(gx) > 1e-16 || fabs(gy) > 1e-16 || fabs(gz) > 1e-16) {
                        out_phi = val;
                        out_gx = gx;
                        out_gy = gy;
                        out_gz = gz;
                    }
                }
                const size_t idx = meta.mat_offset + (size_t)(local_a + ic) * (size_t)B + (size_t)lg;
                phi_buf[idx] = out_phi;
                gx_buf[idx] = out_gx;
                gy_buf[idx] = out_gy;
                gz_buf[idx] = out_gz;
            }
        }
        local_a += n_funcs;
    }
}

extern "C" __global__ void vxc_contract_batch_rho_grad_kernel(
    const VxcBatchAccumMeta* __restrict__ metas,
    const VxcTileItem* __restrict__ tiles,
    const int* __restrict__ ao_mu_buf,
    const double* __restrict__ p_mat,
    const double* __restrict__ phi_buf,
    const double* __restrict__ gx_buf,
    const double* __restrict__ gy_buf,
    const double* __restrict__ gz_buf,
    double* __restrict__ rho_grad_out,
    int n_tiles,
    int n_ao
) {
    const int tid_blk = (int)blockIdx.x;
    if (tid_blk >= n_tiles) return;
    const VxcTileItem tile = tiles[tid_blk];
    const VxcBatchAccumMeta meta = metas[tile.cb];
    const int M = meta.m_ao;
    const int B = meta.pt_count;
    const int i0 = tile.i0;
    const int tx = (int)threadIdx.x;
    const int ty = (int)threadIdx.y;

    __shared__ int s_mui[16];
    __shared__ int s_muj[16];
    __shared__ float s_ph[16][17];
    __shared__ float s_pl[16][17];
    __shared__ float s_phih[16][65];
    __shared__ float s_phil[16][65];
    __shared__ double s_red[4][16][17];

    if (ty == 0) {
        s_mui[tx] = (i0 + tx < M) ? ao_mu_buf[(size_t)meta.ao_offset + (size_t)(i0 + tx)] : -1;
    }
    __syncthreads();

    const int mui = s_mui[ty];
    const double* p_row = (mui >= 0) ? (p_mat + (size_t)mui * (size_t)n_ao) : nullptr;
    const double* phi_b = phi_buf + meta.mat_offset;
    const double* gx_b = gx_buf + meta.mat_offset;
    const double* gy_b = gy_buf + meta.mat_offset;
    const double* gz_b = gz_buf + meta.mat_offset;
    const int gi = i0 + ty;

    for (int g0 = 0; g0 < B; g0 += 64) {
        double t0 = 0.0;
        double t1 = 0.0;
        double t2 = 0.0;
        double t3 = 0.0;
        const int k0 = g0 + tx;
        const int k1 = k0 + 16;
        const int k2 = k0 + 32;
        const int k3 = k0 + 48;

        for (int j0 = 0; j0 < M; j0 += 16) {
            if (ty == 0) {
                s_muj[tx] = (j0 + tx < M) ? ao_mu_buf[(size_t)meta.ao_offset + (size_t)(j0 + tx)] : -1;
            }
            __syncthreads();

            const int muj = s_muj[tx];
            const double pv_d = (p_row != nullptr && muj >= 0) ? p_row[muj] : 0.0;
            const float pv_h = (float)pv_d;
            s_ph[ty][tx] = pv_h;
            s_pl[ty][tx] = (float)(pv_d - (double)pv_h);

            const int gj = j0 + ty;
            if (gj < M) {
                const double* phi_row = phi_b + (size_t)gj * (size_t)B;
                const double v0 = (k0 < B) ? phi_row[k0] : 0.0;
                const double v1 = (k1 < B) ? phi_row[k1] : 0.0;
                const double v2 = (k2 < B) ? phi_row[k2] : 0.0;
                const double v3 = (k3 < B) ? phi_row[k3] : 0.0;
                const float h0 = (float)v0, h1 = (float)v1, h2 = (float)v2, h3 = (float)v3;
                s_phih[ty][tx]      = h0; s_phil[ty][tx]      = (float)(v0 - (double)h0);
                s_phih[ty][tx + 16] = h1; s_phil[ty][tx + 16] = (float)(v1 - (double)h1);
                s_phih[ty][tx + 32] = h2; s_phil[ty][tx + 32] = (float)(v2 - (double)h2);
                s_phih[ty][tx + 48] = h3; s_phil[ty][tx + 48] = (float)(v3 - (double)h3);
            } else {
                s_phih[ty][tx]      = 0.0f; s_phil[ty][tx]      = 0.0f;
                s_phih[ty][tx + 16] = 0.0f; s_phil[ty][tx + 16] = 0.0f;
                s_phih[ty][tx + 32] = 0.0f; s_phil[ty][tx + 32] = 0.0f;
                s_phih[ty][tx + 48] = 0.0f; s_phil[ty][tx + 48] = 0.0f;
            }
            __syncthreads();

            if (mui >= 0) {
                float h0 = 0.0f, l0 = 0.0f, h1 = 0.0f, l1 = 0.0f;
                float h2 = 0.0f, l2 = 0.0f, h3 = 0.0f, l3 = 0.0f;
#pragma unroll
                for (int k = 0; k < 16; ++k) {
                    const float ph = s_ph[ty][k];
                    const float pl = s_pl[ty][k];
                    df_fma(ph, pl, s_phih[k][tx],      s_phil[k][tx],      h0, l0);
                    df_fma(ph, pl, s_phih[k][tx + 16], s_phil[k][tx + 16], h1, l1);
                    df_fma(ph, pl, s_phih[k][tx + 32], s_phil[k][tx + 32], h2, l2);
                    df_fma(ph, pl, s_phih[k][tx + 48], s_phil[k][tx + 48], h3, l3);
                }
                t0 += (double)h0 + (double)l0;
                t1 += (double)h1 + (double)l1;
                t2 += (double)h2 + (double)l2;
                t3 += (double)h3 + (double)l3;
            }
            __syncthreads();
        }

        for (int q = 0; q < 4; ++q) {
            if (g0 + q * 16 >= B) break;
            const int kg = g0 + q * 16 + tx;
            const double tv = (q == 0) ? t0 : ((q == 1) ? t1 : ((q == 2) ? t2 : t3));
            double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0;
            if (gi < M && kg < B) {
                const size_t idx = (size_t)gi * (size_t)B + (size_t)kg;
                c0 = tv * phi_b[idx];
                const double two_t = 2.0 * tv;
                c1 = two_t * gx_b[idx];
                c2 = two_t * gy_b[idx];
                c3 = two_t * gz_b[idx];
            }
            s_red[0][ty][tx] = c0;
            s_red[1][ty][tx] = c1;
            s_red[2][ty][tx] = c2;
            s_red[3][ty][tx] = c3;
            __syncthreads();

            if (ty < 4 && kg < B) {
                double sum = 0.0;
#pragma unroll
                for (int r = 0; r < 16; ++r) {
                    sum += s_red[ty][r][tx];
                }
                if (sum != 0.0) {
                    atomicAdd(&rho_grad_out[(size_t)(meta.pt_start + kg) * 4 + (size_t)ty], sum);
                }
            }
            __syncthreads();
        }
    }
}

extern "C" __global__ void vxc_contract_batch_rho_grad_tau_kernel(
    const VxcBatchAccumMeta* __restrict__ metas,
    const VxcTileItem* __restrict__ tiles,
    const int* __restrict__ ao_mu_buf,
    const double* __restrict__ p_mat,
    const double* __restrict__ phi_buf,
    const double* __restrict__ gx_buf,
    const double* __restrict__ gy_buf,
    const double* __restrict__ gz_buf,
    double* __restrict__ rho_grad_out,
    double* __restrict__ tau_out,
    int n_tiles,
    int n_ao
) {
    const int tid_blk = (int)blockIdx.x;
    if (tid_blk >= n_tiles) return;
    const VxcTileItem tile = tiles[tid_blk];
    const VxcBatchAccumMeta meta = metas[tile.cb];
    const int M = meta.m_ao;
    const int B = meta.pt_count;
    const int i0 = tile.i0;
    const int tx = (int)threadIdx.x;
    const int ty = (int)threadIdx.y;

    __shared__ int s_mui[16];
    __shared__ int s_muj[16];
    __shared__ double s_p[16][17];
    __shared__ double s_buf[16][65];
    __shared__ double s_red[5][16][17];

    if (ty == 0) {
        s_mui[tx] = (i0 + tx < M) ? ao_mu_buf[(size_t)meta.ao_offset + (size_t)(i0 + tx)] : -1;
    }
    __syncthreads();

    const int mui = s_mui[ty];
    const double* p_row = (mui >= 0) ? (p_mat + (size_t)mui * (size_t)n_ao) : nullptr;
    const double* phi_b = phi_buf + meta.mat_offset;
    const double* gx_b = gx_buf + meta.mat_offset;
    const double* gy_b = gy_buf + meta.mat_offset;
    const double* gz_b = gz_buf + meta.mat_offset;
    const double* srcs[4] = {phi_b, gx_b, gy_b, gz_b};
    const int gi = i0 + ty;

    for (int g0 = 0; g0 < B; g0 += 64) {
        double acc[4][4] = {};
        const int k0 = g0 + tx;
        const int k1 = k0 + 16;
        const int k2 = k0 + 32;
        const int k3 = k0 + 48;

        for (int j0 = 0; j0 < M; j0 += 16) {
            if (ty == 0) {
                s_muj[tx] = (j0 + tx < M) ? ao_mu_buf[(size_t)meta.ao_offset + (size_t)(j0 + tx)] : -1;
            }
            __syncthreads();
            const int muj = s_muj[tx];
            s_p[ty][tx] = (p_row != nullptr && muj >= 0) ? p_row[muj] : 0.0;
            const int gj = j0 + ty;
            for (int ax = 0; ax < 4; ++ax) {
                if (gj < M) {
                    const double* row = srcs[ax] + (size_t)gj * (size_t)B;
                    s_buf[ty][tx]      = (k0 < B) ? row[k0] : 0.0;
                    s_buf[ty][tx + 16] = (k1 < B) ? row[k1] : 0.0;
                    s_buf[ty][tx + 32] = (k2 < B) ? row[k2] : 0.0;
                    s_buf[ty][tx + 48] = (k3 < B) ? row[k3] : 0.0;
                } else {
                    s_buf[ty][tx] = 0.0; s_buf[ty][tx + 16] = 0.0;
                    s_buf[ty][tx + 32] = 0.0; s_buf[ty][tx + 48] = 0.0;
                }
                __syncthreads();
                if (mui >= 0) {
#pragma unroll
                    for (int k = 0; k < 16; ++k) {
                        const double pv = s_p[ty][k];
                        acc[ax][0] += pv * s_buf[k][tx];
                        acc[ax][1] += pv * s_buf[k][tx + 16];
                        acc[ax][2] += pv * s_buf[k][tx + 32];
                        acc[ax][3] += pv * s_buf[k][tx + 48];
                    }
                }
                __syncthreads();
            }
        }

        for (int q = 0; q < 4; ++q) {
            if (g0 + q * 16 >= B) break;
            const int kg = g0 + q * 16 + tx;
            double c0 = 0.0, c1 = 0.0, c2 = 0.0, c3 = 0.0, c4 = 0.0;
            if (gi < M && kg < B) {
                const size_t idx = (size_t)gi * (size_t)B + (size_t)kg;
                const double t0 = acc[0][q], txv = acc[1][q], tyv = acc[2][q], tzv = acc[3][q];
                const double gxv = gx_b[idx], gyv = gy_b[idx], gzv = gz_b[idx];
                c0 = t0 * phi_b[idx];
                const double two_t = 2.0 * t0;
                c1 = two_t * gxv;
                c2 = two_t * gyv;
                c3 = two_t * gzv;
                c4 = 0.5 * (txv * gxv + tyv * gyv + tzv * gzv);
            }
            s_red[0][ty][tx] = c0;
            s_red[1][ty][tx] = c1;
            s_red[2][ty][tx] = c2;
            s_red[3][ty][tx] = c3;
            s_red[4][ty][tx] = c4;
            __syncthreads();

            if (ty < 5 && kg < B) {
                double sum = 0.0;
#pragma unroll
                for (int r = 0; r < 16; ++r) sum += s_red[ty][r][tx];
                if (sum != 0.0) {
                    if (ty < 4) {
                        atomicAdd(&rho_grad_out[(size_t)(meta.pt_start + kg) * 4 + (size_t)ty], sum);
                    } else {
                        atomicAdd(&tau_out[(size_t)(meta.pt_start + kg)], sum);
                    }
                }
            }
            __syncthreads();
        }
    }
}

__device__ __forceinline__ void boys_batch_dev(int max_m, double t, double* out) {
    if (t < 1e-10) {
        for (int m = 0; m <= max_m; ++m) {
            double dm = (double)(2 * m);
            out[m] = 1.0 / (dm + 1.0) - t / (dm + 3.0) + 0.5 * t * t / (dm + 5.0);
        }
        return;
    }
    if (t >= 35.0) {
        const double inv_2t = 0.5 / t;
        out[0] = 0.5 * sqrt(3.14159265358979323846 / t);
        for (int m = 1; m <= max_m; ++m) {
            out[m] = (double)(2 * m - 1) * out[m - 1] * inv_2t;
        }
        return;
    }
    if (t >= 4.0) {
        const double inv_2t = 0.5 / t;
        const double exp_mt = exp(-t);
        out[0] = 0.5 * sqrt(3.14159265358979323846 / t) * erf(sqrt(t));
        for (int m = 1; m <= max_m; ++m) {
            out[m] = ((double)(2 * m - 1) * out[m - 1] - exp_mt) * inv_2t;
        }
        return;
    }
    const double exp_mt = exp(-t);
    const double two_t = 2.0 * t;
    const int m_top = max_m + 34;
    double fm = 0.0;
    for (int m = m_top; m > max_m; --m) {
        fm = (two_t * fm + exp_mt) / (double)(2 * m - 1);
    }
    out[max_m] = fm;
    for (int m = max_m; m >= 1; --m) {
        fm = (two_t * fm + exp_mt) / (double)(2 * m - 1);
        out[m - 1] = fm;
    }
}

__device__ __forceinline__ void boys_batch_table_f64(
    int max_m,
    double rho,
    double pq2,
    double omega,
    int has_omega,
    const double* __restrict__ boys_table_f64,
    double* out
) {
    double t;
    double theta = 1.0;
    if (has_omega) {
        theta = omega / hypot(omega, sqrt(rho));
        t = rho * theta * theta * pq2;
    } else {
        t = rho * pq2;
    }

    if (boys_table_f64 != nullptr && max_m <= 16 && t >= 1e-14 && t <= 50.0) {
        int i = (int)llrint(8.0 * t);
        double h = (double)i * 0.125 - t;
        const double* row = boys_table_f64 + i * 26;
        double weights[10];
        weights[0] = 1.0;
        for (int k = 1; k < 10; ++k) {
            weights[k] = weights[k - 1] * h / (double)k;
        }
        for (int m = 0; m <= max_m; ++m) {
            double v = 0.0;
            for (int k = 9; k >= 0; --k) {
                v += weights[k] * __ldg(&row[m + k]);
            }
            out[m] = v;
        }
    } else {
        boys_batch_dev(max_m, t, out);
    }

    if (has_omega) {
        double curr = theta;
        double theta2 = theta * theta;
        for (int m = 0; m <= max_m; ++m) {
            out[m] *= curr;
            curr *= theta2;
        }
    }
}

__device__ __forceinline__ void boys_batch_table_f32(
    int max_m,
    float rho,
    float pq2,
    float omega,
    int has_omega,
    const float* __restrict__ boys_table_f32,
    float* out
) {
    float t;
    float theta = 1.0f;
    if (has_omega) {
        theta = omega / hypotf(omega, sqrtf(rho));
        t = rho * theta * theta * pq2;
    } else {
        t = rho * pq2;
    }

    if (boys_table_f32 != nullptr && max_m <= 16 && t >= 1e-7f && t <= 50.0f) {
        int i = __float2int_rn(8.0f * t);
        float h = (float)i * 0.125f - t;
        const float* row = boys_table_f32 + i * 26;
        float weights[7];
        weights[0] = 1.0f;
        for (int k = 1; k < 7; ++k) {
            weights[k] = weights[k - 1] * h / (float)k;
        }
        for (int m = 0; m <= max_m; ++m) {
            float v = 0.0f;
            for (int k = 6; k >= 0; --k) {
                v += weights[k] * __ldg(&row[m + k]);
            }
            out[m] = v;
        }
    } else if (t < 1e-6f) {
        for (int m = 0; m <= max_m; ++m) {
            float dm = (float)(2 * m);
            out[m] = 1.0f / (dm + 1.0f) - t / (dm + 3.0f);
        }
    } else if (t >= 35.0f) {
        const float inv_2t = 0.5f / t;
        out[0] = 0.5f * sqrtf(3.14159265358979323846f / t);
        for (int m = 1; m <= max_m; ++m) {
            out[m] = (float)(2 * m - 1) * out[m - 1] * inv_2t;
        }
    } else {
        const float inv_2t = 0.5f / t;
        const float exp_mt = expf(-t);
        out[0] = 0.5f * sqrtf(3.14159265358979323846f / t) * erff(sqrtf(t));
        for (int m = 1; m <= max_m; ++m) {
            out[m] = ((float)(2 * m - 1) * out[m - 1] - exp_mt) * inv_2t;
        }
    }

    if (has_omega) {
        float curr = theta;
        float theta2 = theta * theta;
        for (int m = 0; m <= max_m; ++m) {
            out[m] *= curr;
            curr *= theta2;
        }
    }
}

// Static table of 35 components for L <= 4
struct Comp3C {
    signed char x, y, z, L;
    signed char axis, n_k, idx1, idx2;
    signed char sub[3];
};

__constant__ const Comp3C COMPS_3C[35] = {
    {0, 0, 0, 0, 0, 0, 0, -1, {-1, -1, -1}}, // 0: (0,0,0)
    {1, 0, 0, 1, 0, 0, 0, -1, {0, -1, -1}}, // 1: (1,0,0)
    {0, 1, 0, 1, 1, 0, 0, -1, {-1, 0, -1}}, // 2: (0,1,0)
    {0, 0, 1, 1, 2, 0, 0, -1, {-1, -1, 0}}, // 3: (0,0,1)
    {2, 0, 0, 2, 0, 1, 1, 0, {1, -1, -1}}, // 4: (2,0,0)
    {1, 1, 0, 2, 0, 0, 2, -1, {2, 1, -1}}, // 5: (1,1,0)
    {1, 0, 1, 2, 0, 0, 3, -1, {3, -1, 1}}, // 6: (1,0,1)
    {0, 2, 0, 2, 1, 1, 2, 0, {-1, 2, -1}}, // 7: (0,2,0)
    {0, 1, 1, 2, 1, 0, 3, -1, {-1, 3, 2}}, // 8: (0,1,1)
    {0, 0, 2, 2, 2, 1, 3, 0, {-1, -1, 3}}, // 9: (0,0,2)
    {3, 0, 0, 3, 0, 2, 4, 1, {4, -1, -1}}, // 10: (3,0,0)
    {2, 1, 0, 3, 0, 1, 5, 2, {5, 4, -1}}, // 11: (2,1,0)
    {2, 0, 1, 3, 0, 1, 6, 3, {6, -1, 4}}, // 12: (2,0,1)
    {1, 2, 0, 3, 0, 0, 7, -1, {7, 5, -1}}, // 13: (1,2,0)
    {1, 1, 1, 3, 0, 0, 8, -1, {8, 6, 5}}, // 14: (1,1,1)
    {1, 0, 2, 3, 0, 0, 9, -1, {9, -1, 6}}, // 15: (1,0,2)
    {0, 3, 0, 3, 1, 2, 7, 2, {-1, 7, -1}}, // 16: (0,3,0)
    {0, 2, 1, 3, 1, 1, 8, 3, {-1, 8, 7}}, // 17: (0,2,1)
    {0, 1, 2, 3, 1, 0, 9, -1, {-1, 9, 8}}, // 18: (0,1,2)
    {0, 0, 3, 3, 2, 2, 9, 3, {-1, -1, 9}}, // 19: (0,0,3)
    {4, 0, 0, 4, 0, 3, 10, 4, {10, -1, -1}}, // 20: (4,0,0)
    {3, 1, 0, 4, 0, 2, 11, 5, {11, 10, -1}}, // 21: (3,1,0)
    {3, 0, 1, 4, 0, 2, 12, 6, {12, -1, 10}}, // 22: (3,0,1)
    {2, 2, 0, 4, 0, 1, 13, 7, {13, 11, -1}}, // 23: (2,2,0)
    {2, 1, 1, 4, 0, 1, 14, 8, {14, 12, 11}}, // 24: (2,1,1)
    {2, 0, 2, 4, 0, 1, 15, 9, {15, -1, 12}}, // 25: (2,0,2)
    {1, 3, 0, 4, 0, 0, 16, -1, {16, 13, -1}}, // 26: (1,3,0)
    {1, 2, 1, 4, 0, 0, 17, -1, {17, 14, 13}}, // 27: (1,2,1)
    {1, 1, 2, 4, 0, 0, 18, -1, {18, 15, 14}}, // 28: (1,1,2)
    {1, 0, 3, 4, 0, 0, 19, -1, {19, -1, 15}}, // 29: (1,0,3)
    {0, 4, 0, 4, 1, 3, 16, 7, {-1, 16, -1}}, // 30: (0,4,0)
    {0, 3, 1, 4, 1, 2, 17, 8, {-1, 17, 16}}, // 31: (0,3,1)
    {0, 2, 2, 4, 1, 1, 18, 9, {-1, 18, 17}}, // 32: (0,2,2)
    {0, 1, 3, 4, 1, 0, 19, -1, {-1, 19, 18}}, // 33: (0,1,3)
    {0, 0, 4, 4, 2, 3, 19, 9, {-1, -1, 19}}, // 34: (0,0,4)
};

__constant__ const signed char ADD_AXIS_3C[35][3] = {
    {1, 2, 3}, // 0: (0,0,0)
    {4, 5, 6}, // 1: (1,0,0)
    {5, 7, 8}, // 2: (0,1,0)
    {6, 8, 9}, // 3: (0,0,1)
    {10, 11, 12}, // 4: (2,0,0)
    {11, 13, 14}, // 5: (1,1,0)
    {12, 14, 15}, // 6: (1,0,1)
    {13, 16, 17}, // 7: (0,2,0)
    {14, 17, 18}, // 8: (0,1,1)
    {15, 18, 19}, // 9: (0,0,2)
    {20, 21, 22}, // 10: (3,0,0)
    {21, 23, 24}, // 11: (2,1,0)
    {22, 24, 25}, // 12: (2,0,1)
    {23, 26, 27}, // 13: (1,2,0)
    {24, 27, 28}, // 14: (1,1,1)
    {25, 28, 29}, // 15: (1,0,2)
    {26, 30, 31}, // 16: (0,3,0)
    {27, 31, 32}, // 17: (0,2,1)
    {28, 32, 33}, // 18: (0,1,2)
    {29, 33, 34}, // 19: (0,0,3)
    {-1, -1, -1},
    {-1, -1, -1},
    {-1, -1, -1},
    {-1, -1, -1},
    {-1, -1, -1},
    {-1, -1, -1},
    {-1, -1, -1},
    {-1, -1, -1},
    {-1, -1, -1},
    {-1, -1, -1},
    {-1, -1, -1},
    {-1, -1, -1},
    {-1, -1, -1},
    {-1, -1, -1},
    {-1, -1, -1},
};

extern "C" __global__ void eri3c_build_packed_kernel(
    const AuxShellGpu* __restrict__ aux_shells,
    const AuxPrimGpu* __restrict__ aux_prims,
    const ShellPair3CGpu* __restrict__ shell_pairs,
    const PrimPair3CGpu* __restrict__ prim_pairs,
    double* __restrict__ b_out,
    int n_aux_shells,
    int n_shell_pairs,
    int width,
    int aux_ao_base,
    int aux_ao_limit
) {
    int sp_idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int p_idx = (int)blockIdx.y;
    if (sp_idx >= n_shell_pairs || p_idx >= n_aux_shells) return;

    const AuxShellGpu aux = aux_shells[p_idx];
    const ShellPair3CGpu sp = shell_pairs[sp_idx];
    const int lp = aux.lp;
    const int li = sp.li;
    const int lj = sp.lj;
    if (lp < 0 || lp > 3 || li < 0 || li > 2 || lj < 0 || lj > 2) return;
    const int np = (lp == 0) ? 1 : ((lp == 1) ? 3 : ((lp == 2) ? 6 : 10));
    const int ni = (li == 0) ? 1 : ((li == 1) ? 3 : 6);
    const int nj = (lj == 0) ? 1 : ((lj == 1) ? 3 : 6);
    const int n_cols = sp.same_shell ? (ni * (ni + 1) / 2) : (ni * nj);
    const int ao_rel = aux.ao_offset - aux_ao_base;
    if (aux.ao_offset < aux_ao_base || ao_rel < 0 || ao_rel > aux_ao_limit - np) return;
    if (sp.col_offset < 0 || sp.col_offset > width - n_cols) return;

    if (aux.bound * sp.q_ij < 1e-12) {
        for (int pf = 0; pf < np; ++pf) {
            size_t base = (size_t)(ao_rel + pf) * (size_t)width + (size_t)sp.col_offset;
            for (int c = 0; c < n_cols; ++c) {
                b_out[base + (size_t)c] = 0.0;
            }
        }
        return;
    }

    double acc[360]; // max 10 * 6 * 6 = 360
    const int blk_len = np * ni * nj;
    for (int k = 0; k < blk_len; ++k) acc[k] = 0.0;

    const int max_m = lp + li + lj;
    const int l_ket = li + lj;
    const int n_ket = (l_ket + 1) * (l_ket + 2) * (l_ket + 3) / 6;
    const double rp0 = aux.center[0];
    const double rp1 = aux.center[1];
    const double rp2 = aux.center[2];
    const int D_K[6] = {0, 0, 0, 1, 1, 2};
    const int D_L[6] = {0, 1, 2, 1, 2, 2};

    const int comp_off_i = (li == 0) ? 0 : ((li == 1) ? 1 : 4);

    for (int pp_i = 0; pp_i < aux.n_prims; ++pp_i) {
        const AuxPrimGpu ap = aux_prims[aux.prim_start + pp_i];
        const double p = ap.gamma_p;
        const double inv_2p = 0.5 / p;

        for (int ij_i = 0; ij_i < sp.n_prims; ++ij_i) {
            const PrimPair3CGpu pp = prim_pairs[sp.prim_start + ij_i];
            const double q = pp.q;
            const double zeta = p + q;
            const double inv_zeta = 1.0 / zeta;
            const double inv_2zeta = 0.5 * inv_zeta;
            const double rho = p * q * inv_zeta;
            const double dx = rp0 - pp.p_center[0];
            const double dy = rp1 - pp.p_center[1];
            const double dz = rp2 - pp.p_center[2];
            const double pq2 = dx * dx + dy * dy + dz * dz;

            double boys[8];
            boys_batch_dev(max_m, rho * pq2, boys);
            const double pref = pp.two_pi25_kab_over_q / (p * sqrt(zeta));

            const double wx = (p * rp0 + q * pp.p_center[0]) * inv_zeta;
            const double wy = (p * rp1 + q * pp.p_center[1]) * inv_zeta;
            const double wz = (p * rp2 + q * pp.p_center[2]) * inv_zeta;
            const double wp[3] = {wx - rp0, wy - rp1, wz - rp2};
            const double wq[3] = {wx - pp.p_center[0], wy - pp.p_center[1], wz - pp.p_center[2]};
            const double rab[3] = {pp.qd[0] - pp.qc[0], pp.qd[1] - pp.qc[1], pp.qd[2] - pp.qc[2]};
            const double inv_2q = 0.5 / q;
            const double rho_over_q = rho / q;
            const double rho_over_p = rho / p;

            // Step 1: V0[35][8]
            double V0[35][8];
            for (int m = 0; m <= max_m; ++m) {
                V0[0][m] = pref * boys[m];
            }

            for (int idx = 1; idx < n_ket; ++idx) {
                const Comp3C& c = COMPS_3C[idx];
                int axis = c.axis;
                int idx1 = c.idx1;
                int idx2 = c.idx2;
                int n_k = c.n_k;
                for (int m = 0; m <= max_m - c.L; ++m) {
                    double val = pp.qc[axis] * V0[idx1][m] + wq[axis] * V0[idx1][m + 1];
                    if (n_k > 0) {
                        val += (double)n_k * inv_2q * (V0[idx2][m] - rho_over_q * V0[idx2][m + 1]);
                    }
                    V0[idx][m] = val;
                }
            }

            // Step 2: Aux VRR
            double V_P[10][35];
            if (lp == 0) {
                for (int idx = 0; idx < n_ket; ++idx) {
                    V_P[0][idx] = V0[idx][0];
                }
            } else if (lp == 1) {
                for (int u = 0; u < 3; ++u) {
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        double val = wp[u] * V0[idx][1];
                        int sub_idx = c.sub[u];
                        if (sub_idx >= 0) {
                            int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                            val += (double)cu * inv_2zeta * V0[sub_idx][1];
                        }
                        V_P[u][idx] = val;
                    }
                }
            } else if (lp == 2) {
                double V1[3][35][2];
                for (int u = 0; u < 3; ++u) {
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        int sub_idx = c.sub[u];
                        int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                        for (int m_sub = 0; m_sub < 2; ++m_sub) {
                            double val = wp[u] * V0[idx][m_sub + 1];
                            if (sub_idx >= 0) {
                                val += (double)cu * inv_2zeta * V0[sub_idx][m_sub + 1];
                            }
                            V1[u][idx][m_sub] = val;
                        }
                    }
                }
                for (int kl = 0; kl < 6; ++kl) {
                    int u = D_K[kl];
                    int v = D_L[kl];
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        double val = wp[u] * V1[v][idx][1];
                        if (u == v) {
                            val += inv_2p * (V0[idx][0] - rho_over_p * V0[idx][1]);
                        }
                        int sub_idx = c.sub[u];
                        if (sub_idx >= 0) {
                            int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                            val += (double)cu * inv_2zeta * V1[v][sub_idx][1];
                        }
                        V_P[kl][idx] = val;
                    }
                }
            } else { // lp == 3
                double V1[3][35][3];
                for (int u = 0; u < 3; ++u) {
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        int sub_idx = c.sub[u];
                        int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                        for (int m_sub = 0; m_sub < 3; ++m_sub) {
                            double val = wp[u] * V0[idx][m_sub + 1];
                            if (sub_idx >= 0) {
                                val += (double)cu * inv_2zeta * V0[sub_idx][m_sub + 1];
                            }
                            V1[u][idx][m_sub] = val;
                        }
                    }
                }
                double V_D[6][35]; // m = 1 only
                for (int kl = 0; kl < 6; ++kl) {
                    int u = D_K[kl];
                    int v = D_L[kl];
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        double val = wp[u] * V1[v][idx][2];
                        if (u == v) {
                            val += inv_2p * (V0[idx][1] - rho_over_p * V0[idx][2]);
                        }
                        int sub_idx = c.sub[u];
                        if (sub_idx >= 0) {
                            int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                            val += (double)cu * inv_2zeta * V1[v][sub_idx][2];
                        }
                        V_D[kl][idx] = val;
                    }
                }
                for (int pf = 0; pf < 10; ++pf) {
                    const Comp3C& cp_f = COMPS_3C[10 + pf];
                    int u = cp_f.axis;
                    int d_idx = cp_f.idx1 - 4;
                    int p_idx_v1 = cp_f.idx2 - 1;
                    int n_k = cp_f.n_k;
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        double val = wp[u] * V_D[d_idx][idx];
                        if (n_k > 0) {
                            val += (double)n_k * inv_2p * (V1[p_idx_v1][idx][0] - rho_over_p * V1[p_idx_v1][idx][1]);
                        }
                        int sub_idx = c.sub[u];
                        if (sub_idx >= 0) {
                            int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                            val += (double)cu * inv_2zeta * V_D[d_idx][sub_idx];
                        }
                        V_P[pf][idx] = val;
                    }
                }
            }

            // Step 3: HRR to (P | a, b) and accumulate into acc
            for (int pf = 0; pf < np; ++pf) {
                double cp_pf = ap.cp_norm[pf];
                int p_blk = pf * ni * nj;
                for (int a = 0; a < ni; ++a) {
                    int a_idx = comp_off_i + a;
                    double cp_ci = cp_pf * pp.ci_norm[a];
                    for (int b = 0; b < nj; ++b) {
                        double val;
                        if (lj == 0) {
                            val = V_P[pf][a_idx];
                        } else if (lj == 1) {
                            int k = b;
                            int a_k = ADD_AXIS_3C[a_idx][k];
                            val = V_P[pf][a_k] + rab[k] * V_P[pf][a_idx];
                        } else { // lj == 2
                            int k = D_K[b];
                            int l = D_L[b];
                            int a_k = ADD_AXIS_3C[a_idx][k];
                            int a_kl = ADD_AXIS_3C[a_k][l];
                            int a_l = ADD_AXIS_3C[a_idx][l];
                            double term1 = V_P[pf][a_kl] + rab[l] * V_P[pf][a_k];
                            double term2 = V_P[pf][a_l] + rab[l] * V_P[pf][a_idx];
                            val = term1 + rab[k] * term2;
                        }
                        acc[p_blk + a * nj + b] += cp_ci * pp.cj_norm[b] * val;
                    }
                }
            }
        }
    }

    // Write packed block to B
    for (int pf = 0; pf < np; ++pf) {
        size_t base = (size_t)(ao_rel + pf) * (size_t)width + (size_t)sp.col_offset;
        int p_blk = pf * ni * nj;
        if (sp.same_shell) {
            int pos = 0;
            for (int mu = 0; mu < ni; ++mu) {
                for (int nu = 0; nu <= mu; ++nu) {
                    b_out[base + (size_t)pos] = acc[p_blk + mu * nj + nu];
                    pos++;
                }
            }
        } else {
            for (int c = 0; c < ni * nj; ++c) {
                b_out[base + (size_t)c] = acc[p_blk + c];
            }
        }
    }
}


__device__ __forceinline__ void boys_batch_f32_dev(int max_m, float t, float* out) {
    if (t < 1e-5f) {
        for (int m = 0; m <= max_m; ++m) {
            float dm = (float)(2 * m);
            out[m] = 1.0f / (dm + 1.0f) - t / (dm + 3.0f) + 0.5f * t * t / (dm + 5.0f);
        }
        return;
    }
    if (t >= 18.0f) {
        const float inv_2t = 0.5f / t;
        out[0] = 0.5f * sqrtf(3.14159265358979323846f / t);
        for (int m = 1; m <= max_m; ++m) {
            out[m] = (float)(2 * m - 1) * out[m - 1] * inv_2t;
        }
        return;
    }
    if (t >= 4.0f) {
        const float inv_2t = 0.5f / t;
        const float exp_mt = expf(-t);
        out[0] = 0.5f * sqrtf(3.14159265358979323846f / t) * erff(sqrtf(t));
        for (int m = 1; m <= max_m; ++m) {
            out[m] = ((float)(2 * m - 1) * out[m - 1] - exp_mt) * inv_2t;
        }
        return;
    }
    const float exp_mt = expf(-t);
    const float two_t = 2.0f * t;
    const int m_top = max_m + 18;
    float fm = 0.0f;
    for (int m = m_top; m > max_m; --m) {
        fm = (two_t * fm + exp_mt) / (float)(2 * m - 1);
    }
    out[max_m] = fm;
    for (int m = max_m; m >= 1; --m) {
        fm = (two_t * fm + exp_mt) / (float)(2 * m - 1);
        out[m - 1] = fm;
    }
}

template<typename Real>
__device__ __forceinline__ void boys_batch_t(int max_m, Real t, Real* out);

template<>
__device__ __forceinline__ void boys_batch_t<double>(int max_m, double t, double* out) {
    boys_batch_dev(max_m, t, out);
}

template<>
__device__ __forceinline__ void boys_batch_t<float>(int max_m, float t, float* out) {
    boys_batch_f32_dev(max_m, t, out);
}

template<typename Real>
__device__ __forceinline__ Real sqrt_t(Real x);
template<> __device__ __forceinline__ double sqrt_t<double>(double x) { return sqrt(x); }
template<> __device__ __forceinline__ float sqrt_t<float>(float x) { return sqrtf(x); }

template<typename Real, int MODE>
__device__ __forceinline__ void eri3c_stream_fused_core(
    const AuxShellGpu& aux,
    const AuxPrimGpu* __restrict__ aux_prims,
    const ShellPair3CGpu& sp,
    const PrimPair3CGpu* __restrict__ prim_pairs,
    const double* p_local,
    double* v_acc,
    const double* x_local,
    double* j_acc
) {
    const int lp = aux.lp;
    const int li = sp.li;
    const int lj = sp.lj;
    const int np = (lp == 0) ? 1 : ((lp == 1) ? 3 : ((lp == 2) ? 6 : 10));
    const int ni = (li == 0) ? 1 : ((li == 1) ? 3 : 6);
    const int nj = (lj == 0) ? 1 : ((lj == 1) ? 3 : 6);
    const int max_m = lp + li + lj;
    const int l_ket = li + lj;
    const int n_ket = (l_ket + 1) * (l_ket + 2) * (l_ket + 3) / 6;
    const Real rp0 = (Real)aux.center[0];
    const Real rp1 = (Real)aux.center[1];
    const Real rp2 = (Real)aux.center[2];
    const int D_K[6] = {0, 0, 0, 1, 1, 2};
    const int D_L[6] = {0, 1, 2, 1, 2, 2};
    const int comp_off_i = (li == 0) ? 0 : ((li == 1) ? 1 : 4);

    for (int ij_i = 0; ij_i < sp.n_prims; ++ij_i) {
        const PrimPair3CGpu pp = prim_pairs[sp.prim_start + ij_i];
        const Real q = (Real)pp.q;
        const Real inv_2q = (Real)0.5 / q;
        const Real pc0 = (Real)pp.p_center[0];
        const Real pc1 = (Real)pp.p_center[1];
        const Real pc2 = (Real)pp.p_center[2];
        const Real qc[3] = {(Real)pp.qc[0], (Real)pp.qc[1], (Real)pp.qc[2]};
        const Real rab[3] = {
            (Real)(pp.qd[0] - pp.qc[0]),
            (Real)(pp.qd[1] - pp.qc[1]),
            (Real)(pp.qd[2] - pp.qc[2])
        };

        // Pass 1: pre-transpose HRR of p_local into P_ket[n_ket] once per ij_i
        Real P_ket[35];
        if (MODE == 1) {
            for (int idx = 0; idx < n_ket; ++idx) P_ket[idx] = (Real)0;
            for (int a = 0; a < ni; ++a) {
                int a_idx = comp_off_i + a;
                Real ci = (Real)pp.ci_norm[a];
                int b_lim = sp.same_shell ? (a + 1) : nj;
                int col_base = sp.same_shell ? (a * (a + 1) / 2) : (a * nj);
                for (int b = 0; b < b_lim; ++b) {
                    Real w = ci * (Real)pp.cj_norm[b] * (Real)p_local[col_base + b];
                    if (w == (Real)0) continue;
                    if (lj == 0) {
                        P_ket[a_idx] += w;
                    } else if (lj == 1) {
                        int k = b;
                        int a_k = ADD_AXIS_3C[a_idx][k];
                        P_ket[a_k] += w;
                        P_ket[a_idx] += rab[k] * w;
                    } else {
                        int k = D_K[b];
                        int l = D_L[b];
                        int a_k = ADD_AXIS_3C[a_idx][k];
                        int a_kl = ADD_AXIS_3C[a_k][l];
                        int a_l = ADD_AXIS_3C[a_idx][l];
                        P_ket[a_kl] += w;
                        P_ket[a_k] += rab[l] * w;
                        P_ket[a_l] += rab[k] * w;
                        P_ket[a_idx] += (rab[k] * rab[l]) * w;
                    }
                }
            }
        }

        const Real dx = rp0 - pc0;
        const Real dy = rp1 - pc1;
        const Real dz = rp2 - pc2;
        const Real pq2 = dx * dx + dy * dy + dz * dz;

        for (int pp_i = 0; pp_i < aux.n_prims; ++pp_i) {
            const AuxPrimGpu ap = aux_prims[aux.prim_start + pp_i];
            const Real p = (Real)ap.gamma_p;
            const Real inv_2p = (Real)0.5 / p;
            const Real zeta = p + q;
            const Real inv_zeta = (Real)1 / zeta;
            const Real inv_2zeta = (Real)0.5 * inv_zeta;
            const Real rho = p * q * inv_zeta;

            Real boys[8];
            boys_batch_t<Real>(max_m, rho * pq2, boys);
            const Real pref = (Real)pp.two_pi25_kab_over_q / (p * sqrt_t<Real>(zeta));

            const Real wx = (p * rp0 + q * pc0) * inv_zeta;
            const Real wy = (p * rp1 + q * pc1) * inv_zeta;
            const Real wz = (p * rp2 + q * pc2) * inv_zeta;
            const Real wp[3] = {wx - rp0, wy - rp1, wz - rp2};
            const Real wq[3] = {wx - pc0, wy - pc1, wz - pc2};
            const Real rho_over_q = rho / q;
            const Real rho_over_p = rho / p;

            // Step 1: V0[35][8]
            Real V0[35][8];
            for (int m = 0; m <= max_m; ++m) {
                V0[0][m] = pref * boys[m];
            }
            for (int idx = 1; idx < n_ket; ++idx) {
                const Comp3C& c = COMPS_3C[idx];
                int axis = c.axis;
                int idx1 = c.idx1;
                int idx2 = c.idx2;
                int n_k = c.n_k;
                for (int m = 0; m <= max_m - c.L; ++m) {
                    Real val = qc[axis] * V0[idx1][m] + wq[axis] * V0[idx1][m + 1];
                    if (n_k > 0) {
                        val += (Real)n_k * inv_2q * (V0[idx2][m] - rho_over_q * V0[idx2][m + 1]);
                    }
                    V0[idx][m] = val;
                }
            }

            // Step 2: Aux VRR -> V_P[np][n_ket]
            Real V_P[10][35];
            if (lp == 0) {
                for (int idx = 0; idx < n_ket; ++idx) {
                    V_P[0][idx] = V0[idx][0];
                }
            } else if (lp == 1) {
                for (int u = 0; u < 3; ++u) {
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        Real val = wp[u] * V0[idx][1];
                        int sub_idx = c.sub[u];
                        if (sub_idx >= 0) {
                            int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                            val += (Real)cu * inv_2zeta * V0[sub_idx][1];
                        }
                        V_P[u][idx] = val;
                    }
                }
            } else if (lp == 2) {
                Real V1[3][35][2];
                for (int u = 0; u < 3; ++u) {
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        int sub_idx = c.sub[u];
                        int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                        for (int m_sub = 0; m_sub < 2; ++m_sub) {
                            Real val = wp[u] * V0[idx][m_sub + 1];
                            if (sub_idx >= 0) {
                                val += (Real)cu * inv_2zeta * V0[sub_idx][m_sub + 1];
                            }
                            V1[u][idx][m_sub] = val;
                        }
                    }
                }
                for (int kl = 0; kl < 6; ++kl) {
                    int u = D_K[kl];
                    int v = D_L[kl];
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        Real val = wp[u] * V1[v][idx][1];
                        if (u == v) {
                            val += inv_2p * (V0[idx][0] - rho_over_p * V0[idx][1]);
                        }
                        int sub_idx = c.sub[u];
                        if (sub_idx >= 0) {
                            int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                            val += (Real)cu * inv_2zeta * V1[v][sub_idx][1];
                        }
                        V_P[kl][idx] = val;
                    }
                }
            } else { // lp == 3
                Real V1[3][35][3];
                for (int u = 0; u < 3; ++u) {
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        int sub_idx = c.sub[u];
                        int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                        for (int m_sub = 0; m_sub < 3; ++m_sub) {
                            Real val = wp[u] * V0[idx][m_sub + 1];
                            if (sub_idx >= 0) {
                                val += (Real)cu * inv_2zeta * V0[sub_idx][m_sub + 1];
                            }
                            V1[u][idx][m_sub] = val;
                        }
                    }
                }
                Real V_D[6][35];
                for (int kl = 0; kl < 6; ++kl) {
                    int u = D_K[kl];
                    int v = D_L[kl];
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        Real val = wp[u] * V1[v][idx][2];
                        if (u == v) {
                            val += inv_2p * (V0[idx][1] - rho_over_p * V0[idx][2]);
                        }
                        int sub_idx = c.sub[u];
                        if (sub_idx >= 0) {
                            int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                            val += (Real)cu * inv_2zeta * V1[v][sub_idx][2];
                        }
                        V_D[kl][idx] = val;
                    }
                }
                for (int pf = 0; pf < 10; ++pf) {
                    const Comp3C& cp_f = COMPS_3C[10 + pf];
                    int u = cp_f.axis;
                    int d_idx = cp_f.idx1 - 4;
                    int p_idx_v1 = cp_f.idx2 - 1;
                    int n_k = cp_f.n_k;
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        Real val = wp[u] * V_D[d_idx][idx];
                        if (n_k > 0) {
                            val += (Real)n_k * inv_2p * (V1[p_idx_v1][idx][0] - rho_over_p * V1[p_idx_v1][idx][1]);
                        }
                        int sub_idx = c.sub[u];
                        if (sub_idx >= 0) {
                            int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                            val += (Real)cu * inv_2zeta * V_D[d_idx][sub_idx];
                        }
                        V_P[pf][idx] = val;
                    }
                }
            }

            // Step 3: Fused contraction
            if (MODE == 1) {
                for (int pf = 0; pf < np; ++pf) {
                    Real s = (Real)0;
                    for (int idx = 0; idx < n_ket; ++idx) {
                        s += V_P[pf][idx] * P_ket[idx];
                    }
                    v_acc[pf] += (double)ap.cp_norm[pf] * (double)s;
                }
            } else {
                // MODE == 2: contract V_P with x_local * cp_norm BEFORE HRR
                Real x_cp[10];
                for (int pf = 0; pf < np; ++pf) {
                    x_cp[pf] = (Real)(x_local[pf] * ap.cp_norm[pf]);
                }
                Real V_x[35];
                for (int idx = 0; idx < n_ket; ++idx) {
                    Real s = (Real)0;
                    for (int pf = 0; pf < np; ++pf) {
                        s += x_cp[pf] * V_P[pf][idx];
                    }
                    V_x[idx] = s;
                }
                for (int a = 0; a < ni; ++a) {
                    int a_idx = comp_off_i + a;
                    double ci = pp.ci_norm[a];
                    int b_lim = sp.same_shell ? (a + 1) : nj;
                    int col_base = sp.same_shell ? (a * (a + 1) / 2) : (a * nj);
                    for (int b = 0; b < b_lim; ++b) {
                        Real val;
                        if (lj == 0) {
                            val = V_x[a_idx];
                        } else if (lj == 1) {
                            int k = b;
                            int a_k = ADD_AXIS_3C[a_idx][k];
                            val = V_x[a_k] + rab[k] * V_x[a_idx];
                        } else {
                            int k = D_K[b];
                            int l = D_L[b];
                            int a_k = ADD_AXIS_3C[a_idx][k];
                            int a_kl = ADD_AXIS_3C[a_k][l];
                            int a_l = ADD_AXIS_3C[a_idx][l];
                            Real term1 = V_x[a_kl] + rab[l] * V_x[a_k];
                            Real term2 = V_x[a_l] + rab[l] * V_x[a_idx];
                            val = term1 + rab[k] * term2;
                        }
                        j_acc[col_base + b] += ci * pp.cj_norm[b] * (double)val;
                    }
                }
            }
        }
    }
}

extern "C" __global__ void eri3c_stream_pass1_fused_kernel(
    const AuxShellGpu* __restrict__ aux_shells,
    const AuxPrimGpu* __restrict__ aux_prims,
    const ShellPair3CGpu* __restrict__ shell_pairs,
    const PrimPair3CGpu* __restrict__ prim_pairs,
    const double* __restrict__ p_packed,
    double* __restrict__ v_out,
    int n_aux_shells,
    int n_shell_pairs,
    int width,
    int aux_ao_base,
    int aux_ao_limit
) {
    int sp_idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int p_idx = (int)blockIdx.y;
    if (p_idx >= n_aux_shells) return;

    const AuxShellGpu aux = aux_shells[p_idx];
    const int lp = aux.lp;
    if (lp < 0 || lp > 3) return;
    const int np = (lp == 0) ? 1 : ((lp == 1) ? 3 : ((lp == 2) ? 6 : 10));
    const int ao_rel = aux.ao_offset - aux_ao_base;
    if (aux.ao_offset < aux_ao_base || ao_rel < 0 || ao_rel > aux_ao_limit - np) return;

    double v_acc[10];
    for (int pf = 0; pf < np; ++pf) v_acc[pf] = 0.0;

    if (sp_idx < n_shell_pairs) {
        const ShellPair3CGpu sp = shell_pairs[sp_idx];
        const int li = sp.li;
        const int lj = sp.lj;
        if (li >= 0 && li <= 2 && lj >= 0 && lj <= 2) {
            const int ni = (li == 0) ? 1 : ((li == 1) ? 3 : 6);
            const int nj = (lj == 0) ? 1 : ((lj == 1) ? 3 : 6);
            const int n_cols = sp.same_shell ? (ni * (ni + 1) / 2) : (ni * nj);
            if (sp.col_offset >= 0 && sp.col_offset <= width - n_cols) {
                double p_local[36];
                double p_max = 0.0;
                for (int c = 0; c < n_cols; ++c) {
                    double pv = p_packed[sp.col_offset + c];
                    p_local[c] = pv;
                    double apv = fabs(pv);
                    if (apv > p_max) p_max = apv;
                }
                double est = aux.bound * sp.q_ij * p_max;
                if (est >= 1e-13) {
                    int max_m = lp + li + lj;
                    if (est < 2e-6 && max_m <= 5) {
                        eri3c_stream_fused_core<float, 1>(aux, aux_prims, sp, prim_pairs, p_local, v_acc, nullptr, nullptr);
                    } else {
                        eri3c_stream_fused_core<double, 1>(aux, aux_prims, sp, prim_pairs, p_local, v_acc, nullptr, nullptr);
                    }
                }
            }
        }
    }

    // Warp-level reduction then atomicAdd to v_out
    unsigned int mask = 0xffffffffu;
    int lane = threadIdx.x & 31;
    for (int pf = 0; pf < np; ++pf) {
        double v = v_acc[pf];
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(mask, v, off);
        }
        if (lane == 0 && v != 0.0) {
            atomicAdd(&v_out[ao_rel + pf], v);
        }
    }
}

extern "C" __global__ void eri3c_stream_pass2_fused_kernel(
    const AuxShellGpu* __restrict__ aux_shells,
    const AuxPrimGpu* __restrict__ aux_prims,
    const ShellPair3CGpu* __restrict__ shell_pairs,
    const PrimPair3CGpu* __restrict__ prim_pairs,
    const double* __restrict__ x_chunk,
    double* __restrict__ j_packed,
    int n_aux_shells,
    int n_shell_pairs,
    int width,
    int aux_ao_base,
    int aux_ao_limit
) {
    int sp_idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (sp_idx >= n_shell_pairs) return;

    const ShellPair3CGpu sp = shell_pairs[sp_idx];
    const int li = sp.li;
    const int lj = sp.lj;
    if (li < 0 || li > 2 || lj < 0 || lj > 2) return;
    const int ni = (li == 0) ? 1 : ((li == 1) ? 3 : 6);
    const int nj = (lj == 0) ? 1 : ((lj == 1) ? 3 : 6);
    const int n_cols = sp.same_shell ? (ni * (ni + 1) / 2) : (ni * nj);
    if (sp.col_offset < 0 || sp.col_offset > width - n_cols) return;

    double j_acc[36];
    for (int c = 0; c < n_cols; ++c) j_acc[c] = 0.0;

    for (int p_idx = 0; p_idx < n_aux_shells; ++p_idx) {
        const AuxShellGpu aux = aux_shells[p_idx];
        const int lp = aux.lp;
        if (lp < 0 || lp > 3) continue;
        const int np = (lp == 0) ? 1 : ((lp == 1) ? 3 : ((lp == 2) ? 6 : 10));
        const int ao_rel = aux.ao_offset - aux_ao_base;
        if (aux.ao_offset < aux_ao_base || ao_rel < 0 || ao_rel > aux_ao_limit - np) continue;

        double x_local[10];
        double x_max = 0.0;
        for (int pf = 0; pf < np; ++pf) {
            double xv = x_chunk[ao_rel + pf];
            x_local[pf] = xv;
            double axv = fabs(xv);
            if (axv > x_max) x_max = axv;
        }
        double est = aux.bound * sp.q_ij * x_max;
        if (est < 1e-13) continue;

        int max_m = lp + li + lj;
        if (est < 2e-6 && max_m <= 5) {
            eri3c_stream_fused_core<float, 2>(aux, aux_prims, sp, prim_pairs, nullptr, nullptr, x_local, j_acc);
        } else {
            eri3c_stream_fused_core<double, 2>(aux, aux_prims, sp, prim_pairs, nullptr, nullptr, x_local, j_acc);
        }
    }

    for (int c = 0; c < n_cols; ++c) {
        j_packed[sp.col_offset + c] += j_acc[c];
    }
}


template<int MODE>
__device__ __forceinline__ void eri3c_stream_fused_core_small_f32(
    const AuxShellGpu& aux,
    const AuxPrimGpu* __restrict__ aux_prims,
    const ShellPair3CGpu& sp,
    const PrimPair3CGpu* __restrict__ prim_pairs,
    const double* p_local,
    double* v_acc,
    const double* x_local,
    double* j_acc
) {
    const int lp = aux.lp;
    const int li = sp.li;
    const int lj = sp.lj;
    const int np = (lp == 0) ? 1 : ((lp == 1) ? 3 : 6);
    const int ni = (li == 0) ? 1 : ((li == 1) ? 3 : 6);
    const int nj = (lj == 0) ? 1 : ((lj == 1) ? 3 : 6);
    const int max_m = lp + li + lj;
    const int l_ket = li + lj;
    const int n_ket = (l_ket == 0) ? 1 : ((l_ket == 1) ? 4 : 10);
    const float rp0 = (float)aux.center[0];
    const float rp1 = (float)aux.center[1];
    const float rp2 = (float)aux.center[2];
    const int D_K[6] = {0, 0, 0, 1, 1, 2};
    const int D_L[6] = {0, 1, 2, 1, 2, 2};
    const int comp_off_i = (li == 0) ? 0 : ((li == 1) ? 1 : 4);

    for (int ij_i = 0; ij_i < sp.n_prims; ++ij_i) {
        const PrimPair3CGpu pp = prim_pairs[sp.prim_start + ij_i];
        const float q = (float)pp.q;
        const float inv_2q = 0.5f / q;
        const float pc0 = (float)pp.p_center[0];
        const float pc1 = (float)pp.p_center[1];
        const float pc2 = (float)pp.p_center[2];
        const float qc[3] = {(float)pp.qc[0], (float)pp.qc[1], (float)pp.qc[2]};
        const float rab[3] = {
            (float)(pp.qd[0] - pp.qc[0]),
            (float)(pp.qd[1] - pp.qc[1]),
            (float)(pp.qd[2] - pp.qc[2])
        };

        float P_ket[10];
        if constexpr (MODE == 1) {
            for (int idx = 0; idx < n_ket; ++idx) P_ket[idx] = 0.0f;
            for (int a = 0; a < ni; ++a) {
                int a_idx = comp_off_i + a;
                float ci = (float)pp.ci_norm[a];
                int b_lim = sp.same_shell ? (a + 1) : nj;
                int col_base = sp.same_shell ? (a * (a + 1) / 2) : (a * nj);
                for (int b = 0; b < b_lim; ++b) {
                    float w = ci * (float)pp.cj_norm[b] * (float)p_local[col_base + b];
                    if (w == 0.0f) continue;
                    if (lj == 0) {
                        P_ket[a_idx] += w;
                    } else if (lj == 1) {
                        int k = b;
                        int a_k = ADD_AXIS_3C[a_idx][k];
                        P_ket[a_k] += w;
                        P_ket[a_idx] += rab[k] * w;
                    } else {
                        int k = D_K[b];
                        int l = D_L[b];
                        int a_k = ADD_AXIS_3C[a_idx][k];
                        int a_kl = ADD_AXIS_3C[a_k][l];
                        int a_l = ADD_AXIS_3C[a_idx][l];
                        P_ket[a_kl] += w;
                        P_ket[a_k] += rab[l] * w;
                        P_ket[a_l] += rab[k] * w;
                        P_ket[a_idx] += (rab[k] * rab[l]) * w;
                    }
                }
            }
        }

        const float dx = rp0 - pc0;
        const float dy = rp1 - pc1;
        const float dz = rp2 - pc2;
        const float pq2 = dx * dx + dy * dy + dz * dz;

        for (int pp_i = 0; pp_i < aux.n_prims; ++pp_i) {
            const AuxPrimGpu ap = aux_prims[aux.prim_start + pp_i];
            const float p = (float)ap.gamma_p;
            const float inv_2p = 0.5f / p;
            const float zeta = p + q;
            const float inv_zeta = 1.0f / zeta;
            const float inv_2zeta = 0.5f * inv_zeta;
            const float rho = p * q * inv_zeta;

            float boys[5];
            boys_batch_f32_dev(max_m, rho * pq2, boys);
            const float pref = (float)pp.two_pi25_kab_over_q / (p * sqrtf(zeta));

            const float wx = (p * rp0 + q * pc0) * inv_zeta;
            const float wy = (p * rp1 + q * pc1) * inv_zeta;
            const float wz = (p * rp2 + q * pc2) * inv_zeta;
            const float wp[3] = {wx - rp0, wy - rp1, wz - rp2};
            const float wq[3] = {wx - pc0, wy - pc1, wz - pc2};
            const float rho_over_q = rho / q;
            const float rho_over_p = rho / p;

            float V0[10][5];
            for (int m = 0; m <= max_m; ++m) {
                V0[0][m] = pref * boys[m];
            }
            for (int idx = 1; idx < n_ket; ++idx) {
                const Comp3C& c = COMPS_3C[idx];
                int axis = c.axis;
                int idx1 = c.idx1;
                int idx2 = c.idx2;
                int n_k = c.n_k;
                for (int m = 0; m <= max_m - c.L; ++m) {
                    float val = qc[axis] * V0[idx1][m] + wq[axis] * V0[idx1][m + 1];
                    if (n_k > 0) {
                        val += (float)n_k * inv_2q * (V0[idx2][m] - rho_over_q * V0[idx2][m + 1]);
                    }
                    V0[idx][m] = val;
                }
            }

            float V_P[6][10];
            if (lp == 0) {
                for (int idx = 0; idx < n_ket; ++idx) {
                    V_P[0][idx] = V0[idx][0];
                }
            } else if (lp == 1) {
                for (int u = 0; u < 3; ++u) {
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        float val = wp[u] * V0[idx][1];
                        int sub_idx = c.sub[u];
                        if (sub_idx >= 0) {
                            int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                            val += (float)cu * inv_2zeta * V0[sub_idx][1];
                        }
                        V_P[u][idx] = val;
                    }
                }
            } else {
                float V1[3][10][2];
                for (int u = 0; u < 3; ++u) {
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        int sub_idx = c.sub[u];
                        int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                        for (int m_sub = 0; m_sub < 2; ++m_sub) {
                            float val = wp[u] * V0[idx][m_sub + 1];
                            if (sub_idx >= 0) {
                                val += (float)cu * inv_2zeta * V0[sub_idx][m_sub + 1];
                            }
                            V1[u][idx][m_sub] = val;
                        }
                    }
                }
                for (int kl = 0; kl < 6; ++kl) {
                    int u = D_K[kl];
                    int v = D_L[kl];
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        float val = wp[u] * V1[v][idx][1];
                        if (u == v) {
                            val += inv_2p * (V0[idx][0] - rho_over_p * V0[idx][1]);
                        }
                        int sub_idx = c.sub[u];
                        if (sub_idx >= 0) {
                            int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                            val += (float)cu * inv_2zeta * V1[v][sub_idx][1];
                        }
                        V_P[kl][idx] = val;
                    }
                }
            }

            if constexpr (MODE == 1) {
                for (int pf = 0; pf < np; ++pf) {
                    float s = 0.0f;
                    for (int idx = 0; idx < n_ket; ++idx) {
                        s = fmaf(V_P[pf][idx], P_ket[idx], s);
                    }
                    v_acc[pf] += (double)ap.cp_norm[pf] * (double)s;
                }
            } else {
                float x_cp[6];
                for (int pf = 0; pf < np; ++pf) {
                    x_cp[pf] = (float)(x_local[pf] * ap.cp_norm[pf]);
                }
                float V_x[10];
                for (int idx = 0; idx < n_ket; ++idx) {
                    float s = 0.0f;
                    for (int pf = 0; pf < np; ++pf) {
                        s = fmaf(x_cp[pf], V_P[pf][idx], s);
                    }
                    V_x[idx] = s;
                }
                for (int a = 0; a < ni; ++a) {
                    int a_idx = comp_off_i + a;
                    double ci = pp.ci_norm[a];
                    int b_lim = sp.same_shell ? (a + 1) : nj;
                    int col_base = sp.same_shell ? (a * (a + 1) / 2) : (a * nj);
                    for (int b = 0; b < b_lim; ++b) {
                        float val;
                        if (lj == 0) {
                            val = V_x[a_idx];
                        } else if (lj == 1) {
                            int k = b;
                            int a_k = ADD_AXIS_3C[a_idx][k];
                            val = V_x[a_k] + rab[k] * V_x[a_idx];
                        } else {
                            int k = D_K[b];
                            int l = D_L[b];
                            int a_k = ADD_AXIS_3C[a_idx][k];
                            int a_kl = ADD_AXIS_3C[a_k][l];
                            int a_l = ADD_AXIS_3C[a_idx][l];
                            float term1 = V_x[a_kl] + rab[l] * V_x[a_k];
                            float term2 = V_x[a_l] + rab[l] * V_x[a_idx];
                            val = term1 + rab[k] * term2;
                        }
                        j_acc[col_base + b] += ci * pp.cj_norm[b] * (double)val;
                    }
                }
            }
        }
    }
}

extern "C" __global__ void eri3c_stream_pass1_small_f32_kernel(
    const AuxShellGpu* __restrict__ aux_shells,
    const AuxPrimGpu* __restrict__ aux_prims,
    const ShellPair3CGpu* __restrict__ shell_pairs,
    const PrimPair3CGpu* __restrict__ prim_pairs,
    const double* __restrict__ p_packed,
    double* __restrict__ v_out,
    int n_aux_shells,
    int n_shell_pairs,
    int width,
    int aux_ao_base,
    int aux_ao_limit
) {
    int sp_idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int p_idx = (int)blockIdx.y;
    if (p_idx >= n_aux_shells) return;
    const AuxShellGpu aux = aux_shells[p_idx];
    const int lp = aux.lp;
    if (lp < 0 || lp > 2) return;
    const int np = (lp == 0) ? 1 : ((lp == 1) ? 3 : 6);
    const int ao_rel = aux.ao_offset - aux_ao_base;
    if (aux.ao_offset < aux_ao_base || ao_rel < 0 || ao_rel > aux_ao_limit - np) return;

    double v_acc[6];
    for (int pf = 0; pf < np; ++pf) v_acc[pf] = 0.0;

    if (sp_idx < n_shell_pairs) {
        const ShellPair3CGpu sp = shell_pairs[sp_idx];
        const int li = sp.li;
        const int lj = sp.lj;
        if (li >= 0 && lj >= 0 && li + lj <= 2) {
            const int ni = (li == 0) ? 1 : ((li == 1) ? 3 : 6);
            const int nj = (lj == 0) ? 1 : ((lj == 1) ? 3 : 6);
            const int n_cols = sp.same_shell ? (ni * (ni + 1) / 2) : (ni * nj);
            if (sp.col_offset >= 0 && sp.col_offset <= width - n_cols) {
                double p_local[9];
                double p_max = 0.0;
                for (int c = 0; c < n_cols; ++c) {
                    double pv = p_packed[sp.col_offset + c];
                    p_local[c] = pv;
                    double apv = fabs(pv);
                    if (apv > p_max) p_max = apv;
                }
                double est = aux.bound * sp.q_ij * p_max;
                if (est >= 1e-13 && est < 2e-6) {
                    eri3c_stream_fused_core_small_f32<1>(aux, aux_prims, sp, prim_pairs, p_local, v_acc, nullptr, nullptr);
                }
            }
        }
    }

    unsigned int mask = 0xffffffffu;
    int lane = threadIdx.x & 31;
    for (int pf = 0; pf < np; ++pf) {
        double v = v_acc[pf];
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(mask, v, off);
        }
        if (lane == 0 && v != 0.0) {
            atomicAdd(&v_out[ao_rel + pf], v);
        }
    }
}

extern "C" __global__ void eri3c_stream_pass1_highl_f32_kernel(
    const AuxShellGpu* __restrict__ aux_shells,
    const AuxPrimGpu* __restrict__ aux_prims,
    const ShellPair3CGpu* __restrict__ shell_pairs,
    const PrimPair3CGpu* __restrict__ prim_pairs,
    const double* __restrict__ p_packed,
    double* __restrict__ v_out,
    int n_aux_shells,
    int n_shell_pairs,
    int width,
    int aux_ao_base,
    int aux_ao_limit
) {
    int sp_idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int p_idx = (int)blockIdx.y;
    if (p_idx >= n_aux_shells) return;
    const AuxShellGpu aux = aux_shells[p_idx];
    const int lp = aux.lp;
    if (lp < 0 || lp > 3) return;
    const int np = (lp == 0) ? 1 : ((lp == 1) ? 3 : ((lp == 2) ? 6 : 10));
    const int ao_rel = aux.ao_offset - aux_ao_base;
    if (aux.ao_offset < aux_ao_base || ao_rel < 0 || ao_rel > aux_ao_limit - np) return;

    double v_acc[10];
    for (int pf = 0; pf < np; ++pf) v_acc[pf] = 0.0;

    if (sp_idx < n_shell_pairs) {
        const ShellPair3CGpu sp = shell_pairs[sp_idx];
        const int li = sp.li;
        const int lj = sp.lj;
        if (li >= 0 && li <= 2 && lj >= 0 && lj <= 2 && !(lp <= 2 && li + lj <= 2)) {
            const int ni = (li == 0) ? 1 : ((li == 1) ? 3 : 6);
            const int nj = (lj == 0) ? 1 : ((lj == 1) ? 3 : 6);
            const int n_cols = sp.same_shell ? (ni * (ni + 1) / 2) : (ni * nj);
            if (sp.col_offset >= 0 && sp.col_offset <= width - n_cols) {
                double p_local[36];
                double p_max = 0.0;
                for (int c = 0; c < n_cols; ++c) {
                    double pv = p_packed[sp.col_offset + c];
                    p_local[c] = pv;
                    double apv = fabs(pv);
                    if (apv > p_max) p_max = apv;
                }
                double est = aux.bound * sp.q_ij * p_max;
                if (est >= 1e-13 && est < 2e-6 && (lp + li + lj) <= 5) {
                    eri3c_stream_fused_core<float, 1>(aux, aux_prims, sp, prim_pairs, p_local, v_acc, nullptr, nullptr);
                }
            }
        }
    }

    unsigned int mask = 0xffffffffu;
    int lane = threadIdx.x & 31;
    for (int pf = 0; pf < np; ++pf) {
        double v = v_acc[pf];
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(mask, v, off);
        }
        if (lane == 0 && v != 0.0) {
            atomicAdd(&v_out[ao_rel + pf], v);
        }
    }
}

extern "C" __global__ void eri3c_stream_pass1_exact_f64_kernel(
    const AuxShellGpu* __restrict__ aux_shells,
    const AuxPrimGpu* __restrict__ aux_prims,
    const ShellPair3CGpu* __restrict__ shell_pairs,
    const PrimPair3CGpu* __restrict__ prim_pairs,
    const double* __restrict__ p_packed,
    double* __restrict__ v_out,
    int n_aux_shells,
    int n_shell_pairs,
    int width,
    int aux_ao_base,
    int aux_ao_limit
) {
    int sp_idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int p_idx = (int)blockIdx.y;
    if (p_idx >= n_aux_shells) return;
    const AuxShellGpu aux = aux_shells[p_idx];
    const int lp = aux.lp;
    if (lp < 0 || lp > 3) return;
    const int np = (lp == 0) ? 1 : ((lp == 1) ? 3 : ((lp == 2) ? 6 : 10));
    const int ao_rel = aux.ao_offset - aux_ao_base;
    if (aux.ao_offset < aux_ao_base || ao_rel < 0 || ao_rel > aux_ao_limit - np) return;

    double v_acc[10];
    for (int pf = 0; pf < np; ++pf) v_acc[pf] = 0.0;

    if (sp_idx < n_shell_pairs) {
        const ShellPair3CGpu sp = shell_pairs[sp_idx];
        const int li = sp.li;
        const int lj = sp.lj;
        if (li >= 0 && li <= 2 && lj >= 0 && lj <= 2 && !(lp <= 2 && li + lj <= 2)) {
            const int ni = (li == 0) ? 1 : ((li == 1) ? 3 : 6);
            const int nj = (lj == 0) ? 1 : ((lj == 1) ? 3 : 6);
            const int n_cols = sp.same_shell ? (ni * (ni + 1) / 2) : (ni * nj);
            if (sp.col_offset >= 0 && sp.col_offset <= width - n_cols) {
                double p_local[36];
                double p_max = 0.0;
                for (int c = 0; c < n_cols; ++c) {
                    double pv = p_packed[sp.col_offset + c];
                    p_local[c] = pv;
                    double apv = fabs(pv);
                    if (apv > p_max) p_max = apv;
                }
                double est = aux.bound * sp.q_ij * p_max;
                if (est >= 2e-6 || ((lp + li + lj) > 5 && est >= 1e-13)) {
                    eri3c_stream_fused_core<double, 1>(aux, aux_prims, sp, prim_pairs, p_local, v_acc, nullptr, nullptr);
                }
            }
        }
    }

    unsigned int mask = 0xffffffffu;
    int lane = threadIdx.x & 31;
    for (int pf = 0; pf < np; ++pf) {
        double v = v_acc[pf];
        for (int off = 16; off > 0; off >>= 1) {
            v += __shfl_down_sync(mask, v, off);
        }
        if (lane == 0 && v != 0.0) {
            atomicAdd(&v_out[ao_rel + pf], v);
        }
    }
}

extern "C" __global__ void eri3c_stream_pass2_small_f32_kernel(
    const AuxShellGpu* __restrict__ aux_shells,
    const AuxPrimGpu* __restrict__ aux_prims,
    const ShellPair3CGpu* __restrict__ shell_pairs,
    const PrimPair3CGpu* __restrict__ prim_pairs,
    const double* __restrict__ x_chunk,
    double* __restrict__ j_packed,
    int n_aux_shells,
    int n_shell_pairs,
    int width,
    int aux_ao_base,
    int aux_ao_limit
) {
    int sp_idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (sp_idx >= n_shell_pairs) return;
    const ShellPair3CGpu sp = shell_pairs[sp_idx];
    const int li = sp.li;
    const int lj = sp.lj;
    if (li < 0 || lj < 0 || li + lj > 2) return;
    const int ni = (li == 0) ? 1 : ((li == 1) ? 3 : 6);
    const int nj = (lj == 0) ? 1 : ((lj == 1) ? 3 : 6);
    const int n_cols = sp.same_shell ? (ni * (ni + 1) / 2) : (ni * nj);
    if (sp.col_offset < 0 || sp.col_offset > width - n_cols) return;

    double j_acc[9];
    for (int c = 0; c < n_cols; ++c) j_acc[c] = 0.0;

    for (int p_idx = 0; p_idx < n_aux_shells; ++p_idx) {
        const AuxShellGpu aux = aux_shells[p_idx];
        const int lp = aux.lp;
        if (lp < 0 || lp > 2) continue;
        const int np = (lp == 0) ? 1 : ((lp == 1) ? 3 : 6);
        const int ao_rel = aux.ao_offset - aux_ao_base;
        if (aux.ao_offset < aux_ao_base || ao_rel < 0 || ao_rel > aux_ao_limit - np) continue;

        double x_local[6];
        double x_max = 0.0;
        for (int pf = 0; pf < np; ++pf) {
            double xv = x_chunk[ao_rel + pf];
            x_local[pf] = xv;
            double axv = fabs(xv);
            if (axv > x_max) x_max = axv;
        }
        double est = aux.bound * sp.q_ij * x_max;
        if (est < 1e-13 || est >= 2e-6) continue;
        eri3c_stream_fused_core_small_f32<2>(aux, aux_prims, sp, prim_pairs, nullptr, nullptr, x_local, j_acc);
    }

    for (int c = 0; c < n_cols; ++c) {
        if (j_acc[c] != 0.0) {
            j_packed[sp.col_offset + c] += j_acc[c];
        }
    }
}

extern "C" __global__ void eri3c_stream_pass2_highl_f32_kernel(
    const AuxShellGpu* __restrict__ aux_shells,
    const AuxPrimGpu* __restrict__ aux_prims,
    const ShellPair3CGpu* __restrict__ shell_pairs,
    const PrimPair3CGpu* __restrict__ prim_pairs,
    const double* __restrict__ x_chunk,
    double* __restrict__ j_packed,
    int n_aux_shells,
    int n_shell_pairs,
    int width,
    int aux_ao_base,
    int aux_ao_limit
) {
    int sp_idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (sp_idx >= n_shell_pairs) return;
    const ShellPair3CGpu sp = shell_pairs[sp_idx];
    const int li = sp.li;
    const int lj = sp.lj;
    if (li < 0 || li > 2 || lj < 0 || lj > 2) return;
    const int ni = (li == 0) ? 1 : ((li == 1) ? 3 : 6);
    const int nj = (lj == 0) ? 1 : ((lj == 1) ? 3 : 6);
    const int n_cols = sp.same_shell ? (ni * (ni + 1) / 2) : (ni * nj);
    if (sp.col_offset < 0 || sp.col_offset > width - n_cols) return;

    double j_acc[36];
    for (int c = 0; c < n_cols; ++c) j_acc[c] = 0.0;
    const bool sp_small = (li + lj <= 2);

    for (int p_idx = 0; p_idx < n_aux_shells; ++p_idx) {
        const AuxShellGpu aux = aux_shells[p_idx];
        const int lp = aux.lp;
        if (lp < 0 || lp > 3) continue;
        if (sp_small && lp <= 2) continue;
        const int np = (lp == 0) ? 1 : ((lp == 1) ? 3 : ((lp == 2) ? 6 : 10));
        const int ao_rel = aux.ao_offset - aux_ao_base;
        if (aux.ao_offset < aux_ao_base || ao_rel < 0 || ao_rel > aux_ao_limit - np) continue;

        double x_local[10];
        double x_max = 0.0;
        for (int pf = 0; pf < np; ++pf) {
            double xv = x_chunk[ao_rel + pf];
            x_local[pf] = xv;
            double axv = fabs(xv);
            if (axv > x_max) x_max = axv;
        }
        double est = aux.bound * sp.q_ij * x_max;
        if (est < 1e-13 || est >= 2e-6 || (lp + li + lj) > 5) continue;
        eri3c_stream_fused_core<float, 2>(aux, aux_prims, sp, prim_pairs, nullptr, nullptr, x_local, j_acc);
    }

    for (int c = 0; c < n_cols; ++c) {
        if (j_acc[c] != 0.0) {
            j_packed[sp.col_offset + c] += j_acc[c];
        }
    }
}

extern "C" __global__ void eri3c_stream_pass2_exact_f64_kernel(
    const AuxShellGpu* __restrict__ aux_shells,
    const AuxPrimGpu* __restrict__ aux_prims,
    const ShellPair3CGpu* __restrict__ shell_pairs,
    const PrimPair3CGpu* __restrict__ prim_pairs,
    const double* __restrict__ x_chunk,
    double* __restrict__ j_packed,
    int n_aux_shells,
    int n_shell_pairs,
    int width,
    int aux_ao_base,
    int aux_ao_limit
) {
    int sp_idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (sp_idx >= n_shell_pairs) return;
    const ShellPair3CGpu sp = shell_pairs[sp_idx];
    const int li = sp.li;
    const int lj = sp.lj;
    if (li < 0 || li > 2 || lj < 0 || lj > 2) return;
    const int ni = (li == 0) ? 1 : ((li == 1) ? 3 : 6);
    const int nj = (lj == 0) ? 1 : ((lj == 1) ? 3 : 6);
    const int n_cols = sp.same_shell ? (ni * (ni + 1) / 2) : (ni * nj);
    if (sp.col_offset < 0 || sp.col_offset > width - n_cols) return;

    double j_acc[36];
    for (int c = 0; c < n_cols; ++c) j_acc[c] = 0.0;
    const bool sp_small = (li + lj <= 2);

    for (int p_idx = 0; p_idx < n_aux_shells; ++p_idx) {
        const AuxShellGpu aux = aux_shells[p_idx];
        const int lp = aux.lp;
        if (lp < 0 || lp > 3) continue;
        if (sp_small && lp <= 2) continue;
        const int np = (lp == 0) ? 1 : ((lp == 1) ? 3 : ((lp == 2) ? 6 : 10));
        const int ao_rel = aux.ao_offset - aux_ao_base;
        if (aux.ao_offset < aux_ao_base || ao_rel < 0 || ao_rel > aux_ao_limit - np) continue;

        double x_local[10];
        double x_max = 0.0;
        for (int pf = 0; pf < np; ++pf) {
            double xv = x_chunk[ao_rel + pf];
            x_local[pf] = xv;
            double axv = fabs(xv);
            if (axv > x_max) x_max = axv;
        }
        double est = aux.bound * sp.q_ij * x_max;
        if (est < 2e-6 && !((lp + li + lj) > 5 && est >= 1e-13)) continue;
        eri3c_stream_fused_core<double, 2>(aux, aux_prims, sp, prim_pairs, nullptr, nullptr, x_local, j_acc);
    }

    for (int c = 0; c < n_cols; ++c) {
        if (j_acc[c] != 0.0) {
            j_packed[sp.col_offset + c] += j_acc[c];
        }
    }
}


template<int MODE>
__device__ __forceinline__ void eri3c_stream_fused_core_small_f64(
    const AuxShellGpu& aux,
    const AuxPrimGpu* __restrict__ aux_prims,
    const ShellPair3CGpu& sp,
    const PrimPair3CGpu* __restrict__ prim_pairs,
    const double* p_local,
    double* v_acc,
    const double* x_local,
    double* j_acc
) {
    const int lp = aux.lp;
    const int li = sp.li;
    const int lj = sp.lj;
    const int np = (lp == 0) ? 1 : ((lp == 1) ? 3 : 6);
    const int ni = (li == 0) ? 1 : ((li == 1) ? 3 : 6);
    const int nj = (lj == 0) ? 1 : ((lj == 1) ? 3 : 6);
    const int max_m = lp + li + lj;
    const int l_ket = li + lj;
    const int n_ket = (l_ket == 0) ? 1 : ((l_ket == 1) ? 4 : 10);
    const double rp0 = aux.center[0];
    const double rp1 = aux.center[1];
    const double rp2 = aux.center[2];
    const int D_K[6] = {0, 0, 0, 1, 1, 2};
    const int D_L[6] = {0, 1, 2, 1, 2, 2};
    const int comp_off_i = (li == 0) ? 0 : ((li == 1) ? 1 : 4);

    for (int ij_i = 0; ij_i < sp.n_prims; ++ij_i) {
        const PrimPair3CGpu pp = prim_pairs[sp.prim_start + ij_i];
        const double q = pp.q;
        const double inv_2q = 0.5 / q;
        const double pc0 = pp.p_center[0];
        const double pc1 = pp.p_center[1];
        const double pc2 = pp.p_center[2];
        const double qc[3] = {pp.qc[0], pp.qc[1], pp.qc[2]};
        const double rab[3] = {pp.qd[0] - pp.qc[0], pp.qd[1] - pp.qc[1], pp.qd[2] - pp.qc[2]};

        double P_ket[10];
        if constexpr (MODE == 1) {
            for (int idx = 0; idx < n_ket; ++idx) P_ket[idx] = 0.0;
            for (int a = 0; a < ni; ++a) {
                int a_idx = comp_off_i + a;
                double ci = pp.ci_norm[a];
                int b_lim = sp.same_shell ? (a + 1) : nj;
                int col_base = sp.same_shell ? (a * (a + 1) / 2) : (a * nj);
                for (int b = 0; b < b_lim; ++b) {
                    double w = ci * pp.cj_norm[b] * p_local[col_base + b];
                    if (w == 0.0) continue;
                    if (lj == 0) {
                        P_ket[a_idx] += w;
                    } else if (lj == 1) {
                        int k = b;
                        int a_k = ADD_AXIS_3C[a_idx][k];
                        P_ket[a_k] += w;
                        P_ket[a_idx] += rab[k] * w;
                    } else {
                        int k = D_K[b];
                        int l = D_L[b];
                        int a_k = ADD_AXIS_3C[a_idx][k];
                        int a_kl = ADD_AXIS_3C[a_k][l];
                        int a_l = ADD_AXIS_3C[a_idx][l];
                        P_ket[a_kl] += w;
                        P_ket[a_k] += rab[l] * w;
                        P_ket[a_l] += rab[k] * w;
                        P_ket[a_idx] += (rab[k] * rab[l]) * w;
                    }
                }
            }
        }

        const double dx = rp0 - pc0;
        const double dy = rp1 - pc1;
        const double dz = rp2 - pc2;
        const double pq2 = dx * dx + dy * dy + dz * dz;

        for (int pp_i = 0; pp_i < aux.n_prims; ++pp_i) {
            const AuxPrimGpu ap = aux_prims[aux.prim_start + pp_i];
            const double p = ap.gamma_p;
            const double inv_2p = 0.5 / p;
            const double zeta = p + q;
            const double inv_zeta = 1.0 / zeta;
            const double inv_2zeta = 0.5 * inv_zeta;
            const double rho = p * q * inv_zeta;

            double boys[5];
            boys_batch_dev(max_m, rho * pq2, boys);
            const double pref = pp.two_pi25_kab_over_q / (p * sqrt(zeta));

            const double wx = (p * rp0 + q * pc0) * inv_zeta;
            const double wy = (p * rp1 + q * pc1) * inv_zeta;
            const double wz = (p * rp2 + q * pc2) * inv_zeta;
            const double wp[3] = {wx - rp0, wy - rp1, wz - rp2};
            const double wq[3] = {wx - pc0, wy - pc1, wz - pc2};
            const double rho_over_q = rho / q;
            const double rho_over_p = rho / p;

            double V0[10][5];
            for (int m = 0; m <= max_m; ++m) V0[0][m] = pref * boys[m];
            for (int idx = 1; idx < n_ket; ++idx) {
                const Comp3C& c = COMPS_3C[idx];
                int axis = c.axis;
                int idx1 = c.idx1;
                int idx2 = c.idx2;
                int n_k = c.n_k;
                for (int m = 0; m <= max_m - c.L; ++m) {
                    double val = qc[axis] * V0[idx1][m] + wq[axis] * V0[idx1][m + 1];
                    if (n_k > 0) val += (double)n_k * inv_2q * (V0[idx2][m] - rho_over_q * V0[idx2][m + 1]);
                    V0[idx][m] = val;
                }
            }

            double V_P[6][10];
            if (lp == 0) {
                for (int idx = 0; idx < n_ket; ++idx) V_P[0][idx] = V0[idx][0];
            } else if (lp == 1) {
                for (int u = 0; u < 3; ++u) {
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        double val = wp[u] * V0[idx][1];
                        int sub_idx = c.sub[u];
                        if (sub_idx >= 0) {
                            int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                            val += (double)cu * inv_2zeta * V0[sub_idx][1];
                        }
                        V_P[u][idx] = val;
                    }
                }
            } else {
                double V1[3][10][2];
                for (int u = 0; u < 3; ++u) {
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        int sub_idx = c.sub[u];
                        int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                        for (int m_sub = 0; m_sub < 2; ++m_sub) {
                            double val = wp[u] * V0[idx][m_sub + 1];
                            if (sub_idx >= 0) val += (double)cu * inv_2zeta * V0[sub_idx][m_sub + 1];
                            V1[u][idx][m_sub] = val;
                        }
                    }
                }
                for (int kl = 0; kl < 6; ++kl) {
                    int u = D_K[kl];
                    int v = D_L[kl];
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        double val = wp[u] * V1[v][idx][1];
                        if (u == v) val += inv_2p * (V0[idx][0] - rho_over_p * V0[idx][1]);
                        int sub_idx = c.sub[u];
                        if (sub_idx >= 0) {
                            int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                            val += (double)cu * inv_2zeta * V1[v][sub_idx][1];
                        }
                        V_P[kl][idx] = val;
                    }
                }
            }

            if constexpr (MODE == 1) {
                for (int pf = 0; pf < np; ++pf) {
                    double s = 0.0;
                    for (int idx = 0; idx < n_ket; ++idx) s += V_P[pf][idx] * P_ket[idx];
                    v_acc[pf] += ap.cp_norm[pf] * s;
                }
            } else {
                double x_cp[6];
                for (int pf = 0; pf < np; ++pf) x_cp[pf] = x_local[pf] * ap.cp_norm[pf];
                double V_x[10];
                for (int idx = 0; idx < n_ket; ++idx) {
                    double s = 0.0;
                    for (int pf = 0; pf < np; ++pf) s += x_cp[pf] * V_P[pf][idx];
                    V_x[idx] = s;
                }
                for (int a = 0; a < ni; ++a) {
                    int a_idx = comp_off_i + a;
                    double ci = pp.ci_norm[a];
                    int b_lim = sp.same_shell ? (a + 1) : nj;
                    int col_base = sp.same_shell ? (a * (a + 1) / 2) : (a * nj);
                    for (int b = 0; b < b_lim; ++b) {
                        double val;
                        if (lj == 0) {
                            val = V_x[a_idx];
                        } else if (lj == 1) {
                            int k = b;
                            int a_k = ADD_AXIS_3C[a_idx][k];
                            val = V_x[a_k] + rab[k] * V_x[a_idx];
                        } else {
                            int k = D_K[b];
                            int l = D_L[b];
                            int a_k = ADD_AXIS_3C[a_idx][k];
                            int a_kl = ADD_AXIS_3C[a_k][l];
                            int a_l = ADD_AXIS_3C[a_idx][l];
                            double term1 = V_x[a_kl] + rab[l] * V_x[a_k];
                            double term2 = V_x[a_l] + rab[l] * V_x[a_idx];
                            val = term1 + rab[k] * term2;
                        }
                        j_acc[col_base + b] += ci * pp.cj_norm[b] * val;
                    }
                }
            }
        }
    }
}

extern "C" __global__ void eri3c_stream_pass1_small_f64_kernel(
    const AuxShellGpu* __restrict__ aux_shells,
    const AuxPrimGpu* __restrict__ aux_prims,
    const ShellPair3CGpu* __restrict__ shell_pairs,
    const PrimPair3CGpu* __restrict__ prim_pairs,
    const double* __restrict__ p_packed,
    double* __restrict__ v_out,
    int n_aux_shells,
    int n_shell_pairs,
    int width,
    int aux_ao_base,
    int aux_ao_limit
) {
    int sp_idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int p_idx = (int)blockIdx.y;
    if (p_idx >= n_aux_shells) return;
    const AuxShellGpu aux = aux_shells[p_idx];
    const int lp = aux.lp;
    if (lp < 0 || lp > 2) return;
    const int np = (lp == 0) ? 1 : ((lp == 1) ? 3 : 6);
    const int ao_rel = aux.ao_offset - aux_ao_base;
    if (aux.ao_offset < aux_ao_base || ao_rel < 0 || ao_rel > aux_ao_limit - np) return;

    double v_acc[6];
    for (int pf = 0; pf < np; ++pf) v_acc[pf] = 0.0;

    if (sp_idx < n_shell_pairs) {
        const ShellPair3CGpu sp = shell_pairs[sp_idx];
        const int li = sp.li;
        const int lj = sp.lj;
        if (li >= 0 && lj >= 0 && li + lj <= 2) {
            const int ni = (li == 0) ? 1 : ((li == 1) ? 3 : 6);
            const int nj = (lj == 0) ? 1 : ((lj == 1) ? 3 : 6);
            const int n_cols = sp.same_shell ? (ni * (ni + 1) / 2) : (ni * nj);
            if (sp.col_offset >= 0 && sp.col_offset <= width - n_cols) {
                double p_local[9];
                double p_max = 0.0;
                for (int c = 0; c < n_cols; ++c) {
                    double pv = p_packed[sp.col_offset + c];
                    p_local[c] = pv;
                    double apv = fabs(pv);
                    if (apv > p_max) p_max = apv;
                }
                double est = aux.bound * sp.q_ij * p_max;
                if (est >= 2e-6) {
                    eri3c_stream_fused_core_small_f64<1>(aux, aux_prims, sp, prim_pairs, p_local, v_acc, nullptr, nullptr);
                }
            }
        }
    }

    unsigned int mask = 0xffffffffu;
    int lane = threadIdx.x & 31;
    for (int pf = 0; pf < np; ++pf) {
        double v = v_acc[pf];
        for (int off = 16; off > 0; off >>= 1) v += __shfl_down_sync(mask, v, off);
        if (lane == 0 && v != 0.0) atomicAdd(&v_out[ao_rel + pf], v);
    }
}

extern "C" __global__ void eri3c_stream_pass2_small_f64_kernel(
    const AuxShellGpu* __restrict__ aux_shells,
    const AuxPrimGpu* __restrict__ aux_prims,
    const ShellPair3CGpu* __restrict__ shell_pairs,
    const PrimPair3CGpu* __restrict__ prim_pairs,
    const double* __restrict__ x_chunk,
    double* __restrict__ j_packed,
    int n_aux_shells,
    int n_shell_pairs,
    int width,
    int aux_ao_base,
    int aux_ao_limit
) {
    int sp_idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (sp_idx >= n_shell_pairs) return;
    const ShellPair3CGpu sp = shell_pairs[sp_idx];
    const int li = sp.li;
    const int lj = sp.lj;
    if (li < 0 || lj < 0 || li + lj > 2) return;
    const int ni = (li == 0) ? 1 : ((li == 1) ? 3 : 6);
    const int nj = (lj == 0) ? 1 : ((lj == 1) ? 3 : 6);
    const int n_cols = sp.same_shell ? (ni * (ni + 1) / 2) : (ni * nj);
    if (sp.col_offset < 0 || sp.col_offset > width - n_cols) return;

    double j_acc[9];
    for (int c = 0; c < n_cols; ++c) j_acc[c] = 0.0;

    for (int p_idx = 0; p_idx < n_aux_shells; ++p_idx) {
        const AuxShellGpu aux = aux_shells[p_idx];
        const int lp = aux.lp;
        if (lp < 0 || lp > 2) continue;
        const int np = (lp == 0) ? 1 : ((lp == 1) ? 3 : 6);
        const int ao_rel = aux.ao_offset - aux_ao_base;
        if (aux.ao_offset < aux_ao_base || ao_rel < 0 || ao_rel > aux_ao_limit - np) continue;

        double x_local[6];
        double x_max = 0.0;
        for (int pf = 0; pf < np; ++pf) {
            double xv = x_chunk[ao_rel + pf];
            x_local[pf] = xv;
            double axv = fabs(xv);
            if (axv > x_max) x_max = axv;
        }
        double est = aux.bound * sp.q_ij * x_max;
        if (est < 2e-6) continue;
        eri3c_stream_fused_core_small_f64<2>(aux, aux_prims, sp, prim_pairs, nullptr, nullptr, x_local, j_acc);
    }

    for (int c = 0; c < n_cols; ++c) {
        if (j_acc[c] != 0.0) j_packed[sp.col_offset + c] += j_acc[c];
    }
}

extern "C" __global__ void eri3c_build_packed_f32_kernel(
    const AuxShellGpu* __restrict__ aux_shells,
    const AuxPrimGpu* __restrict__ aux_prims,
    const ShellPair3CGpu* __restrict__ shell_pairs,
    const PrimPair3CGpu* __restrict__ prim_pairs,
    float* __restrict__ b_out,
    int n_aux_shells,
    int n_shell_pairs,
    int width,
    int aux_ao_base,
    int aux_ao_limit
) {
    int sp_idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int p_idx = (int)blockIdx.y;
    if (sp_idx >= n_shell_pairs || p_idx >= n_aux_shells) return;

    const AuxShellGpu aux = aux_shells[p_idx];
    const ShellPair3CGpu sp = shell_pairs[sp_idx];
    const int lp = aux.lp;
    const int li = sp.li;
    const int lj = sp.lj;
    if (lp < 0 || lp > 3 || li < 0 || li > 2 || lj < 0 || lj > 2) return;
    const int np = (lp == 0) ? 1 : ((lp == 1) ? 3 : ((lp == 2) ? 6 : 10));
    const int ni = (li == 0) ? 1 : ((li == 1) ? 3 : 6);
    const int nj = (lj == 0) ? 1 : ((lj == 1) ? 3 : 6);
    const int n_cols = sp.same_shell ? (ni * (ni + 1) / 2) : (ni * nj);
    const int ao_rel = aux.ao_offset - aux_ao_base;
    if (aux.ao_offset < aux_ao_base || ao_rel < 0 || ao_rel > aux_ao_limit - np) return;
    if (sp.col_offset < 0 || sp.col_offset > width - n_cols) return;

    if (aux.bound * sp.q_ij < 1e-12) {
        for (int pf = 0; pf < np; ++pf) {
            size_t base = (size_t)(ao_rel + pf) * (size_t)width + (size_t)sp.col_offset;
            for (int c = 0; c < n_cols; ++c) {
                b_out[base + (size_t)c] = 0.0f;
            }
        }
        return;
    }

    double acc[360];
    const int blk_len = np * ni * nj;
    for (int k = 0; k < blk_len; ++k) acc[k] = 0.0;

    const int max_m = lp + li + lj;
    const int l_ket = li + lj;
    const int n_ket = (l_ket + 1) * (l_ket + 2) * (l_ket + 3) / 6;
    const double rp0 = aux.center[0];
    const double rp1 = aux.center[1];
    const double rp2 = aux.center[2];
    const int D_K[6] = {0, 0, 0, 1, 1, 2};
    const int D_L[6] = {0, 1, 2, 1, 2, 2};
    const int comp_off_i = (li == 0) ? 0 : ((li == 1) ? 1 : 4);

    for (int pp_i = 0; pp_i < aux.n_prims; ++pp_i) {
        const AuxPrimGpu ap = aux_prims[aux.prim_start + pp_i];
        const double p = ap.gamma_p;
        const double inv_2p = 0.5 / p;
        for (int ij_i = 0; ij_i < sp.n_prims; ++ij_i) {
            const PrimPair3CGpu pp = prim_pairs[sp.prim_start + ij_i];
            const double q = pp.q;
            const double zeta = p + q;
            const double inv_zeta = 1.0 / zeta;
            const double inv_2zeta = 0.5 * inv_zeta;
            const double rho = p * q * inv_zeta;
            const double dx = rp0 - pp.p_center[0];
            const double dy = rp1 - pp.p_center[1];
            const double dz = rp2 - pp.p_center[2];
            const double pq2 = dx * dx + dy * dy + dz * dz;

            double boys[8];
            boys_batch_dev(max_m, rho * pq2, boys);
            const double pref = pp.two_pi25_kab_over_q / (p * sqrt(zeta));

            const double wx = (p * rp0 + q * pp.p_center[0]) * inv_zeta;
            const double wy = (p * rp1 + q * pp.p_center[1]) * inv_zeta;
            const double wz = (p * rp2 + q * pp.p_center[2]) * inv_zeta;
            const double wp[3] = {wx - rp0, wy - rp1, wz - rp2};
            const double wq[3] = {wx - pp.p_center[0], wy - pp.p_center[1], wz - pp.p_center[2]};
            const double rab[3] = {pp.qd[0] - pp.qc[0], pp.qd[1] - pp.qc[1], pp.qd[2] - pp.qc[2]};
            const double inv_2q = 0.5 / q;
            const double rho_over_q = rho / q;
            const double rho_over_p = rho / p;

            double V0[35][8];
            for (int m = 0; m <= max_m; ++m) V0[0][m] = pref * boys[m];
            for (int idx = 1; idx < n_ket; ++idx) {
                const Comp3C& c = COMPS_3C[idx];
                int axis = c.axis, idx1 = c.idx1, idx2 = c.idx2, n_k = c.n_k;
                for (int m = 0; m <= max_m - c.L; ++m) {
                    double val = pp.qc[axis] * V0[idx1][m] + wq[axis] * V0[idx1][m + 1];
                    if (n_k > 0) val += (double)n_k * inv_2q * (V0[idx2][m] - rho_over_q * V0[idx2][m + 1]);
                    V0[idx][m] = val;
                }
            }

            double V_P[10][35];
            if (lp == 0) {
                for (int idx = 0; idx < n_ket; ++idx) V_P[0][idx] = V0[idx][0];
            } else if (lp == 1) {
                for (int u = 0; u < 3; ++u) {
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        double val = wp[u] * V0[idx][1];
                        int sub_idx = c.sub[u];
                        if (sub_idx >= 0) {
                            int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                            val += (double)cu * inv_2zeta * V0[sub_idx][1];
                        }
                        V_P[u][idx] = val;
                    }
                }
            } else if (lp == 2) {
                double V1[3][35][2];
                for (int u = 0; u < 3; ++u) {
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        int sub_idx = c.sub[u];
                        int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                        for (int m_sub = 0; m_sub < 2; ++m_sub) {
                            double val = wp[u] * V0[idx][m_sub + 1];
                            if (sub_idx >= 0) val += (double)cu * inv_2zeta * V0[sub_idx][m_sub + 1];
                            V1[u][idx][m_sub] = val;
                        }
                    }
                }
                for (int kl = 0; kl < 6; ++kl) {
                    int u = D_K[kl], v = D_L[kl];
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        double val = wp[u] * V1[v][idx][1];
                        if (u == v) val += inv_2p * (V0[idx][0] - rho_over_p * V0[idx][1]);
                        int sub_idx = c.sub[u];
                        if (sub_idx >= 0) {
                            int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                            val += (double)cu * inv_2zeta * V1[v][sub_idx][1];
                        }
                        V_P[kl][idx] = val;
                    }
                }
            } else {
                double V1[3][35][3];
                for (int u = 0; u < 3; ++u) {
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        int sub_idx = c.sub[u];
                        int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                        for (int m_sub = 0; m_sub < 3; ++m_sub) {
                            double val = wp[u] * V0[idx][m_sub + 1];
                            if (sub_idx >= 0) val += (double)cu * inv_2zeta * V0[sub_idx][m_sub + 1];
                            V1[u][idx][m_sub] = val;
                        }
                    }
                }
                double V_D[6][35];
                for (int kl = 0; kl < 6; ++kl) {
                    int u = D_K[kl], v = D_L[kl];
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        double val = wp[u] * V1[v][idx][2];
                        if (u == v) val += inv_2p * (V0[idx][1] - rho_over_p * V0[idx][2]);
                        int sub_idx = c.sub[u];
                        if (sub_idx >= 0) {
                            int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                            val += (double)cu * inv_2zeta * V1[v][sub_idx][2];
                        }
                        V_D[kl][idx] = val;
                    }
                }
                for (int pf = 0; pf < 10; ++pf) {
                    const Comp3C& cp_f = COMPS_3C[10 + pf];
                    int u = cp_f.axis, d_idx = cp_f.idx1 - 4, p_idx_v1 = cp_f.idx2 - 1, n_k = cp_f.n_k;
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        double val = wp[u] * V_D[d_idx][idx];
                        if (n_k > 0) val += (double)n_k * inv_2p * (V1[p_idx_v1][idx][0] - rho_over_p * V1[p_idx_v1][idx][1]);
                        int sub_idx = c.sub[u];
                        if (sub_idx >= 0) {
                            int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                            val += (double)cu * inv_2zeta * V_D[d_idx][sub_idx];
                        }
                        V_P[pf][idx] = val;
                    }
                }
            }

            for (int pf = 0; pf < np; ++pf) {
                double cp_pf = ap.cp_norm[pf];
                int p_blk = pf * ni * nj;
                for (int a = 0; a < ni; ++a) {
                    int a_idx = comp_off_i + a;
                    double cp_ci = cp_pf * pp.ci_norm[a];
                    for (int b = 0; b < nj; ++b) {
                        double val;
                        if (lj == 0) {
                            val = V_P[pf][a_idx];
                        } else if (lj == 1) {
                            int k = b;
                            int a_k = ADD_AXIS_3C[a_idx][k];
                            val = V_P[pf][a_k] + rab[k] * V_P[pf][a_idx];
                        } else {
                            int k = D_K[b], l = D_L[b];
                            int a_k = ADD_AXIS_3C[a_idx][k];
                            int a_kl = ADD_AXIS_3C[a_k][l];
                            int a_l = ADD_AXIS_3C[a_idx][l];
                            double term1 = V_P[pf][a_kl] + rab[l] * V_P[pf][a_k];
                            double term2 = V_P[pf][a_l] + rab[l] * V_P[pf][a_idx];
                            val = term1 + rab[k] * term2;
                        }
                        acc[p_blk + a * nj + b] += cp_ci * pp.cj_norm[b] * val;
                    }
                }
            }
        }
    }

    for (int pf = 0; pf < np; ++pf) {
        size_t base = (size_t)(ao_rel + pf) * (size_t)width + (size_t)sp.col_offset;
        int p_blk = pf * ni * nj;
        if (sp.same_shell) {
            int pos = 0;
            for (int mu = 0; mu < ni; ++mu) {
                for (int nu = 0; nu <= mu; ++nu) {
                    b_out[base + (size_t)pos] = (float)acc[p_blk + mu * nj + nu];
                    pos++;
                }
            }
        } else {
            for (int c = 0; c < ni * nj; ++c) {
                b_out[base + (size_t)c] = (float)acc[p_blk + c];
            }
        }
    }
}

extern "C" __global__ void rij_accumulate_f32_kernel(
    const float* __restrict__ b_block,
    const double* __restrict__ x_block,
    double* __restrict__ j_matrix,
    int n_p,
    int n_ao_sq
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (size_t)n_ao_sq) {
        double sum = 0.0;
        #pragma unroll 4
        for (int p = 0; p < n_p; ++p) {
            sum += x_block[p] * (double)b_block[(size_t)p * (size_t)n_ao_sq + idx];
        }
        j_matrix[idx] += sum;
    }
}

extern "C" __global__ void rij_contract_v_f32_kernel(
    const float* __restrict__ b_block,
    const double* __restrict__ p_mat,
    double* __restrict__ v_out,
    int n_p,
    int n_ao_sq
) {
    int p = (int)blockIdx.x;
    if (p >= n_p) return;
    int tid = (int)threadIdx.x;
    const float* row = b_block + (size_t)p * (size_t)n_ao_sq;
    double sum = 0.0;
    for (size_t idx = (size_t)tid; idx < (size_t)n_ao_sq; idx += (size_t)blockDim.x) {
        sum += (double)row[idx] * p_mat[idx];
    }
    __shared__ double sdata[256];
    sdata[tid] = sum;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sdata[tid] += sdata[tid + s];
        __syncthreads();
    }
    if (tid == 0) v_out[p] = sdata[0];
}

extern "C" __global__ void rij_accumulate_kernel(
    const double* __restrict__ b_block,
    const double* __restrict__ x_block,
    double* __restrict__ j_matrix,
    int n_p,
    int n_ao_sq
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < (size_t)n_ao_sq) {
        double sum = 0.0;
        #pragma unroll 4
        for (int p = 0; p < n_p; ++p) {
            sum += x_block[p] * b_block[(size_t)p * (size_t)n_ao_sq + idx];
        }
        j_matrix[idx] += sum;
    }
}

extern "C" __global__ void rij_contract_v_kernel(
    const double* __restrict__ b_block,
    const double* __restrict__ p_mat,
    double* __restrict__ v_out,
    int n_p,
    int n_ao_sq
) {
    int p = (int)blockIdx.x;
    if (p >= n_p) return;
    int tid = (int)threadIdx.x;
    const double* row = b_block + (size_t)p * (size_t)n_ao_sq;
    double sum = 0.0;
    for (size_t idx = (size_t)tid; idx < (size_t)n_ao_sq; idx += (size_t)blockDim.x) {
        sum += row[idx] * p_mat[idx];
    }
    __shared__ double sdata[256];
    sdata[tid] = sum;
    __syncthreads();
    if (tid < 128) sdata[tid] += sdata[tid + 128];
    __syncthreads();
    if (tid < 64) sdata[tid] += sdata[tid + 64];
    __syncthreads();
    if (tid < 32) {
        double val = sdata[tid] + sdata[tid + 32];
        unsigned mask = 0xffffffffu;
        val += __shfl_down_sync(mask, val, 16);
        val += __shfl_down_sync(mask, val, 8);
        val += __shfl_down_sync(mask, val, 4);
        val += __shfl_down_sync(mask, val, 2);
        val += __shfl_down_sync(mask, val, 1);
        if (tid == 0) {
            v_out[p] = val;
        }
    }
}

// ============================================================================
// Direct-JK / Direct-K CUDA Kernels (Worklist, Cache, SSSS/SP/D_WARP/F_BLOCK)
// ============================================================================

struct WorkItem {
    uint32_t pi;
    uint32_t qi;
};

// Bucket indices:
// 0: cached hit
// 1: SSSS FP64, 2: SSSS FP32
// 3: SP_LOW FP64, 4: SP_LOW FP32
// 5: D_WARP FP64, 6: D_WARP FP32
// 7: F_BLOCK FP64
#define WL_HIT 0
#define WL_SSSS_64 1
#define WL_SSSS_32 2
#define WL_SP_64 3
#define WL_SP_32 4
#define WL_D_LOW_64 5
#define WL_D_LOW_32 6
#define WL_D_64 7
#define WL_D_32 8
#define WL_F_LOW_64 9
#define WL_F_LOW_32 10
#define WL_F_64 11
#define NUM_WL_BUCKETS 12

extern "C" __global__ void direct_filter_worklist_kernel(
    const DirectShellGpu* __restrict__ shells,
    const DirectShellPairGpu* __restrict__ pairs,
    const int* __restrict__ ends,
    const double* __restrict__ d_t,
    const double* __restrict__ d_a,
    const double* __restrict__ d_b,
    uint8_t* __restrict__ cache_valid,
    WorkItem* __restrict__ worklists,
    uint32_t wl_stride,
    int* __restrict__ wl_counts,
    unsigned long long* __restrict__ stats_out, // [computed, skipped, hits, misses, fp64, fp32]
    int pi_start,
    int n_active,
    int n_shells,
    int mode, // 0=RKS_JK, 1=K_ONLY, 2=K_PAIR, 3=UKS_JK, 4=TD_BATCH
    double exx,
    int has_omega,
    double thresh,
    double fp32_thresh,
    int qi_start,
    int qi_end_override,
    double k_weight
) {
    int rel_pi = (int)blockIdx.x;
    if (rel_pi >= n_active) return;
    int pi = pi_start + rel_pi;
    const DirectShellPairGpu bra = pairs[pi];
    const int end_raw = ends[pi];
    const int end = (qi_end_override >= 0 && qi_end_override < end_raw) ? qi_end_override : end_raw;
    const int i = bra.shell_i;
    const int j = bra.shell_j;
    const int la = shells[i].l;
    const int lb = shells[j].l;
    const double b_ij = bra.bound;
    const double exx_scale = fabs(exx);
    const double jw_scale = fabs(exx);
    const double kw_scale = fabs(k_weight);
    const int do_j_filt = (mode == 4 && jw_scale > 0.0) ? 1 : 0;
    const int do_k_filt = (mode == 4 && kw_scale > 0.0) ? 1 : 0;
    const int has_exch = (mode == 1 || mode == 2) ? 1 : ((mode == 4) ? do_k_filt : (exx_scale > 1e-15 ? 1 : 0));
    const double dt_ij = (mode == 0 || mode == 3 || do_j_filt) ? d_t[i * n_shells + j] : 0.0;

    unsigned long long loc_comp = 0, loc_skip = 0, loc_hit = 0, loc_miss = 0, loc_64 = 0, loc_32 = 0;

    for (int qi = qi_start + (int)threadIdx.x; qi < end; qi += (int)blockDim.x) {
        const DirectShellPairGpu ket = pairs[qi];
        const int k = ket.shell_i;
        const int l = ket.shell_j;
        const double b_ijkl = b_ij * ket.bound;

        double bound = 0.0;
        if (mode == 0) {
            double d_kl = d_t[k * n_shells + l];
            double bound_j = 4.0 * b_ijkl * fmax(dt_ij, d_kl);
            if (has_exch) {
                double d_ik = d_t[i * n_shells + k];
                double d_il = d_t[i * n_shells + l];
                double d_jk = d_t[j * n_shells + k];
                double d_jl = d_t[j * n_shells + l];
                double d_exch = fmax(fmax(d_ik, d_il), fmax(d_jk, d_jl));
                bound = bound_j + 4.0 * exx_scale * b_ijkl * d_exch;
            } else {
                bound = bound_j;
            }
        } else if (mode == 1) {
            double d_ik = d_a[i * n_shells + k];
            double d_il = d_a[i * n_shells + l];
            double d_jk = d_a[j * n_shells + k];
            double d_jl = d_a[j * n_shells + l];
            double d_exch = fmax(fmax(d_ik, d_il), fmax(d_jk, d_jl));
            bound = 4.0 * b_ijkl * d_exch;
        } else if (mode == 2) {
            double da_ex = fmax(fmax(d_a[i * n_shells + k], d_a[i * n_shells + l]),
                                fmax(d_a[j * n_shells + k], d_a[j * n_shells + l]));
            double db_ex = fmax(fmax(d_b[i * n_shells + k], d_b[i * n_shells + l]),
                                fmax(d_b[j * n_shells + k], d_b[j * n_shells + l]));
            bound = 4.0 * b_ijkl * fmax(da_ex, db_ex);
        } else if (mode == 3) { // mode == 3 (UKS_JK)
            double dt_kl = d_t[k * n_shells + l];
            double bound_j = 4.0 * b_ijkl * fmax(dt_ij, dt_kl);
            double da_ex = fmax(fmax(d_a[i * n_shells + k], d_a[i * n_shells + l]),
                                fmax(d_a[j * n_shells + k], d_a[j * n_shells + l]));
            double db_ex = fmax(fmax(d_b[i * n_shells + k], d_b[i * n_shells + l]),
                                fmax(d_b[j * n_shells + k], d_b[j * n_shells + l]));
            bound = bound_j + 4.0 * exx_scale * b_ijkl * fmax(da_ex, db_ex);
        } else { // mode == 4 (TD_BATCH)
            double bound_j = 0.0;
            if (do_j_filt) {
                double d_kl = d_t[k * n_shells + l];
                bound_j = 4.0 * jw_scale * b_ijkl * fmax(dt_ij, d_kl);
            }
            double bound_k = 0.0;
            if (do_k_filt) {
                double da_ex = fmax(fmax(d_a[i * n_shells + k], d_a[i * n_shells + l]),
                                    fmax(d_a[j * n_shells + k], d_a[j * n_shells + l]));
                bound_k = 4.0 * kw_scale * b_ijkl * da_ex;
            }
            bound = bound_j + bound_k;
        }

        if (thresh > 0.0 && bound < thresh) {
            loc_skip++;
            continue;
        }

        loc_comp++;
        const int cache_slot_avail = (has_omega == 0 && qi < bra.cached_kets) ? 1 : 0;
        if (cache_slot_avail) {
            const uint8_t valid = cache_valid[(size_t)bra.cache_valid_offset + (size_t)qi];
            if (valid != 0) {
                loc_hit++;
                loc_64++;
                int pos = atomicAdd(&wl_counts[WL_HIT], 1);
                worklists[(size_t)WL_HIT * (size_t)wl_stride + (size_t)pos] = {(uint32_t)pi, (uint32_t)qi};
                continue;
            }
            loc_miss++;
        }

        const int lc = shells[k].l;
        const int ld = shells[l].l;
        const int max_ab = la + lb;
        const int max_cd = lc + ld;
        const int max_l = max(max(la, lb), max(lc, ld));
        // Only force FP64 when precision actually requires it (do NOT force FP64 merely because a cache slot exists;
        // FP32 kernels guard write_cache on sizeof(T) == 8 so FP64 cache slots remain uncorrupted).
        const int force_fp64 = (fp32_thresh <= 0.0 || bound >= fp32_thresh || (max_ab >= 5 && max_cd >= 3) || (max_cd >= 5 && max_ab >= 3)) ? 1 : 0;
        if (force_fp64) loc_64++; else loc_32++;

        int bucket;
        if (max_l == 0) {
            bucket = force_fp64 ? WL_SSSS_64 : WL_SSSS_32;
        } else if (max_l <= 1 && (max_ab <= 1 || max_cd <= 1)) {
            bucket = force_fp64 ? WL_SP_64 : WL_SP_32;
        } else if (max_ab <= 4 && max_cd <= 4 && lb < 3 && ld < 3) {
            if (max_ab <= 2 || max_cd <= 2) {
                bucket = force_fp64 ? WL_D_LOW_64 : WL_D_LOW_32;
            } else {
                bucket = force_fp64 ? WL_D_64 : WL_D_32;
            }
        } else if (((max_ab >= 5 && max_cd <= 2) || (max_cd >= 5 && max_ab <= 2)) && !(max_ab > 4 && lb < 2 && la < 3) && !(max_cd > 4 && ld < 2 && lc < 3)) {
            bucket = force_fp64 ? WL_F_LOW_64 : WL_F_LOW_32;
        } else {
            bucket = WL_F_64;
        }
        int pos = atomicAdd(&wl_counts[bucket], 1);
        worklists[(size_t)bucket * (size_t)wl_stride + (size_t)pos] = {(uint32_t)pi, (uint32_t)qi};
    }

    if (loc_comp) atomicAdd(&stats_out[0], loc_comp);
    if (loc_skip) atomicAdd(&stats_out[1], loc_skip);
    if (loc_hit)  atomicAdd(&stats_out[2], loc_hit);
    if (loc_miss) atomicAdd(&stats_out[3], loc_miss);
    if (loc_64)   atomicAdd(&stats_out[4], loc_64);
    if (loc_32)   atomicAdd(&stats_out[5], loc_32);
}

__device__ __forceinline__ void contract_quartet_element_canonical(
    double val,
    int mu0, int nu0, int lam0, int sig0,
    int n,
    int mode,
    double exx,
    const double* __restrict__ p_a,
    const double* __restrict__ p_b,
    double* __restrict__ out_a,
    double* __restrict__ out_b
) {
    if (val == 0.0) return;
    int mu = (mu0 <= nu0) ? mu0 : nu0;
    int nu = (mu0 <= nu0) ? nu0 : mu0;
    int lam = (lam0 <= sig0) ? lam0 : sig0;
    int sig = (lam0 <= sig0) ? sig0 : lam0;
    double s1 = (mu == nu) ? 2.0 : 1.0;
    double s2 = (lam == sig) ? 2.0 : 1.0;
    double s3 = (mu == lam && nu == sig) ? 2.0 : 1.0;
    double v = val / (s1 * s2 * s3);

    if (mode == 0) {
        double p_ls = 2.0 * v * p_a[lam * n + sig];
        double p_mn = 2.0 * v * p_a[mu * n + nu];
        atomicAdd(&out_a[mu * n + nu], p_ls);
        atomicAdd(&out_a[lam * n + sig], p_mn);
        if (fabs(exx) > 1e-15) {
            double vc = 0.5 * exx * v;
            atomicAdd(&out_a[mu * n + lam], -vc * p_a[nu * n + sig]);
            atomicAdd(&out_a[nu * n + lam], -vc * p_a[mu * n + sig]);
            atomicAdd(&out_a[mu * n + sig], -vc * p_a[nu * n + lam]);
            atomicAdd(&out_a[nu * n + sig], -vc * p_a[mu * n + lam]);
        }
    } else if (mode == 1) {
        atomicAdd(&out_a[mu * n + lam], v * p_a[nu * n + sig]);
        atomicAdd(&out_a[nu * n + lam], v * p_a[mu * n + sig]);
        atomicAdd(&out_a[mu * n + sig], v * p_a[nu * n + lam]);
        atomicAdd(&out_a[nu * n + sig], v * p_a[mu * n + lam]);
    } else if (mode == 2) {
        atomicAdd(&out_a[mu * n + lam], v * p_a[nu * n + sig]);
        atomicAdd(&out_a[nu * n + lam], v * p_a[mu * n + sig]);
        atomicAdd(&out_a[mu * n + sig], v * p_a[nu * n + lam]);
        atomicAdd(&out_a[nu * n + sig], v * p_a[mu * n + lam]);

        atomicAdd(&out_b[mu * n + lam], v * p_b[nu * n + sig]);
        atomicAdd(&out_b[nu * n + lam], v * p_b[mu * n + sig]);
        atomicAdd(&out_b[mu * n + sig], v * p_b[nu * n + lam]);
        atomicAdd(&out_b[nu * n + sig], v * p_b[mu * n + lam]);
    } else { // mode == 3 (UKS_JK)
        double pt_ls = p_a[lam * n + sig] + p_b[lam * n + sig];
        double pt_mn = p_a[mu * n + nu] + p_b[mu * n + nu];
        double j_ls = 2.0 * v * pt_ls;
        double j_mn = 2.0 * v * pt_mn;
        atomicAdd(&out_a[mu * n + nu], j_ls);
        atomicAdd(&out_a[lam * n + sig], j_mn);
        atomicAdd(&out_b[mu * n + nu], j_ls);
        atomicAdd(&out_b[lam * n + sig], j_mn);
        if (fabs(exx) > 1e-15) {
            double vc = exx * v;
            atomicAdd(&out_a[mu * n + lam], -vc * p_a[nu * n + sig]);
            atomicAdd(&out_a[nu * n + lam], -vc * p_a[mu * n + sig]);
            atomicAdd(&out_a[mu * n + sig], -vc * p_a[nu * n + lam]);
            atomicAdd(&out_a[nu * n + sig], -vc * p_a[mu * n + lam]);

            atomicAdd(&out_b[mu * n + lam], -vc * p_b[nu * n + sig]);
            atomicAdd(&out_b[nu * n + lam], -vc * p_b[mu * n + sig]);
            atomicAdd(&out_b[mu * n + sig], -vc * p_b[nu * n + lam]);
            atomicAdd(&out_b[nu * n + sig], -vc * p_b[mu * n + lam]);
        }
    }
}

// Warp-parallel cached quartet contraction (1 warp = 32 threads per quartet)
extern "C" __global__ void direct_contract_cached_kernel(
    const DirectShellGpu* __restrict__ shells,
    const DirectShellPairGpu* __restrict__ pairs,
    const uint64_t* __restrict__ pair_prefix,
    const double* __restrict__ eri_cache,
    const WorkItem* __restrict__ wl_hit,
    int n_hit,
    int n,
    int mode,
    double exx,
    const double* __restrict__ p_a,
    const double* __restrict__ p_b,
    double* __restrict__ out_a,
    double* __restrict__ out_b
) {
    int warp_id = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int lane = (int)(threadIdx.x & 31);
    if (warp_id >= n_hit) return;

    const WorkItem item = wl_hit[warp_id];
    const DirectShellPairGpu& bra = pairs[item.pi];
    const DirectShellPairGpu& ket = pairs[item.qi];
    const int i = bra.shell_i, j = bra.shell_j;
    const int k = ket.shell_i, l = ket.shell_j;
    const DirectShellGpu& sh_a = shells[i];
    const DirectShellGpu& sh_b = shells[j];
    const DirectShellGpu& sh_c = shells[k];
    const DirectShellGpu& sh_d = shells[l];
    const int na = sh_a.n_funcs, nb = sh_b.n_funcs;
    const int nc = sh_c.n_funcs, nd = sh_d.n_funcs;
    const int bra_w = na * nb;
    const int ket_w = nc * nd;
    const double* blk = eri_cache + bra.cache_data_offset + pair_prefix[item.qi] * (uint64_t)bra_w;
    const int distinct = (i != j && k != l && (i != k || j != l)) ? 1 : 0;
    const int has_exch = (fabs(exx) > 1e-15) ? 1 : 0;
    const double half_c = 0.5 * exx;

    if (distinct) {
        for (int ab = lane; ab < bra_w; ab += 32) {
            int ia = ab / nb;
            int ib = ab - ia * nb;
            int mu = sh_a.ao_offset + ia;
            int nu = sh_b.ao_offset + ib;
            int mu_n = mu * n, nu_n = nu * n;
            const double* row = blk + ab * ket_w;
            if (mode == 0) {
                double p_mn2 = 2.0 * p_a[mu_n + nu];
                double acc_mn = 0.0;
                for (int ic = 0; ic < nc; ++ic) {
                    int lam = sh_c.ao_offset + ic;
                    int lam_n = lam * n;
                    if (!has_exch) {
                        for (int id = 0; id < nd; ++id) {
                            double v = row[ic * nd + id];
                            if (v != 0.0) {
                                int sig = sh_d.ao_offset + id;
                                acc_mn += v * p_a[lam_n + sig];
                                atomicAdd(&out_a[lam_n + sig], v * p_mn2);
                            }
                        }
                    } else {
                        double c_nl = half_c * p_a[nu_n + lam];
                        double c_ml = half_c * p_a[mu_n + lam];
                        double acc_ml = 0.0, acc_nl = 0.0;
                        for (int id = 0; id < nd; ++id) {
                            double v = row[ic * nd + id];
                            if (v != 0.0) {
                                int sig = sh_d.ao_offset + id;
                                acc_mn += v * p_a[lam_n + sig];
                                atomicAdd(&out_a[lam_n + sig], v * p_mn2);
                                acc_ml += v * p_a[nu_n + sig];
                                acc_nl += v * p_a[mu_n + sig];
                                atomicAdd(&out_a[mu_n + sig], -v * c_nl);
                                atomicAdd(&out_a[nu_n + sig], -v * c_ml);
                            }
                        }
                        if (acc_ml != 0.0) atomicAdd(&out_a[mu_n + lam], -half_c * acc_ml);
                        if (acc_nl != 0.0) atomicAdd(&out_a[nu_n + lam], -half_c * acc_nl);
                    }
                }
                if (acc_mn != 0.0) atomicAdd(&out_a[mu_n + nu], 2.0 * acc_mn);
            } else if (mode == 1) {
                for (int ic = 0; ic < nc; ++ic) {
                    int lam = sh_c.ao_offset + ic;
                    double p_nl = p_a[nu_n + lam];
                    double p_ml = p_a[mu_n + lam];
                    double acc_ml = 0.0, acc_nl = 0.0;
                    for (int id = 0; id < nd; ++id) {
                        double v = row[ic * nd + id];
                        if (v != 0.0) {
                            int sig = sh_d.ao_offset + id;
                            acc_ml += v * p_a[nu_n + sig];
                            acc_nl += v * p_a[mu_n + sig];
                            atomicAdd(&out_a[mu_n + sig], v * p_nl);
                            atomicAdd(&out_a[nu_n + sig], v * p_ml);
                        }
                    }
                    if (acc_ml != 0.0) atomicAdd(&out_a[mu_n + lam], acc_ml);
                    if (acc_nl != 0.0) atomicAdd(&out_a[nu_n + lam], acc_nl);
                }
            } else if (mode == 2) {
                for (int ic = 0; ic < nc; ++ic) {
                    int lam = sh_c.ao_offset + ic;
                    double pa_nl = p_a[nu_n + lam], pa_ml = p_a[mu_n + lam];
                    double pb_nl = p_b[nu_n + lam], pb_ml = p_b[mu_n + lam];
                    double acc_a_ml = 0.0, acc_a_nl = 0.0;
                    double acc_b_ml = 0.0, acc_b_nl = 0.0;
                    for (int id = 0; id < nd; ++id) {
                        double v = row[ic * nd + id];
                        if (v != 0.0) {
                            int sig = sh_d.ao_offset + id;
                            acc_a_ml += v * p_a[nu_n + sig];
                            acc_a_nl += v * p_a[mu_n + sig];
                            atomicAdd(&out_a[mu_n + sig], v * pa_nl);
                            atomicAdd(&out_a[nu_n + sig], v * pa_ml);

                            acc_b_ml += v * p_b[nu_n + sig];
                            acc_b_nl += v * p_b[mu_n + sig];
                            atomicAdd(&out_b[mu_n + sig], v * pb_nl);
                            atomicAdd(&out_b[nu_n + sig], v * pb_ml);
                        }
                    }
                    if (acc_a_ml != 0.0) atomicAdd(&out_a[mu_n + lam], acc_a_ml);
                    if (acc_a_nl != 0.0) atomicAdd(&out_a[nu_n + lam], acc_a_nl);
                    if (acc_b_ml != 0.0) atomicAdd(&out_b[mu_n + lam], acc_b_ml);
                    if (acc_b_nl != 0.0) atomicAdd(&out_b[nu_n + lam], acc_b_nl);
                }
            } else { // mode == 3 (UKS_JK)
                double pt_mn2 = 2.0 * (p_a[mu_n + nu] + p_b[mu_n + nu]);
                double acc_mn = 0.0;
                for (int ic = 0; ic < nc; ++ic) {
                    int lam = sh_c.ao_offset + ic;
                    int lam_n = lam * n;
                    double ca_nl = exx * p_a[nu_n + lam], ca_ml = exx * p_a[mu_n + lam];
                    double cb_nl = exx * p_b[nu_n + lam], cb_ml = exx * p_b[mu_n + lam];
                    double acc_a_ml = 0.0, acc_a_nl = 0.0;
                    double acc_b_ml = 0.0, acc_b_nl = 0.0;
                    for (int id = 0; id < nd; ++id) {
                        double v = row[ic * nd + id];
                        if (v != 0.0) {
                            int sig = sh_d.ao_offset + id;
                            acc_mn += v * (p_a[lam_n + sig] + p_b[lam_n + sig]);
                            double j_ls = v * pt_mn2;
                            atomicAdd(&out_a[lam_n + sig], j_ls);
                            atomicAdd(&out_b[lam_n + sig], j_ls);
                            if (has_exch) {
                                acc_a_ml += v * p_a[nu_n + sig];
                                acc_a_nl += v * p_a[mu_n + sig];
                                atomicAdd(&out_a[mu_n + sig], -v * ca_nl);
                                atomicAdd(&out_a[nu_n + sig], -v * ca_ml);

                                acc_b_ml += v * p_b[nu_n + sig];
                                acc_b_nl += v * p_b[mu_n + sig];
                                atomicAdd(&out_b[mu_n + sig], -v * cb_nl);
                                atomicAdd(&out_b[nu_n + sig], -v * cb_ml);
                            }
                        }
                    }
                    if (has_exch) {
                        if (acc_a_ml != 0.0) atomicAdd(&out_a[mu_n + lam], -exx * acc_a_ml);
                        if (acc_a_nl != 0.0) atomicAdd(&out_a[nu_n + lam], -exx * acc_a_nl);
                        if (acc_b_ml != 0.0) atomicAdd(&out_b[mu_n + lam], -exx * acc_b_ml);
                        if (acc_b_nl != 0.0) atomicAdd(&out_b[nu_n + lam], -exx * acc_b_nl);
                    }
                }
                if (acc_mn != 0.0) {
                    double j_mn = 2.0 * acc_mn;
                    atomicAdd(&out_a[mu_n + nu], j_mn);
                    atomicAdd(&out_b[mu_n + nu], j_mn);
                }
            }
        }
    } else {
        for (int ab = lane; ab < bra_w; ab += 32) {
            int ia = ab / nb;
            int ib = ab - ia * nb;
            if (i == j && ib > ia) continue;
            int mu0 = sh_a.ao_offset + ia;
            int nu0 = sh_b.ao_offset + ib;
            const double* row = blk + ab * ket_w;
            for (int ic = 0; ic < nc; ++ic) {
                int id_end = (k == l) ? (ic + 1) : nd;
                int lam0 = sh_c.ao_offset + ic;
                for (int id = 0; id < id_end; ++id) {
                    if (i == k && j == l && (ia < ic || (ia == ic && ib < id))) continue;
                    int sig0 = sh_d.ao_offset + id;
                    double val = row[ic * nd + id];
                    contract_quartet_element_canonical(val, mu0, nu0, lam0, sig0, n, mode, exx, p_a, p_b, out_a, out_b);
                }
            }
        }
    }
}

// Kernel: SSSS (la=lb=lc=ld=0), 1 thread per quartet
template <typename T>
__device__ __forceinline__ void eval_ssss_impl(
    const DirectShellGpu* __restrict__ shells,
    const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims,
    const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache,
    uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl,
    int count,
    int n,
    int mode,
    double exx,
    double omega,
    int has_omega,
    const double* __restrict__ d_boys_f64,
    const float* __restrict__ d_boys_f32,
    const double* __restrict__ p_a,
    const double* __restrict__ p_b,
    double* __restrict__ out_a,
    double* __restrict__ out_b
) {
    int qid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (qid >= count) return;
    const WorkItem item = wl[qid];
    const DirectShellPairGpu& bra = pairs[item.pi];
    const DirectShellPairGpu& ket = pairs[item.qi];
    const int i = bra.shell_i, j = bra.shell_j;
    const int k = ket.shell_i, l = ket.shell_j;
    const DirectShellGpu& sh_a = shells[i];
    const DirectShellGpu& sh_b = shells[j];
    const DirectShellGpu& sh_c = shells[k];
    const DirectShellGpu& sh_d = shells[l];

    const T two_pi25 = (T)34.986836655249725693;
    const T s_norm = (T)(sh_a.comp_scales[0] * sh_b.comp_scales[0] * sh_c.comp_scales[0] * sh_d.comp_scales[0]);
    T sum = (T)0.0;

    for (int pab_i = 0; pab_i < bra.n_prim_pairs; ++pab_i) {
        const DirectPrimPairGpu& pab = prims[bra.prim_pair_start + pab_i];
        const T p = (T)pab.gamma;
        for (int pcd_i = 0; pcd_i < ket.n_prim_pairs; ++pcd_i) {
            const DirectPrimPairGpu& pcd = prims[ket.prim_pair_start + pcd_i];
            const T q = (T)pcd.gamma;
            const T zeta = p + q;
            const T rho = p * q / zeta;
            const T dx = (T)pab.p[0] - (T)pcd.p[0];
            const T dy = (T)pab.p[1] - (T)pcd.p[1];
            const T dz = (T)pab.p[2] - (T)pcd.p[2];
            const T pq2 = dx * dx + dy * dy + dz * dz;
            T b0[1];
            if constexpr (sizeof(T) == 8) {
                boys_batch_table_f64(0, rho, pq2, omega, has_omega, d_boys_f64, b0);
            } else {
                boys_batch_table_f32(0, rho, pq2, (float)omega, has_omega, d_boys_f32, b0);
            }
            const T pref = two_pi25 / (p * q * sqrt(zeta)) * (T)pab.kab_w * (T)pcd.kab_w;
            sum += pref * b0[0];
        }
    }
    const double val = (double)(s_norm * sum);
    if (sizeof(T) == 8 && has_omega == 0 && (int)item.qi < bra.cached_kets && eri_cache != nullptr) {
        eri_cache[bra.cache_data_offset + pair_prefix[item.qi]] = val;
        cache_valid[(size_t)bra.cache_valid_offset + (size_t)item.qi] = 1;
    }

    const int mu0 = sh_a.ao_offset, nu0 = sh_b.ao_offset;
    const int lam0 = sh_c.ao_offset, sig0 = sh_d.ao_offset;
    if (i != j && k != l && (i != k || j != l)) {
        // Distinct half-write
        if (mode == 0) {
            atomicAdd(&out_a[mu0 * n + nu0], 2.0 * val * p_a[lam0 * n + sig0]);
            atomicAdd(&out_a[lam0 * n + sig0], 2.0 * val * p_a[mu0 * n + nu0]);
            if (fabs(exx) > 1e-15) {
                double vc = 0.5 * exx * val;
                atomicAdd(&out_a[mu0 * n + lam0], -vc * p_a[nu0 * n + sig0]);
                atomicAdd(&out_a[nu0 * n + lam0], -vc * p_a[mu0 * n + sig0]);
                atomicAdd(&out_a[mu0 * n + sig0], -vc * p_a[nu0 * n + lam0]);
                atomicAdd(&out_a[nu0 * n + sig0], -vc * p_a[mu0 * n + lam0]);
            }
        } else if (mode == 1) {
            atomicAdd(&out_a[mu0 * n + lam0], val * p_a[nu0 * n + sig0]);
            atomicAdd(&out_a[nu0 * n + lam0], val * p_a[mu0 * n + sig0]);
            atomicAdd(&out_a[mu0 * n + sig0], val * p_a[nu0 * n + lam0]);
            atomicAdd(&out_a[nu0 * n + sig0], val * p_a[mu0 * n + lam0]);
        } else if (mode == 2) {
            atomicAdd(&out_a[mu0 * n + lam0], val * p_a[nu0 * n + sig0]);
            atomicAdd(&out_a[nu0 * n + lam0], val * p_a[mu0 * n + sig0]);
            atomicAdd(&out_a[mu0 * n + sig0], val * p_a[nu0 * n + lam0]);
            atomicAdd(&out_a[nu0 * n + sig0], val * p_a[mu0 * n + lam0]);
            atomicAdd(&out_b[mu0 * n + lam0], val * p_b[nu0 * n + sig0]);
            atomicAdd(&out_b[nu0 * n + lam0], val * p_b[mu0 * n + sig0]);
            atomicAdd(&out_b[mu0 * n + sig0], val * p_b[nu0 * n + lam0]);
            atomicAdd(&out_b[nu0 * n + sig0], val * p_b[mu0 * n + lam0]);
        } else {
            double j_ls = 2.0 * val * (p_a[mu0 * n + nu0] + p_b[mu0 * n + nu0]);
            double j_mn = 2.0 * val * (p_a[lam0 * n + sig0] + p_b[lam0 * n + sig0]);
            atomicAdd(&out_a[mu0 * n + nu0], j_mn);
            atomicAdd(&out_a[lam0 * n + sig0], j_ls);
            atomicAdd(&out_b[mu0 * n + nu0], j_mn);
            atomicAdd(&out_b[lam0 * n + sig0], j_ls);
            if (fabs(exx) > 1e-15) {
                double vc = exx * val;
                atomicAdd(&out_a[mu0 * n + lam0], -vc * p_a[nu0 * n + sig0]);
                atomicAdd(&out_a[nu0 * n + lam0], -vc * p_a[mu0 * n + sig0]);
                atomicAdd(&out_a[mu0 * n + sig0], -vc * p_a[nu0 * n + lam0]);
                atomicAdd(&out_a[nu0 * n + sig0], -vc * p_a[mu0 * n + lam0]);
                atomicAdd(&out_b[mu0 * n + lam0], -vc * p_b[nu0 * n + sig0]);
                atomicAdd(&out_b[nu0 * n + lam0], -vc * p_b[mu0 * n + sig0]);
                atomicAdd(&out_b[mu0 * n + sig0], -vc * p_b[nu0 * n + lam0]);
                atomicAdd(&out_b[nu0 * n + sig0], -vc * p_b[mu0 * n + lam0]);
            }
        }
    } else {
        contract_quartet_element_canonical(val, mu0, nu0, lam0, sig0, n, mode, exx, p_a, p_b, out_a, out_b);
    }
}

extern "C" __global__ void direct_eval_ssss_f64_kernel(
    const DirectShellGpu* __restrict__ shells, const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims, const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache, uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl, int count, int n, int mode, double exx, double omega, int has_omega,
    const double* __restrict__ d_boys_f64, const float* __restrict__ d_boys_f32,
    const double* __restrict__ p_a, const double* __restrict__ p_b,
    double* __restrict__ out_a, double* __restrict__ out_b
) {
    eval_ssss_impl<double>(shells, pairs, prims, pair_prefix, eri_cache, cache_valid, wl, count, n, mode, exx, omega, has_omega, d_boys_f64, d_boys_f32, p_a, p_b, out_a, out_b);
}

extern "C" __global__ void direct_eval_ssss_f32_kernel(
    const DirectShellGpu* __restrict__ shells, const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims, const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache, uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl, int count, int n, int mode, double exx, double omega, int has_omega,
    const double* __restrict__ d_boys_f64, const float* __restrict__ d_boys_f32,
    const double* __restrict__ p_a, const double* __restrict__ p_b,
    double* __restrict__ out_a, double* __restrict__ out_b
) {
    eval_ssss_impl<float>(shells, pairs, prims, pair_prefix, eri_cache, cache_valid, wl, count, n, mode, exx, omega, has_omega, d_boys_f64, d_boys_f32, p_a, p_b, out_a, out_b);
}

// Helper for HRR on L <= 2 from a 35x35 vrr_cont table (row stride 35)
template <typename T>
__device__ __forceinline__ T hrr_ket_L2(
    const T* __restrict__ row,
    int c_idx,
    int id,
    int ld,
    const T* __restrict__ cd_vec
) {
    if (ld == 0) {
        return row[c_idx];
    } else if (ld == 1) {
        int k = id;
        int c_k = ADD_AXIS_3C[c_idx][k];
        return row[c_k] + cd_vec[k] * row[c_idx];
    } else { // ld == 2
        const int D_K[6] = {0, 0, 0, 1, 1, 2};
        const int D_L[6] = {0, 1, 2, 1, 2, 2};
        int k = D_K[id];
        int l = D_L[id];
        int c_k = ADD_AXIS_3C[c_idx][k];
        int c_kl = ADD_AXIS_3C[c_k][l];
        int c_l = ADD_AXIS_3C[c_idx][l];
        T t1 = row[c_kl] + cd_vec[l] * row[c_k];
        T t2 = row[c_l] + cd_vec[l] * row[c_idx];
        return t1 + cd_vec[k] * t2;
    }
}

template <typename T>
__device__ __forceinline__ T hrr_bra_ket_L2(
    const T* __restrict__ vrr_cont,
    int row_stride,
    int a_idx,
    int ib,
    int lb,
    int c_idx,
    int id,
    int ld,
    const T* __restrict__ ab_vec,
    const T* __restrict__ cd_vec
) {
    if (lb == 0) {
        return hrr_ket_L2(vrr_cont + a_idx * row_stride, c_idx, id, ld, cd_vec);
    } else if (lb == 1) {
        int k = ib;
        int a_k = ADD_AXIS_3C[a_idx][k];
        T v1 = hrr_ket_L2(vrr_cont + a_k * row_stride, c_idx, id, ld, cd_vec);
        T v2 = hrr_ket_L2(vrr_cont + a_idx * row_stride, c_idx, id, ld, cd_vec);
        return v1 + ab_vec[k] * v2;
    } else { // lb == 2
        const int D_K[6] = {0, 0, 0, 1, 1, 2};
        const int D_L[6] = {0, 1, 2, 1, 2, 2};
        int k = D_K[ib];
        int l = D_L[ib];
        int a_k = ADD_AXIS_3C[a_idx][k];
        int a_kl = ADD_AXIS_3C[a_k][l];
        int a_l = ADD_AXIS_3C[a_idx][l];
        T t1 = hrr_ket_L2(vrr_cont + a_kl * row_stride, c_idx, id, ld, cd_vec)
             + ab_vec[l] * hrr_ket_L2(vrr_cont + a_k * row_stride, c_idx, id, ld, cd_vec);
        T t2 = hrr_ket_L2(vrr_cont + a_l * row_stride, c_idx, id, ld, cd_vec)
             + ab_vec[l] * hrr_ket_L2(vrr_cont + a_idx * row_stride, c_idx, id, ld, cd_vec);
        return t1 + ab_vec[k] * t2;
    }
}

// Kernel: SP_LOW (la,lb,lc,ld <= 1, and max_ab <= 1 || max_cd <= 1), 1 thread per quartet
template <typename T>
__device__ __forceinline__ void eval_sp_low_impl(
    const DirectShellGpu* __restrict__ shells,
    const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims,
    const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache,
    uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl,
    int count,
    int n,
    int mode,
    double exx,
    double omega,
    int has_omega,
    const double* __restrict__ d_boys_f64,
    const float* __restrict__ d_boys_f32,
    const double* __restrict__ p_a,
    const double* __restrict__ p_b,
    double* __restrict__ out_a,
    double* __restrict__ out_b
) {
    int qid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (qid >= count) return;
    const WorkItem item = wl[qid];
    const DirectShellPairGpu& bra = pairs[item.pi];
    const DirectShellPairGpu& ket = pairs[item.qi];
    const int i = bra.shell_i, j = bra.shell_j;
    const int k = ket.shell_i, l = ket.shell_j;
    const DirectShellGpu& sh_a = shells[i];
    const DirectShellGpu& sh_b = shells[j];
    const DirectShellGpu& sh_c = shells[k];
    const DirectShellGpu& sh_d = shells[l];
    const int la = sh_a.l, lb = sh_b.l, lc = sh_c.l, ld = sh_d.l;
    const int na = sh_a.n_funcs, nb = sh_b.n_funcs, nc = sh_c.n_funcs, nd = sh_d.n_funcs;
    const int max_ab = la + lb;
    const int max_cd = lc + ld;
    const int max_m = max_ab + max_cd; // <= 3
    const int na_comp = (max_ab == 0) ? 1 : ((max_ab == 1) ? 4 : 10);
    const int nc_comp = (max_cd == 0) ? 1 : ((max_cd == 1) ? 4 : 10);

    // Compact [10][10] zero-init (at least one of na_comp, nc_comp <= 4, max 40 active)
    T comp_cont[100];
    for (int a = 0; a < na_comp; ++a) {
        for (int c = 0; c < nc_comp; ++c) {
            comp_cont[a * 10 + c] = (T)0.0;
        }
    }

    const int PAIRS2_K[6] = {0, 0, 0, 1, 1, 2};
    const int PAIRS2_L[6] = {0, 1, 2, 1, 2, 2};
    const T two_pi25 = (T)34.986836655249725693;

    for (int pab_i = 0; pab_i < bra.n_prim_pairs; ++pab_i) {
        const DirectPrimPairGpu& pab = prims[bra.prim_pair_start + pab_i];
        const T p = (T)pab.gamma;
        const T inv_2p = (T)0.5 / p;
        for (int pcd_i = 0; pcd_i < ket.n_prim_pairs; ++pcd_i) {
            const DirectPrimPairGpu& pcd = prims[ket.prim_pair_start + pcd_i];
            const T q = (T)pcd.gamma;
            const T inv_2q = (T)0.5 / q;
            const T zeta = p + q;
            const T inv_zeta = (T)1.0 / zeta;
            const T inv_2zeta = (T)0.5 * inv_zeta;
            const T rho = p * q * inv_zeta;
            const T w0 = (p * (T)pab.p[0] + q * (T)pcd.p[0]) * inv_zeta;
            const T w1 = (p * (T)pab.p[1] + q * (T)pcd.p[1]) * inv_zeta;
            const T w2 = (p * (T)pab.p[2] + q * (T)pcd.p[2]) * inv_zeta;
            const T wp[3] = {w0 - (T)pab.p[0], w1 - (T)pab.p[1], w2 - (T)pab.p[2]};
            const T wq[3] = {w0 - (T)pcd.p[0], w1 - (T)pcd.p[1], w2 - (T)pcd.p[2]};
            const T dx = (T)pab.p[0] - (T)pcd.p[0];
            const T dy = (T)pab.p[1] - (T)pcd.p[1];
            const T dz = (T)pab.p[2] - (T)pcd.p[2];
            const T pq2 = dx * dx + dy * dy + dz * dz;

            T boys[4];
            if constexpr (sizeof(T) == 8) {
                boys_batch_table_f64(max_m, rho, pq2, omega, has_omega, d_boys_f64, boys);
            } else {
                boys_batch_table_f32(max_m, rho, pq2, (float)omega, has_omega, d_boys_f32, boys);
            }
            const T scale = two_pi25 / (p * q * sqrt(zeta)) * (T)pab.kab_w * (T)pcd.kab_w;
            const T rho_over_p = rho / p;
            const T rho_over_q = rho / q;

            T g00[4];
            for (int m = 0; m <= max_m; ++m) g00[m] = scale * boys[m];

            T g10[3][3];
            if (max_ab >= 1) {
                for (int u = 0; u < 3; ++u) {
                    for (int m = 0; m <= max_m - 1; ++m) {
                        g10[u][m] = (T)pab.pa[u] * g00[m] + wp[u] * g00[m + 1];
                    }
                }
            }
            T g20[6][2];
            if (max_ab >= 2) {
                T diag_a[2];
                for (int m = 0; m <= max_m - 2; ++m) {
                    diag_a[m] = inv_2p * (g00[m] - rho_over_p * g00[m + 1]);
                }
                for (int idx = 0; idx < 6; ++idx) {
                    int u = PAIRS2_K[idx], v = PAIRS2_L[idx];
                    for (int m = 0; m <= max_m - 2; ++m) {
                        T val = (T)pab.pa[u] * g10[v][m] + wp[u] * g10[v][m + 1];
                        if (u == v) val += diag_a[m];
                        g20[idx][m] = val;
                    }
                }
            }

            if (lc == 0) {
                comp_cont[0] += g00[0];
                if (max_ab >= 1) {
                    comp_cont[10] += g10[0][0];
                    comp_cont[20] += g10[1][0];
                    comp_cont[30] += g10[2][0];
                }
                if (max_ab >= 2) {
                    for (int idx = 0; idx < 6; ++idx) comp_cont[(4 + idx) * 10] += g20[idx][0];
                }
            }

            if (max_cd >= 1) {
                int m_lim_c1 = max_cd - 1;
                T g01[3][2];
                for (int u = 0; u < 3; ++u) {
                    for (int m = 0; m <= m_lim_c1; ++m) {
                        g01[u][m] = (T)pcd.pa[u] * g00[m] + wq[u] * g00[m + 1];
                    }
                }
                T g11[3][3][2];
                if (max_ab >= 1) {
                    for (int u = 0; u < 3; ++u) {
                        for (int v = 0; v < 3; ++v) {
                            for (int m = 0; m <= m_lim_c1; ++m) {
                                T val = (T)pcd.pa[v] * g10[u][m] + wq[v] * g10[u][m + 1];
                                if (u == v) val += inv_2zeta * g00[m + 1];
                                g11[u][v][m] = val;
                            }
                        }
                    }
                }
                T g21[6][3][2];
                if (max_ab >= 2) {
                    for (int idx = 0; idx < 6; ++idx) {
                        int u = PAIRS2_K[idx], v = PAIRS2_L[idx];
                        for (int w = 0; w < 3; ++w) {
                            for (int m = 0; m <= m_lim_c1; ++m) {
                                T val = (T)pcd.pa[w] * g20[idx][m] + wq[w] * g20[idx][m + 1];
                                if (u == w) val += inv_2zeta * g10[v][m + 1];
                                if (v == w) val += inv_2zeta * g10[u][m + 1];
                                g21[idx][w][m] = val;
                            }
                        }
                    }
                }
                for (int w = 0; w < 3; ++w) comp_cont[1 + w] += g01[w][0];
                if (max_ab >= 1) {
                    for (int u = 0; u < 3; ++u)
                        for (int w = 0; w < 3; ++w)
                            comp_cont[(1 + u) * 10 + (1 + w)] += g11[u][w][0];
                }
                if (max_ab >= 2) {
                    for (int idx = 0; idx < 6; ++idx)
                        for (int w = 0; w < 3; ++w)
                            comp_cont[(4 + idx) * 10 + (1 + w)] += g21[idx][w][0];
                }
                if (max_cd >= 2) {
                    T diag_c0 = inv_2q * (g00[0] - rho_over_q * g00[1]);
                    for (int cd_idx = 0; cd_idx < 6; ++cd_idx) {
                        int w = PAIRS2_K[cd_idx], z = PAIRS2_L[cd_idx];
                        T v0 = (T)pcd.pa[w] * g01[z][0] + wq[w] * g01[z][1];
                        if (w == z) v0 += diag_c0;
                        comp_cont[4 + cd_idx] += v0;
                    }
                    if (max_ab >= 1) {
                        for (int u = 0; u < 3; ++u) {
                            T diag_c1 = inv_2q * (g10[u][0] - rho_over_q * g10[u][1]);
                            for (int cd_idx = 0; cd_idx < 6; ++cd_idx) {
                                int w = PAIRS2_K[cd_idx], z = PAIRS2_L[cd_idx];
                                T v = (T)pcd.pa[w] * g11[u][z][0] + wq[w] * g11[u][z][1];
                                if (w == z) v += diag_c1;
                                if (u == w) v += inv_2zeta * g01[z][1];
                                comp_cont[(1 + u) * 10 + 4 + cd_idx] += v;
                            }
                        }
                    }
                }
            }
        }
    }

    const T ab_vec[3] = {
        (T)(sh_a.center[0] - sh_b.center[0]),
        (T)(sh_a.center[1] - sh_b.center[1]),
        (T)(sh_a.center[2] - sh_b.center[2])
    };
    const T cd_vec[3] = {
        (T)(sh_c.center[0] - sh_d.center[0]),
        (T)(sh_c.center[1] - sh_d.center[1]),
        (T)(sh_c.center[2] - sh_d.center[2])
    };
    const int a_off = (la == 0) ? 0 : 1;
    const int c_off = (lc == 0) ? 0 : 1;
    const int distinct = (i != j && k != l && (i != k || j != l)) ? 1 : 0;
    const int write_cache = (sizeof(T) == 8 && has_omega == 0 && (int)item.qi < bra.cached_kets && eri_cache != nullptr) ? 1 : 0;
    const uint64_t cache_base = write_cache ? (bra.cache_data_offset + pair_prefix[item.qi] * (uint64_t)(na * nb)) : 0;
    const int ket_w = nc * nd;

    for (int ia = 0; ia < na; ++ia) {
        int a_idx = a_off + ia;
        double sa = sh_a.comp_scales[ia];
        for (int ib = 0; ib < nb; ++ib) {
            double sab = sa * sh_b.comp_scales[ib];
            int mu0 = sh_a.ao_offset + ia;
            int nu0 = sh_b.ao_offset + ib;
            for (int ic = 0; ic < nc; ++ic) {
                int c_idx = c_off + ic;
                double sabc = sab * sh_c.comp_scales[ic];
                int lam0 = sh_c.ao_offset + ic;
                for (int id = 0; id < nd; ++id) {
                    int sig0 = sh_d.ao_offset + id;
                    T hval = hrr_bra_ket_L2(comp_cont, 10, a_idx, ib, lb, c_idx, id, ld, ab_vec, cd_vec);
                    double val = sabc * sh_d.comp_scales[id] * (double)hval;
                    if (write_cache) {
                        eri_cache[cache_base + (uint64_t)((ia * nb + ib) * ket_w + ic * nd + id)] = val;
                    }
                    if (!distinct) {
                        if (i == j && ib > ia) continue;
                        if (k == l && id > ic) continue;
                        if (i == k && j == l && (ia < ic || (ia == ic && ib < id))) continue;
                        contract_quartet_element_canonical(val, mu0, nu0, lam0, sig0, n, mode, exx, p_a, p_b, out_a, out_b);
                    } else if (val != 0.0) {
                        if (mode == 0) {
                            atomicAdd(&out_a[mu0 * n + nu0], 2.0 * val * p_a[lam0 * n + sig0]);
                            atomicAdd(&out_a[lam0 * n + sig0], 2.0 * val * p_a[mu0 * n + nu0]);
                            if (fabs(exx) > 1e-15) {
                                double vc = 0.5 * exx * val;
                                atomicAdd(&out_a[mu0 * n + lam0], -vc * p_a[nu0 * n + sig0]);
                                atomicAdd(&out_a[nu0 * n + lam0], -vc * p_a[mu0 * n + sig0]);
                                atomicAdd(&out_a[mu0 * n + sig0], -vc * p_a[nu0 * n + lam0]);
                                atomicAdd(&out_a[nu0 * n + sig0], -vc * p_a[mu0 * n + lam0]);
                            }
                        } else if (mode == 1) {
                            atomicAdd(&out_a[mu0 * n + lam0], val * p_a[nu0 * n + sig0]);
                            atomicAdd(&out_a[nu0 * n + lam0], val * p_a[mu0 * n + sig0]);
                            atomicAdd(&out_a[mu0 * n + sig0], val * p_a[nu0 * n + lam0]);
                            atomicAdd(&out_a[nu0 * n + sig0], val * p_a[mu0 * n + lam0]);
                        } else if (mode == 2) {
                            atomicAdd(&out_a[mu0 * n + lam0], val * p_a[nu0 * n + sig0]);
                            atomicAdd(&out_a[nu0 * n + lam0], val * p_a[mu0 * n + sig0]);
                            atomicAdd(&out_a[mu0 * n + sig0], val * p_a[nu0 * n + lam0]);
                            atomicAdd(&out_a[nu0 * n + sig0], val * p_a[mu0 * n + lam0]);
                            atomicAdd(&out_b[mu0 * n + lam0], val * p_b[nu0 * n + sig0]);
                            atomicAdd(&out_b[nu0 * n + lam0], val * p_b[mu0 * n + sig0]);
                            atomicAdd(&out_b[mu0 * n + sig0], val * p_b[nu0 * n + lam0]);
                            atomicAdd(&out_b[nu0 * n + sig0], val * p_b[mu0 * n + lam0]);
                        } else {
                            double pt_ls = p_a[lam0 * n + sig0] + p_b[lam0 * n + sig0];
                            double pt_mn = p_a[mu0 * n + nu0] + p_b[mu0 * n + nu0];
                            atomicAdd(&out_a[mu0 * n + nu0], 2.0 * val * pt_ls);
                            atomicAdd(&out_a[lam0 * n + sig0], 2.0 * val * pt_mn);
                            atomicAdd(&out_b[mu0 * n + nu0], 2.0 * val * pt_ls);
                            atomicAdd(&out_b[lam0 * n + sig0], 2.0 * val * pt_mn);
                            if (fabs(exx) > 1e-15) {
                                double vc = exx * val;
                                atomicAdd(&out_a[mu0 * n + lam0], -vc * p_a[nu0 * n + sig0]);
                                atomicAdd(&out_a[nu0 * n + lam0], -vc * p_a[mu0 * n + sig0]);
                                atomicAdd(&out_a[mu0 * n + sig0], -vc * p_a[nu0 * n + lam0]);
                                atomicAdd(&out_a[nu0 * n + sig0], -vc * p_a[mu0 * n + lam0]);
                                atomicAdd(&out_b[mu0 * n + lam0], -vc * p_b[nu0 * n + sig0]);
                                atomicAdd(&out_b[nu0 * n + lam0], -vc * p_b[mu0 * n + sig0]);
                                atomicAdd(&out_b[mu0 * n + sig0], -vc * p_b[nu0 * n + lam0]);
                                atomicAdd(&out_b[nu0 * n + sig0], -vc * p_b[mu0 * n + lam0]);
                            }
                        }
                    }
                }
            }
        }
    }
    if (write_cache) {
        cache_valid[(size_t)bra.cache_valid_offset + (size_t)item.qi] = 1;
    }
}

extern "C" __global__ void direct_eval_sp_f64_kernel(
    const DirectShellGpu* __restrict__ shells, const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims, const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache, uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl, int count, int n, int mode, double exx, double omega, int has_omega,
    const double* __restrict__ d_boys_f64, const float* __restrict__ d_boys_f32,
    const double* __restrict__ p_a, const double* __restrict__ p_b,
    double* __restrict__ out_a, double* __restrict__ out_b
) {
    eval_sp_low_impl<double>(shells, pairs, prims, pair_prefix, eri_cache, cache_valid, wl, count, n, mode, exx, omega, has_omega, d_boys_f64, d_boys_f32, p_a, p_b, out_a, out_b);
}

extern "C" __global__ void direct_eval_sp_f32_kernel(
    const DirectShellGpu* __restrict__ shells, const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims, const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache, uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl, int count, int n, int mode, double exx, double omega, int has_omega,
    const double* __restrict__ d_boys_f64, const float* __restrict__ d_boys_f32,
    const double* __restrict__ p_a, const double* __restrict__ p_b,
    double* __restrict__ out_a, double* __restrict__ out_b
) {
    eval_sp_low_impl<float>(shells, pairs, prims, pair_prefix, eri_cache, cache_valid, wl, count, n, mode, exx, omega, has_omega, d_boys_f64, d_boys_f32, p_a, p_b, out_a, out_b);
}

// D_LOW_WARP: max_ab <= 4 && max_cd <= 4 && lb < 3 && ld < 3 && (max_ab <= 2 || max_cd <= 2)
// Swaps bra/ket so max_ab <= 4, max_cd <= 2, max_m <= 6, n_c <= 10.
// Shared memory layout per warp (in T elements):
//   vrr_cont: 35 * 10 = 350
//   Va:       35 * 7  = 245
//   Vc1:   3 * 35 * 2 = 210
// Total per warp = 805 T elements (6,440 B in double; 3,220 B in float).
// With 4 warps/block = 25,760 B in double; 12,880 B in float.
#define DLOW_VRR_OFF 0
#define DLOW_VA_OFF 350
#define DLOW_VC1_OFF (350 + 245)
#define DLOW_STRIDE_T (350 + 245 + 210)

template <typename T>
__device__ __forceinline__ void eval_d_low_warp_impl(
    const DirectShellGpu* __restrict__ shells,
    const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims,
    const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache,
    uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl,
    int count,
    int n,
    int mode,
    double exx,
    double omega,
    int has_omega,
    const double* __restrict__ d_boys_f64,
    const float* __restrict__ d_boys_f32,
    const double* __restrict__ p_a,
    const double* __restrict__ p_b,
    double* __restrict__ out_a,
    double* __restrict__ out_b
) {
    extern __shared__ unsigned char dyn_smem[];
    const int warp_in_blk = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int warp_id = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    if (warp_id >= count) return;

    T* wmem = ((T*)dyn_smem) + warp_in_blk * DLOW_STRIDE_T;
    T* vrr_cont = wmem + DLOW_VRR_OFF; // [35 * 10]
    T* Va = wmem + DLOW_VA_OFF;         // [35 * 7]
    T* Vc1 = wmem + DLOW_VC1_OFF;       // [3 * 35 * 2]

    const WorkItem item = wl[warp_id];
    const DirectShellPairGpu& raw_bra = pairs[item.pi];
    const DirectShellPairGpu& raw_ket = pairs[item.qi];
    const int raw_max_ab = shells[raw_bra.shell_i].l + shells[raw_bra.shell_j].l;
    const int raw_max_cd = shells[raw_ket.shell_i].l + shells[raw_ket.shell_j].l;
    const int swap = (raw_max_cd > raw_max_ab) ? 1 : 0;

    const DirectShellPairGpu& bra = swap ? raw_ket : raw_bra;
    const DirectShellPairGpu& ket = swap ? raw_bra : raw_ket;
    const int i = bra.shell_i, j = bra.shell_j;
    const int k = ket.shell_i, l = ket.shell_j;
    const DirectShellGpu& sh_a = shells[i];
    const DirectShellGpu& sh_b = shells[j];
    const DirectShellGpu& sh_c = shells[k];
    const DirectShellGpu& sh_d = shells[l];
    const int la = sh_a.l, lb = sh_b.l, lc = sh_c.l, ld = sh_d.l;
    const int na = sh_a.n_funcs, nb = sh_b.n_funcs, nc = sh_c.n_funcs, nd = sh_d.n_funcs;
    const int max_ab = la + lb;
    const int max_cd = lc + ld;
    const int max_m = max_ab + max_cd;
    const int n_a = (max_ab + 1) * (max_ab + 2) * (max_ab + 3) / 6;
    const int n_c = (max_cd + 1) * (max_cd + 2) * (max_cd + 3) / 6;

    for (int idx = lane; idx < n_a * 10; idx += 32) {
        vrr_cont[idx] = (T)0.0;
    }
    __syncwarp();

    const int D_K[6] = {0, 0, 0, 1, 1, 2};
    const int D_L[6] = {0, 1, 2, 1, 2, 2};
    const T two_pi25 = (T)34.986836655249725693;

    for (int pab_i = 0; pab_i < bra.n_prim_pairs; ++pab_i) {
        const DirectPrimPairGpu& pab = prims[bra.prim_pair_start + pab_i];
        const T p = (T)pab.gamma;
        const T inv_2p = (T)0.5 / p;
        for (int pcd_i = 0; pcd_i < ket.n_prim_pairs; ++pcd_i) {
            const DirectPrimPairGpu& pcd = prims[ket.prim_pair_start + pcd_i];
            const T q = (T)pcd.gamma;
            const T inv_2q = (T)0.5 / q;
            const T zeta = p + q;
            const T inv_zeta = (T)1.0 / zeta;
            const T inv_2zeta = (T)0.5 * inv_zeta;
            const T rho = p * q * inv_zeta;
            const T w0 = (p * (T)pab.p[0] + q * (T)pcd.p[0]) * inv_zeta;
            const T w1 = (p * (T)pab.p[1] + q * (T)pcd.p[1]) * inv_zeta;
            const T w2 = (p * (T)pab.p[2] + q * (T)pcd.p[2]) * inv_zeta;
            const T wp[3] = {w0 - (T)pab.p[0], w1 - (T)pab.p[1], w2 - (T)pab.p[2]};
            const T wq[3] = {w0 - (T)pcd.p[0], w1 - (T)pcd.p[1], w2 - (T)pcd.p[2]};
            const T dx = (T)pab.p[0] - (T)pcd.p[0];
            const T dy = (T)pab.p[1] - (T)pcd.p[1];
            const T dz = (T)pab.p[2] - (T)pcd.p[2];
            const T pq2 = dx * dx + dy * dy + dz * dz;
            const T rho_over_p = rho / p;
            const T rho_over_q = rho / q;
            const T scale = two_pi25 / (p * q * sqrt(zeta)) * (T)pab.kab_w * (T)pcd.kab_w;

            if (lane == 0) {
                T boys[7];
                if constexpr (sizeof(T) == 8) {
                    boys_batch_table_f64(max_m, rho, pq2, omega, has_omega, d_boys_f64, boys);
                } else {
                    boys_batch_table_f32(max_m, rho, pq2, (float)omega, has_omega, d_boys_f32, boys);
                }
                for (int m = 0; m <= max_m; ++m) {
                    Va[m] = scale * boys[m];
                }
            }
            __syncwarp();

            if (max_ab >= 1) {
                if (lane >= 1 && lane <= 3) {
                    const Comp3C& c = COMPS_3C[lane];
                    int u = c.axis;
                    for (int m = 0; m <= max_m - 1; ++m) {
                        Va[lane * 7 + m] = (T)pab.pa[u] * Va[m] + wp[u] * Va[m + 1];
                    }
                }
                __syncwarp();
            }
            if (max_ab >= 2) {
                if (lane >= 4 && lane <= 9) {
                    const Comp3C& c = COMPS_3C[lane];
                    int u = c.axis, i1 = c.idx1, i2 = c.idx2, nk = c.n_k;
                    for (int m = 0; m <= max_m - 2; ++m) {
                        T val = (T)pab.pa[u] * Va[i1 * 7 + m] + wp[u] * Va[i1 * 7 + m + 1];
                        if (nk > 0) val += (T)nk * inv_2p * (Va[i2 * 7 + m] - rho_over_p * Va[i2 * 7 + m + 1]);
                        Va[lane * 7 + m] = val;
                    }
                }
                __syncwarp();
            }
            if (max_ab >= 3) {
                if (lane >= 10 && lane <= 19) {
                    const Comp3C& c = COMPS_3C[lane];
                    int u = c.axis, i1 = c.idx1, i2 = c.idx2, nk = c.n_k;
                    for (int m = 0; m <= max_m - 3; ++m) {
                        T val = (T)pab.pa[u] * Va[i1 * 7 + m] + wp[u] * Va[i1 * 7 + m + 1];
                        if (nk > 0) val += (T)nk * inv_2p * (Va[i2 * 7 + m] - rho_over_p * Va[i2 * 7 + m + 1]);
                        Va[lane * 7 + m] = val;
                    }
                }
                __syncwarp();
            }
            if (max_ab >= 4) {
                int a = (lane >= 20) ? lane : ((lane < 3) ? (32 + lane) : -1);
                if (a >= 20 && a < 35) {
                    const Comp3C& c = COMPS_3C[a];
                    int u = c.axis, i1 = c.idx1, i2 = c.idx2, nk = c.n_k;
                    for (int m = 0; m <= max_m - 4; ++m) {
                        T val = (T)pab.pa[u] * Va[i1 * 7 + m] + wp[u] * Va[i1 * 7 + m + 1];
                        if (nk > 0) val += (T)nk * inv_2p * (Va[i2 * 7 + m] - rho_over_p * Va[i2 * 7 + m + 1]);
                        Va[a * 7 + m] = val;
                    }
                }
                __syncwarp();
            }

            if (lc == 0) {
                for (int a = lane; a < n_a; a += 32) {
                    vrr_cont[a * 10 + 0] += Va[a * 7 + 0];
                }
            }

            if (max_cd >= 1) {
                int m_lim = max_cd - 1;
                for (int a = lane; a < n_a; a += 32) {
                    const Comp3C& ca = COMPS_3C[a];
                    for (int w = 0; w < 3; ++w) {
                        int sub_a = ca.sub[w];
                        int aw = (w == 0) ? ca.x : ((w == 1) ? ca.y : ca.z);
                        for (int m = 0; m <= m_lim; ++m) {
                            T val = (T)pcd.pa[w] * Va[a * 7 + m] + wq[w] * Va[a * 7 + m + 1];
                            if (sub_a >= 0) val += (T)aw * inv_2zeta * Va[sub_a * 7 + m + 1];
                            Vc1[(w * 35 + a) * 2 + m] = val;
                        }
                        if (lc <= 1) vrr_cont[a * 10 + 1 + w] += Vc1[(w * 35 + a) * 2 + 0];
                    }
                }
                __syncwarp();
            }

            if (max_cd >= 2) {
                for (int a = lane; a < n_a; a += 32) {
                    const Comp3C& ca = COMPS_3C[a];
                    for (int kl = 0; kl < 6; ++kl) {
                        int w = D_K[kl], z = D_L[kl];
                        int sub_a = ca.sub[w];
                        int aw = (w == 0) ? ca.x : ((w == 1) ? ca.y : ca.z);
                        T val = (T)pcd.pa[w] * Vc1[(z * 35 + a) * 2 + 0]
                              + wq[w] * Vc1[(z * 35 + a) * 2 + 1];
                        if (w == z) val += inv_2q * (Va[a * 7 + 0] - rho_over_q * Va[a * 7 + 1]);
                        if (sub_a >= 0) val += (T)aw * inv_2zeta * Vc1[(z * 35 + sub_a) * 2 + 1];
                        vrr_cont[a * 10 + 4 + kl] += val;
                    }
                }
            }
            __syncwarp();
        }
    }

    const T ab_vec[3] = {
        (T)(sh_a.center[0] - sh_b.center[0]),
        (T)(sh_a.center[1] - sh_b.center[1]),
        (T)(sh_a.center[2] - sh_b.center[2])
    };
    const T cd_vec[3] = {
        (T)(sh_c.center[0] - sh_d.center[0]),
        (T)(sh_c.center[1] - sh_d.center[1]),
        (T)(sh_c.center[2] - sh_d.center[2])
    };
    const int L_OFF4[4] = {0, 1, 4, 10};
    const int a_off = L_OFF4[la];
    const int c_off = L_OFF4[lc];
    const int bra_w = na * nb;
    const int ket_w = nc * nd;
    const int orig_bra_w = swap ? ket_w : bra_w;
    const int distinct = (i != j && k != l && (i != k || j != l)) ? 1 : 0;
    const int has_exch = (fabs(exx) > 1e-15) ? 1 : 0;
    const double half_c = 0.5 * exx;
    const int write_cache = (sizeof(T) == 8 && has_omega == 0 && (int)item.qi < raw_bra.cached_kets && eri_cache != nullptr) ? 1 : 0;
    const uint64_t cache_base = write_cache ? (raw_bra.cache_data_offset + pair_prefix[item.qi] * (uint64_t)orig_bra_w) : 0;

    for (int ab = lane; ab < bra_w; ab += 32) {
        int ia = ab / nb;
        int ib = ab - ia * nb;
        int a_idx = a_off + ia;
        double sab = sh_a.comp_scales[ia] * sh_b.comp_scales[ib];

        T bra_c[10];
        if (lb == 0) {
            const T* row = vrr_cont + a_idx * 10;
            for (int c = 0; c < n_c; ++c) bra_c[c] = row[c];
        } else if (lb == 1) {
            int ax = ib;
            int a_k = ADD_AXIS_3C[a_idx][ax];
            const T* r1 = vrr_cont + a_k * 10;
            const T* r2 = vrr_cont + a_idx * 10;
            for (int c = 0; c < n_c; ++c) bra_c[c] = r1[c] + ab_vec[ax] * r2[c];
        } else {
            int ax1 = D_K[ib], ax2 = D_L[ib];
            int a_k = ADD_AXIS_3C[a_idx][ax1];
            int a_kl = ADD_AXIS_3C[a_k][ax2];
            int a_l = ADD_AXIS_3C[a_idx][ax2];
            const T* r_kl = vrr_cont + a_kl * 10;
            const T* r_k  = vrr_cont + a_k  * 10;
            const T* r_l  = vrr_cont + a_l  * 10;
            const T* r_0  = vrr_cont + a_idx * 10;
            for (int c = 0; c < n_c; ++c) {
                T t1 = r_kl[c] + ab_vec[ax2] * r_k[c];
                T t2 = r_l[c]  + ab_vec[ax2] * r_0[c];
                bra_c[c] = t1 + ab_vec[ax1] * t2;
            }
        }

        if (write_cache) {
            for (int ic = 0; ic < nc; ++ic) {
                int c_idx = c_off + ic;
                double sabc = sab * sh_c.comp_scales[ic];
                for (int id = 0; id < nd; ++id) {
                    T hval = hrr_ket_L2(bra_c, c_idx, id, ld, cd_vec);
                    double val = sabc * sh_d.comp_scales[id] * (double)hval;
                    uint64_t flat = swap
                        ? ((uint64_t)(ic * nd + id) * (uint64_t)bra_w + (uint64_t)ab)
                        : (uint64_t)(ab * ket_w + ic * nd + id);
                    eri_cache[cache_base + flat] = val;
                }
            }
        }

        int mu0 = sh_a.ao_offset + ia;
        int nu0 = sh_b.ao_offset + ib;
        if (distinct) {
            int mu_n = mu0 * n, nu_n = nu0 * n;
            if (mode == 0) {
                double p_mn2 = 2.0 * p_a[mu_n + nu0];
                double acc_mn = 0.0;
                for (int ic = 0; ic < nc; ++ic) {
                    int c_idx = c_off + ic;
                    int lam = sh_c.ao_offset + ic;
                    int lam_n = lam * n;
                    double sabc = sab * sh_c.comp_scales[ic];
                    if (!has_exch) {
                        for (int id = 0; id < nd; ++id) {
                            double val = sabc * sh_d.comp_scales[id] * (double)hrr_ket_L2(bra_c, c_idx, id, ld, cd_vec);
                            if (val != 0.0) {
                                int sig = sh_d.ao_offset + id;
                                acc_mn += val * p_a[lam_n + sig];
                                atomicAdd(&out_a[lam_n + sig], val * p_mn2);
                            }
                        }
                    } else {
                        double c_nl = half_c * p_a[nu_n + lam];
                        double c_ml = half_c * p_a[mu_n + lam];
                        double acc_ml = 0.0, acc_nl = 0.0;
                        for (int id = 0; id < nd; ++id) {
                            double val = sabc * sh_d.comp_scales[id] * (double)hrr_ket_L2(bra_c, c_idx, id, ld, cd_vec);
                            if (val != 0.0) {
                                int sig = sh_d.ao_offset + id;
                                acc_mn += val * p_a[lam_n + sig];
                                atomicAdd(&out_a[lam_n + sig], val * p_mn2);
                                acc_ml += val * p_a[nu_n + sig];
                                acc_nl += val * p_a[mu_n + sig];
                                atomicAdd(&out_a[mu_n + sig], -val * c_nl);
                                atomicAdd(&out_a[nu_n + sig], -val * c_ml);
                            }
                        }
                        if (acc_ml != 0.0) atomicAdd(&out_a[mu_n + lam], -half_c * acc_ml);
                        if (acc_nl != 0.0) atomicAdd(&out_a[nu_n + lam], -half_c * acc_nl);
                    }
                }
                if (acc_mn != 0.0) atomicAdd(&out_a[mu_n + nu0], 2.0 * acc_mn);
            } else if (mode == 1) {
                for (int ic = 0; ic < nc; ++ic) {
                    int c_idx = c_off + ic;
                    int lam = sh_c.ao_offset + ic;
                    double sabc = sab * sh_c.comp_scales[ic];
                    double p_nl = p_a[nu_n + lam], p_ml = p_a[mu_n + lam];
                    double acc_ml = 0.0, acc_nl = 0.0;
                    for (int id = 0; id < nd; ++id) {
                        double val = sabc * sh_d.comp_scales[id] * (double)hrr_ket_L2(bra_c, c_idx, id, ld, cd_vec);
                        if (val != 0.0) {
                            int sig = sh_d.ao_offset + id;
                            acc_ml += val * p_a[nu_n + sig];
                            acc_nl += val * p_a[mu_n + sig];
                            atomicAdd(&out_a[mu_n + sig], val * p_nl);
                            atomicAdd(&out_a[nu_n + sig], val * p_ml);
                        }
                    }
                    if (acc_ml != 0.0) atomicAdd(&out_a[mu_n + lam], acc_ml);
                    if (acc_nl != 0.0) atomicAdd(&out_a[nu_n + lam], acc_nl);
                }
            } else if (mode == 2) {
                for (int ic = 0; ic < nc; ++ic) {
                    int c_idx = c_off + ic;
                    int lam = sh_c.ao_offset + ic;
                    double sabc = sab * sh_c.comp_scales[ic];
                    double pa_nl = p_a[nu_n + lam], pa_ml = p_a[mu_n + lam];
                    double pb_nl = p_b[nu_n + lam], pb_ml = p_b[mu_n + lam];
                    double acc_a_ml = 0.0, acc_a_nl = 0.0, acc_b_ml = 0.0, acc_b_nl = 0.0;
                    for (int id = 0; id < nd; ++id) {
                        double val = sabc * sh_d.comp_scales[id] * (double)hrr_ket_L2(bra_c, c_idx, id, ld, cd_vec);
                        if (val != 0.0) {
                            int sig = sh_d.ao_offset + id;
                            acc_a_ml += val * p_a[nu_n + sig];
                            acc_a_nl += val * p_a[mu_n + sig];
                            atomicAdd(&out_a[mu_n + sig], val * pa_nl);
                            atomicAdd(&out_a[nu_n + sig], val * pa_ml);
                            acc_b_ml += val * p_b[nu_n + sig];
                            acc_b_nl += val * p_b[mu_n + sig];
                            atomicAdd(&out_b[mu_n + sig], val * pb_nl);
                            atomicAdd(&out_b[nu_n + sig], val * pb_ml);
                        }
                    }
                    if (acc_a_ml != 0.0) atomicAdd(&out_a[mu_n + lam], acc_a_ml);
                    if (acc_a_nl != 0.0) atomicAdd(&out_a[nu_n + lam], acc_a_nl);
                    if (acc_b_ml != 0.0) atomicAdd(&out_b[mu_n + lam], acc_b_ml);
                    if (acc_b_nl != 0.0) atomicAdd(&out_b[nu_n + lam], acc_b_nl);
                }
            } else {
                double pt_mn2 = 2.0 * (p_a[mu_n + nu0] + p_b[mu_n + nu0]);
                double acc_mn = 0.0;
                for (int ic = 0; ic < nc; ++ic) {
                    int c_idx = c_off + ic;
                    int lam = sh_c.ao_offset + ic;
                    int lam_n = lam * n;
                    double sabc = sab * sh_c.comp_scales[ic];
                    double ca_nl = exx * p_a[nu_n + lam], ca_ml = exx * p_a[mu_n + lam];
                    double cb_nl = exx * p_b[nu_n + lam], cb_ml = exx * p_b[mu_n + lam];
                    double acc_a_ml = 0.0, acc_a_nl = 0.0, acc_b_ml = 0.0, acc_b_nl = 0.0;
                    for (int id = 0; id < nd; ++id) {
                        double val = sabc * sh_d.comp_scales[id] * (double)hrr_ket_L2(bra_c, c_idx, id, ld, cd_vec);
                        if (val != 0.0) {
                            int sig = sh_d.ao_offset + id;
                            acc_mn += val * (p_a[lam_n + sig] + p_b[lam_n + sig]);
                            double j_ls = val * pt_mn2;
                            atomicAdd(&out_a[lam_n + sig], j_ls);
                            atomicAdd(&out_b[lam_n + sig], j_ls);
                            if (has_exch) {
                                acc_a_ml += val * p_a[nu_n + sig];
                                acc_a_nl += val * p_a[mu_n + sig];
                                atomicAdd(&out_a[mu_n + sig], -val * ca_nl);
                                atomicAdd(&out_a[nu_n + sig], -val * ca_ml);
                                acc_b_ml += val * p_b[nu_n + sig];
                                acc_b_nl += val * p_b[mu_n + sig];
                                atomicAdd(&out_b[mu_n + sig], -val * cb_nl);
                                atomicAdd(&out_b[nu_n + sig], -val * cb_ml);
                            }
                        }
                    }
                    if (has_exch) {
                        if (acc_a_ml != 0.0) atomicAdd(&out_a[mu_n + lam], -exx * acc_a_ml);
                        if (acc_a_nl != 0.0) atomicAdd(&out_a[nu_n + lam], -exx * acc_a_nl);
                        if (acc_b_ml != 0.0) atomicAdd(&out_b[mu_n + lam], -exx * acc_b_ml);
                        if (acc_b_nl != 0.0) atomicAdd(&out_b[nu_n + lam], -exx * acc_b_nl);
                    }
                }
                if (acc_mn != 0.0) {
                    double j_mn = 2.0 * acc_mn;
                    atomicAdd(&out_a[mu_n + nu0], j_mn);
                    atomicAdd(&out_b[mu_n + nu0], j_mn);
                }
            }
        } else {
            if (i == j && ib > ia) continue;
            for (int ic = 0; ic < nc; ++ic) {
                int c_idx = c_off + ic;
                int id_end = (k == l) ? (ic + 1) : nd;
                int lam0 = sh_c.ao_offset + ic;
                double sabc = sab * sh_c.comp_scales[ic];
                for (int id = 0; id < id_end; ++id) {
                    if (i == k && j == l && (ia < ic || (ia == ic && ib < id))) continue;
                    int sig0 = sh_d.ao_offset + id;
                    double val = sabc * sh_d.comp_scales[id] * (double)hrr_ket_L2(bra_c, c_idx, id, ld, cd_vec);
                    contract_quartet_element_canonical(val, mu0, nu0, lam0, sig0, n, mode, exx, p_a, p_b, out_a, out_b);
                }
            }
        }
    }
    __syncwarp();
    if (write_cache && lane == 0) {
        cache_valid[(size_t)raw_bra.cache_valid_offset + (size_t)item.qi] = 1;
    }
}

extern "C" __global__ void direct_eval_d_low_f64_kernel(
    const DirectShellGpu* __restrict__ shells, const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims, const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache, uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl, int count, int n, int mode, double exx, double omega, int has_omega,
    const double* __restrict__ d_boys_f64, const float* __restrict__ d_boys_f32,
    const double* __restrict__ p_a, const double* __restrict__ p_b,
    double* __restrict__ out_a, double* __restrict__ out_b
) {
    eval_d_low_warp_impl<double>(shells, pairs, prims, pair_prefix, eri_cache, cache_valid, wl, count, n, mode, exx, omega, has_omega, d_boys_f64, d_boys_f32, p_a, p_b, out_a, out_b);
}

extern "C" __global__ void direct_eval_d_low_f32_kernel(
    const DirectShellGpu* __restrict__ shells, const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims, const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache, uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl, int count, int n, int mode, double exx, double omega, int has_omega,
    const double* __restrict__ d_boys_f64, const float* __restrict__ d_boys_f32,
    const double* __restrict__ p_a, const double* __restrict__ p_b,
    double* __restrict__ out_a, double* __restrict__ out_b
) {
    eval_d_low_warp_impl<float>(shells, pairs, prims, pair_prefix, eri_cache, cache_valid, wl, count, n, mode, exx, omega, has_omega, d_boys_f64, d_boys_f32, p_a, p_b, out_a, out_b);
}

// D_WARP: max(la, lb, lc, ld) <= 2, 1 warp (32 threads) per quartet, 2 warps (64 threads) per block.
// Shared memory layout per warp (in T elements):
//   vrr_cont: 35 * 35 = 1225
//   Va:       35 * 9  = 315
//   Vc1:   3 * 35 * 4 = 420
//   Vc2:   6 * 35 * 3 = 630
//   Vc3:  10 * 35 * 2 = 700
// Total per warp = 3290 T elements (26,320 B in double; 13,160 B in float).
// With 2 warps/block = 52,640 B in double (< 64 KB via cuFuncSetAttribute).
#define DWARP_VRR_OFF 0
#define DWARP_VA_OFF 1225
#define DWARP_VC1_OFF (1225 + 315)
#define DWARP_VC2_OFF (1225 + 315 + 420)
#define DWARP_VC3_OFF (1225 + 315 + 420 + 630)
#define DWARP_STRIDE_T 3290

template <typename T>
__device__ __forceinline__ void eval_d_warp_impl(
    const DirectShellGpu* __restrict__ shells,
    const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims,
    const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache,
    uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl,
    int count,
    int n,
    int mode,
    double exx,
    double omega,
    int has_omega,
    const double* __restrict__ d_boys_f64,
    const float* __restrict__ d_boys_f32,
    const double* __restrict__ p_a,
    const double* __restrict__ p_b,
    double* __restrict__ out_a,
    double* __restrict__ out_b
) {
    extern __shared__ unsigned char dyn_smem[];
    const int warp_in_blk = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int warp_id = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    if (warp_id >= count) return;

    T* wmem = ((T*)dyn_smem) + warp_in_blk * DWARP_STRIDE_T;
    T* vrr_cont = wmem + DWARP_VRR_OFF;
    T* Va = wmem + DWARP_VA_OFF;   // [35 * 9]
    T* Vc1 = wmem + DWARP_VC1_OFF; // [3 * 35 * 4]
    T* Vc2 = wmem + DWARP_VC2_OFF; // [6 * 35 * 3]
    T* Vc3 = wmem + DWARP_VC3_OFF; // [10 * 35 * 2]

    const WorkItem item = wl[warp_id];
    const DirectShellPairGpu& bra = pairs[item.pi];
    const DirectShellPairGpu& ket = pairs[item.qi];
    const int i = bra.shell_i, j = bra.shell_j;
    const int k = ket.shell_i, l = ket.shell_j;
    const DirectShellGpu& sh_a = shells[i];
    const DirectShellGpu& sh_b = shells[j];
    const DirectShellGpu& sh_c = shells[k];
    const DirectShellGpu& sh_d = shells[l];
    const int la = sh_a.l, lb = sh_b.l, lc = sh_c.l, ld = sh_d.l;
    const int na = sh_a.n_funcs, nb = sh_b.n_funcs, nc = sh_c.n_funcs, nd = sh_d.n_funcs;
    const int max_ab = la + lb;
    const int max_cd = lc + ld;
    const int max_m = max_ab + max_cd;
    const int n_a = (max_ab + 1) * (max_ab + 2) * (max_ab + 3) / 6;
    const int n_c = (max_cd + 1) * (max_cd + 2) * (max_cd + 3) / 6;

    for (int idx = lane; idx < n_a * 35; idx += 32) {
        vrr_cont[idx] = (T)0.0;
    }
    __syncwarp();

    const int D_K[6] = {0, 0, 0, 1, 1, 2};
    const int D_L[6] = {0, 1, 2, 1, 2, 2};
    const T two_pi25 = (T)34.986836655249725693;

    for (int pab_i = 0; pab_i < bra.n_prim_pairs; ++pab_i) {
        const DirectPrimPairGpu& pab = prims[bra.prim_pair_start + pab_i];
        const T p = (T)pab.gamma;
        const T inv_2p = (T)0.5 / p;
        for (int pcd_i = 0; pcd_i < ket.n_prim_pairs; ++pcd_i) {
            const DirectPrimPairGpu& pcd = prims[ket.prim_pair_start + pcd_i];
            const T q = (T)pcd.gamma;
            const T inv_2q = (T)0.5 / q;
            const T zeta = p + q;
            const T inv_zeta = (T)1.0 / zeta;
            const T inv_2zeta = (T)0.5 * inv_zeta;
            const T rho = p * q * inv_zeta;
            const T w0 = (p * (T)pab.p[0] + q * (T)pcd.p[0]) * inv_zeta;
            const T w1 = (p * (T)pab.p[1] + q * (T)pcd.p[1]) * inv_zeta;
            const T w2 = (p * (T)pab.p[2] + q * (T)pcd.p[2]) * inv_zeta;
            const T wp[3] = {w0 - (T)pab.p[0], w1 - (T)pab.p[1], w2 - (T)pab.p[2]};
            const T wq[3] = {w0 - (T)pcd.p[0], w1 - (T)pcd.p[1], w2 - (T)pcd.p[2]};
            const T dx = (T)pab.p[0] - (T)pcd.p[0];
            const T dy = (T)pab.p[1] - (T)pcd.p[1];
            const T dz = (T)pab.p[2] - (T)pcd.p[2];
            const T pq2 = dx * dx + dy * dy + dz * dz;
            const T rho_over_p = rho / p;
            const T rho_over_q = rho / q;
            const T scale = two_pi25 / (p * q * sqrt(zeta)) * (T)pab.kab_w * (T)pcd.kab_w;

            // Compute Boys across lane 0 (or broadcast) -> lane 0..max_m
            if (lane == 0) {
                T boys[9];
                if constexpr (sizeof(T) == 8) {
                    boys_batch_table_f64(max_m, rho, pq2, omega, has_omega, d_boys_f64, boys);
                } else {
                    boys_batch_table_f32(max_m, rho, pq2, (float)omega, has_omega, d_boys_f32, boys);
                }
                for (int m = 0; m <= max_m; ++m) {
                    Va[m] = scale * boys[m];
                }
            }
            __syncwarp();

            // Bra VRR by level |a| = 1..max_ab (each level parallelized across warp lanes)
            if (max_ab >= 1) {
                if (lane >= 1 && lane <= 3) {
                    const Comp3C& c = COMPS_3C[lane];
                    int u = c.axis;
                    for (int m = 0; m <= max_m - 1; ++m) {
                        Va[lane * 9 + m] = (T)pab.pa[u] * Va[m] + wp[u] * Va[m + 1];
                    }
                }
                __syncwarp();
            }
            if (max_ab >= 2) {
                if (lane >= 4 && lane <= 9) {
                    const Comp3C& c = COMPS_3C[lane];
                    int u = c.axis, i1 = c.idx1, i2 = c.idx2, nk = c.n_k;
                    for (int m = 0; m <= max_m - 2; ++m) {
                        T val = (T)pab.pa[u] * Va[i1 * 9 + m] + wp[u] * Va[i1 * 9 + m + 1];
                        if (nk > 0) val += (T)nk * inv_2p * (Va[i2 * 9 + m] - rho_over_p * Va[i2 * 9 + m + 1]);
                        Va[lane * 9 + m] = val;
                    }
                }
                __syncwarp();
            }
            if (max_ab >= 3) {
                if (lane >= 10 && lane <= 19) {
                    const Comp3C& c = COMPS_3C[lane];
                    int u = c.axis, i1 = c.idx1, i2 = c.idx2, nk = c.n_k;
                    for (int m = 0; m <= max_m - 3; ++m) {
                        T val = (T)pab.pa[u] * Va[i1 * 9 + m] + wp[u] * Va[i1 * 9 + m + 1];
                        if (nk > 0) val += (T)nk * inv_2p * (Va[i2 * 9 + m] - rho_over_p * Va[i2 * 9 + m + 1]);
                        Va[lane * 9 + m] = val;
                    }
                }
                __syncwarp();
            }
            if (max_ab >= 4) {
                int a = (lane >= 20) ? lane : ((lane < 3) ? (32 + lane) : -1);
                if (a >= 20 && a < 35) {
                    const Comp3C& c = COMPS_3C[a];
                    int u = c.axis, i1 = c.idx1, i2 = c.idx2, nk = c.n_k;
                    for (int m = 0; m <= max_m - 4; ++m) {
                        T val = (T)pab.pa[u] * Va[i1 * 9 + m] + wp[u] * Va[i1 * 9 + m + 1];
                        if (nk > 0) val += (T)nk * inv_2p * (Va[i2 * 9 + m] - rho_over_p * Va[i2 * 9 + m + 1]);
                        Va[a * 9 + m] = val;
                    }
                }
                __syncwarp();
            }

            // Accumulate c = 0
            if (lc == 0) {
                for (int a = lane; a < n_a; a += 32) {
                    vrr_cont[a * 35 + 0] += Va[a * 9 + 0];
                }
            }

            // Ket |c| = 1
            if (max_cd >= 1) {
                int m_lim = max_cd - 1;
                for (int a = lane; a < n_a; a += 32) {
                    const Comp3C& ca = COMPS_3C[a];
                    for (int w = 0; w < 3; ++w) {
                        int sub_a = ca.sub[w];
                        int aw = (w == 0) ? ca.x : ((w == 1) ? ca.y : ca.z);
                        for (int m = 0; m <= m_lim; ++m) {
                            T val = (T)pcd.pa[w] * Va[a * 9 + m] + wq[w] * Va[a * 9 + m + 1];
                            if (sub_a >= 0) val += (T)aw * inv_2zeta * Va[sub_a * 9 + m + 1];
                            Vc1[(w * 35 + a) * 4 + m] = val;
                        }
                        if (lc <= 1) vrr_cont[a * 35 + 1 + w] += Vc1[(w * 35 + a) * 4 + 0];
                    }
                }
                __syncwarp();
            }

            // Ket |c| = 2
            if (max_cd >= 2) {
                int m_lim = max_cd - 2;
                for (int a = lane; a < n_a; a += 32) {
                    const Comp3C& ca = COMPS_3C[a];
                    for (int kl = 0; kl < 6; ++kl) {
                        int w = D_K[kl], z = D_L[kl];
                        int sub_a = ca.sub[w];
                        int aw = (w == 0) ? ca.x : ((w == 1) ? ca.y : ca.z);
                        for (int m = 0; m <= m_lim; ++m) {
                            T val = (T)pcd.pa[w] * Vc1[(z * 35 + a) * 4 + m]
                                  + wq[w] * Vc1[(z * 35 + a) * 4 + m + 1];
                            if (w == z) val += inv_2q * (Va[a * 9 + m] - rho_over_q * Va[a * 9 + m + 1]);
                            if (sub_a >= 0) val += (T)aw * inv_2zeta * Vc1[(z * 35 + sub_a) * 4 + m + 1];
                            Vc2[(kl * 35 + a) * 3 + m] = val;
                        }
                        if (lc <= 2) vrr_cont[a * 35 + 4 + kl] += Vc2[(kl * 35 + a) * 3 + 0];
                    }
                }
                __syncwarp();
            }

            // Ket |c| = 3
            if (max_cd >= 3) {
                int m_lim = max_cd - 3;
                for (int a = lane; a < n_a; a += 32) {
                    const Comp3C& ca = COMPS_3C[a];
                    for (int cf = 0; cf < 10; ++cf) {
                        const Comp3C& cc = COMPS_3C[10 + cf];
                        int w = cc.axis;
                        int d_idx = cc.idx1 - 4;
                        int p_idx_c = cc.idx2 - 1;
                        int nk = cc.n_k;
                        int sub_a = ca.sub[w];
                        int aw = (w == 0) ? ca.x : ((w == 1) ? ca.y : ca.z);
                        for (int m = 0; m <= m_lim; ++m) {
                            T val = (T)pcd.pa[w] * Vc2[(d_idx * 35 + a) * 3 + m]
                                  + wq[w] * Vc2[(d_idx * 35 + a) * 3 + m + 1];
                            if (nk > 0) {
                                val += (T)nk * inv_2q * (Vc1[(p_idx_c * 35 + a) * 4 + m]
                                    - rho_over_q * Vc1[(p_idx_c * 35 + a) * 4 + m + 1]);
                            }
                            if (sub_a >= 0) val += (T)aw * inv_2zeta * Vc2[(d_idx * 35 + sub_a) * 3 + m + 1];
                            Vc3[(cf * 35 + a) * 2 + m] = val;
                        }
                        if (lc <= 3) vrr_cont[a * 35 + 10 + cf] += Vc3[(cf * 35 + a) * 2 + 0];
                    }
                }
                __syncwarp();
            }

            // Ket |c| = 4 (m = 0 only!)
            if (max_cd >= 4) {
                for (int a = lane; a < n_a; a += 32) {
                    const Comp3C& ca = COMPS_3C[a];
                    for (int cg = 0; cg < 15; ++cg) {
                        const Comp3C& cc = COMPS_3C[20 + cg];
                        int w = cc.axis;
                        int f_idx = cc.idx1 - 10;
                        int d_idx = cc.idx2 - 4;
                        int nk = cc.n_k;
                        int sub_a = ca.sub[w];
                        int aw = (w == 0) ? ca.x : ((w == 1) ? ca.y : ca.z);
                        T val = (T)pcd.pa[w] * Vc3[(f_idx * 35 + a) * 2 + 0]
                              + wq[w] * Vc3[(f_idx * 35 + a) * 2 + 1];
                        if (nk > 0) {
                            val += (T)nk * inv_2q * (Vc2[(d_idx * 35 + a) * 3 + 0]
                                - rho_over_q * Vc2[(d_idx * 35 + a) * 3 + 1]);
                        }
                        if (sub_a >= 0) val += (T)aw * inv_2zeta * Vc3[(f_idx * 35 + sub_a) * 2 + 1];
                        vrr_cont[a * 35 + 20 + cg] += val;
                    }
                }
            }
            __syncwarp();
        }
    }

    // HRR + Contraction: warp-parallel across ab = 0..na*nb
    const T ab_vec[3] = {
        (T)(sh_a.center[0] - sh_b.center[0]),
        (T)(sh_a.center[1] - sh_b.center[1]),
        (T)(sh_a.center[2] - sh_b.center[2])
    };
    const T cd_vec[3] = {
        (T)(sh_c.center[0] - sh_d.center[0]),
        (T)(sh_c.center[1] - sh_d.center[1]),
        (T)(sh_c.center[2] - sh_d.center[2])
    };
    const int L_OFF4[4] = {0, 1, 4, 10};
    const int a_off = L_OFF4[la];
    const int c_off = L_OFF4[lc];
    const int bra_w = na * nb;
    const int ket_w = nc * nd;
    const int distinct = (i != j && k != l && (i != k || j != l)) ? 1 : 0;
    const int has_exch = (fabs(exx) > 1e-15) ? 1 : 0;
    const double half_c = 0.5 * exx;
    const int write_cache = (sizeof(T) == 8 && has_omega == 0 && (int)item.qi < bra.cached_kets && eri_cache != nullptr) ? 1 : 0;
    const uint64_t cache_base = write_cache ? (bra.cache_data_offset + pair_prefix[item.qi] * (uint64_t)bra_w) : 0;

    for (int ab = lane; ab < bra_w; ab += 32) {
        int ia = ab / nb;
        int ib = ab - ia * nb;
        int a_idx = a_off + ia;
        double sab = sh_a.comp_scales[ia] * sh_b.comp_scales[ib];

        // Compute bra-HRR once for this (ia, ib) into register vector bra_c[0..n_c]
        T bra_c[35];
        if (lb == 0) {
            const T* row = vrr_cont + a_idx * 35;
            for (int c = 0; c < n_c; ++c) bra_c[c] = row[c];
        } else if (lb == 1) {
            int ax = ib;
            int a_k = ADD_AXIS_3C[a_idx][ax];
            const T* r1 = vrr_cont + a_k * 35;
            const T* r2 = vrr_cont + a_idx * 35;
            for (int c = 0; c < n_c; ++c) bra_c[c] = r1[c] + ab_vec[ax] * r2[c];
        } else { // lb == 2
            int ax1 = D_K[ib], ax2 = D_L[ib];
            int a_k = ADD_AXIS_3C[a_idx][ax1];
            int a_kl = ADD_AXIS_3C[a_k][ax2];
            int a_l = ADD_AXIS_3C[a_idx][ax2];
            const T* r_kl = vrr_cont + a_kl * 35;
            const T* r_k  = vrr_cont + a_k  * 35;
            const T* r_l  = vrr_cont + a_l  * 35;
            const T* r_0  = vrr_cont + a_idx * 35;
            for (int c = 0; c < n_c; ++c) {
                T t1 = r_kl[c] + ab_vec[ax2] * r_k[c];
                T t2 = r_l[c]  + ab_vec[ax2] * r_0[c];
                bra_c[c] = t1 + ab_vec[ax1] * t2;
            }
        }

        if (write_cache) {
            for (int ic = 0; ic < nc; ++ic) {
                int c_idx = c_off + ic;
                double sabc = sab * sh_c.comp_scales[ic];
                for (int id = 0; id < nd; ++id) {
                    T hval = hrr_ket_L2(bra_c, c_idx, id, ld, cd_vec);
                    double val = sabc * sh_d.comp_scales[id] * (double)hval;
                    eri_cache[cache_base + (uint64_t)(ab * ket_w + ic * nd + id)] = val;
                }
            }
        }

        int mu0 = sh_a.ao_offset + ia;
        int nu0 = sh_b.ao_offset + ib;
        if (distinct) {
            int mu_n = mu0 * n, nu_n = nu0 * n;
            if (mode == 0) {
                double p_mn2 = 2.0 * p_a[mu_n + nu0];
                double acc_mn = 0.0;
                for (int ic = 0; ic < nc; ++ic) {
                    int c_idx = c_off + ic;
                    int lam = sh_c.ao_offset + ic;
                    int lam_n = lam * n;
                    double sabc = sab * sh_c.comp_scales[ic];
                    if (!has_exch) {
                        for (int id = 0; id < nd; ++id) {
                            double val = sabc * sh_d.comp_scales[id] * (double)hrr_ket_L2(bra_c, c_idx, id, ld, cd_vec);
                            if (val != 0.0) {
                                int sig = sh_d.ao_offset + id;
                                acc_mn += val * p_a[lam_n + sig];
                                atomicAdd(&out_a[lam_n + sig], val * p_mn2);
                            }
                        }
                    } else {
                        double c_nl = half_c * p_a[nu_n + lam];
                        double c_ml = half_c * p_a[mu_n + lam];
                        double acc_ml = 0.0, acc_nl = 0.0;
                        for (int id = 0; id < nd; ++id) {
                            double val = sabc * sh_d.comp_scales[id] * (double)hrr_ket_L2(bra_c, c_idx, id, ld, cd_vec);
                            if (val != 0.0) {
                                int sig = sh_d.ao_offset + id;
                                acc_mn += val * p_a[lam_n + sig];
                                atomicAdd(&out_a[lam_n + sig], val * p_mn2);
                                acc_ml += val * p_a[nu_n + sig];
                                acc_nl += val * p_a[mu_n + sig];
                                atomicAdd(&out_a[mu_n + sig], -val * c_nl);
                                atomicAdd(&out_a[nu_n + sig], -val * c_ml);
                            }
                        }
                        if (acc_ml != 0.0) atomicAdd(&out_a[mu_n + lam], -half_c * acc_ml);
                        if (acc_nl != 0.0) atomicAdd(&out_a[nu_n + lam], -half_c * acc_nl);
                    }
                }
                if (acc_mn != 0.0) atomicAdd(&out_a[mu_n + nu0], 2.0 * acc_mn);
            } else if (mode == 1) {
                for (int ic = 0; ic < nc; ++ic) {
                    int c_idx = c_off + ic;
                    int lam = sh_c.ao_offset + ic;
                    double sabc = sab * sh_c.comp_scales[ic];
                    double p_nl = p_a[nu_n + lam], p_ml = p_a[mu_n + lam];
                    double acc_ml = 0.0, acc_nl = 0.0;
                    for (int id = 0; id < nd; ++id) {
                        double val = sabc * sh_d.comp_scales[id] * (double)hrr_ket_L2(bra_c, c_idx, id, ld, cd_vec);
                        if (val != 0.0) {
                            int sig = sh_d.ao_offset + id;
                            acc_ml += val * p_a[nu_n + sig];
                            acc_nl += val * p_a[mu_n + sig];
                            atomicAdd(&out_a[mu_n + sig], val * p_nl);
                            atomicAdd(&out_a[nu_n + sig], val * p_ml);
                        }
                    }
                    if (acc_ml != 0.0) atomicAdd(&out_a[mu_n + lam], acc_ml);
                    if (acc_nl != 0.0) atomicAdd(&out_a[nu_n + lam], acc_nl);
                }
            } else if (mode == 2) {
                for (int ic = 0; ic < nc; ++ic) {
                    int c_idx = c_off + ic;
                    int lam = sh_c.ao_offset + ic;
                    double sabc = sab * sh_c.comp_scales[ic];
                    double pa_nl = p_a[nu_n + lam], pa_ml = p_a[mu_n + lam];
                    double pb_nl = p_b[nu_n + lam], pb_ml = p_b[mu_n + lam];
                    double acc_a_ml = 0.0, acc_a_nl = 0.0, acc_b_ml = 0.0, acc_b_nl = 0.0;
                    for (int id = 0; id < nd; ++id) {
                        double val = sabc * sh_d.comp_scales[id] * (double)hrr_ket_L2(bra_c, c_idx, id, ld, cd_vec);
                        if (val != 0.0) {
                            int sig = sh_d.ao_offset + id;
                            acc_a_ml += val * p_a[nu_n + sig];
                            acc_a_nl += val * p_a[mu_n + sig];
                            atomicAdd(&out_a[mu_n + sig], val * pa_nl);
                            atomicAdd(&out_a[nu_n + sig], val * pa_ml);

                            acc_b_ml += val * p_b[nu_n + sig];
                            acc_b_nl += val * p_b[mu_n + sig];
                            atomicAdd(&out_b[mu_n + sig], val * pb_nl);
                            atomicAdd(&out_b[nu_n + sig], val * pb_ml);
                        }
                    }
                    if (acc_a_ml != 0.0) atomicAdd(&out_a[mu_n + lam], acc_a_ml);
                    if (acc_a_nl != 0.0) atomicAdd(&out_a[nu_n + lam], acc_a_nl);
                    if (acc_b_ml != 0.0) atomicAdd(&out_b[mu_n + lam], acc_b_ml);
                    if (acc_b_nl != 0.0) atomicAdd(&out_b[nu_n + lam], acc_b_nl);
                }
            } else { // mode == 3 (UKS_JK)
                double pt_mn2 = 2.0 * (p_a[mu_n + nu0] + p_b[mu_n + nu0]);
                double acc_mn = 0.0;
                for (int ic = 0; ic < nc; ++ic) {
                    int c_idx = c_off + ic;
                    int lam = sh_c.ao_offset + ic;
                    int lam_n = lam * n;
                    double sabc = sab * sh_c.comp_scales[ic];
                    double ca_nl = exx * p_a[nu_n + lam], ca_ml = exx * p_a[mu_n + lam];
                    double cb_nl = exx * p_b[nu_n + lam], cb_ml = exx * p_b[mu_n + lam];
                    double acc_a_ml = 0.0, acc_a_nl = 0.0, acc_b_ml = 0.0, acc_b_nl = 0.0;
                    for (int id = 0; id < nd; ++id) {
                        double val = sabc * sh_d.comp_scales[id] * (double)hrr_ket_L2(bra_c, c_idx, id, ld, cd_vec);
                        if (val != 0.0) {
                            int sig = sh_d.ao_offset + id;
                            acc_mn += val * (p_a[lam_n + sig] + p_b[lam_n + sig]);
                            double j_ls = val * pt_mn2;
                            atomicAdd(&out_a[lam_n + sig], j_ls);
                            atomicAdd(&out_b[lam_n + sig], j_ls);
                            if (has_exch) {
                                acc_a_ml += val * p_a[nu_n + sig];
                                acc_a_nl += val * p_a[mu_n + sig];
                                atomicAdd(&out_a[mu_n + sig], -val * ca_nl);
                                atomicAdd(&out_a[nu_n + sig], -val * ca_ml);

                                acc_b_ml += val * p_b[nu_n + sig];
                                acc_b_nl += val * p_b[mu_n + sig];
                                atomicAdd(&out_b[mu_n + sig], -val * cb_nl);
                                atomicAdd(&out_b[nu_n + sig], -val * cb_ml);
                            }
                        }
                    }
                    if (has_exch) {
                        if (acc_a_ml != 0.0) atomicAdd(&out_a[mu_n + lam], -exx * acc_a_ml);
                        if (acc_a_nl != 0.0) atomicAdd(&out_a[nu_n + lam], -exx * acc_a_nl);
                        if (acc_b_ml != 0.0) atomicAdd(&out_b[mu_n + lam], -exx * acc_b_ml);
                        if (acc_b_nl != 0.0) atomicAdd(&out_b[nu_n + lam], -exx * acc_b_nl);
                    }
                }
                if (acc_mn != 0.0) {
                    double j_mn = 2.0 * acc_mn;
                    atomicAdd(&out_a[mu_n + nu0], j_mn);
                    atomicAdd(&out_b[mu_n + nu0], j_mn);
                }
            }
        } else {
            if (i == j && ib > ia) continue;
            for (int ic = 0; ic < nc; ++ic) {
                int c_idx = c_off + ic;
                int id_end = (k == l) ? (ic + 1) : nd;
                int lam0 = sh_c.ao_offset + ic;
                double sabc = sab * sh_c.comp_scales[ic];
                for (int id = 0; id < id_end; ++id) {
                    if (i == k && j == l && (ia < ic || (ia == ic && ib < id))) continue;
                    int sig0 = sh_d.ao_offset + id;
                    double val = sabc * sh_d.comp_scales[id] * (double)hrr_ket_L2(bra_c, c_idx, id, ld, cd_vec);
                    contract_quartet_element_canonical(val, mu0, nu0, lam0, sig0, n, mode, exx, p_a, p_b, out_a, out_b);
                }
            }
        }
    }
    __syncwarp();
    if (write_cache && lane == 0) {
        cache_valid[(size_t)bra.cache_valid_offset + (size_t)item.qi] = 1;
    }
}

extern "C" __global__ void direct_eval_d_f64_kernel(
    const DirectShellGpu* __restrict__ shells, const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims, const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache, uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl, int count, int n, int mode, double exx, double omega, int has_omega,
    const double* __restrict__ d_boys_f64, const float* __restrict__ d_boys_f32,
    const double* __restrict__ p_a, const double* __restrict__ p_b,
    double* __restrict__ out_a, double* __restrict__ out_b
) {
    eval_d_warp_impl<double>(shells, pairs, prims, pair_prefix, eri_cache, cache_valid, wl, count, n, mode, exx, omega, has_omega, d_boys_f64, d_boys_f32, p_a, p_b, out_a, out_b);
}

extern "C" __global__ void direct_eval_d_f32_kernel(
    const DirectShellGpu* __restrict__ shells, const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims, const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache, uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl, int count, int n, int mode, double exx, double omega, int has_omega,
    const double* __restrict__ d_boys_f64, const float* __restrict__ d_boys_f32,
    const double* __restrict__ p_a, const double* __restrict__ p_b,
    double* __restrict__ out_a, double* __restrict__ out_b
) {
    eval_d_warp_impl<float>(shells, pairs, prims, pair_prefix, eri_cache, cache_valid, wl, count, n, mode, exx, omega, has_omega, d_boys_f64, d_boys_f32, p_a, p_b, out_a, out_b);
}

// Flat non-recursive HRR helpers for L <= 3 using comps6 (0..120, valid through L <= 7).
template <typename T>
__device__ __forceinline__ T hrr_ket_L3_flat(
    const Comp6* __restrict__ comps6,
    const T* __restrict__ row,
    int c_idx,
    int id,
    int ld,
    const T* __restrict__ cd_vec
) {
    if (ld == 0) {
        return row[c_idx];
    } else if (ld == 1) {
        int c_k = comps6[c_idx].add[id];
        return row[c_k] + cd_vec[id] * row[c_idx];
    } else if (ld == 2) {
        const int D_K[6] = {0, 0, 0, 1, 1, 2};
        const int D_L[6] = {0, 1, 2, 1, 2, 2};
        int k = D_K[id], l = D_L[id];
        int c_k = comps6[c_idx].add[k];
        int c_kl = comps6[c_k].add[l];
        int c_l = comps6[c_idx].add[l];
        T t1 = row[c_kl] + cd_vec[l] * row[c_k];
        T t2 = row[c_l]  + cd_vec[l] * row[c_idx];
        return t1 + cd_vec[k] * t2;
    } else {
        const int F_K[10] = {0, 0, 0, 0, 0, 0, 1, 1, 1, 2};
        const int F_L[10] = {0, 0, 0, 1, 1, 2, 1, 1, 2, 2};
        const int F_M[10] = {0, 1, 2, 1, 2, 2, 1, 2, 2, 2};
        int k = F_K[id], l = F_L[id], m = F_M[id];
        int ck = comps6[c_idx].add[k];
        int cl = comps6[c_idx].add[l];
        int cm = comps6[c_idx].add[m];
        int ckl = comps6[ck].add[l];
        int ckm = comps6[ck].add[m];
        int clm = comps6[cl].add[m];
        int cklm = comps6[ckl].add[m];
        T d_m = cd_vec[m];
        T u_kl = row[cklm] + d_m * row[ckl];
        T u_k  = row[ckm]  + d_m * row[ck];
        T u_l  = row[clm]  + d_m * row[cl];
        T u_0  = row[cm]   + d_m * row[c_idx];
        T d_l = cd_vec[l];
        T t1 = u_kl + d_l * u_k;
        T t2 = u_l  + d_l * u_0;
        return t1 + cd_vec[k] * t2;
    }
}

template <int ROW_STRIDE, typename T>
__device__ __forceinline__ void hrr_bra_L3_flat(
    const Comp6* __restrict__ comps6,
    const T* __restrict__ vrr_cont,
    int a_idx,
    int ib,
    int lb,
    int n_c,
    const T* __restrict__ ab_vec,
    T* __restrict__ bra_c
) {
    if (lb == 0) {
        const T* r0 = vrr_cont + a_idx * ROW_STRIDE;
        for (int c = 0; c < n_c; ++c) bra_c[c] = r0[c];
    } else if (lb == 1) {
        int ak = comps6[a_idx].add[ib];
        const T* rk = vrr_cont + ak * ROW_STRIDE;
        const T* r0 = vrr_cont + a_idx * ROW_STRIDE;
        T abk = ab_vec[ib];
        for (int c = 0; c < n_c; ++c) bra_c[c] = rk[c] + abk * r0[c];
    } else if (lb == 2) {
        const int D_K[6] = {0, 0, 0, 1, 1, 2};
        const int D_L[6] = {0, 1, 2, 1, 2, 2};
        int k = D_K[ib], l = D_L[ib];
        int ak = comps6[a_idx].add[k];
        int akl = comps6[ak].add[l];
        int al = comps6[a_idx].add[l];
        const T* rkl = vrr_cont + akl * ROW_STRIDE;
        const T* rk  = vrr_cont + ak  * ROW_STRIDE;
        const T* rl  = vrr_cont + al  * ROW_STRIDE;
        const T* r0  = vrr_cont + a_idx * ROW_STRIDE;
        T abk = ab_vec[k], abl = ab_vec[l];
        for (int c = 0; c < n_c; ++c) {
            T t1 = rkl[c] + abl * rk[c];
            T t2 = rl[c]  + abl * r0[c];
            bra_c[c] = t1 + abk * t2;
        }
    } else {
        const int F_K[10] = {0, 0, 0, 0, 0, 0, 1, 1, 1, 2};
        const int F_L[10] = {0, 0, 0, 1, 1, 2, 1, 1, 2, 2};
        const int F_M[10] = {0, 1, 2, 1, 2, 2, 1, 2, 2, 2};
        int k = F_K[ib], l = F_L[ib], m = F_M[ib];
        int ak = comps6[a_idx].add[k];
        int al = comps6[a_idx].add[l];
        int am = comps6[a_idx].add[m];
        int akl = comps6[ak].add[l];
        int akm = comps6[ak].add[m];
        int alm = comps6[al].add[m];
        int aklm = comps6[akl].add[m];
        const T* r0   = vrr_cont + a_idx * ROW_STRIDE;
        const T* rk   = vrr_cont + ak    * ROW_STRIDE;
        const T* rl   = vrr_cont + al    * ROW_STRIDE;
        const T* rm   = vrr_cont + am    * ROW_STRIDE;
        const T* rkl  = vrr_cont + akl   * ROW_STRIDE;
        const T* rkm  = vrr_cont + akm   * ROW_STRIDE;
        const T* rlm  = vrr_cont + alm   * ROW_STRIDE;
        const T* rklm = vrr_cont + aklm  * ROW_STRIDE;
        T abk = ab_vec[k], abl = ab_vec[l], abm = ab_vec[m];
        for (int c = 0; c < n_c; ++c) {
            T u_kl = rklm[c] + abm * rkl[c];
            T u_k  = rkm[c]  + abm * rk[c];
            T u_l  = rlm[c]  + abm * rl[c];
            T u_0  = rm[c]   + abm * r0[c];
            T t1 = u_kl + abl * u_k;
            T t2 = u_l  + abl * u_0;
            bra_c[c] = t1 + abk * t2;
        }
    }
}

// F_LOW_WARP: (max_ab >= 5, max_cd <= 2) or symmetric swap, 1 warp (32 threads) per quartet.
// Shared memory = 2100 * sizeof(T) per warp (FP64: 2 warps = 33,600 B; FP32: 4 warps = 33,600 B).
#define FLOW_VRR_OFF 0
#define FLOW_VA_OFF (84 * 10)
#define FLOW_VC1_OFF (84 * 10 + 84 * 9)
#define FLOW_STRIDE_D (84 * 10 + 84 * 9 + 3 * 84 * 2)
#define FLOW_STRIDE_T FLOW_STRIDE_D

template <typename T>
__device__ __forceinline__ void eval_f_lowket_impl(
    const DirectShellGpu* __restrict__ shells,
    const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims,
    const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache,
    uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl,
    int count,
    int n,
    int mode,
    double exx,
    double omega,
    int has_omega,
    const double* __restrict__ d_boys_f64,
    const float* __restrict__ d_boys_f32,
    const Comp6* __restrict__ comps6,
    const double* __restrict__ p_a,
    const double* __restrict__ p_b,
    double* __restrict__ out_a,
    double* __restrict__ out_b
) {
    extern __shared__ unsigned char flow_dyn[];
    const int warp_in_blk = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int warp_id = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    if (warp_id >= count) return;

    T* wmem = ((T*)flow_dyn) + warp_in_blk * FLOW_STRIDE_T;
    T* vrr_cont = wmem + FLOW_VRR_OFF;
    T* Va       = wmem + FLOW_VA_OFF;   // [84 * 9]
    T* Vc1      = wmem + FLOW_VC1_OFF;  // [3 * 84 * 2]

    const WorkItem item = wl[warp_id];
    const DirectShellPairGpu& raw_bra = pairs[item.pi];
    const DirectShellPairGpu& raw_ket = pairs[item.qi];
    const int raw_max_ab = shells[raw_bra.shell_i].l + shells[raw_bra.shell_j].l;
    const int raw_max_cd = shells[raw_ket.shell_i].l + shells[raw_ket.shell_j].l;
    const int swap = (raw_max_cd > raw_max_ab) ? 1 : 0;

    const DirectShellPairGpu& bra = swap ? raw_ket : raw_bra;
    const DirectShellPairGpu& ket = swap ? raw_bra : raw_ket;
    const int i = bra.shell_i, j = bra.shell_j;
    const int k = ket.shell_i, l = ket.shell_j;
    const DirectShellGpu& sh_a = shells[i];
    const DirectShellGpu& sh_b = shells[j];
    const DirectShellGpu& sh_c = shells[k];
    const DirectShellGpu& sh_d = shells[l];
    const int la = sh_a.l, lb = sh_b.l, lc = sh_c.l, ld = sh_d.l;
    const int na = sh_a.n_funcs, nb = sh_b.n_funcs, nc = sh_c.n_funcs, nd = sh_d.n_funcs;
    const int max_ab = la + lb; // 5 or 6
    const int max_cd = lc + ld; // 0, 1, or 2
    const int max_m = max_ab + max_cd; // <= 8
    const int L_START[8] = {0, 1, 4, 10, 20, 35, 56, 84};
    const int n_a = L_START[max_ab + 1];
    const int n_c = L_START[max_cd + 1];
    const int D_K[6] = {0, 0, 0, 1, 1, 2};
    const int D_L[6] = {0, 1, 2, 1, 2, 2};

    for (int idx = lane; idx < n_a * 10; idx += 32) {
        vrr_cont[idx] = (T)0.0;
    }
    __syncwarp();

    const T two_pi25 = (T)34.986836655249725693;
    for (int pab_i = 0; pab_i < bra.n_prim_pairs; ++pab_i) {
        const DirectPrimPairGpu& pab = prims[bra.prim_pair_start + pab_i];
        const T p = (T)pab.gamma;
        const T inv_2p = (T)0.5 / p;
        for (int pcd_i = 0; pcd_i < ket.n_prim_pairs; ++pcd_i) {
            const DirectPrimPairGpu& pcd = prims[ket.prim_pair_start + pcd_i];
            const T q = (T)pcd.gamma;
            const T inv_2q = (T)0.5 / q;
            const T zeta = p + q;
            const T inv_zeta = (T)1.0 / zeta;
            const T inv_2zeta = (T)0.5 * inv_zeta;
            const T rho = p * q * inv_zeta;
            const T w0 = (p * (T)pab.p[0] + q * (T)pcd.p[0]) * inv_zeta;
            const T w1 = (p * (T)pab.p[1] + q * (T)pcd.p[1]) * inv_zeta;
            const T w2 = (p * (T)pab.p[2] + q * (T)pcd.p[2]) * inv_zeta;
            const T wp[3] = {w0 - (T)pab.p[0], w1 - (T)pab.p[1], w2 - (T)pab.p[2]};
            const T wq[3] = {w0 - (T)pcd.p[0], w1 - (T)pcd.p[1], w2 - (T)pcd.p[2]};
            const T dx = (T)pab.p[0] - (T)pcd.p[0];
            const T dy = (T)pab.p[1] - (T)pcd.p[1];
            const T dz = (T)pab.p[2] - (T)pcd.p[2];
            const T pq2 = dx * dx + dy * dy + dz * dz;
            const T rho_over_p = rho / p;
            const T rho_over_q = rho / q;
            const T scale = two_pi25 / (p * q * sqrt(zeta)) * (T)pab.kab_w * (T)pcd.kab_w;

            if (lane == 0) {
                T boys[9];
                if constexpr (sizeof(T) == 8) {
                    boys_batch_table_f64(max_m, rho, pq2, omega, has_omega, d_boys_f64, boys);
                } else {
                    boys_batch_table_f32(max_m, rho, pq2, (float)omega, has_omega, d_boys_f32, boys);
                }
                for (int m = 0; m <= max_m; ++m) Va[m] = scale * boys[m];
            }
            __syncwarp();

            for (int la_cur = 1; la_cur <= max_ab; ++la_cur) {
                int a_beg = L_START[la_cur], a_end = L_START[la_cur + 1];
                for (int a = a_beg + lane; a < a_end; a += 32) {
                    const Comp6 ca = comps6[a];
                    int u = ca.axis, i1 = ca.idx1, i2 = ca.idx2, nk = ca.n_k;
                    for (int m = 0; m <= max_m - la_cur; ++m) {
                        T val = (T)pab.pa[u] * Va[i1 * 9 + m] + wp[u] * Va[i1 * 9 + m + 1];
                        if (nk > 0) val += (T)nk * inv_2p * (Va[i2 * 9 + m] - rho_over_p * Va[i2 * 9 + m + 1]);
                        Va[a * 9 + m] = val;
                    }
                }
                __syncwarp();
            }

            if (lc == 0) {
                for (int a = lane; a < n_a; a += 32) {
                    vrr_cont[a * 10 + 0] += Va[a * 9 + 0];
                }
            }

            if (max_cd >= 1) {
                int m_lim = max_cd - 1;
                for (int a = lane; a < n_a; a += 32) {
                    const Comp6 ca = comps6[a];
                    for (int w = 0; w < 3; ++w) {
                        int sub_a = ca.sub[w];
                        int aw = (w == 0) ? ca.x : ((w == 1) ? ca.y : ca.z);
                        for (int m = 0; m <= m_lim; ++m) {
                            T val = (T)pcd.pa[w] * Va[a * 9 + m] + wq[w] * Va[a * 9 + m + 1];
                            if (sub_a >= 0) val += (T)aw * inv_2zeta * Va[sub_a * 9 + m + 1];
                            Vc1[(w * 84 + a) * 2 + m] = val;
                        }
                        if (lc <= 1) vrr_cont[a * 10 + 1 + w] += Vc1[(w * 84 + a) * 2 + 0];
                    }
                }
                __syncwarp();
            }

            if (max_cd >= 2) {
                for (int a = lane; a < n_a; a += 32) {
                    const Comp6 ca = comps6[a];
                    for (int kl = 0; kl < 6; ++kl) {
                        int w = D_K[kl], z = D_L[kl];
                        int sub_a = ca.sub[w];
                        int aw = (w == 0) ? ca.x : ((w == 1) ? ca.y : ca.z);
                        T val = (T)pcd.pa[w] * Vc1[(z * 84 + a) * 2 + 0]
                              + wq[w]          * Vc1[(z * 84 + a) * 2 + 1];
                        if (w == z) val += inv_2q * (Va[a * 9 + 0] - rho_over_q * Va[a * 9 + 1]);
                        if (sub_a >= 0) val += (T)aw * inv_2zeta * Vc1[(z * 84 + sub_a) * 2 + 1];
                        vrr_cont[a * 10 + 4 + kl] += val;
                    }
                }
            }
            __syncwarp();
        }
    }

    const T ab_vec[3] = {
        (T)(sh_a.center[0] - sh_b.center[0]),
        (T)(sh_a.center[1] - sh_b.center[1]),
        (T)(sh_a.center[2] - sh_b.center[2])
    };
    const T cd_vec[3] = {
        (T)(sh_c.center[0] - sh_d.center[0]),
        (T)(sh_c.center[1] - sh_d.center[1]),
        (T)(sh_c.center[2] - sh_d.center[2])
    };
    const int a_off = L_START[la], c_off = L_START[lc];
    const int bra_w = na * nb, ket_w = nc * nd;
    const int orig_bra_w = swap ? ket_w : bra_w;
    const int distinct = (i != j && k != l && (i != k || j != l)) ? 1 : 0;
    const int has_exch = (fabs(exx) > 1e-15) ? 1 : 0;
    const double half_c = 0.5 * exx;
    const int write_cache = (sizeof(T) == 8 && has_omega == 0 && (int)item.qi < raw_bra.cached_kets && eri_cache != nullptr) ? 1 : 0;
    const uint64_t cache_base = write_cache ? (raw_bra.cache_data_offset + pair_prefix[item.qi] * (uint64_t)orig_bra_w) : 0;

    for (int ab = lane; ab < bra_w; ab += 32) {
        int ia = ab / nb, ib = ab - ia * nb;
        double sab = sh_a.comp_scales[ia] * sh_b.comp_scales[ib];
        T bra_c[10];
        hrr_bra_L3_flat<10, T>(comps6, vrr_cont, a_off + ia, ib, lb, n_c, ab_vec, bra_c);

        if (write_cache) {
            for (int ic = 0; ic < nc; ++ic) {
                int c_idx = c_off + ic;
                double sabc = sab * sh_c.comp_scales[ic];
                for (int id = 0; id < nd; ++id) {
                    double val = sabc * sh_d.comp_scales[id] * (double)hrr_ket_L3_flat<T>(comps6, bra_c, c_idx, id, ld, cd_vec);
                    uint64_t flat = swap
                        ? ((uint64_t)(ic * nd + id) * (uint64_t)bra_w + (uint64_t)ab)
                        : (uint64_t)(ab * ket_w + ic * nd + id);
                    eri_cache[cache_base + flat] = val;
                }
            }
        }

        int mu0 = sh_a.ao_offset + ia, nu0 = sh_b.ao_offset + ib;
        if (distinct) {
            int mu_n = mu0 * n, nu_n = nu0 * n;
            if (mode == 0) {
                double p_mn2 = 2.0 * p_a[mu_n + nu0];
                double acc_mn = 0.0;
                for (int ic = 0; ic < nc; ++ic) {
                    int c_idx = c_off + ic;
                    int lam = sh_c.ao_offset + ic;
                    int lam_n = lam * n;
                    double sabc = sab * sh_c.comp_scales[ic];
                    if (!has_exch) {
                        for (int id = 0; id < nd; ++id) {
                            double val = sabc * sh_d.comp_scales[id] * (double)hrr_ket_L3_flat<T>(comps6, bra_c, c_idx, id, ld, cd_vec);
                            if (val != 0.0) {
                                int sig = sh_d.ao_offset + id;
                                acc_mn += val * p_a[lam_n + sig];
                                atomicAdd(&out_a[lam_n + sig], val * p_mn2);
                            }
                        }
                    } else {
                        double c_nl = half_c * p_a[nu_n + lam];
                        double c_ml = half_c * p_a[mu_n + lam];
                        double acc_ml = 0.0, acc_nl = 0.0;
                        for (int id = 0; id < nd; ++id) {
                            double val = sabc * sh_d.comp_scales[id] * (double)hrr_ket_L3_flat<T>(comps6, bra_c, c_idx, id, ld, cd_vec);
                            if (val != 0.0) {
                                int sig = sh_d.ao_offset + id;
                                acc_mn += val * p_a[lam_n + sig];
                                atomicAdd(&out_a[lam_n + sig], val * p_mn2);
                                acc_ml += val * p_a[nu_n + sig];
                                acc_nl += val * p_a[mu_n + sig];
                                atomicAdd(&out_a[mu_n + sig], -val * c_nl);
                                atomicAdd(&out_a[nu_n + sig], -val * c_ml);
                            }
                        }
                        if (acc_ml != 0.0) atomicAdd(&out_a[mu_n + lam], -half_c * acc_ml);
                        if (acc_nl != 0.0) atomicAdd(&out_a[nu_n + lam], -half_c * acc_nl);
                    }
                }
                if (acc_mn != 0.0) atomicAdd(&out_a[mu_n + nu0], 2.0 * acc_mn);
            } else if (mode == 1) {
                for (int ic = 0; ic < nc; ++ic) {
                    int c_idx = c_off + ic;
                    int lam = sh_c.ao_offset + ic;
                    double sabc = sab * sh_c.comp_scales[ic];
                    double p_nl = p_a[nu_n + lam], p_ml = p_a[mu_n + lam];
                    double acc_ml = 0.0, acc_nl = 0.0;
                    for (int id = 0; id < nd; ++id) {
                        double val = sabc * sh_d.comp_scales[id] * (double)hrr_ket_L3_flat<T>(comps6, bra_c, c_idx, id, ld, cd_vec);
                        if (val != 0.0) {
                            int sig = sh_d.ao_offset + id;
                            acc_ml += val * p_a[nu_n + sig];
                            acc_nl += val * p_a[mu_n + sig];
                            atomicAdd(&out_a[mu_n + sig], val * p_nl);
                            atomicAdd(&out_a[nu_n + sig], val * p_ml);
                        }
                    }
                    if (acc_ml != 0.0) atomicAdd(&out_a[mu_n + lam], acc_ml);
                    if (acc_nl != 0.0) atomicAdd(&out_a[nu_n + lam], acc_nl);
                }
            } else if (mode == 2) {
                for (int ic = 0; ic < nc; ++ic) {
                    int c_idx = c_off + ic;
                    int lam = sh_c.ao_offset + ic;
                    double sabc = sab * sh_c.comp_scales[ic];
                    double pa_nl = p_a[nu_n + lam], pa_ml = p_a[mu_n + lam];
                    double pb_nl = p_b[nu_n + lam], pb_ml = p_b[mu_n + lam];
                    double acc_a_ml = 0.0, acc_a_nl = 0.0, acc_b_ml = 0.0, acc_b_nl = 0.0;
                    for (int id = 0; id < nd; ++id) {
                        double val = sabc * sh_d.comp_scales[id] * (double)hrr_ket_L3_flat<T>(comps6, bra_c, c_idx, id, ld, cd_vec);
                        if (val != 0.0) {
                            int sig = sh_d.ao_offset + id;
                            acc_a_ml += val * p_a[nu_n + sig];
                            acc_a_nl += val * p_a[mu_n + sig];
                            atomicAdd(&out_a[mu_n + sig], val * pa_nl);
                            atomicAdd(&out_a[nu_n + sig], val * pa_ml);
                            acc_b_ml += val * p_b[nu_n + sig];
                            acc_b_nl += val * p_b[mu_n + sig];
                            atomicAdd(&out_b[mu_n + sig], val * pb_nl);
                            atomicAdd(&out_b[nu_n + sig], val * pb_ml);
                        }
                    }
                    if (acc_a_ml != 0.0) atomicAdd(&out_a[mu_n + lam], acc_a_ml);
                    if (acc_a_nl != 0.0) atomicAdd(&out_a[nu_n + lam], acc_a_nl);
                    if (acc_b_ml != 0.0) atomicAdd(&out_b[mu_n + lam], acc_b_ml);
                    if (acc_b_nl != 0.0) atomicAdd(&out_b[nu_n + lam], acc_b_nl);
                }
            } else {
                double pt_mn2 = 2.0 * (p_a[mu_n + nu0] + p_b[mu_n + nu0]);
                double acc_mn = 0.0;
                for (int ic = 0; ic < nc; ++ic) {
                    int c_idx = c_off + ic;
                    int lam = sh_c.ao_offset + ic;
                    int lam_n = lam * n;
                    double sabc = sab * sh_c.comp_scales[ic];
                    double ca_nl = exx * p_a[nu_n + lam], ca_ml = exx * p_a[mu_n + lam];
                    double cb_nl = exx * p_b[nu_n + lam], cb_ml = exx * p_b[mu_n + lam];
                    double acc_a_ml = 0.0, acc_a_nl = 0.0, acc_b_ml = 0.0, acc_b_nl = 0.0;
                    for (int id = 0; id < nd; ++id) {
                        double val = sabc * sh_d.comp_scales[id] * (double)hrr_ket_L3_flat<T>(comps6, bra_c, c_idx, id, ld, cd_vec);
                        if (val != 0.0) {
                            int sig = sh_d.ao_offset + id;
                            acc_mn += val * (p_a[lam_n + sig] + p_b[lam_n + sig]);
                            double j_ls = val * pt_mn2;
                            atomicAdd(&out_a[lam_n + sig], j_ls);
                            atomicAdd(&out_b[lam_n + sig], j_ls);
                            if (has_exch) {
                                acc_a_ml += val * p_a[nu_n + sig];
                                acc_a_nl += val * p_a[mu_n + sig];
                                atomicAdd(&out_a[mu_n + sig], -val * ca_nl);
                                atomicAdd(&out_a[nu_n + sig], -val * ca_ml);
                                acc_b_ml += val * p_b[nu_n + sig];
                                acc_b_nl += val * p_b[mu_n + sig];
                                atomicAdd(&out_b[mu_n + sig], -val * cb_nl);
                                atomicAdd(&out_b[nu_n + sig], -val * cb_ml);
                            }
                        }
                    }
                    if (has_exch) {
                        if (acc_a_ml != 0.0) atomicAdd(&out_a[mu_n + lam], -exx * acc_a_ml);
                        if (acc_a_nl != 0.0) atomicAdd(&out_a[nu_n + lam], -exx * acc_a_nl);
                        if (acc_b_ml != 0.0) atomicAdd(&out_b[mu_n + lam], -exx * acc_b_ml);
                        if (acc_b_nl != 0.0) atomicAdd(&out_b[nu_n + lam], -exx * acc_b_nl);
                    }
                }
                if (acc_mn != 0.0) {
                    double j_mn = 2.0 * acc_mn;
                    atomicAdd(&out_a[mu_n + nu0], j_mn);
                    atomicAdd(&out_b[mu_n + nu0], j_mn);
                }
            }
        } else {
            if (i == j && ib > ia) continue;
            for (int ic = 0; ic < nc; ++ic) {
                int c_idx = c_off + ic;
                int id_end = (k == l) ? (ic + 1) : nd;
                int lam0 = sh_c.ao_offset + ic;
                double sabc = sab * sh_c.comp_scales[ic];
                for (int id = 0; id < id_end; ++id) {
                    if (i == k && j == l && (ia < ic || (ia == ic && ib < id))) continue;
                    int sig0 = sh_d.ao_offset + id;
                    double val = sabc * sh_d.comp_scales[id] * (double)hrr_ket_L3_flat<T>(comps6, bra_c, c_idx, id, ld, cd_vec);
                    contract_quartet_element_canonical(val, mu0, nu0, lam0, sig0, n, mode, exx, p_a, p_b, out_a, out_b);
                }
            }
        }
    }
    __syncwarp();
    if (write_cache && lane == 0) {
        cache_valid[(size_t)raw_bra.cache_valid_offset + (size_t)item.qi] = 1;
    }
}

extern "C" __global__ void direct_eval_f_lowket_f64_kernel(
    const DirectShellGpu* __restrict__ shells,
    const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims,
    const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache,
    uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl,
    int count,
    int n,
    int mode,
    double exx,
    double omega,
    int has_omega,
    const double* __restrict__ d_boys_f64,
    const float* __restrict__ d_boys_f32,
    const Comp6* __restrict__ comps6,
    const double* __restrict__ p_a,
    const double* __restrict__ p_b,
    double* __restrict__ out_a,
    double* __restrict__ out_b
) {
    eval_f_lowket_impl<double>(shells, pairs, prims, pair_prefix, eri_cache, cache_valid, wl, count, n, mode, exx, omega, has_omega, d_boys_f64, d_boys_f32, comps6, p_a, p_b, out_a, out_b);
}

extern "C" __global__ void direct_eval_f_lowket_f32_kernel(
    const DirectShellGpu* __restrict__ shells,
    const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims,
    const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache,
    uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl,
    int count,
    int n,
    int mode,
    double exx,
    double omega,
    int has_omega,
    const double* __restrict__ d_boys_f64,
    const float* __restrict__ d_boys_f32,
    const Comp6* __restrict__ comps6,
    const double* __restrict__ p_a,
    const double* __restrict__ p_b,
    double* __restrict__ out_a,
    double* __restrict__ out_b
) {
    eval_f_lowket_impl<float>(shells, pairs, prims, pair_prefix, eri_cache, cache_valid, wl, count, n, mode, exx, omega, has_omega, d_boys_f64, d_boys_f32, comps6, p_a, p_b, out_a, out_b);
}

extern "C" __global__ void direct_eval_f_f64_kernel(
    const DirectShellGpu* __restrict__ shells,
    const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims,
    const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache,
    uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl,
    int count,
    int n,
    int mode,
    double exx,
    double omega,
    int has_omega,
    const double* __restrict__ d_boys_f64,
    const Comp6* __restrict__ comps6,
    double* __restrict__ f_vrr_scratch, // gridDim.x * 84 * 84 * 13
    const double* __restrict__ p_a,
    const double* __restrict__ p_b,
    double* __restrict__ out_a,
    double* __restrict__ out_b
) {
    extern __shared__ double vrr_cont[];
    const int tid = (int)threadIdx.x;
    double* V = f_vrr_scratch + (size_t)blockIdx.x * (size_t)(84 * 84 * 13);

    const int L_START[8] = {0, 1, 4, 10, 20, 35, 56, 84};

    for (int qid = (int)blockIdx.x; qid < count; qid += (int)gridDim.x) {
        const WorkItem item = wl[qid];
        const DirectShellPairGpu& bra = pairs[item.pi];
        const DirectShellPairGpu& ket = pairs[item.qi];
        const int i = bra.shell_i, j = bra.shell_j;
        const int k = ket.shell_i, l = ket.shell_j;
        const DirectShellGpu& sh_a = shells[i];
        const DirectShellGpu& sh_b = shells[j];
        const DirectShellGpu& sh_c = shells[k];
        const DirectShellGpu& sh_d = shells[l];
        const int la = sh_a.l, lb = sh_b.l, lc = sh_c.l, ld = sh_d.l;
        const int na = sh_a.n_funcs, nb = sh_b.n_funcs, nc = sh_c.n_funcs, nd = sh_d.n_funcs;
        const int max_ab = la + lb;
        const int max_cd = lc + ld;
        const int max_m = max_ab + max_cd;
        const int n_a = L_START[max_ab + 1];
        const int n_c = L_START[max_cd + 1];
        const size_t str_m = (size_t)(max_m + 1);
        const size_t str_cm = (size_t)n_c * str_m;

        for (int idx = tid; idx < n_a * 84; idx += (int)blockDim.x) {
            vrr_cont[idx] = 0.0;
        }
        __syncthreads();

        const double two_pi25 = 34.986836655249725693;
        for (int pab_i = 0; pab_i < bra.n_prim_pairs; ++pab_i) {
            const DirectPrimPairGpu& pab = prims[bra.prim_pair_start + pab_i];
            const double p = pab.gamma;
            const double inv_2p = 0.5 / p;
            for (int pcd_i = 0; pcd_i < ket.n_prim_pairs; ++pcd_i) {
                const DirectPrimPairGpu& pcd = prims[ket.prim_pair_start + pcd_i];
                const double q = pcd.gamma;
                const double inv_2q = 0.5 / q;
                const double zeta = p + q;
                const double inv_zeta = 1.0 / zeta;
                const double inv_2zeta = 0.5 * inv_zeta;
                const double rho = p * q * inv_zeta;
                const double w0 = (p * pab.p[0] + q * pcd.p[0]) * inv_zeta;
                const double w1 = (p * pab.p[1] + q * pcd.p[1]) * inv_zeta;
                const double w2 = (p * pab.p[2] + q * pcd.p[2]) * inv_zeta;
                const double wp[3] = {w0 - pab.p[0], w1 - pab.p[1], w2 - pab.p[2]};
                const double wq[3] = {w0 - pcd.p[0], w1 - pcd.p[1], w2 - pcd.p[2]};
                const double dx = pab.p[0] - pcd.p[0];
                const double dy = pab.p[1] - pcd.p[1];
                const double dz = pab.p[2] - pcd.p[2];
                const double pq2 = dx * dx + dy * dy + dz * dz;
                const double rho_over_p = rho / p;
                const double rho_over_q = rho / q;
                const double scale = two_pi25 / (p * q * sqrt(zeta)) * pab.kab_w * pcd.kab_w;

                if (tid == 0) {
                    double boys[13];
                    boys_batch_table_f64(max_m, rho, pq2, omega, has_omega, d_boys_f64, boys);
                    for (int m = 0; m <= max_m; ++m) V[m] = scale * boys[m];
                }
                __syncthreads();

                // Bra VRR: c = 0, |a| = 1..max_ab
                for (int la_cur = 1; la_cur <= max_ab; ++la_cur) {
                    int a_beg = L_START[la_cur], a_end = L_START[la_cur + 1];
                    for (int a = a_beg + tid; a < a_end; a += (int)blockDim.x) {
                        const Comp6 ca = comps6[a];
                        int u = ca.axis, i1 = ca.idx1, i2 = ca.idx2, nk = ca.n_k;
                        for (int m = 0; m <= max_m - la_cur; ++m) {
                            double val = pab.pa[u] * V[(size_t)i1 * str_cm + m]
                                       + wp[u]     * V[(size_t)i1 * str_cm + m + 1];
                            if (nk > 0) {
                                val += (double)nk * inv_2p * (V[(size_t)i2 * str_cm + m]
                                    - rho_over_p * V[(size_t)i2 * str_cm + m + 1]);
                            }
                            V[(size_t)a * str_cm + m] = val;
                        }
                    }
                    __syncthreads();
                }

                // Ket VRR: |c| = 1..max_cd across all (a, c)
                for (int lc_cur = 1; lc_cur <= max_cd; ++lc_cur) {
                    int c_beg = L_START[lc_cur], c_end = L_START[lc_cur + 1];
                    int n_c_lvl = c_end - c_beg;
                    int total_ac = n_a * n_c_lvl;
                    for (int ac = tid; ac < total_ac; ac += (int)blockDim.x) {
                        int a = ac / n_c_lvl;
                        int c = c_beg + (ac - a * n_c_lvl);
                        const Comp6 ca = comps6[a];
                        const Comp6 cc = comps6[c];
                        int w = cc.axis, c1 = cc.idx1, c2 = cc.idx2, nk = cc.n_k;
                        int sub_a = ca.sub[w];
                        int aw = (w == 0) ? ca.x : ((w == 1) ? ca.y : ca.z);
                        int m_top = max_m - ca.L - lc_cur;
                        for (int m = 0; m <= m_top; ++m) {
                            double val = pcd.pa[w] * V[(size_t)a * str_cm + (size_t)c1 * str_m + m]
                                       + wq[w]     * V[(size_t)a * str_cm + (size_t)c1 * str_m + m + 1];
                            if (nk > 0) {
                                val += (double)nk * inv_2q * (V[(size_t)a * str_cm + (size_t)c2 * str_m + m]
                                    - rho_over_q * V[(size_t)a * str_cm + (size_t)c2 * str_m + m + 1]);
                            }
                            if (sub_a >= 0) {
                                val += (double)aw * inv_2zeta * V[(size_t)sub_a * str_cm + (size_t)c1 * str_m + m + 1];
                            }
                            V[(size_t)a * str_cm + (size_t)c * str_m + m] = val;
                        }
                    }
                    __syncthreads();
                }

                // Accumulate m = 0 into vrr_cont
                for (int idx = tid; idx < n_a * n_c; idx += (int)blockDim.x) {
                    int a = idx / n_c;
                    int c = idx - a * n_c;
                    vrr_cont[a * 84 + c] += V[(size_t)a * str_cm + (size_t)c * str_m];
                }
                __syncthreads();
            }
        }

        const double ab_vec[3] = {
            sh_a.center[0] - sh_b.center[0],
            sh_a.center[1] - sh_b.center[1],
            sh_a.center[2] - sh_b.center[2]
        };
        const double cd_vec[3] = {
            sh_c.center[0] - sh_d.center[0],
            sh_c.center[1] - sh_d.center[1],
            sh_c.center[2] - sh_d.center[2]
        };
        const int a_off = L_START[la];
        const int c_off = L_START[lc];
        const int bra_w = na * nb, ket_w = nc * nd;
        const int distinct = (i != j && k != l && (i != k || j != l)) ? 1 : 0;
        const int has_exch = (fabs(exx) > 1e-15) ? 1 : 0;
        const double half_c = 0.5 * exx;
        const int write_cache = (has_omega == 0 && (int)item.qi < bra.cached_kets && eri_cache != nullptr) ? 1 : 0;
        const uint64_t cache_base = write_cache ? (bra.cache_data_offset + pair_prefix[item.qi] * (uint64_t)bra_w) : 0;

        for (int ab = tid; ab < bra_w; ab += (int)blockDim.x) {
            int ia = ab / nb, ib = ab - ia * nb;
            double sab = sh_a.comp_scales[ia] * sh_b.comp_scales[ib];
            double bra_c[84];
            hrr_bra_L3_flat<84>(comps6, vrr_cont, a_off + ia, ib, lb, n_c, ab_vec, bra_c);

            if (write_cache) {
                for (int ic = 0; ic < nc; ++ic) {
                    int c_idx = c_off + ic;
                    double sabc = sab * sh_c.comp_scales[ic];
                    for (int id = 0; id < nd; ++id) {
                        double val = sabc * sh_d.comp_scales[id] * hrr_ket_L3_flat(comps6, bra_c, c_idx, id, ld, cd_vec);
                        eri_cache[cache_base + (uint64_t)(ab * ket_w + ic * nd + id)] = val;
                    }
                }
            }

            int mu0 = sh_a.ao_offset + ia, nu0 = sh_b.ao_offset + ib;
            if (distinct) {
                int mu_n = mu0 * n, nu_n = nu0 * n;
                if (mode == 0) {
                    double p_mn2 = 2.0 * p_a[mu_n + nu0];
                    double acc_mn = 0.0;
                    for (int ic = 0; ic < nc; ++ic) {
                        int c_idx = c_off + ic;
                        int lam = sh_c.ao_offset + ic;
                        int lam_n = lam * n;
                        double sabc = sab * sh_c.comp_scales[ic];
                        if (!has_exch) {
                            for (int id = 0; id < nd; ++id) {
                                double val = sabc * sh_d.comp_scales[id] * hrr_ket_L3_flat(comps6, bra_c, c_idx, id, ld, cd_vec);
                                if (val != 0.0) {
                                    int sig = sh_d.ao_offset + id;
                                    acc_mn += val * p_a[lam_n + sig];
                                    atomicAdd(&out_a[lam_n + sig], val * p_mn2);
                                }
                            }
                        } else {
                            double c_nl = half_c * p_a[nu_n + lam];
                            double c_ml = half_c * p_a[mu_n + lam];
                            double acc_ml = 0.0, acc_nl = 0.0;
                            for (int id = 0; id < nd; ++id) {
                                double val = sabc * sh_d.comp_scales[id] * hrr_ket_L3_flat(comps6, bra_c, c_idx, id, ld, cd_vec);
                                if (val != 0.0) {
                                    int sig = sh_d.ao_offset + id;
                                    acc_mn += val * p_a[lam_n + sig];
                                    atomicAdd(&out_a[lam_n + sig], val * p_mn2);
                                    acc_ml += val * p_a[nu_n + sig];
                                    acc_nl += val * p_a[mu_n + sig];
                                    atomicAdd(&out_a[mu_n + sig], -val * c_nl);
                                    atomicAdd(&out_a[nu_n + sig], -val * c_ml);
                                }
                            }
                            if (acc_ml != 0.0) atomicAdd(&out_a[mu_n + lam], -half_c * acc_ml);
                            if (acc_nl != 0.0) atomicAdd(&out_a[nu_n + lam], -half_c * acc_nl);
                        }
                    }
                    if (acc_mn != 0.0) atomicAdd(&out_a[mu_n + nu0], 2.0 * acc_mn);
                } else if (mode == 1) {
                    for (int ic = 0; ic < nc; ++ic) {
                        int c_idx = c_off + ic;
                        int lam = sh_c.ao_offset + ic;
                        double sabc = sab * sh_c.comp_scales[ic];
                        double p_nl = p_a[nu_n + lam], p_ml = p_a[mu_n + lam];
                        double acc_ml = 0.0, acc_nl = 0.0;
                        for (int id = 0; id < nd; ++id) {
                            double val = sabc * sh_d.comp_scales[id] * hrr_ket_L3_flat(comps6, bra_c, c_idx, id, ld, cd_vec);
                            if (val != 0.0) {
                                int sig = sh_d.ao_offset + id;
                                acc_ml += val * p_a[nu_n + sig];
                                acc_nl += val * p_a[mu_n + sig];
                                atomicAdd(&out_a[mu_n + sig], val * p_nl);
                                atomicAdd(&out_a[nu_n + sig], val * p_ml);
                            }
                        }
                        if (acc_ml != 0.0) atomicAdd(&out_a[mu_n + lam], acc_ml);
                        if (acc_nl != 0.0) atomicAdd(&out_a[nu_n + lam], acc_nl);
                    }
                } else if (mode == 2) {
                    for (int ic = 0; ic < nc; ++ic) {
                        int c_idx = c_off + ic;
                        int lam = sh_c.ao_offset + ic;
                        double sabc = sab * sh_c.comp_scales[ic];
                        double pa_nl = p_a[nu_n + lam], pa_ml = p_a[mu_n + lam];
                        double pb_nl = p_b[nu_n + lam], pb_ml = p_b[mu_n + lam];
                        double acc_a_ml = 0.0, acc_a_nl = 0.0, acc_b_ml = 0.0, acc_b_nl = 0.0;
                        for (int id = 0; id < nd; ++id) {
                            double val = sabc * sh_d.comp_scales[id] * hrr_ket_L3_flat(comps6, bra_c, c_idx, id, ld, cd_vec);
                            if (val != 0.0) {
                                int sig = sh_d.ao_offset + id;
                                acc_a_ml += val * p_a[nu_n + sig];
                                acc_a_nl += val * p_a[mu_n + sig];
                                atomicAdd(&out_a[mu_n + sig], val * pa_nl);
                                atomicAdd(&out_a[nu_n + sig], val * pa_ml);
                                acc_b_ml += val * p_b[nu_n + sig];
                                acc_b_nl += val * p_b[mu_n + sig];
                                atomicAdd(&out_b[mu_n + sig], val * pb_nl);
                                atomicAdd(&out_b[nu_n + sig], val * pb_ml);
                            }
                        }
                        if (acc_a_ml != 0.0) atomicAdd(&out_a[mu_n + lam], acc_a_ml);
                        if (acc_a_nl != 0.0) atomicAdd(&out_a[nu_n + lam], acc_a_nl);
                        if (acc_b_ml != 0.0) atomicAdd(&out_b[mu_n + lam], acc_b_ml);
                        if (acc_b_nl != 0.0) atomicAdd(&out_b[nu_n + lam], acc_b_nl);
                    }
                } else {
                    double pt_mn2 = 2.0 * (p_a[mu_n + nu0] + p_b[mu_n + nu0]);
                    double acc_mn = 0.0;
                    for (int ic = 0; ic < nc; ++ic) {
                        int c_idx = c_off + ic;
                        int lam = sh_c.ao_offset + ic;
                        int lam_n = lam * n;
                        double sabc = sab * sh_c.comp_scales[ic];
                        double ca_nl = exx * p_a[nu_n + lam], ca_ml = exx * p_a[mu_n + lam];
                        double cb_nl = exx * p_b[nu_n + lam], cb_ml = exx * p_b[mu_n + lam];
                        double acc_a_ml = 0.0, acc_a_nl = 0.0, acc_b_ml = 0.0, acc_b_nl = 0.0;
                        for (int id = 0; id < nd; ++id) {
                            double val = sabc * sh_d.comp_scales[id] * hrr_ket_L3_flat(comps6, bra_c, c_idx, id, ld, cd_vec);
                            if (val != 0.0) {
                                int sig = sh_d.ao_offset + id;
                                acc_mn += val * (p_a[lam_n + sig] + p_b[lam_n + sig]);
                                double j_ls = val * pt_mn2;
                                atomicAdd(&out_a[lam_n + sig], j_ls);
                                atomicAdd(&out_b[lam_n + sig], j_ls);
                                if (has_exch) {
                                    acc_a_ml += val * p_a[nu_n + sig];
                                    acc_a_nl += val * p_a[mu_n + sig];
                                    atomicAdd(&out_a[mu_n + sig], -val * ca_nl);
                                    atomicAdd(&out_a[nu_n + sig], -val * ca_ml);
                                    acc_b_ml += val * p_b[nu_n + sig];
                                    acc_b_nl += val * p_b[mu_n + sig];
                                    atomicAdd(&out_b[mu_n + sig], -val * cb_nl);
                                    atomicAdd(&out_b[nu_n + sig], -val * cb_ml);
                                }
                            }
                        }
                        if (has_exch) {
                            if (acc_a_ml != 0.0) atomicAdd(&out_a[mu_n + lam], -exx * acc_a_ml);
                            if (acc_a_nl != 0.0) atomicAdd(&out_a[nu_n + lam], -exx * acc_a_nl);
                            if (acc_b_ml != 0.0) atomicAdd(&out_b[mu_n + lam], -exx * acc_b_ml);
                            if (acc_b_nl != 0.0) atomicAdd(&out_b[nu_n + lam], -exx * acc_b_nl);
                        }
                    }
                    if (acc_mn != 0.0) {
                        double j_mn = 2.0 * acc_mn;
                        atomicAdd(&out_a[mu_n + nu0], j_mn);
                        atomicAdd(&out_b[mu_n + nu0], j_mn);
                    }
                }
            } else {
                if (i == j && ib > ia) continue;
                for (int ic = 0; ic < nc; ++ic) {
                    int c_idx = c_off + ic;
                    int id_end = (k == l) ? (ic + 1) : nd;
                    int lam0 = sh_c.ao_offset + ic;
                    double sabc = sab * sh_c.comp_scales[ic];
                    for (int id = 0; id < id_end; ++id) {
                        if (i == k && j == l && (ia < ic || (ia == ic && ib < id))) continue;
                        int sig0 = sh_d.ao_offset + id;
                        double val = sabc * sh_d.comp_scales[id] * hrr_ket_L3_flat(comps6, bra_c, c_idx, id, ld, cd_vec);
                        contract_quartet_element_canonical(val, mu0, nu0, lam0, sig0, n, mode, exx, p_a, p_b, out_a, out_b);
                    }
                }
            }
        }
        __syncthreads();
        if (write_cache && tid == 0) {
            cache_valid[(size_t)bra.cache_valid_offset + (size_t)item.qi] = 1;
        }
        __syncthreads();
    }
}

// ============================================================================
// Batched TD-DFT Response Contraction Kernels (mode == 4 / TD_BATCH)
// ============================================================================

__device__ __forceinline__ void contract_quartet_element_td_canonical(
    double val,
    int mu0, int nu0, int lam0, int sig0,
    int n,
    int b_sym, int b_anti,
    int do_j, int do_k_sym, int do_k_anti,
    const double* __restrict__ d_sym,
    const double* __restrict__ d_anti,
    double* __restrict__ out_j,
    double* __restrict__ out_ks,
    double* __restrict__ out_ka
) {
    if (val == 0.0) return;
    int mu = (mu0 <= nu0) ? mu0 : nu0;
    int nu = (mu0 <= nu0) ? nu0 : mu0;
    int lam = (lam0 <= sig0) ? lam0 : sig0;
    int sig = (lam0 <= sig0) ? sig0 : lam0;
    double s1 = (mu == nu) ? 2.0 : 1.0;
    double s2 = (lam == sig) ? 2.0 : 1.0;
    double s3 = (mu == lam && nu == sig) ? 2.0 : 1.0;
    double v = val / (s1 * s2 * s3);

    size_t nn = (size_t)n * (size_t)n;
    size_t idx_mn = (size_t)mu * (size_t)n + (size_t)nu;
    size_t idx_ls = (size_t)lam * (size_t)n + (size_t)sig;
    size_t idx_ml = (size_t)mu * (size_t)n + (size_t)lam;
    size_t idx_nl = (size_t)nu * (size_t)n + (size_t)lam;
    size_t idx_ms = (size_t)mu * (size_t)n + (size_t)sig;
    size_t idx_ns = (size_t)nu * (size_t)n + (size_t)sig;

    if (do_j || do_k_sym) {
        for (int b = 0; b < b_sym; ++b) {
            const double* ds = d_sym + (size_t)b * nn;
            if (do_j) {
                double* oj = out_j + (size_t)b * nn;
                atomicAdd(&oj[idx_mn], 2.0 * v * ds[idx_ls]);
                atomicAdd(&oj[idx_ls], 2.0 * v * ds[idx_mn]);
            }
            if (do_k_sym) {
                double* oks = out_ks + (size_t)b * nn;
                atomicAdd(&oks[idx_ml], v * ds[idx_ns]);
                atomicAdd(&oks[idx_nl], v * ds[idx_ms]);
                atomicAdd(&oks[idx_ms], v * ds[idx_nl]);
                atomicAdd(&oks[idx_ns], v * ds[idx_ml]);
            }
        }
    }
    if (do_k_anti) {
        for (int b = 0; b < b_anti; ++b) {
            const double* da = d_anti + (size_t)b * nn;
            double* oka = out_ka + (size_t)b * nn;
            atomicAdd(&oka[idx_ml], v * da[idx_ns]);
            atomicAdd(&oka[idx_nl], v * da[idx_ms]);
            atomicAdd(&oka[idx_ms], v * da[idx_nl]);
            atomicAdd(&oka[idx_ns], v * da[idx_ml]);
        }
    }
}

extern "C" __global__ void direct_contract_cached_td_kernel(
    const DirectShellGpu* __restrict__ shells,
    const DirectShellPairGpu* __restrict__ pairs,
    const uint64_t* __restrict__ pair_prefix,
    const double* __restrict__ eri_cache,
    const WorkItem* __restrict__ wl_hit,
    int n_hit,
    int n,
    int b_sym, int b_anti,
    int do_j, int do_k_sym, int do_k_anti,
    const double* __restrict__ d_sym,
    const double* __restrict__ d_anti,
    double* __restrict__ out_j,
    double* __restrict__ out_ks,
    double* __restrict__ out_ka
) {
    int warp_id = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    int lane = (int)(threadIdx.x & 31);
    if (warp_id >= n_hit) return;

    const WorkItem item = wl_hit[warp_id];
    const DirectShellPairGpu& bra = pairs[item.pi];
    const DirectShellPairGpu& ket = pairs[item.qi];
    const int i = bra.shell_i, j = bra.shell_j;
    const int k = ket.shell_i, l = ket.shell_j;
    const DirectShellGpu& sh_a = shells[i];
    const DirectShellGpu& sh_b = shells[j];
    const DirectShellGpu& sh_c = shells[k];
    const DirectShellGpu& sh_d = shells[l];
    const int na = sh_a.n_funcs, nb = sh_b.n_funcs;
    const int nc = sh_c.n_funcs, nd = sh_d.n_funcs;
    const int bra_w = na * nb;
    const int ket_w = nc * nd;
    const double* blk = eri_cache + bra.cache_data_offset + pair_prefix[item.qi] * (uint64_t)bra_w;
    const int distinct = (i != j && k != l && (i != k || j != l)) ? 1 : 0;
    const size_t nn = (size_t)n * (size_t)n;

    if (distinct) {
        for (int ab = lane; ab < bra_w; ab += 32) {
            int ia = ab / nb;
            int ib = ab - ia * nb;
            int mu = sh_a.ao_offset + ia;
            int nu = sh_b.ao_offset + ib;
            size_t mu_n = (size_t)mu * (size_t)n;
            size_t nu_n = (size_t)nu * (size_t)n;
            const double* row = blk + ab * ket_w;

            if (do_j || do_k_sym) {
                for (int b0 = 0; b0 < b_sym; b0 += 4) {
                    int bt = (b_sym - b0 < 4) ? (b_sym - b0) : 4;
                    double d_mn2[4];
                    double acc_mn[4];
                    for (int t = 0; t < bt; ++t) {
                        const double* ds = d_sym + (size_t)(b0 + t) * nn;
                        d_mn2[t] = do_j ? (2.0 * ds[mu_n + nu]) : 0.0;
                        acc_mn[t] = 0.0;
                    }
                    for (int ic = 0; ic < nc; ++ic) {
                        int lam = sh_c.ao_offset + ic;
                        size_t lam_n = (size_t)lam * (size_t)n;
                        double d_nl[4], d_ml[4], acc_ml[4], acc_nl[4];
                        for (int t = 0; t < bt; ++t) {
                            const double* ds = d_sym + (size_t)(b0 + t) * nn;
                            d_nl[t] = do_k_sym ? ds[nu_n + lam] : 0.0;
                            d_ml[t] = do_k_sym ? ds[mu_n + lam] : 0.0;
                            acc_ml[t] = 0.0;
                            acc_nl[t] = 0.0;
                        }
                        for (int id = 0; id < nd; ++id) {
                            double v = row[ic * nd + id];
                            if (v == 0.0) continue;
                            int sig = sh_d.ao_offset + id;
                            for (int t = 0; t < bt; ++t) {
                                const double* ds = d_sym + (size_t)(b0 + t) * nn;
                                if (do_j) {
                                    double* oj = out_j + (size_t)(b0 + t) * nn;
                                    acc_mn[t] += v * ds[lam_n + sig];
                                    atomicAdd(&oj[lam_n + sig], v * d_mn2[t]);
                                }
                                if (do_k_sym) {
                                    double* oks = out_ks + (size_t)(b0 + t) * nn;
                                    acc_ml[t] += v * ds[nu_n + sig];
                                    acc_nl[t] += v * ds[mu_n + sig];
                                    atomicAdd(&oks[mu_n + sig], v * d_nl[t]);
                                    atomicAdd(&oks[nu_n + sig], v * d_ml[t]);
                                }
                            }
                        }
                        if (do_k_sym) {
                            for (int t = 0; t < bt; ++t) {
                                double* oks = out_ks + (size_t)(b0 + t) * nn;
                                if (acc_ml[t] != 0.0) atomicAdd(&oks[mu_n + lam], acc_ml[t]);
                                if (acc_nl[t] != 0.0) atomicAdd(&oks[nu_n + lam], acc_nl[t]);
                            }
                        }
                    }
                    if (do_j) {
                        for (int t = 0; t < bt; ++t) {
                            if (acc_mn[t] != 0.0) {
                                double* oj = out_j + (size_t)(b0 + t) * nn;
                                atomicAdd(&oj[mu_n + nu], 2.0 * acc_mn[t]);
                            }
                        }
                    }
                }
            }

            if (do_k_anti) {
                for (int b0 = 0; b0 < b_anti; b0 += 4) {
                    int bt = (b_anti - b0 < 4) ? (b_anti - b0) : 4;
                    for (int ic = 0; ic < nc; ++ic) {
                        int lam = sh_c.ao_offset + ic;
                        double d_nl[4], d_ml[4], acc_ml[4], acc_nl[4];
                        for (int t = 0; t < bt; ++t) {
                            const double* da = d_anti + (size_t)(b0 + t) * nn;
                            d_nl[t] = da[nu_n + lam];
                            d_ml[t] = da[mu_n + lam];
                            acc_ml[t] = 0.0;
                            acc_nl[t] = 0.0;
                        }
                        for (int id = 0; id < nd; ++id) {
                            double v = row[ic * nd + id];
                            if (v == 0.0) continue;
                            int sig = sh_d.ao_offset + id;
                            for (int t = 0; t < bt; ++t) {
                                const double* da = d_anti + (size_t)(b0 + t) * nn;
                                double* oka = out_ka + (size_t)(b0 + t) * nn;
                                acc_ml[t] += v * da[nu_n + sig];
                                acc_nl[t] += v * da[mu_n + sig];
                                atomicAdd(&oka[mu_n + sig], v * d_nl[t]);
                                atomicAdd(&oka[nu_n + sig], v * d_ml[t]);
                            }
                        }
                        for (int t = 0; t < bt; ++t) {
                            double* oka = out_ka + (size_t)(b0 + t) * nn;
                            if (acc_ml[t] != 0.0) atomicAdd(&oka[mu_n + lam], acc_ml[t]);
                            if (acc_nl[t] != 0.0) atomicAdd(&oka[nu_n + lam], acc_nl[t]);
                        }
                    }
                }
            }
        }
    } else {
        for (int ab = lane; ab < bra_w; ab += 32) {
            int ia = ab / nb;
            int ib = ab - ia * nb;
            if (i == j && ib > ia) continue;
            int mu0 = sh_a.ao_offset + ia;
            int nu0 = sh_b.ao_offset + ib;
            const double* row = blk + ab * ket_w;
            for (int ic = 0; ic < nc; ++ic) {
                int id_end = (k == l) ? (ic + 1) : nd;
                int lam0 = sh_c.ao_offset + ic;
                for (int id = 0; id < id_end; ++id) {
                    if (i == k && j == l && (ia < ic || (ia == ic && ib < id))) continue;
                    int sig0 = sh_d.ao_offset + id;
                    double val = row[ic * nd + id];
                    contract_quartet_element_td_canonical(
                        val, mu0, nu0, lam0, sig0, n,
                        b_sym, b_anti, do_j, do_k_sym, do_k_anti,
                        d_sym, d_anti, out_j, out_ks, out_ka
                    );
                }
            }
        }
    }
}

template <typename T>
__device__ __forceinline__ void eval_ssss_td_impl(
    const DirectShellGpu* __restrict__ shells,
    const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims,
    const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache,
    uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl,
    int count,
    int n,
    int b_sym, int b_anti,
    int do_j, int do_k_sym, int do_k_anti,
    double omega,
    int has_omega,
    const double* __restrict__ d_boys_f64,
    const float* __restrict__ d_boys_f32,
    const double* __restrict__ d_sym,
    const double* __restrict__ d_anti,
    double* __restrict__ out_j,
    double* __restrict__ out_ks,
    double* __restrict__ out_ka
) {
    int qid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (qid >= count) return;
    const WorkItem item = wl[qid];
    const DirectShellPairGpu& bra = pairs[item.pi];
    const DirectShellPairGpu& ket = pairs[item.qi];
    const int i = bra.shell_i, j = bra.shell_j;
    const int k = ket.shell_i, l = ket.shell_j;
    const DirectShellGpu& sh_a = shells[i];
    const DirectShellGpu& sh_b = shells[j];
    const DirectShellGpu& sh_c = shells[k];
    const DirectShellGpu& sh_d = shells[l];

    const T two_pi25 = (T)34.986836655249725693;
    const T s_norm = (T)(sh_a.comp_scales[0] * sh_b.comp_scales[0] * sh_c.comp_scales[0] * sh_d.comp_scales[0]);
    T sum = (T)0.0;

    for (int pab_i = 0; pab_i < bra.n_prim_pairs; ++pab_i) {
        const DirectPrimPairGpu& pab = prims[bra.prim_pair_start + pab_i];
        const T p = (T)pab.gamma;
        for (int pcd_i = 0; pcd_i < ket.n_prim_pairs; ++pcd_i) {
            const DirectPrimPairGpu& pcd = prims[ket.prim_pair_start + pcd_i];
            const T q = (T)pcd.gamma;
            const T zeta = p + q;
            const T rho = p * q / zeta;
            const T dx = (T)pab.p[0] - (T)pcd.p[0];
            const T dy = (T)pab.p[1] - (T)pcd.p[1];
            const T dz = (T)pab.p[2] - (T)pcd.p[2];
            const T pq2 = dx * dx + dy * dy + dz * dz;
            T b0[1];
            if constexpr (sizeof(T) == 8) {
                boys_batch_table_f64(0, rho, pq2, omega, has_omega, d_boys_f64, b0);
            } else {
                boys_batch_table_f32(0, rho, pq2, (float)omega, has_omega, d_boys_f32, b0);
            }
            const T pref = two_pi25 / (p * q * sqrt(zeta)) * (T)pab.kab_w * (T)pcd.kab_w;
            sum += pref * b0[0];
        }
    }
    const double val = (double)(s_norm * sum);
    if (sizeof(T) == 8 && has_omega == 0 && (int)item.qi < bra.cached_kets && eri_cache != nullptr) {
        eri_cache[bra.cache_data_offset + pair_prefix[item.qi]] = val;
        cache_valid[(size_t)bra.cache_valid_offset + (size_t)item.qi] = 1;
    }
    if (val == 0.0) return;

    const int mu0 = sh_a.ao_offset, nu0 = sh_b.ao_offset;
    const int lam0 = sh_c.ao_offset, sig0 = sh_d.ao_offset;
    if (i != j && k != l && (i != k || j != l)) {
        const size_t nn = (size_t)n * (size_t)n;
        const size_t idx_mn = (size_t)mu0 * (size_t)n + (size_t)nu0;
        const size_t idx_ls = (size_t)lam0 * (size_t)n + (size_t)sig0;
        const size_t idx_ml = (size_t)mu0 * (size_t)n + (size_t)lam0;
        const size_t idx_nl = (size_t)nu0 * (size_t)n + (size_t)lam0;
        const size_t idx_ms = (size_t)mu0 * (size_t)n + (size_t)sig0;
        const size_t idx_ns = (size_t)nu0 * (size_t)n + (size_t)sig0;

        if (do_j || do_k_sym) {
            for (int b = 0; b < b_sym; ++b) {
                const double* ds = d_sym + (size_t)b * nn;
                if (do_j) {
                    double* oj = out_j + (size_t)b * nn;
                    atomicAdd(&oj[idx_mn], 2.0 * val * ds[idx_ls]);
                    atomicAdd(&oj[idx_ls], 2.0 * val * ds[idx_mn]);
                }
                if (do_k_sym) {
                    double* oks = out_ks + (size_t)b * nn;
                    atomicAdd(&oks[idx_ml], val * ds[idx_ns]);
                    atomicAdd(&oks[idx_nl], val * ds[idx_ms]);
                    atomicAdd(&oks[idx_ms], val * ds[idx_nl]);
                    atomicAdd(&oks[idx_ns], val * ds[idx_ml]);
                }
            }
        }
        if (do_k_anti) {
            for (int b = 0; b < b_anti; ++b) {
                const double* da = d_anti + (size_t)b * nn;
                double* oka = out_ka + (size_t)b * nn;
                atomicAdd(&oka[idx_ml], val * da[idx_ns]);
                atomicAdd(&oka[idx_nl], val * da[idx_ms]);
                atomicAdd(&oka[idx_ms], val * da[idx_nl]);
                atomicAdd(&oka[idx_ns], val * da[idx_ml]);
            }
        }
    } else {
        contract_quartet_element_td_canonical(
            val, mu0, nu0, lam0, sig0, n,
            b_sym, b_anti, do_j, do_k_sym, do_k_anti,
            d_sym, d_anti, out_j, out_ks, out_ka
        );
    }
}

extern "C" __global__ void direct_eval_ssss_td_f64_kernel(
    const DirectShellGpu* __restrict__ shells, const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims, const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache, uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl, int count, int n,
    int b_sym, int b_anti, int do_j, int do_k_sym, int do_k_anti,
    double omega, int has_omega,
    const double* __restrict__ d_boys_f64, const float* __restrict__ d_boys_f32,
    const double* __restrict__ d_sym, const double* __restrict__ d_anti,
    double* __restrict__ out_j, double* __restrict__ out_ks, double* __restrict__ out_ka
) {
    eval_ssss_td_impl<double>(
        shells, pairs, prims, pair_prefix, eri_cache, cache_valid, wl, count, n,
        b_sym, b_anti, do_j, do_k_sym, do_k_anti, omega, has_omega, d_boys_f64, d_boys_f32,
        d_sym, d_anti, out_j, out_ks, out_ka
    );
}

extern "C" __global__ void direct_eval_ssss_td_f32_kernel(
    const DirectShellGpu* __restrict__ shells, const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims, const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache, uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl, int count, int n,
    int b_sym, int b_anti, int do_j, int do_k_sym, int do_k_anti,
    double omega, int has_omega,
    const double* __restrict__ d_boys_f64, const float* __restrict__ d_boys_f32,
    const double* __restrict__ d_sym, const double* __restrict__ d_anti,
    double* __restrict__ out_j, double* __restrict__ out_ks, double* __restrict__ out_ka
) {
    eval_ssss_td_impl<float>(
        shells, pairs, prims, pair_prefix, eri_cache, cache_valid, wl, count, n,
        b_sym, b_anti, do_j, do_k_sym, do_k_anti, omega, has_omega, d_boys_f64, d_boys_f32,
        d_sym, d_anti, out_j, out_ks, out_ka
    );
}

template <typename T>
__device__ __forceinline__ void eval_sp_low_td_impl(
    const DirectShellGpu* __restrict__ shells,
    const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims,
    const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache,
    uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl,
    int count,
    int n,
    int b_sym, int b_anti,
    int do_j, int do_k_sym, int do_k_anti,
    double omega,
    int has_omega,
    const double* __restrict__ d_boys_f64,
    const float* __restrict__ d_boys_f32,
    const double* __restrict__ d_sym,
    const double* __restrict__ d_anti,
    double* __restrict__ out_j,
    double* __restrict__ out_ks,
    double* __restrict__ out_ka
) {
    int qid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (qid >= count) return;
    const WorkItem item = wl[qid];
    const DirectShellPairGpu& bra = pairs[item.pi];
    const DirectShellPairGpu& ket = pairs[item.qi];
    const int i = bra.shell_i, j = bra.shell_j;
    const int k = ket.shell_i, l = ket.shell_j;
    const DirectShellGpu& sh_a = shells[i];
    const DirectShellGpu& sh_b = shells[j];
    const DirectShellGpu& sh_c = shells[k];
    const DirectShellGpu& sh_d = shells[l];
    const int la = sh_a.l, lb = sh_b.l, lc = sh_c.l, ld = sh_d.l;
    const int na = sh_a.n_funcs, nb = sh_b.n_funcs, nc = sh_c.n_funcs, nd = sh_d.n_funcs;
    const int max_ab = la + lb;
    const int max_cd = lc + ld;
    const int max_m = max_ab + max_cd;
    const int na_comp = (max_ab == 0) ? 1 : ((max_ab == 1) ? 4 : 10);
    const int nc_comp = (max_cd == 0) ? 1 : ((max_cd == 1) ? 4 : 10);

    T comp_cont[100];
    for (int a = 0; a < na_comp; ++a) {
        for (int c = 0; c < nc_comp; ++c) {
            comp_cont[a * 10 + c] = (T)0.0;
        }
    }

    const int PAIRS2_K[6] = {0, 0, 0, 1, 1, 2};
    const int PAIRS2_L[6] = {0, 1, 2, 1, 2, 2};
    const T two_pi25 = (T)34.986836655249725693;

    for (int pab_i = 0; pab_i < bra.n_prim_pairs; ++pab_i) {
        const DirectPrimPairGpu& pab = prims[bra.prim_pair_start + pab_i];
        const T p = (T)pab.gamma;
        const T inv_2p = (T)0.5 / p;
        for (int pcd_i = 0; pcd_i < ket.n_prim_pairs; ++pcd_i) {
            const DirectPrimPairGpu& pcd = prims[ket.prim_pair_start + pcd_i];
            const T q = (T)pcd.gamma;
            const T inv_2q = (T)0.5 / q;
            const T zeta = p + q;
            const T inv_zeta = (T)1.0 / zeta;
            const T inv_2zeta = (T)0.5 * inv_zeta;
            const T rho = p * q * inv_zeta;
            const T w0 = (p * (T)pab.p[0] + q * (T)pcd.p[0]) * inv_zeta;
            const T w1 = (p * (T)pab.p[1] + q * (T)pcd.p[1]) * inv_zeta;
            const T w2 = (p * (T)pab.p[2] + q * (T)pcd.p[2]) * inv_zeta;
            const T wp[3] = {w0 - (T)pab.p[0], w1 - (T)pab.p[1], w2 - (T)pab.p[2]};
            const T wq[3] = {w0 - (T)pcd.p[0], w1 - (T)pcd.p[1], w2 - (T)pcd.p[2]};
            const T dx = (T)pab.p[0] - (T)pcd.p[0];
            const T dy = (T)pab.p[1] - (T)pcd.p[1];
            const T dz = (T)pab.p[2] - (T)pcd.p[2];
            const T pq2 = dx * dx + dy * dy + dz * dz;

            T boys[4];
            if constexpr (sizeof(T) == 8) {
                boys_batch_table_f64(max_m, rho, pq2, omega, has_omega, d_boys_f64, boys);
            } else {
                boys_batch_table_f32(max_m, rho, pq2, (float)omega, has_omega, d_boys_f32, boys);
            }
            const T scale = two_pi25 / (p * q * sqrt(zeta)) * (T)pab.kab_w * (T)pcd.kab_w;
            const T rho_over_p = rho / p;
            const T rho_over_q = rho / q;

            T g00[4];
            for (int m = 0; m <= max_m; ++m) g00[m] = scale * boys[m];

            T g10[3][3];
            if (max_ab >= 1) {
                for (int u = 0; u < 3; ++u) {
                    for (int m = 0; m <= max_m - 1; ++m) {
                        g10[u][m] = (T)pab.pa[u] * g00[m] + wp[u] * g00[m + 1];
                    }
                }
            }
            T g20[6][2];
            if (max_ab >= 2) {
                T diag_a[2];
                for (int m = 0; m <= max_m - 2; ++m) {
                    diag_a[m] = inv_2p * (g00[m] - rho_over_p * g00[m + 1]);
                }
                for (int idx = 0; idx < 6; ++idx) {
                    int u = PAIRS2_K[idx], v = PAIRS2_L[idx];
                    for (int m = 0; m <= max_m - 2; ++m) {
                        T val = (T)pab.pa[u] * g10[v][m] + wp[u] * g10[v][m + 1];
                        if (u == v) val += diag_a[m];
                        g20[idx][m] = val;
                    }
                }
            }

            if (lc == 0) {
                comp_cont[0] += g00[0];
                if (max_ab >= 1) {
                    comp_cont[10] += g10[0][0];
                    comp_cont[20] += g10[1][0];
                    comp_cont[30] += g10[2][0];
                }
                if (max_ab >= 2) {
                    for (int idx = 0; idx < 6; ++idx) comp_cont[(4 + idx) * 10] += g20[idx][0];
                }
            }

            if (max_cd >= 1) {
                int m_lim_c1 = max_cd - 1;
                T g01[3][2];
                for (int u = 0; u < 3; ++u) {
                    for (int m = 0; m <= m_lim_c1; ++m) {
                        g01[u][m] = (T)pcd.pa[u] * g00[m] + wq[u] * g00[m + 1];
                    }
                }
                T g11[3][3][2];
                if (max_ab >= 1) {
                    for (int u = 0; u < 3; ++u) {
                        for (int v = 0; v < 3; ++v) {
                            for (int m = 0; m <= m_lim_c1; ++m) {
                                T val = (T)pcd.pa[v] * g10[u][m] + wq[v] * g10[u][m + 1];
                                if (u == v) val += inv_2zeta * g00[m + 1];
                                g11[u][v][m] = val;
                            }
                        }
                    }
                }
                T g21[6][3][2];
                if (max_ab >= 2) {
                    for (int idx = 0; idx < 6; ++idx) {
                        int u = PAIRS2_K[idx], v = PAIRS2_L[idx];
                        for (int w = 0; w < 3; ++w) {
                            for (int m = 0; m <= m_lim_c1; ++m) {
                                T val = (T)pcd.pa[w] * g20[idx][m] + wq[w] * g20[idx][m + 1];
                                if (u == w) val += inv_2zeta * g10[v][m + 1];
                                if (v == w) val += inv_2zeta * g10[u][m + 1];
                                g21[idx][w][m] = val;
                            }
                        }
                    }
                }
                for (int w = 0; w < 3; ++w) comp_cont[1 + w] += g01[w][0];
                if (max_ab >= 1) {
                    for (int u = 0; u < 3; ++u)
                        for (int w = 0; w < 3; ++w)
                            comp_cont[(1 + u) * 10 + (1 + w)] += g11[u][w][0];
                }
                if (max_ab >= 2) {
                    for (int idx = 0; idx < 6; ++idx)
                        for (int w = 0; w < 3; ++w)
                            comp_cont[(4 + idx) * 10 + (1 + w)] += g21[idx][w][0];
                }
                if (max_cd >= 2) {
                    T diag_c0 = inv_2q * (g00[0] - rho_over_q * g00[1]);
                    for (int cd_idx = 0; cd_idx < 6; ++cd_idx) {
                        int w = PAIRS2_K[cd_idx], z = PAIRS2_L[cd_idx];
                        T v0 = (T)pcd.pa[w] * g01[z][0] + wq[w] * g01[z][1];
                        if (w == z) v0 += diag_c0;
                        comp_cont[4 + cd_idx] += v0;
                    }
                    if (max_ab >= 1) {
                        for (int u = 0; u < 3; ++u) {
                            T diag_c1 = inv_2q * (g10[u][0] - rho_over_q * g10[u][1]);
                            for (int cd_idx = 0; cd_idx < 6; ++cd_idx) {
                                int w = PAIRS2_K[cd_idx], z = PAIRS2_L[cd_idx];
                                T v = (T)pcd.pa[w] * g11[u][z][0] + wq[w] * g11[u][z][1];
                                if (w == z) v += diag_c1;
                                if (u == w) v += inv_2zeta * g01[z][1];
                                comp_cont[(1 + u) * 10 + 4 + cd_idx] += v;
                            }
                        }
                    }
                }
            }
        }
    }

    const T ab_vec[3] = {
        (T)(sh_a.center[0] - sh_b.center[0]),
        (T)(sh_a.center[1] - sh_b.center[1]),
        (T)(sh_a.center[2] - sh_b.center[2])
    };
    const T cd_vec[3] = {
        (T)(sh_c.center[0] - sh_d.center[0]),
        (T)(sh_c.center[1] - sh_d.center[1]),
        (T)(sh_c.center[2] - sh_d.center[2])
    };
    const int a_off = (la == 0) ? 0 : 1;
    const int c_off = (lc == 0) ? 0 : 1;
    const int distinct = (i != j && k != l && (i != k || j != l)) ? 1 : 0;
    const int write_cache = (sizeof(T) == 8 && has_omega == 0 && (int)item.qi < bra.cached_kets && eri_cache != nullptr) ? 1 : 0;
    const uint64_t cache_base = write_cache ? (bra.cache_data_offset + pair_prefix[item.qi] * (uint64_t)(na * nb)) : 0;
    const int ket_w = nc * nd;

    // Max block size for SP_LOW is 3 * 9 = 27 integrals
    double eri_blk[27];
    for (int ia = 0; ia < na; ++ia) {
        int a_idx = a_off + ia;
        double sa = sh_a.comp_scales[ia];
        for (int ib = 0; ib < nb; ++ib) {
            double sab = sa * sh_b.comp_scales[ib];
            int ab = ia * nb + ib;
            for (int ic = 0; ic < nc; ++ic) {
                int c_idx = c_off + ic;
                double sabc = sab * sh_c.comp_scales[ic];
                for (int id = 0; id < nd; ++id) {
                    T hval = hrr_bra_ket_L2(comp_cont, 10, a_idx, ib, lb, c_idx, id, ld, ab_vec, cd_vec);
                    double val = sabc * sh_d.comp_scales[id] * (double)hval;
                    int flat = ab * ket_w + ic * nd + id;
                    eri_blk[flat] = val;
                    if (write_cache) {
                        eri_cache[cache_base + (uint64_t)flat] = val;
                    }
                }
            }
        }
    }
    if (write_cache) {
        cache_valid[(size_t)bra.cache_valid_offset + (size_t)item.qi] = 1;
    }

    const size_t nn = (size_t)n * (size_t)n;
    if (distinct) {
        for (int ia = 0; ia < na; ++ia) {
            int mu0 = sh_a.ao_offset + ia;
            size_t mu_n = (size_t)mu0 * (size_t)n;
            for (int ib = 0; ib < nb; ++ib) {
                int nu0 = sh_b.ao_offset + ib;
                size_t nu_n = (size_t)nu0 * (size_t)n;
                int ab = ia * nb + ib;
                if (do_j || do_k_sym) {
                    for (int b = 0; b < b_sym; ++b) {
                        const double* ds = d_sym + (size_t)b * nn;
                        double* oj = do_j ? (out_j + (size_t)b * nn) : nullptr;
                        double* oks = do_k_sym ? (out_ks + (size_t)b * nn) : nullptr;
                        double d_mn2 = do_j ? (2.0 * ds[mu_n + nu0]) : 0.0;
                        double acc_mn = 0.0;
                        for (int ic = 0; ic < nc; ++ic) {
                            int lam0 = sh_c.ao_offset + ic;
                            size_t lam_n = (size_t)lam0 * (size_t)n;
                            double d_nl = do_k_sym ? ds[nu_n + lam0] : 0.0;
                            double d_ml = do_k_sym ? ds[mu_n + lam0] : 0.0;
                            double acc_ml = 0.0, acc_nl = 0.0;
                            for (int id = 0; id < nd; ++id) {
                                double val = eri_blk[ab * ket_w + ic * nd + id];
                                if (val != 0.0) {
                                    int sig0 = sh_d.ao_offset + id;
                                    if (do_j) {
                                        acc_mn += val * ds[lam_n + sig0];
                                        atomicAdd(&oj[lam_n + sig0], val * d_mn2);
                                    }
                                    if (do_k_sym) {
                                        acc_ml += val * ds[nu_n + sig0];
                                        acc_nl += val * ds[mu_n + sig0];
                                        atomicAdd(&oks[mu_n + sig0], val * d_nl);
                                        atomicAdd(&oks[nu_n + sig0], val * d_ml);
                                    }
                                }
                            }
                            if (do_k_sym) {
                                if (acc_ml != 0.0) atomicAdd(&oks[mu_n + lam0], acc_ml);
                                if (acc_nl != 0.0) atomicAdd(&oks[nu_n + lam0], acc_nl);
                            }
                        }
                        if (do_j && acc_mn != 0.0) {
                            atomicAdd(&oj[mu_n + nu0], 2.0 * acc_mn);
                        }
                    }
                }
                if (do_k_anti) {
                    for (int b = 0; b < b_anti; ++b) {
                        const double* da = d_anti + (size_t)b * nn;
                        double* oka = out_ka + (size_t)b * nn;
                        for (int ic = 0; ic < nc; ++ic) {
                            int lam0 = sh_c.ao_offset + ic;
                            double d_nl = da[nu_n + lam0];
                            double d_ml = da[mu_n + lam0];
                            double acc_ml = 0.0, acc_nl = 0.0;
                            for (int id = 0; id < nd; ++id) {
                                double val = eri_blk[ab * ket_w + ic * nd + id];
                                if (val != 0.0) {
                                    int sig0 = sh_d.ao_offset + id;
                                    acc_ml += val * da[nu_n + sig0];
                                    acc_nl += val * da[mu_n + sig0];
                                    atomicAdd(&oka[mu_n + sig0], val * d_nl);
                                    atomicAdd(&oka[nu_n + sig0], val * d_ml);
                                }
                            }
                            if (acc_ml != 0.0) atomicAdd(&oka[mu_n + lam0], acc_ml);
                            if (acc_nl != 0.0) atomicAdd(&oka[nu_n + lam0], acc_nl);
                        }
                    }
                }
            }
        }
    } else {
        for (int ia = 0; ia < na; ++ia) {
            int mu0 = sh_a.ao_offset + ia;
            for (int ib = 0; ib < nb; ++ib) {
                if (i == j && ib > ia) continue;
                int nu0 = sh_b.ao_offset + ib;
                int ab = ia * nb + ib;
                for (int ic = 0; ic < nc; ++ic) {
                    int lam0 = sh_c.ao_offset + ic;
                    int id_end = (k == l) ? (ic + 1) : nd;
                    for (int id = 0; id < id_end; ++id) {
                        if (i == k && j == l && (ia < ic || (ia == ic && ib < id))) continue;
                        int sig0 = sh_d.ao_offset + id;
                        double val = eri_blk[ab * ket_w + ic * nd + id];
                        contract_quartet_element_td_canonical(
                            val, mu0, nu0, lam0, sig0, n,
                            b_sym, b_anti, do_j, do_k_sym, do_k_anti,
                            d_sym, d_anti, out_j, out_ks, out_ka
                        );
                    }
                }
            }
        }
    }
}

extern "C" __global__ void direct_eval_sp_td_f64_kernel(
    const DirectShellGpu* __restrict__ shells, const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims, const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache, uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl, int count, int n,
    int b_sym, int b_anti, int do_j, int do_k_sym, int do_k_anti,
    double omega, int has_omega,
    const double* __restrict__ d_boys_f64, const float* __restrict__ d_boys_f32,
    const double* __restrict__ d_sym, const double* __restrict__ d_anti,
    double* __restrict__ out_j, double* __restrict__ out_ks, double* __restrict__ out_ka
) {
    eval_sp_low_td_impl<double>(
        shells, pairs, prims, pair_prefix, eri_cache, cache_valid, wl, count, n,
        b_sym, b_anti, do_j, do_k_sym, do_k_anti, omega, has_omega, d_boys_f64, d_boys_f32,
        d_sym, d_anti, out_j, out_ks, out_ka
    );
}

extern "C" __global__ void direct_eval_sp_td_f32_kernel(
    const DirectShellGpu* __restrict__ shells, const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims, const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache, uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl, int count, int n,
    int b_sym, int b_anti, int do_j, int do_k_sym, int do_k_anti,
    double omega, int has_omega,
    const double* __restrict__ d_boys_f64, const float* __restrict__ d_boys_f32,
    const double* __restrict__ d_sym, const double* __restrict__ d_anti,
    double* __restrict__ out_j, double* __restrict__ out_ks, double* __restrict__ out_ka
) {
    eval_sp_low_td_impl<float>(
        shells, pairs, prims, pair_prefix, eri_cache, cache_valid, wl, count, n,
        b_sym, b_anti, do_j, do_k_sym, do_k_anti, omega, has_omega, d_boys_f64, d_boys_f32,
        d_sym, d_anti, out_j, out_ks, out_ka
    );
}

template <typename T>
__device__ __forceinline__ void eval_d_low_warp_td_impl(
    const DirectShellGpu* __restrict__ shells,
    const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims,
    const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache,
    uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl,
    int count,
    int n,
    int b_sym, int b_anti,
    int do_j, int do_k_sym, int do_k_anti,
    double omega,
    int has_omega,
    const double* __restrict__ d_boys_f64,
    const float* __restrict__ d_boys_f32,
    const double* __restrict__ d_sym,
    const double* __restrict__ d_anti,
    double* __restrict__ out_j,
    double* __restrict__ out_ks,
    double* __restrict__ out_ka
) {
    extern __shared__ unsigned char dyn_smem[];
    const int warp_in_blk = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int warp_id = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    if (warp_id >= count) return;

    T* wmem = ((T*)dyn_smem) + warp_in_blk * DLOW_STRIDE_T;
    T* vrr_cont = wmem + DLOW_VRR_OFF;
    T* Va = wmem + DLOW_VA_OFF;
    T* Vc1 = wmem + DLOW_VC1_OFF;

    const WorkItem item = wl[warp_id];
    const DirectShellPairGpu& raw_bra = pairs[item.pi];
    const DirectShellPairGpu& raw_ket = pairs[item.qi];
    const int raw_max_ab = shells[raw_bra.shell_i].l + shells[raw_bra.shell_j].l;
    const int raw_max_cd = shells[raw_ket.shell_i].l + shells[raw_ket.shell_j].l;
    const int swap = (raw_max_cd > raw_max_ab) ? 1 : 0;

    const DirectShellPairGpu& bra = swap ? raw_ket : raw_bra;
    const DirectShellPairGpu& ket = swap ? raw_bra : raw_ket;
    const int i = bra.shell_i, j = bra.shell_j;
    const int k = ket.shell_i, l = ket.shell_j;
    const DirectShellGpu& sh_a = shells[i];
    const DirectShellGpu& sh_b = shells[j];
    const DirectShellGpu& sh_c = shells[k];
    const DirectShellGpu& sh_d = shells[l];
    const int la = sh_a.l, lb = sh_b.l, lc = sh_c.l, ld = sh_d.l;
    const int na = sh_a.n_funcs, nb = sh_b.n_funcs, nc = sh_c.n_funcs, nd = sh_d.n_funcs;
    const int max_ab = la + lb;
    const int max_cd = lc + ld;
    const int max_m = max_ab + max_cd;
    const int n_a = (max_ab + 1) * (max_ab + 2) * (max_ab + 3) / 6;
    const int n_c = (max_cd + 1) * (max_cd + 2) * (max_cd + 3) / 6;

    for (int idx = lane; idx < n_a * 10; idx += 32) {
        vrr_cont[idx] = (T)0.0;
    }
    __syncwarp();

    const int D_K[6] = {0, 0, 0, 1, 1, 2};
    const int D_L[6] = {0, 1, 2, 1, 2, 2};
    const T two_pi25 = (T)34.986836655249725693;

    for (int pab_i = 0; pab_i < bra.n_prim_pairs; ++pab_i) {
        const DirectPrimPairGpu& pab = prims[bra.prim_pair_start + pab_i];
        const T p = (T)pab.gamma;
        const T inv_2p = (T)0.5 / p;
        for (int pcd_i = 0; pcd_i < ket.n_prim_pairs; ++pcd_i) {
            const DirectPrimPairGpu& pcd = prims[ket.prim_pair_start + pcd_i];
            const T q = (T)pcd.gamma;
            const T inv_2q = (T)0.5 / q;
            const T zeta = p + q;
            const T inv_zeta = (T)1.0 / zeta;
            const T inv_2zeta = (T)0.5 * inv_zeta;
            const T rho = p * q * inv_zeta;
            const T w0 = (p * (T)pab.p[0] + q * (T)pcd.p[0]) * inv_zeta;
            const T w1 = (p * (T)pab.p[1] + q * (T)pcd.p[1]) * inv_zeta;
            const T w2 = (p * (T)pab.p[2] + q * (T)pcd.p[2]) * inv_zeta;
            const T wp[3] = {w0 - (T)pab.p[0], w1 - (T)pab.p[1], w2 - (T)pab.p[2]};
            const T wq[3] = {w0 - (T)pcd.p[0], w1 - (T)pcd.p[1], w2 - (T)pcd.p[2]};
            const T dx = (T)pab.p[0] - (T)pcd.p[0];
            const T dy = (T)pab.p[1] - (T)pcd.p[1];
            const T dz = (T)pab.p[2] - (T)pcd.p[2];
            const T pq2 = dx * dx + dy * dy + dz * dz;
            const T rho_over_p = rho / p;
            const T rho_over_q = rho / q;
            const T scale = two_pi25 / (p * q * sqrt(zeta)) * (T)pab.kab_w * (T)pcd.kab_w;

            if (lane == 0) {
                T boys[7];
                if constexpr (sizeof(T) == 8) {
                    boys_batch_table_f64(max_m, rho, pq2, omega, has_omega, d_boys_f64, boys);
                } else {
                    boys_batch_table_f32(max_m, rho, pq2, (float)omega, has_omega, d_boys_f32, boys);
                }
                for (int m = 0; m <= max_m; ++m) {
                    Va[m] = scale * boys[m];
                }
            }
            __syncwarp();

            if (max_ab >= 1) {
                if (lane >= 1 && lane <= 3) {
                    const Comp3C& c = COMPS_3C[lane];
                    int u = c.axis;
                    for (int m = 0; m <= max_m - 1; ++m) {
                        Va[lane * 7 + m] = (T)pab.pa[u] * Va[m] + wp[u] * Va[m + 1];
                    }
                }
                __syncwarp();
            }
            if (max_ab >= 2) {
                if (lane >= 4 && lane <= 9) {
                    const Comp3C& c = COMPS_3C[lane];
                    int u = c.axis, i1 = c.idx1, i2 = c.idx2, nk = c.n_k;
                    for (int m = 0; m <= max_m - 2; ++m) {
                        T val = (T)pab.pa[u] * Va[i1 * 7 + m] + wp[u] * Va[i1 * 7 + m + 1];
                        if (nk > 0) val += (T)nk * inv_2p * (Va[i2 * 7 + m] - rho_over_p * Va[i2 * 7 + m + 1]);
                        Va[lane * 7 + m] = val;
                    }
                }
                __syncwarp();
            }
            if (max_ab >= 3) {
                if (lane >= 10 && lane <= 19) {
                    const Comp3C& c = COMPS_3C[lane];
                    int u = c.axis, i1 = c.idx1, i2 = c.idx2, nk = c.n_k;
                    for (int m = 0; m <= max_m - 3; ++m) {
                        T val = (T)pab.pa[u] * Va[i1 * 7 + m] + wp[u] * Va[i1 * 7 + m + 1];
                        if (nk > 0) val += (T)nk * inv_2p * (Va[i2 * 7 + m] - rho_over_p * Va[i2 * 7 + m + 1]);
                        Va[lane * 7 + m] = val;
                    }
                }
                __syncwarp();
            }
            if (max_ab >= 4) {
                int a = (lane >= 20) ? lane : ((lane < 3) ? (32 + lane) : -1);
                if (a >= 20 && a < 35) {
                    const Comp3C& c = COMPS_3C[a];
                    int u = c.axis, i1 = c.idx1, i2 = c.idx2, nk = c.n_k;
                    for (int m = 0; m <= max_m - 4; ++m) {
                        T val = (T)pab.pa[u] * Va[i1 * 7 + m] + wp[u] * Va[i1 * 7 + m + 1];
                        if (nk > 0) val += (T)nk * inv_2p * (Va[i2 * 7 + m] - rho_over_p * Va[i2 * 7 + m + 1]);
                        Va[a * 7 + m] = val;
                    }
                }
                __syncwarp();
            }

            if (lc == 0) {
                for (int a = lane; a < n_a; a += 32) {
                    vrr_cont[a * 10 + 0] += Va[a * 7 + 0];
                }
            }

            if (max_cd >= 1) {
                int m_lim = max_cd - 1;
                for (int a = lane; a < n_a; a += 32) {
                    const Comp3C& ca = COMPS_3C[a];
                    for (int w = 0; w < 3; ++w) {
                        int sub_a = ca.sub[w];
                        int aw = (w == 0) ? ca.x : ((w == 1) ? ca.y : ca.z);
                        for (int m = 0; m <= m_lim; ++m) {
                            T val = (T)pcd.pa[w] * Va[a * 7 + m] + wq[w] * Va[a * 7 + m + 1];
                            if (sub_a >= 0) val += (T)aw * inv_2zeta * Va[sub_a * 7 + m + 1];
                            Vc1[(w * 35 + a) * 2 + m] = val;
                        }
                        if (lc <= 1) vrr_cont[a * 10 + 1 + w] += Vc1[(w * 35 + a) * 2 + 0];
                    }
                }
                __syncwarp();
            }

            if (max_cd >= 2) {
                for (int a = lane; a < n_a; a += 32) {
                    const Comp3C& ca = COMPS_3C[a];
                    for (int kl = 0; kl < 6; ++kl) {
                        int w = D_K[kl], z = D_L[kl];
                        int sub_a = ca.sub[w];
                        int aw = (w == 0) ? ca.x : ((w == 1) ? ca.y : ca.z);
                        T val = (T)pcd.pa[w] * Vc1[(z * 35 + a) * 2 + 0]
                              + wq[w] * Vc1[(z * 35 + a) * 2 + 1];
                        if (w == z) val += inv_2q * (Va[a * 7 + 0] - rho_over_q * Va[a * 7 + 1]);
                        if (sub_a >= 0) val += (T)aw * inv_2zeta * Vc1[(z * 35 + sub_a) * 2 + 1];
                        vrr_cont[a * 10 + 4 + kl] += val;
                    }
                }
            }
            __syncwarp();
        }
    }

    // Reuse dead Va + Vc1 (455 T elements >= 36 * 9 = 324 max) as eri_blk
    T* eri_blk = wmem + DLOW_VA_OFF;
    const T ab_vec[3] = {
        (T)(sh_a.center[0] - sh_b.center[0]),
        (T)(sh_a.center[1] - sh_b.center[1]),
        (T)(sh_a.center[2] - sh_b.center[2])
    };
    const T cd_vec[3] = {
        (T)(sh_c.center[0] - sh_d.center[0]),
        (T)(sh_c.center[1] - sh_d.center[1]),
        (T)(sh_c.center[2] - sh_d.center[2])
    };
    const int L_OFF4[4] = {0, 1, 4, 10};
    const int a_off = L_OFF4[la];
    const int c_off = L_OFF4[lc];
    const int bra_w = na * nb;
    const int ket_w = nc * nd;
    const int orig_bra_w = swap ? ket_w : bra_w;
    const int distinct = (i != j && k != l && (i != k || j != l)) ? 1 : 0;
    const int write_cache = (sizeof(T) == 8 && has_omega == 0 && (int)item.qi < raw_bra.cached_kets && eri_cache != nullptr) ? 1 : 0;
    const uint64_t cache_base = write_cache ? (raw_bra.cache_data_offset + pair_prefix[item.qi] * (uint64_t)orig_bra_w) : 0;

    for (int ab = lane; ab < bra_w; ab += 32) {
        int ia = ab / nb;
        int ib = ab - ia * nb;
        int a_idx = a_off + ia;
        double sab = sh_a.comp_scales[ia] * sh_b.comp_scales[ib];

        T bra_c[10];
        if (lb == 0) {
            const T* row = vrr_cont + a_idx * 10;
            for (int c = 0; c < n_c; ++c) bra_c[c] = row[c];
        } else if (lb == 1) {
            int ax = ib;
            int a_k = ADD_AXIS_3C[a_idx][ax];
            const T* r1 = vrr_cont + a_k * 10;
            const T* r2 = vrr_cont + a_idx * 10;
            for (int c = 0; c < n_c; ++c) bra_c[c] = r1[c] + ab_vec[ax] * r2[c];
        } else {
            int ax1 = D_K[ib], ax2 = D_L[ib];
            int a_k = ADD_AXIS_3C[a_idx][ax1];
            int a_kl = ADD_AXIS_3C[a_k][ax2];
            int a_l = ADD_AXIS_3C[a_idx][ax2];
            const T* r_kl = vrr_cont + a_kl * 10;
            const T* r_k  = vrr_cont + a_k  * 10;
            const T* r_l  = vrr_cont + a_l  * 10;
            const T* r_0  = vrr_cont + a_idx * 10;
            for (int c = 0; c < n_c; ++c) {
                T t1 = r_kl[c] + ab_vec[ax2] * r_k[c];
                T t2 = r_l[c]  + ab_vec[ax2] * r_0[c];
                bra_c[c] = t1 + ab_vec[ax1] * t2;
            }
        }

        for (int ic = 0; ic < nc; ++ic) {
            int c_idx = c_off + ic;
            double sabc = sab * sh_c.comp_scales[ic];
            for (int id = 0; id < nd; ++id) {
                T hval = hrr_ket_L2(bra_c, c_idx, id, ld, cd_vec);
                double val = sabc * sh_d.comp_scales[id] * (double)hval;
                int flat = ab * ket_w + ic * nd + id;
                eri_blk[flat] = (T)val;
                if (write_cache) {
                    uint64_t c_flat = swap
                        ? ((uint64_t)(ic * nd + id) * (uint64_t)bra_w + (uint64_t)ab)
                        : (uint64_t)flat;
                    eri_cache[cache_base + c_flat] = val;
                }
            }
        }
    }
    __syncwarp();
    if (write_cache && lane == 0) {
        cache_valid[(size_t)raw_bra.cache_valid_offset + (size_t)item.qi] = 1;
    }

    const size_t nn = (size_t)n * (size_t)n;
    if (distinct) {
        // Warp-uniform bra loop: reduces oj[lam_n + sig] across all 32 lanes via shuffle -> 1 atomicAdd per warp!
        for (int ab_base = 0; ab_base < bra_w; ab_base += 32) {
            const int ab = ab_base + lane;
            const bool active_ab = (ab < bra_w);
            int ia = active_ab ? (ab / nb) : 0;
            int ib = active_ab ? (ab - ia * nb) : 0;
            int mu0 = sh_a.ao_offset + ia;
            int nu0 = sh_b.ao_offset + ib;
            size_t mu_n = (size_t)mu0 * (size_t)n;
            size_t nu_n = (size_t)nu0 * (size_t)n;
            const T* row = active_ab ? (eri_blk + ab * ket_w) : nullptr;

            if (do_j || do_k_sym) {
                for (int b = 0; b < b_sym; ++b) {
                    const double* ds = d_sym + (size_t)b * nn;
                    double* oj = do_j ? (out_j + (size_t)b * nn) : nullptr;
                    double* oks = do_k_sym ? (out_ks + (size_t)b * nn) : nullptr;
                    double d_mn2 = (active_ab && do_j) ? (2.0 * ds[mu_n + nu0]) : 0.0;
                    double acc_mn = 0.0;
                    for (int ic = 0; ic < nc; ++ic) {
                        int lam = sh_c.ao_offset + ic;
                        size_t lam_n = (size_t)lam * (size_t)n;
                        double d_nl = (active_ab && do_k_sym) ? ds[nu_n + lam] : 0.0;
                        double d_ml = (active_ab && do_k_sym) ? ds[mu_n + lam] : 0.0;
                        double acc_ml = 0.0, acc_nl = 0.0;
                        for (int id = 0; id < nd; ++id) {
                            int sig = sh_d.ao_offset + id;
                            double val = active_ab ? (double)row[ic * nd + id] : 0.0;
                            if (do_j) {
                                if (active_ab && val != 0.0) {
                                    acc_mn += val * ds[lam_n + sig];
                                }
                                double j_ls = (active_ab && val != 0.0) ? (val * d_mn2) : 0.0;
                                for (int off = 16; off > 0; off >>= 1) {
                                    j_ls += __shfl_down_sync(0xffffffffu, j_ls, off);
                                }
                                if (lane == 0 && j_ls != 0.0) {
                                    atomicAdd(&oj[lam_n + sig], j_ls);
                                }
                            }
                            if (active_ab && do_k_sym && val != 0.0) {
                                acc_ml += val * ds[nu_n + sig];
                                acc_nl += val * ds[mu_n + sig];
                                atomicAdd(&oks[mu_n + sig], val * d_nl);
                                atomicAdd(&oks[nu_n + sig], val * d_ml);
                            }
                        }
                        if (active_ab && do_k_sym) {
                            if (acc_ml != 0.0) atomicAdd(&oks[mu_n + lam], acc_ml);
                            if (acc_nl != 0.0) atomicAdd(&oks[nu_n + lam], acc_nl);
                        }
                    }
                    if (active_ab && do_j && acc_mn != 0.0) {
                        atomicAdd(&oj[mu_n + nu0], 2.0 * acc_mn);
                    }
                }
            }
            if (active_ab && do_k_anti) {
                for (int b = 0; b < b_anti; ++b) {
                    const double* da = d_anti + (size_t)b * nn;
                    double* oka = out_ka + (size_t)b * nn;
                    for (int ic = 0; ic < nc; ++ic) {
                        int lam = sh_c.ao_offset + ic;
                        double d_nl = da[nu_n + lam];
                        double d_ml = da[mu_n + lam];
                        double acc_ml = 0.0, acc_nl = 0.0;
                        for (int id = 0; id < nd; ++id) {
                            double val = (double)row[ic * nd + id];
                            if (val != 0.0) {
                                int sig = sh_d.ao_offset + id;
                                acc_ml += val * da[nu_n + sig];
                                acc_nl += val * da[mu_n + sig];
                                atomicAdd(&oka[mu_n + sig], val * d_nl);
                                atomicAdd(&oka[nu_n + sig], val * d_ml);
                            }
                        }
                        if (acc_ml != 0.0) atomicAdd(&oka[mu_n + lam], acc_ml);
                        if (acc_nl != 0.0) atomicAdd(&oka[nu_n + lam], acc_nl);
                    }
                }
            }
        }
    } else {
        for (int ab = lane; ab < bra_w; ab += 32) {
            int ia = ab / nb;
            int ib = ab - ia * nb;
            int mu0 = sh_a.ao_offset + ia;
            int nu0 = sh_b.ao_offset + ib;
            const T* row = eri_blk + ab * ket_w;
            if (i == j && ib > ia) continue;
            for (int ic = 0; ic < nc; ++ic) {
                int id_end = (k == l) ? (ic + 1) : nd;
                int lam0 = sh_c.ao_offset + ic;
                for (int id = 0; id < id_end; ++id) {
                    if (i == k && j == l && (ia < ic || (ia == ic && ib < id))) continue;
                    int sig0 = sh_d.ao_offset + id;
                    double val = (double)row[ic * nd + id];
                    contract_quartet_element_td_canonical(
                        val, mu0, nu0, lam0, sig0, n,
                        b_sym, b_anti, do_j, do_k_sym, do_k_anti,
                        d_sym, d_anti, out_j, out_ks, out_ka
                    );
                }
            }
        }
    }
    __syncwarp();
}

extern "C" __global__ void direct_eval_d_low_td_f64_kernel(
    const DirectShellGpu* __restrict__ shells, const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims, const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache, uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl, int count, int n,
    int b_sym, int b_anti, int do_j, int do_k_sym, int do_k_anti,
    double omega, int has_omega,
    const double* __restrict__ d_boys_f64, const float* __restrict__ d_boys_f32,
    const double* __restrict__ d_sym, const double* __restrict__ d_anti,
    double* __restrict__ out_j, double* __restrict__ out_ks, double* __restrict__ out_ka
) {
    eval_d_low_warp_td_impl<double>(
        shells, pairs, prims, pair_prefix, eri_cache, cache_valid, wl, count, n,
        b_sym, b_anti, do_j, do_k_sym, do_k_anti, omega, has_omega, d_boys_f64, d_boys_f32,
        d_sym, d_anti, out_j, out_ks, out_ka
    );
}

extern "C" __global__ void direct_eval_d_low_td_f32_kernel(
    const DirectShellGpu* __restrict__ shells, const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims, const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache, uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl, int count, int n,
    int b_sym, int b_anti, int do_j, int do_k_sym, int do_k_anti,
    double omega, int has_omega,
    const double* __restrict__ d_boys_f64, const float* __restrict__ d_boys_f32,
    const double* __restrict__ d_sym, const double* __restrict__ d_anti,
    double* __restrict__ out_j, double* __restrict__ out_ks, double* __restrict__ out_ka
) {
    eval_d_low_warp_td_impl<float>(
        shells, pairs, prims, pair_prefix, eri_cache, cache_valid, wl, count, n,
        b_sym, b_anti, do_j, do_k_sym, do_k_anti, omega, has_omega, d_boys_f64, d_boys_f32,
        d_sym, d_anti, out_j, out_ks, out_ka
    );
}

template <typename T>
__device__ __forceinline__ void eval_d_warp_td_impl(
    const DirectShellGpu* __restrict__ shells,
    const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims,
    const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache,
    uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl,
    int count,
    int n,
    int b_sym, int b_anti,
    int do_j, int do_k_sym, int do_k_anti,
    double omega,
    int has_omega,
    const double* __restrict__ d_boys_f64,
    const float* __restrict__ d_boys_f32,
    const double* __restrict__ d_sym,
    const double* __restrict__ d_anti,
    double* __restrict__ out_j,
    double* __restrict__ out_ks,
    double* __restrict__ out_ka
) {
    extern __shared__ unsigned char dyn_smem[];
    const int warp_in_blk = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int warp_id = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    if (warp_id >= count) return;

    T* wmem = ((T*)dyn_smem) + warp_in_blk * DWARP_STRIDE_T;
    T* vrr_cont = wmem + DWARP_VRR_OFF;
    T* Va = wmem + DWARP_VA_OFF;
    T* Vc1 = wmem + DWARP_VC1_OFF;
    T* Vc2 = wmem + DWARP_VC2_OFF;
    T* Vc3 = wmem + DWARP_VC3_OFF;

    const WorkItem item = wl[warp_id];
    const DirectShellPairGpu& bra = pairs[item.pi];
    const DirectShellPairGpu& ket = pairs[item.qi];
    const int i = bra.shell_i, j = bra.shell_j;
    const int k = ket.shell_i, l = ket.shell_j;
    const DirectShellGpu& sh_a = shells[i];
    const DirectShellGpu& sh_b = shells[j];
    const DirectShellGpu& sh_c = shells[k];
    const DirectShellGpu& sh_d = shells[l];
    const int la = sh_a.l, lb = sh_b.l, lc = sh_c.l, ld = sh_d.l;
    const int na = sh_a.n_funcs, nb = sh_b.n_funcs, nc = sh_c.n_funcs, nd = sh_d.n_funcs;
    const int max_ab = la + lb;
    const int max_cd = lc + ld;
    const int max_m = max_ab + max_cd;
    const int n_a = (max_ab + 1) * (max_ab + 2) * (max_ab + 3) / 6;
    const int n_c = (max_cd + 1) * (max_cd + 2) * (max_cd + 3) / 6;

    for (int idx = lane; idx < n_a * 35; idx += 32) {
        vrr_cont[idx] = (T)0.0;
    }
    __syncwarp();

    const int D_K[6] = {0, 0, 0, 1, 1, 2};
    const int D_L[6] = {0, 1, 2, 1, 2, 2};
    const T two_pi25 = (T)34.986836655249725693;

    for (int pab_i = 0; pab_i < bra.n_prim_pairs; ++pab_i) {
        const DirectPrimPairGpu& pab = prims[bra.prim_pair_start + pab_i];
        const T p = (T)pab.gamma;
        const T inv_2p = (T)0.5 / p;
        for (int pcd_i = 0; pcd_i < ket.n_prim_pairs; ++pcd_i) {
            const DirectPrimPairGpu& pcd = prims[ket.prim_pair_start + pcd_i];
            const T q = (T)pcd.gamma;
            const T inv_2q = (T)0.5 / q;
            const T zeta = p + q;
            const T inv_zeta = (T)1.0 / zeta;
            const T inv_2zeta = (T)0.5 * inv_zeta;
            const T rho = p * q * inv_zeta;
            const T w0 = (p * (T)pab.p[0] + q * (T)pcd.p[0]) * inv_zeta;
            const T w1 = (p * (T)pab.p[1] + q * (T)pcd.p[1]) * inv_zeta;
            const T w2 = (p * (T)pab.p[2] + q * (T)pcd.p[2]) * inv_zeta;
            const T wp[3] = {w0 - (T)pab.p[0], w1 - (T)pab.p[1], w2 - (T)pab.p[2]};
            const T wq[3] = {w0 - (T)pcd.p[0], w1 - (T)pcd.p[1], w2 - (T)pcd.p[2]};
            const T dx = (T)pab.p[0] - (T)pcd.p[0];
            const T dy = (T)pab.p[1] - (T)pcd.p[1];
            const T dz = (T)pab.p[2] - (T)pcd.p[2];
            const T pq2 = dx * dx + dy * dy + dz * dz;
            const T rho_over_p = rho / p;
            const T rho_over_q = rho / q;
            const T scale = two_pi25 / (p * q * sqrt(zeta)) * (T)pab.kab_w * (T)pcd.kab_w;

            if (lane == 0) {
                T boys[9];
                if constexpr (sizeof(T) == 8) {
                    boys_batch_table_f64(max_m, rho, pq2, omega, has_omega, d_boys_f64, boys);
                } else {
                    boys_batch_table_f32(max_m, rho, pq2, (float)omega, has_omega, d_boys_f32, boys);
                }
                for (int m = 0; m <= max_m; ++m) {
                    Va[m] = scale * boys[m];
                }
            }
            __syncwarp();

            if (max_ab >= 1) {
                if (lane >= 1 && lane <= 3) {
                    const Comp3C& c = COMPS_3C[lane];
                    int u = c.axis;
                    for (int m = 0; m <= max_m - 1; ++m) {
                        Va[lane * 9 + m] = (T)pab.pa[u] * Va[m] + wp[u] * Va[m + 1];
                    }
                }
                __syncwarp();
            }
            if (max_ab >= 2) {
                if (lane >= 4 && lane <= 9) {
                    const Comp3C& c = COMPS_3C[lane];
                    int u = c.axis, i1 = c.idx1, i2 = c.idx2, nk = c.n_k;
                    for (int m = 0; m <= max_m - 2; ++m) {
                        T val = (T)pab.pa[u] * Va[i1 * 9 + m] + wp[u] * Va[i1 * 9 + m + 1];
                        if (nk > 0) val += (T)nk * inv_2p * (Va[i2 * 9 + m] - rho_over_p * Va[i2 * 9 + m + 1]);
                        Va[lane * 9 + m] = val;
                    }
                }
                __syncwarp();
            }
            if (max_ab >= 3) {
                if (lane >= 10 && lane <= 19) {
                    const Comp3C& c = COMPS_3C[lane];
                    int u = c.axis, i1 = c.idx1, i2 = c.idx2, nk = c.n_k;
                    for (int m = 0; m <= max_m - 3; ++m) {
                        T val = (T)pab.pa[u] * Va[i1 * 9 + m] + wp[u] * Va[i1 * 9 + m + 1];
                        if (nk > 0) val += (T)nk * inv_2p * (Va[i2 * 9 + m] - rho_over_p * Va[i2 * 9 + m + 1]);
                        Va[lane * 9 + m] = val;
                    }
                }
                __syncwarp();
            }
            if (max_ab >= 4) {
                int a = (lane >= 20) ? lane : ((lane < 3) ? (32 + lane) : -1);
                if (a >= 20 && a < 35) {
                    const Comp3C& c = COMPS_3C[a];
                    int u = c.axis, i1 = c.idx1, i2 = c.idx2, nk = c.n_k;
                    for (int m = 0; m <= max_m - 4; ++m) {
                        T val = (T)pab.pa[u] * Va[i1 * 9 + m] + wp[u] * Va[i1 * 9 + m + 1];
                        if (nk > 0) val += (T)nk * inv_2p * (Va[i2 * 9 + m] - rho_over_p * Va[i2 * 9 + m + 1]);
                        Va[a * 9 + m] = val;
                    }
                }
                __syncwarp();
            }

            if (lc == 0) {
                for (int a = lane; a < n_a; a += 32) {
                    vrr_cont[a * 35 + 0] += Va[a * 9 + 0];
                }
            }

            if (max_cd >= 1) {
                int m_lim = max_cd - 1;
                for (int a = lane; a < n_a; a += 32) {
                    const Comp3C& ca = COMPS_3C[a];
                    for (int w = 0; w < 3; ++w) {
                        int sub_a = ca.sub[w];
                        int aw = (w == 0) ? ca.x : ((w == 1) ? ca.y : ca.z);
                        for (int m = 0; m <= m_lim; ++m) {
                            T val = (T)pcd.pa[w] * Va[a * 9 + m] + wq[w] * Va[a * 9 + m + 1];
                            if (sub_a >= 0) val += (T)aw * inv_2zeta * Va[sub_a * 9 + m + 1];
                            Vc1[(w * 35 + a) * 4 + m] = val;
                        }
                        if (lc <= 1) vrr_cont[a * 35 + 1 + w] += Vc1[(w * 35 + a) * 4 + 0];
                    }
                }
                __syncwarp();
            }

            if (max_cd >= 2) {
                int m_lim = max_cd - 2;
                for (int a = lane; a < n_a; a += 32) {
                    const Comp3C& ca = COMPS_3C[a];
                    for (int kl = 0; kl < 6; ++kl) {
                        int w = D_K[kl], z = D_L[kl];
                        int sub_a = ca.sub[w];
                        int aw = (w == 0) ? ca.x : ((w == 1) ? ca.y : ca.z);
                        for (int m = 0; m <= m_lim; ++m) {
                            T val = (T)pcd.pa[w] * Vc1[(z * 35 + a) * 4 + m]
                                  + wq[w] * Vc1[(z * 35 + a) * 4 + m + 1];
                            if (w == z) val += inv_2q * (Va[a * 9 + m] - rho_over_q * Va[a * 9 + m + 1]);
                            if (sub_a >= 0) val += (T)aw * inv_2zeta * Vc1[(z * 35 + sub_a) * 4 + m + 1];
                            Vc2[(kl * 35 + a) * 3 + m] = val;
                        }
                        if (lc <= 2) vrr_cont[a * 35 + 4 + kl] += Vc2[(kl * 35 + a) * 3 + 0];
                    }
                }
                __syncwarp();
            }

            if (max_cd >= 3) {
                int m_lim = max_cd - 3;
                for (int a = lane; a < n_a; a += 32) {
                    const Comp3C& ca = COMPS_3C[a];
                    for (int cf = 0; cf < 10; ++cf) {
                        const Comp3C& cc = COMPS_3C[10 + cf];
                        int w = cc.axis;
                        int d_idx = cc.idx1 - 4;
                        int p_idx_c = cc.idx2 - 1;
                        int nk = cc.n_k;
                        int sub_a = ca.sub[w];
                        int aw = (w == 0) ? ca.x : ((w == 1) ? ca.y : ca.z);
                        for (int m = 0; m <= m_lim; ++m) {
                            T val = (T)pcd.pa[w] * Vc2[(d_idx * 35 + a) * 3 + m]
                                  + wq[w] * Vc2[(d_idx * 35 + a) * 3 + m + 1];
                            if (nk > 0) {
                                val += (T)nk * inv_2q * (Vc1[(p_idx_c * 35 + a) * 4 + m]
                                    - rho_over_q * Vc1[(p_idx_c * 35 + a) * 4 + m + 1]);
                            }
                            if (sub_a >= 0) val += (T)aw * inv_2zeta * Vc2[(d_idx * 35 + sub_a) * 3 + m + 1];
                            Vc3[(cf * 35 + a) * 2 + m] = val;
                        }
                        if (lc <= 3) vrr_cont[a * 35 + 10 + cf] += Vc3[(cf * 35 + a) * 2 + 0];
                    }
                }
                __syncwarp();
            }

            if (max_cd >= 4) {
                for (int a = lane; a < n_a; a += 32) {
                    const Comp3C& ca = COMPS_3C[a];
                    for (int cg = 0; cg < 15; ++cg) {
                        const Comp3C& cc = COMPS_3C[20 + cg];
                        int w = cc.axis;
                        int f_idx = cc.idx1 - 10;
                        int d_idx = cc.idx2 - 4;
                        int nk = cc.n_k;
                        int sub_a = ca.sub[w];
                        int aw = (w == 0) ? ca.x : ((w == 1) ? ca.y : ca.z);
                        T val = (T)pcd.pa[w] * Vc3[(f_idx * 35 + a) * 2 + 0]
                              + wq[w] * Vc3[(f_idx * 35 + a) * 2 + 1];
                        if (nk > 0) {
                            val += (T)nk * inv_2q * (Vc2[(d_idx * 35 + a) * 3 + 0]
                                - rho_over_q * Vc2[(d_idx * 35 + a) * 3 + 1]);
                        }
                        if (sub_a >= 0) val += (T)aw * inv_2zeta * Vc3[(f_idx * 35 + sub_a) * 2 + 1];
                        vrr_cont[a * 35 + 20 + cg] += val;
                    }
                }
            }
            __syncwarp();
        }
    }

    // Va + Vc1 + Vc2 + Vc3 (2065 T elements) is now dead; reuse it as shared eri_blk (max 6^4 = 1296 <= 2065)
    T* eri_blk = wmem + DWARP_VA_OFF;
    const T ab_vec[3] = {
        (T)(sh_a.center[0] - sh_b.center[0]),
        (T)(sh_a.center[1] - sh_b.center[1]),
        (T)(sh_a.center[2] - sh_b.center[2])
    };
    const T cd_vec[3] = {
        (T)(sh_c.center[0] - sh_d.center[0]),
        (T)(sh_c.center[1] - sh_d.center[1]),
        (T)(sh_c.center[2] - sh_d.center[2])
    };
    const int L_OFF4[4] = {0, 1, 4, 10};
    const int a_off = L_OFF4[la];
    const int c_off = L_OFF4[lc];
    const int bra_w = na * nb;
    const int ket_w = nc * nd;
    const int distinct = (i != j && k != l && (i != k || j != l)) ? 1 : 0;
    const int write_cache = (sizeof(T) == 8 && has_omega == 0 && (int)item.qi < bra.cached_kets && eri_cache != nullptr) ? 1 : 0;
    const uint64_t cache_base = write_cache ? (bra.cache_data_offset + pair_prefix[item.qi] * (uint64_t)bra_w) : 0;

    for (int ab = lane; ab < bra_w; ab += 32) {
        int ia = ab / nb;
        int ib = ab - ia * nb;
        int a_idx = a_off + ia;
        double sab = sh_a.comp_scales[ia] * sh_b.comp_scales[ib];

        T bra_c[35];
        if (lb == 0) {
            const T* row = vrr_cont + a_idx * 35;
            for (int c = 0; c < n_c; ++c) bra_c[c] = row[c];
        } else if (lb == 1) {
            int ax = ib;
            int a_k = ADD_AXIS_3C[a_idx][ax];
            const T* r1 = vrr_cont + a_k * 35;
            const T* r2 = vrr_cont + a_idx * 35;
            for (int c = 0; c < n_c; ++c) bra_c[c] = r1[c] + ab_vec[ax] * r2[c];
        } else {
            int ax1 = D_K[ib], ax2 = D_L[ib];
            int a_k = ADD_AXIS_3C[a_idx][ax1];
            int a_kl = ADD_AXIS_3C[a_k][ax2];
            int a_l = ADD_AXIS_3C[a_idx][ax2];
            const T* r_kl = vrr_cont + a_kl * 35;
            const T* r_k  = vrr_cont + a_k  * 35;
            const T* r_l  = vrr_cont + a_l  * 35;
            const T* r_0  = vrr_cont + a_idx * 35;
            for (int c = 0; c < n_c; ++c) {
                T t1 = r_kl[c] + ab_vec[ax2] * r_k[c];
                T t2 = r_l[c]  + ab_vec[ax2] * r_0[c];
                bra_c[c] = t1 + ab_vec[ax1] * t2;
            }
        }

        for (int ic = 0; ic < nc; ++ic) {
            int c_idx = c_off + ic;
            double sabc = sab * sh_c.comp_scales[ic];
            for (int id = 0; id < nd; ++id) {
                T hval = hrr_ket_L2(bra_c, c_idx, id, ld, cd_vec);
                double val = sabc * sh_d.comp_scales[id] * (double)hval;
                int flat = ab * ket_w + ic * nd + id;
                eri_blk[flat] = (T)val;
                if (write_cache) {
                    eri_cache[cache_base + (uint64_t)flat] = val;
                }
            }
        }
    }
    __syncwarp();
    if (write_cache && lane == 0) {
        cache_valid[(size_t)bra.cache_valid_offset + (size_t)item.qi] = 1;
    }

    const size_t nn = (size_t)n * (size_t)n;
    if (distinct) {
        // Warp-uniform bra loop: reduces oj[lam_n + sig] across all 32 lanes via shuffle -> 1 atomicAdd per warp!
        for (int ab_base = 0; ab_base < bra_w; ab_base += 32) {
            const int ab = ab_base + lane;
            const bool active_ab = (ab < bra_w);
            int ia = active_ab ? (ab / nb) : 0;
            int ib = active_ab ? (ab - ia * nb) : 0;
            int mu0 = sh_a.ao_offset + ia;
            int nu0 = sh_b.ao_offset + ib;
            size_t mu_n = (size_t)mu0 * (size_t)n;
            size_t nu_n = (size_t)nu0 * (size_t)n;
            const T* row = active_ab ? (eri_blk + ab * ket_w) : nullptr;

            if (do_j || do_k_sym) {
                for (int b = 0; b < b_sym; ++b) {
                    const double* ds = d_sym + (size_t)b * nn;
                    double* oj = do_j ? (out_j + (size_t)b * nn) : nullptr;
                    double* oks = do_k_sym ? (out_ks + (size_t)b * nn) : nullptr;
                    double d_mn2 = (active_ab && do_j) ? (2.0 * ds[mu_n + nu0]) : 0.0;
                    double acc_mn = 0.0;
                    for (int ic = 0; ic < nc; ++ic) {
                        int lam = sh_c.ao_offset + ic;
                        size_t lam_n = (size_t)lam * (size_t)n;
                        double d_nl = (active_ab && do_k_sym) ? ds[nu_n + lam] : 0.0;
                        double d_ml = (active_ab && do_k_sym) ? ds[mu_n + lam] : 0.0;
                        double acc_ml = 0.0, acc_nl = 0.0;
                        for (int id = 0; id < nd; ++id) {
                            int sig = sh_d.ao_offset + id;
                            double val = active_ab ? (double)row[ic * nd + id] : 0.0;
                            if (do_j) {
                                if (active_ab && val != 0.0) {
                                    acc_mn += val * ds[lam_n + sig];
                                }
                                double j_ls = (active_ab && val != 0.0) ? (val * d_mn2) : 0.0;
                                for (int off = 16; off > 0; off >>= 1) {
                                    j_ls += __shfl_down_sync(0xffffffffu, j_ls, off);
                                }
                                if (lane == 0 && j_ls != 0.0) {
                                    atomicAdd(&oj[lam_n + sig], j_ls);
                                }
                            }
                            if (active_ab && do_k_sym && val != 0.0) {
                                acc_ml += val * ds[nu_n + sig];
                                acc_nl += val * ds[mu_n + sig];
                                atomicAdd(&oks[mu_n + sig], val * d_nl);
                                atomicAdd(&oks[nu_n + sig], val * d_ml);
                            }
                        }
                        if (active_ab && do_k_sym) {
                            if (acc_ml != 0.0) atomicAdd(&oks[mu_n + lam], acc_ml);
                            if (acc_nl != 0.0) atomicAdd(&oks[nu_n + lam], acc_nl);
                        }
                    }
                    if (active_ab && do_j && acc_mn != 0.0) {
                        atomicAdd(&oj[mu_n + nu0], 2.0 * acc_mn);
                    }
                }
            }
            if (active_ab && do_k_anti) {
                for (int b = 0; b < b_anti; ++b) {
                    const double* da = d_anti + (size_t)b * nn;
                    double* oka = out_ka + (size_t)b * nn;
                    for (int ic = 0; ic < nc; ++ic) {
                        int lam = sh_c.ao_offset + ic;
                        double d_nl = da[nu_n + lam];
                        double d_ml = da[mu_n + lam];
                        double acc_ml = 0.0, acc_nl = 0.0;
                        for (int id = 0; id < nd; ++id) {
                            double val = (double)row[ic * nd + id];
                            if (val != 0.0) {
                                int sig = sh_d.ao_offset + id;
                                acc_ml += val * da[nu_n + sig];
                                acc_nl += val * da[mu_n + sig];
                                atomicAdd(&oka[mu_n + sig], val * d_nl);
                                atomicAdd(&oka[nu_n + sig], val * d_ml);
                            }
                        }
                        if (acc_ml != 0.0) atomicAdd(&oka[mu_n + lam], acc_ml);
                        if (acc_nl != 0.0) atomicAdd(&oka[nu_n + lam], acc_nl);
                    }
                }
            }
        }
    } else {
        for (int ab = lane; ab < bra_w; ab += 32) {
            int ia = ab / nb;
            int ib = ab - ia * nb;
            int mu0 = sh_a.ao_offset + ia;
            int nu0 = sh_b.ao_offset + ib;
            const T* row = eri_blk + ab * ket_w;
            if (i == j && ib > ia) continue;
            for (int ic = 0; ic < nc; ++ic) {
                int id_end = (k == l) ? (ic + 1) : nd;
                int lam0 = sh_c.ao_offset + ic;
                for (int id = 0; id < id_end; ++id) {
                    if (i == k && j == l && (ia < ic || (ia == ic && ib < id))) continue;
                    int sig0 = sh_d.ao_offset + id;
                    double val = (double)row[ic * nd + id];
                    contract_quartet_element_td_canonical(
                        val, mu0, nu0, lam0, sig0, n,
                        b_sym, b_anti, do_j, do_k_sym, do_k_anti,
                        d_sym, d_anti, out_j, out_ks, out_ka
                    );
                }
            }
        }
    }
    __syncwarp();
}

extern "C" __global__ void direct_eval_d_td_f64_kernel(
    const DirectShellGpu* __restrict__ shells, const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims, const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache, uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl, int count, int n,
    int b_sym, int b_anti, int do_j, int do_k_sym, int do_k_anti,
    double omega, int has_omega,
    const double* __restrict__ d_boys_f64, const float* __restrict__ d_boys_f32,
    const double* __restrict__ d_sym, const double* __restrict__ d_anti,
    double* __restrict__ out_j, double* __restrict__ out_ks, double* __restrict__ out_ka
) {
    eval_d_warp_td_impl<double>(
        shells, pairs, prims, pair_prefix, eri_cache, cache_valid, wl, count, n,
        b_sym, b_anti, do_j, do_k_sym, do_k_anti, omega, has_omega, d_boys_f64, d_boys_f32,
        d_sym, d_anti, out_j, out_ks, out_ka
    );
}

extern "C" __global__ void direct_eval_d_td_f32_kernel(
    const DirectShellGpu* __restrict__ shells, const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims, const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache, uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl, int count, int n,
    int b_sym, int b_anti, int do_j, int do_k_sym, int do_k_anti,
    double omega, int has_omega,
    const double* __restrict__ d_boys_f64, const float* __restrict__ d_boys_f32,
    const double* __restrict__ d_sym, const double* __restrict__ d_anti,
    double* __restrict__ out_j, double* __restrict__ out_ks, double* __restrict__ out_ka
) {
    eval_d_warp_td_impl<float>(
        shells, pairs, prims, pair_prefix, eri_cache, cache_valid, wl, count, n,
        b_sym, b_anti, do_j, do_k_sym, do_k_anti, omega, has_omega, d_boys_f64, d_boys_f32,
        d_sym, d_anti, out_j, out_ks, out_ka
    );
}

template <typename T>
__device__ __forceinline__ void eval_f_lowket_td_impl(
    const DirectShellGpu* __restrict__ shells,
    const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims,
    const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache,
    uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl,
    int count,
    int n,
    int b_sym, int b_anti,
    int do_j, int do_k_sym, int do_k_anti,
    double omega,
    int has_omega,
    const double* __restrict__ d_boys_f64,
    const float* __restrict__ d_boys_f32,
    const Comp6* __restrict__ comps6,
    const double* __restrict__ d_sym,
    const double* __restrict__ d_anti,
    double* __restrict__ out_j,
    double* __restrict__ out_ks,
    double* __restrict__ out_ka
) {
    extern __shared__ unsigned char flow_dyn[];
    const int warp_in_blk = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int warp_id = (int)((blockIdx.x * blockDim.x + threadIdx.x) >> 5);
    if (warp_id >= count) return;

    T* wmem = ((T*)flow_dyn) + warp_in_blk * FLOW_STRIDE_T;
    T* vrr_cont = wmem + FLOW_VRR_OFF;
    T* Va       = wmem + FLOW_VA_OFF;   // [84 * 9]
    T* Vc1      = wmem + FLOW_VC1_OFF;  // [3 * 84 * 2]

    const WorkItem item = wl[warp_id];
    const DirectShellPairGpu& raw_bra = pairs[item.pi];
    const DirectShellPairGpu& raw_ket = pairs[item.qi];
    const int raw_max_ab = shells[raw_bra.shell_i].l + shells[raw_bra.shell_j].l;
    const int raw_max_cd = shells[raw_ket.shell_i].l + shells[raw_ket.shell_j].l;
    const int swap = (raw_max_cd > raw_max_ab) ? 1 : 0;

    const DirectShellPairGpu& bra = swap ? raw_ket : raw_bra;
    const DirectShellPairGpu& ket = swap ? raw_bra : raw_ket;
    const int i = bra.shell_i, j = bra.shell_j;
    const int k = ket.shell_i, l = ket.shell_j;
    const DirectShellGpu& sh_a = shells[i];
    const DirectShellGpu& sh_b = shells[j];
    const DirectShellGpu& sh_c = shells[k];
    const DirectShellGpu& sh_d = shells[l];
    const int la = sh_a.l, lb = sh_b.l, lc = sh_c.l, ld = sh_d.l;
    const int na = sh_a.n_funcs, nb = sh_b.n_funcs, nc = sh_c.n_funcs, nd = sh_d.n_funcs;
    const int max_ab = la + lb;
    const int max_cd = lc + ld;
    const int max_m = max_ab + max_cd;
    const int L_START[8] = {0, 1, 4, 10, 20, 35, 56, 84};
    const int n_a = L_START[max_ab + 1];
    const int n_c = L_START[max_cd + 1];
    const int D_K[6] = {0, 0, 0, 1, 1, 2};
    const int D_L[6] = {0, 1, 2, 1, 2, 2};

    for (int idx = lane; idx < n_a * 10; idx += 32) {
        vrr_cont[idx] = (T)0.0;
    }
    __syncwarp();

    const T two_pi25 = (T)34.986836655249725693;
    for (int pab_i = 0; pab_i < bra.n_prim_pairs; ++pab_i) {
        const DirectPrimPairGpu& pab = prims[bra.prim_pair_start + pab_i];
        const T p = (T)pab.gamma;
        const T inv_2p = (T)0.5 / p;
        for (int pcd_i = 0; pcd_i < ket.n_prim_pairs; ++pcd_i) {
            const DirectPrimPairGpu& pcd = prims[ket.prim_pair_start + pcd_i];
            const T q = (T)pcd.gamma;
            const T inv_2q = (T)0.5 / q;
            const T zeta = p + q;
            const T inv_zeta = (T)1.0 / zeta;
            const T inv_2zeta = (T)0.5 * inv_zeta;
            const T rho = p * q * inv_zeta;
            const T w0 = (p * (T)pab.p[0] + q * (T)pcd.p[0]) * inv_zeta;
            const T w1 = (p * (T)pab.p[1] + q * (T)pcd.p[1]) * inv_zeta;
            const T w2 = (p * (T)pab.p[2] + q * (T)pcd.p[2]) * inv_zeta;
            const T wp[3] = {w0 - (T)pab.p[0], w1 - (T)pab.p[1], w2 - (T)pab.p[2]};
            const T wq[3] = {w0 - (T)pcd.p[0], w1 - (T)pcd.p[1], w2 - (T)pcd.p[2]};
            const T dx = (T)pab.p[0] - (T)pcd.p[0];
            const T dy = (T)pab.p[1] - (T)pcd.p[1];
            const T dz = (T)pab.p[2] - (T)pcd.p[2];
            const T pq2 = dx * dx + dy * dy + dz * dz;
            const T rho_over_p = rho / p;
            const T rho_over_q = rho / q;
            const T scale = two_pi25 / (p * q * sqrt(zeta)) * (T)pab.kab_w * (T)pcd.kab_w;

            if (lane == 0) {
                T boys[9];
                if constexpr (sizeof(T) == 8) {
                    boys_batch_table_f64(max_m, rho, pq2, omega, has_omega, d_boys_f64, boys);
                } else {
                    boys_batch_table_f32(max_m, rho, pq2, (float)omega, has_omega, d_boys_f32, boys);
                }
                for (int m = 0; m <= max_m; ++m) Va[m] = scale * boys[m];
            }
            __syncwarp();

            for (int la_cur = 1; la_cur <= max_ab; ++la_cur) {
                int a_beg = L_START[la_cur], a_end = L_START[la_cur + 1];
                for (int a = a_beg + lane; a < a_end; a += 32) {
                    const Comp6 ca = comps6[a];
                    int u = ca.axis, i1 = ca.idx1, i2 = ca.idx2, nk = ca.n_k;
                    for (int m = 0; m <= max_m - la_cur; ++m) {
                        T val = (T)pab.pa[u] * Va[i1 * 9 + m] + wp[u] * Va[i1 * 9 + m + 1];
                        if (nk > 0) val += (T)nk * inv_2p * (Va[i2 * 9 + m] - rho_over_p * Va[i2 * 9 + m + 1]);
                        Va[a * 9 + m] = val;
                    }
                }
                __syncwarp();
            }

            if (lc == 0) {
                for (int a = lane; a < n_a; a += 32) {
                    vrr_cont[a * 10 + 0] += Va[a * 9 + 0];
                }
            }

            if (max_cd >= 1) {
                int m_lim = max_cd - 1;
                for (int a = lane; a < n_a; a += 32) {
                    const Comp6 ca = comps6[a];
                    for (int w = 0; w < 3; ++w) {
                        int sub_a = ca.sub[w];
                        int aw = (w == 0) ? ca.x : ((w == 1) ? ca.y : ca.z);
                        for (int m = 0; m <= m_lim; ++m) {
                            T val = (T)pcd.pa[w] * Va[a * 9 + m] + wq[w] * Va[a * 9 + m + 1];
                            if (sub_a >= 0) val += (T)aw * inv_2zeta * Va[sub_a * 9 + m + 1];
                            Vc1[(w * 84 + a) * 2 + m] = val;
                        }
                        if (lc <= 1) vrr_cont[a * 10 + 1 + w] += Vc1[(w * 84 + a) * 2 + 0];
                    }
                }
                __syncwarp();
            }

            if (max_cd >= 2) {
                for (int a = lane; a < n_a; a += 32) {
                    const Comp6 ca = comps6[a];
                    for (int kl = 0; kl < 6; ++kl) {
                        int w = D_K[kl], z = D_L[kl];
                        int sub_a = ca.sub[w];
                        int aw = (w == 0) ? ca.x : ((w == 1) ? ca.y : ca.z);
                        T val = (T)pcd.pa[w] * Vc1[(z * 84 + a) * 2 + 0]
                              + wq[w]          * Vc1[(z * 84 + a) * 2 + 1];
                        if (w == z) val += inv_2q * (Va[a * 9 + 0] - rho_over_q * Va[a * 9 + 1]);
                        if (sub_a >= 0) val += (T)aw * inv_2zeta * Vc1[(z * 84 + sub_a) * 2 + 1];
                        vrr_cont[a * 10 + 4 + kl] += val;
                    }
                }
            }
            __syncwarp();
        }
    }

    // Reuse dead Va + Vc1 (1260 T elements >= 100 * 9 = 900 max) as eri_blk
    T* eri_blk = wmem + FLOW_VA_OFF;
    const T ab_vec[3] = {
        (T)(sh_a.center[0] - sh_b.center[0]),
        (T)(sh_a.center[1] - sh_b.center[1]),
        (T)(sh_a.center[2] - sh_b.center[2])
    };
    const T cd_vec[3] = {
        (T)(sh_c.center[0] - sh_d.center[0]),
        (T)(sh_c.center[1] - sh_d.center[1]),
        (T)(sh_c.center[2] - sh_d.center[2])
    };
    const int a_off = L_START[la], c_off = L_START[lc];
    const int bra_w = na * nb, ket_w = nc * nd;
    const int orig_bra_w = swap ? ket_w : bra_w;
    const int distinct = (i != j && k != l && (i != k || j != l)) ? 1 : 0;
    const int write_cache = (sizeof(T) == 8 && has_omega == 0 && (int)item.qi < raw_bra.cached_kets && eri_cache != nullptr) ? 1 : 0;
    const uint64_t cache_base = write_cache ? (raw_bra.cache_data_offset + pair_prefix[item.qi] * (uint64_t)orig_bra_w) : 0;

    for (int ab = lane; ab < bra_w; ab += 32) {
        int ia = ab / nb, ib = ab - ia * nb;
        double sab = sh_a.comp_scales[ia] * sh_b.comp_scales[ib];
        T bra_c[10];
        hrr_bra_L3_flat<10, T>(comps6, vrr_cont, a_off + ia, ib, lb, n_c, ab_vec, bra_c);
        for (int ic = 0; ic < nc; ++ic) {
            int c_idx = c_off + ic;
            double sabc = sab * sh_c.comp_scales[ic];
            for (int id = 0; id < nd; ++id) {
                double val = sabc * sh_d.comp_scales[id] * (double)hrr_ket_L3_flat<T>(comps6, bra_c, c_idx, id, ld, cd_vec);
                int flat = ab * ket_w + ic * nd + id;
                eri_blk[flat] = (T)val;
                if (write_cache) {
                    uint64_t c_flat = swap
                        ? ((uint64_t)(ic * nd + id) * (uint64_t)bra_w + (uint64_t)ab)
                        : (uint64_t)flat;
                    eri_cache[cache_base + c_flat] = val;
                }
            }
        }
    }
    __syncwarp();
    if (write_cache && lane == 0) {
        cache_valid[(size_t)raw_bra.cache_valid_offset + (size_t)item.qi] = 1;
    }

    const size_t nn = (size_t)n * (size_t)n;
    for (int ab = lane; ab < bra_w; ab += 32) {
        int ia = ab / nb, ib = ab - ia * nb;
        int mu0 = sh_a.ao_offset + ia, nu0 = sh_b.ao_offset + ib;
        const T* row = eri_blk + ab * ket_w;

        if (distinct) {
            size_t mu_n = (size_t)mu0 * (size_t)n;
            size_t nu_n = (size_t)nu0 * (size_t)n;
            if (do_j || do_k_sym) {
                for (int b = 0; b < b_sym; ++b) {
                    const double* ds = d_sym + (size_t)b * nn;
                    double* oj = do_j ? (out_j + (size_t)b * nn) : nullptr;
                    double* oks = do_k_sym ? (out_ks + (size_t)b * nn) : nullptr;
                    double d_mn2 = do_j ? (2.0 * ds[mu_n + nu0]) : 0.0;
                    double acc_mn = 0.0;
                    for (int ic = 0; ic < nc; ++ic) {
                        int lam0 = sh_c.ao_offset + ic;
                        size_t lam_n = (size_t)lam0 * (size_t)n;
                        double d_nl = do_k_sym ? ds[nu_n + lam0] : 0.0;
                        double d_ml = do_k_sym ? ds[mu_n + lam0] : 0.0;
                        double acc_ml = 0.0, acc_nl = 0.0;
                        for (int id = 0; id < nd; ++id) {
                            double val = (double)row[ic * nd + id];
                            if (val != 0.0) {
                                int sig0 = sh_d.ao_offset + id;
                                if (do_j) {
                                    acc_mn += val * ds[lam_n + sig0];
                                    atomicAdd(&oj[lam_n + sig0], val * d_mn2);
                                }
                                if (do_k_sym) {
                                    acc_ml += val * ds[nu_n + sig0];
                                    acc_nl += val * ds[mu_n + sig0];
                                    atomicAdd(&oks[mu_n + sig0], val * d_nl);
                                    atomicAdd(&oks[nu_n + sig0], val * d_ml);
                                }
                            }
                        }
                        if (do_k_sym) {
                            if (acc_ml != 0.0) atomicAdd(&oks[mu_n + lam0], acc_ml);
                            if (acc_nl != 0.0) atomicAdd(&oks[nu_n + lam0], acc_nl);
                        }
                    }
                    if (do_j && acc_mn != 0.0) {
                        atomicAdd(&oj[mu_n + nu0], 2.0 * acc_mn);
                    }
                }
            }
            if (do_k_anti) {
                for (int b = 0; b < b_anti; ++b) {
                    const double* da = d_anti + (size_t)b * nn;
                    double* oka = out_ka + (size_t)b * nn;
                    for (int ic = 0; ic < nc; ++ic) {
                        int lam0 = sh_c.ao_offset + ic;
                        double d_nl = da[nu_n + lam0];
                        double d_ml = da[mu_n + lam0];
                        double acc_ml = 0.0, acc_nl = 0.0;
                        for (int id = 0; id < nd; ++id) {
                            double val = (double)row[ic * nd + id];
                            if (val != 0.0) {
                                int sig0 = sh_d.ao_offset + id;
                                acc_ml += val * da[nu_n + sig0];
                                acc_nl += val * da[mu_n + sig0];
                                atomicAdd(&oka[mu_n + sig0], val * d_nl);
                                atomicAdd(&oka[nu_n + sig0], val * d_ml);
                            }
                        }
                        if (acc_ml != 0.0) atomicAdd(&oka[mu_n + lam0], acc_ml);
                        if (acc_nl != 0.0) atomicAdd(&oka[nu_n + lam0], acc_nl);
                    }
                }
            }
        } else {
            if (i == j && ib > ia) continue;
            for (int ic = 0; ic < nc; ++ic) {
                int id_end = (k == l) ? (ic + 1) : nd;
                int lam0 = sh_c.ao_offset + ic;
                for (int id = 0; id < id_end; ++id) {
                    if (i == k && j == l && (ia < ic || (ia == ic && ib < id))) continue;
                    int sig0 = sh_d.ao_offset + id;
                    double val = (double)row[ic * nd + id];
                    contract_quartet_element_td_canonical(
                        val, mu0, nu0, lam0, sig0, n,
                        b_sym, b_anti, do_j, do_k_sym, do_k_anti,
                        d_sym, d_anti, out_j, out_ks, out_ka
                    );
                }
            }
        }
    }
    __syncwarp();
}

extern "C" __global__ void direct_eval_f_lowket_td_f64_kernel(
    const DirectShellGpu* __restrict__ shells,
    const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims,
    const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache,
    uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl,
    int count,
    int n,
    int b_sym, int b_anti,
    int do_j, int do_k_sym, int do_k_anti,
    double omega,
    int has_omega,
    const double* __restrict__ d_boys_f64,
    const float* __restrict__ d_boys_f32,
    const Comp6* __restrict__ comps6,
    const double* __restrict__ d_sym,
    const double* __restrict__ d_anti,
    double* __restrict__ out_j,
    double* __restrict__ out_ks,
    double* __restrict__ out_ka
) {
    eval_f_lowket_td_impl<double>(
        shells, pairs, prims, pair_prefix, eri_cache, cache_valid, wl, count, n,
        b_sym, b_anti, do_j, do_k_sym, do_k_anti, omega, has_omega, d_boys_f64, d_boys_f32,
        comps6, d_sym, d_anti, out_j, out_ks, out_ka
    );
}

extern "C" __global__ void direct_eval_f_lowket_td_f32_kernel(
    const DirectShellGpu* __restrict__ shells,
    const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims,
    const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache,
    uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl,
    int count,
    int n,
    int b_sym, int b_anti,
    int do_j, int do_k_sym, int do_k_anti,
    double omega,
    int has_omega,
    const double* __restrict__ d_boys_f64,
    const float* __restrict__ d_boys_f32,
    const Comp6* __restrict__ comps6,
    const double* __restrict__ d_sym,
    const double* __restrict__ d_anti,
    double* __restrict__ out_j,
    double* __restrict__ out_ks,
    double* __restrict__ out_ka
) {
    eval_f_lowket_td_impl<float>(
        shells, pairs, prims, pair_prefix, eri_cache, cache_valid, wl, count, n,
        b_sym, b_anti, do_j, do_k_sym, do_k_anti, omega, has_omega, d_boys_f64, d_boys_f32,
        comps6, d_sym, d_anti, out_j, out_ks, out_ka
    );
}

extern "C" __global__ void direct_eval_f_td_f64_kernel(
    const DirectShellGpu* __restrict__ shells,
    const DirectShellPairGpu* __restrict__ pairs,
    const DirectPrimPairGpu* __restrict__ prims,
    const uint64_t* __restrict__ pair_prefix,
    double* __restrict__ eri_cache,
    uint8_t* __restrict__ cache_valid,
    const WorkItem* __restrict__ wl,
    int count,
    int n,
    int b_sym, int b_anti,
    int do_j, int do_k_sym, int do_k_anti,
    double omega,
    int has_omega,
    const double* __restrict__ d_boys_f64,
    const Comp6* __restrict__ comps6,
    double* __restrict__ f_vrr_scratch, // gridDim.x * 84 * 84 * 13
    const double* __restrict__ d_sym,
    const double* __restrict__ d_anti,
    double* __restrict__ out_j,
    double* __restrict__ out_ks,
    double* __restrict__ out_ka
) {
    extern __shared__ double vrr_cont[];
    const int tid = (int)threadIdx.x;
    double* V = f_vrr_scratch + (size_t)blockIdx.x * (size_t)(84 * 84 * 13);
    const int L_START[8] = {0, 1, 4, 10, 20, 35, 56, 84};
    const size_t nn = (size_t)n * (size_t)n;

    for (int qid = (int)blockIdx.x; qid < count; qid += (int)gridDim.x) {
        const WorkItem item = wl[qid];
        const DirectShellPairGpu& bra = pairs[item.pi];
        const DirectShellPairGpu& ket = pairs[item.qi];
        const int i = bra.shell_i, j = bra.shell_j;
        const int k = ket.shell_i, l = ket.shell_j;
        const DirectShellGpu& sh_a = shells[i];
        const DirectShellGpu& sh_b = shells[j];
        const DirectShellGpu& sh_c = shells[k];
        const DirectShellGpu& sh_d = shells[l];
        const int la = sh_a.l, lb = sh_b.l, lc = sh_c.l, ld = sh_d.l;
        const int na = sh_a.n_funcs, nb = sh_b.n_funcs, nc = sh_c.n_funcs, nd = sh_d.n_funcs;
        const int max_ab = la + lb;
        const int max_cd = lc + ld;
        const int max_m = max_ab + max_cd;
        const int n_a = L_START[max_ab + 1];
        const int n_c = L_START[max_cd + 1];
        const size_t str_m = (size_t)(max_m + 1);
        const size_t str_cm = (size_t)n_c * str_m;

        for (int idx = tid; idx < n_a * 84; idx += (int)blockDim.x) {
            vrr_cont[idx] = 0.0;
        }
        __syncthreads();

        const double two_pi25 = 34.986836655249725693;
        for (int pab_i = 0; pab_i < bra.n_prim_pairs; ++pab_i) {
            const DirectPrimPairGpu& pab = prims[bra.prim_pair_start + pab_i];
            const double p = pab.gamma;
            const double inv_2p = 0.5 / p;
            for (int pcd_i = 0; pcd_i < ket.n_prim_pairs; ++pcd_i) {
                const DirectPrimPairGpu& pcd = prims[ket.prim_pair_start + pcd_i];
                const double q = pcd.gamma;
                const double inv_2q = 0.5 / q;
                const double zeta = p + q;
                const double inv_zeta = 1.0 / zeta;
                const double inv_2zeta = 0.5 * inv_zeta;
                const double rho = p * q * inv_zeta;
                const double w0 = (p * pab.p[0] + q * pcd.p[0]) * inv_zeta;
                const double w1 = (p * pab.p[1] + q * pcd.p[1]) * inv_zeta;
                const double w2 = (p * pab.p[2] + q * pcd.p[2]) * inv_zeta;
                const double wp[3] = {w0 - pab.p[0], w1 - pab.p[1], w2 - pab.p[2]};
                const double wq[3] = {w0 - pcd.p[0], w1 - pcd.p[1], w2 - pcd.p[2]};
                const double dx = pab.p[0] - pcd.p[0];
                const double dy = pab.p[1] - pcd.p[1];
                const double dz = pab.p[2] - pcd.p[2];
                const double pq2 = dx * dx + dy * dy + dz * dz;
                const double rho_over_p = rho / p;
                const double rho_over_q = rho / q;
                const double scale = two_pi25 / (p * q * sqrt(zeta)) * pab.kab_w * pcd.kab_w;

                if (tid == 0) {
                    double boys[13];
                    boys_batch_table_f64(max_m, rho, pq2, omega, has_omega, d_boys_f64, boys);
                    for (int m = 0; m <= max_m; ++m) V[m] = scale * boys[m];
                }
                __syncthreads();

                for (int la_cur = 1; la_cur <= max_ab; ++la_cur) {
                    int a_beg = L_START[la_cur], a_end = L_START[la_cur + 1];
                    for (int a = a_beg + tid; a < a_end; a += (int)blockDim.x) {
                        const Comp6 ca = comps6[a];
                        int u = ca.axis, i1 = ca.idx1, i2 = ca.idx2, nk = ca.n_k;
                        for (int m = 0; m <= max_m - la_cur; ++m) {
                            double val = pab.pa[u] * V[(size_t)i1 * str_cm + m]
                                       + wp[u]     * V[(size_t)i1 * str_cm + m + 1];
                            if (nk > 0) {
                                val += (double)nk * inv_2p * (V[(size_t)i2 * str_cm + m]
                                    - rho_over_p * V[(size_t)i2 * str_cm + m + 1]);
                            }
                            V[(size_t)a * str_cm + m] = val;
                        }
                    }
                    __syncthreads();
                }

                for (int lc_cur = 1; lc_cur <= max_cd; ++lc_cur) {
                    int c_beg = L_START[lc_cur], c_end = L_START[lc_cur + 1];
                    int n_c_lvl = c_end - c_beg;
                    int total_ac = n_a * n_c_lvl;
                    for (int ac = tid; ac < total_ac; ac += (int)blockDim.x) {
                        int a = ac / n_c_lvl;
                        int c = c_beg + (ac - a * n_c_lvl);
                        const Comp6 ca = comps6[a];
                        const Comp6 cc = comps6[c];
                        int w = cc.axis, c1 = cc.idx1, c2 = cc.idx2, nk = cc.n_k;
                        int sub_a = ca.sub[w];
                        int aw = (w == 0) ? ca.x : ((w == 1) ? ca.y : ca.z);
                        int m_top = max_m - ca.L - lc_cur;
                        for (int m = 0; m <= m_top; ++m) {
                            double val = pcd.pa[w] * V[(size_t)a * str_cm + (size_t)c1 * str_m + m]
                                       + wq[w]     * V[(size_t)a * str_cm + (size_t)c1 * str_m + m + 1];
                            if (nk > 0) {
                                val += (double)nk * inv_2q * (V[(size_t)a * str_cm + (size_t)c2 * str_m + m]
                                    - rho_over_q * V[(size_t)a * str_cm + (size_t)c2 * str_m + m + 1]);
                            }
                            if (sub_a >= 0) {
                                val += (double)aw * inv_2zeta * V[(size_t)sub_a * str_cm + (size_t)c1 * str_m + m + 1];
                            }
                            V[(size_t)a * str_cm + (size_t)c * str_m + m] = val;
                        }
                    }
                    __syncthreads();
                }

                for (int idx = tid; idx < n_a * n_c; idx += (int)blockDim.x) {
                    int a = idx / n_c;
                    int c = idx - a * n_c;
                    vrr_cont[a * 84 + c] += V[(size_t)a * str_cm + (size_t)c * str_m];
                }
                __syncthreads();
            }
        }

        const double ab_vec[3] = {
            sh_a.center[0] - sh_b.center[0],
            sh_a.center[1] - sh_b.center[1],
            sh_a.center[2] - sh_b.center[2]
        };
        const double cd_vec[3] = {
            sh_c.center[0] - sh_d.center[0],
            sh_c.center[1] - sh_d.center[1],
            sh_c.center[2] - sh_d.center[2]
        };
        const int a_off = L_START[la], c_off = L_START[lc];
        const int bra_w = na * nb, ket_w = nc * nd;
        const int distinct = (i != j && k != l && (i != k || j != l)) ? 1 : 0;
        const int write_cache = (has_omega == 0 && (int)item.qi < bra.cached_kets && eri_cache != nullptr) ? 1 : 0;
        const uint64_t cache_base = write_cache ? (bra.cache_data_offset + pair_prefix[item.qi] * (uint64_t)bra_w) : 0;

        for (int ab = tid; ab < bra_w; ab += (int)blockDim.x) {
            int ia = ab / nb, ib = ab - ia * nb;
            int mu0 = sh_a.ao_offset + ia, nu0 = sh_b.ao_offset + ib;
            double sab = sh_a.comp_scales[ia] * sh_b.comp_scales[ib];
            double bra_c[84];
            hrr_bra_L3_flat<84>(comps6, vrr_cont, a_off + ia, ib, lb, n_c, ab_vec, bra_c);
            double row[100];
            for (int ic = 0; ic < nc; ++ic) {
                int c_idx = c_off + ic;
                double sabc = sab * sh_c.comp_scales[ic];
                for (int id = 0; id < nd; ++id) {
                    double val = sabc * sh_d.comp_scales[id] * hrr_ket_L3_flat(comps6, bra_c, c_idx, id, ld, cd_vec);
                    int cd = ic * nd + id;
                    row[cd] = val;
                    if (write_cache) {
                        eri_cache[cache_base + (uint64_t)(ab * ket_w + cd)] = val;
                    }
                }
            }

            if (distinct) {
                size_t mu_n = (size_t)mu0 * (size_t)n;
                size_t nu_n = (size_t)nu0 * (size_t)n;
                if (do_j || do_k_sym) {
                    for (int b = 0; b < b_sym; ++b) {
                        const double* ds = d_sym + (size_t)b * nn;
                        double* oj = do_j ? (out_j + (size_t)b * nn) : nullptr;
                        double* oks = do_k_sym ? (out_ks + (size_t)b * nn) : nullptr;
                        double d_mn2 = do_j ? (2.0 * ds[mu_n + nu0]) : 0.0;
                        double acc_mn = 0.0;
                        for (int ic = 0; ic < nc; ++ic) {
                            int lam0 = sh_c.ao_offset + ic;
                            size_t lam_n = (size_t)lam0 * (size_t)n;
                            double d_nl = do_k_sym ? ds[nu_n + lam0] : 0.0;
                            double d_ml = do_k_sym ? ds[mu_n + lam0] : 0.0;
                            double acc_ml = 0.0, acc_nl = 0.0;
                            for (int id = 0; id < nd; ++id) {
                                double val = row[ic * nd + id];
                                if (val != 0.0) {
                                    int sig0 = sh_d.ao_offset + id;
                                    if (do_j) {
                                        acc_mn += val * ds[lam_n + sig0];
                                        atomicAdd(&oj[lam_n + sig0], val * d_mn2);
                                    }
                                    if (do_k_sym) {
                                        acc_ml += val * ds[nu_n + sig0];
                                        acc_nl += val * ds[mu_n + sig0];
                                        atomicAdd(&oks[mu_n + sig0], val * d_nl);
                                        atomicAdd(&oks[nu_n + sig0], val * d_ml);
                                    }
                                }
                            }
                            if (do_k_sym) {
                                if (acc_ml != 0.0) atomicAdd(&oks[mu_n + lam0], acc_ml);
                                if (acc_nl != 0.0) atomicAdd(&oks[nu_n + lam0], acc_nl);
                            }
                        }
                        if (do_j && acc_mn != 0.0) {
                            atomicAdd(&oj[mu_n + nu0], 2.0 * acc_mn);
                        }
                    }
                }
                if (do_k_anti) {
                    for (int b = 0; b < b_anti; ++b) {
                        const double* da = d_anti + (size_t)b * nn;
                        double* oka = out_ka + (size_t)b * nn;
                        for (int ic = 0; ic < nc; ++ic) {
                            int lam0 = sh_c.ao_offset + ic;
                            double d_nl = da[nu_n + lam0];
                            double d_ml = da[mu_n + lam0];
                            double acc_ml = 0.0, acc_nl = 0.0;
                            for (int id = 0; id < nd; ++id) {
                                double val = row[ic * nd + id];
                                if (val != 0.0) {
                                    int sig0 = sh_d.ao_offset + id;
                                    acc_ml += val * da[nu_n + sig0];
                                    acc_nl += val * da[mu_n + sig0];
                                    atomicAdd(&oka[mu_n + sig0], val * d_nl);
                                    atomicAdd(&oka[nu_n + sig0], val * d_ml);
                                }
                            }
                            if (acc_ml != 0.0) atomicAdd(&oka[mu_n + lam0], acc_ml);
                            if (acc_nl != 0.0) atomicAdd(&oka[nu_n + lam0], acc_nl);
                        }
                    }
                }
            } else {
                if (i == j && ib > ia) continue;
                for (int ic = 0; ic < nc; ++ic) {
                    int id_end = (k == l) ? (ic + 1) : nd;
                    int lam0 = sh_c.ao_offset + ic;
                    for (int id = 0; id < id_end; ++id) {
                        if (i == k && j == l && (ia < ic || (ia == ic && ib < id))) continue;
                        int sig0 = sh_d.ao_offset + id;
                        double val = row[ic * nd + id];
                        contract_quartet_element_td_canonical(
                            val, mu0, nu0, lam0, sig0, n,
                            b_sym, b_anti, do_j, do_k_sym, do_k_anti,
                            d_sym, d_anti, out_j, out_ks, out_ka
                        );
                    }
                }
            }
        }
        __syncthreads();
        if (write_cache && tid == 0) {
            cache_valid[(size_t)bra.cache_valid_offset + (size_t)item.qi] = 1;
        }
        __syncthreads();
    }
}

// ============================================================================
// M5b Analytical Gradient CUDA Kernels (Vxc Force, 3c RI-J Grad, 4c ERI Grad)
// ============================================================================

#define VXC_GRAD_MAX_ACTIVE_AO 256

extern "C" __global__ void vxc_grad_force_kernel(
    const AoShellGpu* __restrict__ shells,
    const AoPrimGpu* __restrict__ prims,
    const AoCompGpu* __restrict__ comps,
    const GridPtGpu* __restrict__ pts,
    const int* __restrict__ cand_offsets,
    const int* __restrict__ cand_shells,
    const double* __restrict__ pa_mat,
    const double* __restrict__ pb_mat,
    const double* __restrict__ wxc_in, // [n_pts * 8]: w*vra, w*uax, w*uay, w*uaz, w*vrb, w*ubx, w*uby, w*ubz
    double* __restrict__ grad_out,     // [n_atoms * 3]
    int n_pts,
    int n_ao,
    int is_rks
) {
    int g = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= n_pts) return;

    size_t wo = (size_t)g * 8;
    const double w_vra = wxc_in[wo];
    const double w_uax = wxc_in[wo + 1];
    const double w_uay = wxc_in[wo + 2];
    const double w_uaz = wxc_in[wo + 3];
    const double w_vrb = wxc_in[wo + 4];
    const double w_ubx = wxc_in[wo + 5];
    const double w_uby = wxc_in[wo + 6];
    const double w_ubz = wxc_in[wo + 7];
    if (w_vra == 0.0 && w_uax == 0.0 && w_uay == 0.0 && w_uaz == 0.0
        && w_vrb == 0.0 && w_ubx == 0.0 && w_uby == 0.0 && w_ubz == 0.0) {
        return;
    }

    const GridPtGpu pt = pts[g];
    const int c_start = cand_offsets[pt.batch_id];
    const int c_end = cand_offsets[pt.batch_id + 1];

    int act_mu[VXC_GRAD_MAX_ACTIVE_AO];
    double act_val[VXC_GRAD_MAX_ACTIVE_AO];
    double act_gx[VXC_GRAD_MAX_ACTIVE_AO];
    double act_gy[VXC_GRAD_MAX_ACTIVE_AO];
    double act_gz[VXC_GRAD_MAX_ACTIVE_AO];
    int n_act = 0;
    bool overflow = false;

    for (int ci = c_start; ci < c_end && !overflow; ++ci) {
        const AoShellGpu sh = shells[cand_shells[ci]];
        const double dx = pt.x - sh.center[0];
        const double dy = pt.y - sh.center[1];
        const double dz = pt.z - sh.center[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > sh.r2_cutoff) continue;

        double r0 = 0.0, r1 = 0.0, r2_rad = 0.0;
        for (int pi = 0; pi < sh.n_prims; ++pi) {
            const AoPrimGpu pr = prims[sh.prim_start + pi];
            const double e = pr.weighted_norm * exp(-pr.exponent * r2);
            r0 += e;
            r1 -= 2.0 * pr.exponent * e;
            r2_rad += 4.0 * pr.exponent * pr.exponent * e;
        }
        if (fabs(r0) < 1e-18 && fabs(r1) < 1e-18 && fabs(r2_rad) < 1e-18) continue;

        for (int ic = 0; ic < sh.n_funcs; ++ic) {
            const AoCompGpu cp = comps[sh.comp_start + ic];
            double px, dpx, d2px, py, dpy, d2py, pz, dpz, d2pz;
            pow_d0_d1_d2_dev(dx, cp.lx, px, dpx, d2px);
            pow_d0_d1_d2_dev(dy, cp.ly, py, dpy, d2py);
            pow_d0_d1_d2_dev(dz, cp.lz, pz, dpz, d2pz);
            const double m = px * py * pz;
            const double val = cp.scale * m * r0;
            const double gx = cp.scale * (dpx * py * pz * r0 + m * dx * r1);
            const double gy = cp.scale * (px * dpy * pz * r0 + m * dy * r1);
            const double gz = cp.scale * (px * py * dpz * r0 + m * dz * r1);
            if (n_act >= VXC_GRAD_MAX_ACTIVE_AO) {
                overflow = true;
                break;
            }
            act_mu[n_act] = sh.ao_offset + ic;
            act_val[n_act] = val;
            act_gx[n_act] = gx;
            act_gy[n_act] = gy;
            act_gz[n_act] = gz;
            n_act++;
        }
    }

    if (n_act == 0 && !overflow) return;

    double sum_ao_force[3] = {0.0, 0.0, 0.0};

    for (int ci = c_start; ci < c_end; ++ci) {
        const AoShellGpu sh = shells[cand_shells[ci]];
        const double dx = pt.x - sh.center[0];
        const double dy = pt.y - sh.center[1];
        const double dz = pt.z - sh.center[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > sh.r2_cutoff) continue;

        double r0 = 0.0, r1 = 0.0, r2_rad = 0.0;
        for (int pi = 0; pi < sh.n_prims; ++pi) {
            const AoPrimGpu pr = prims[sh.prim_start + pi];
            const double e = pr.weighted_norm * exp(-pr.exponent * r2);
            r0 += e;
            r1 -= 2.0 * pr.exponent * e;
            r2_rad += 4.0 * pr.exponent * pr.exponent * e;
        }
        if (fabs(r0) < 1e-18 && fabs(r1) < 1e-18 && fabs(r2_rad) < 1e-18) continue;

        for (int ic = 0; ic < sh.n_funcs; ++ic) {
            const AoCompGpu cp = comps[sh.comp_start + ic];
            double px, dpx, d2px, py, dpy, d2py, pz, dpz, d2pz;
            pow_d0_d1_d2_dev(dx, cp.lx, px, dpx, d2px);
            pow_d0_d1_d2_dev(dy, cp.ly, py, dpy, d2py);
            pow_d0_d1_d2_dev(dz, cp.lz, pz, dpz, d2pz);
            const double m = px * py * pz;
            const double dm0 = dpx * py * pz;
            const double dm1 = px * dpy * pz;
            const double dm2 = px * py * dpz;

            const double gx = cp.scale * (dm0 * r0 + m * dx * r1);
            const double gy = cp.scale * (dm1 * r0 + m * dy * r1);
            const double gz = cp.scale * (dm2 * r0 + m * dz * r1);

            const double h_xx = cp.scale * (d2px * py * pz * r0 + (2.0 * dm0 * dx + m) * r1 + m * dx * dx * r2_rad);
            const double h_xy = cp.scale * (dpx * dpy * pz * r0 + (dm0 * dy + dm1 * dx) * r1 + m * dx * dy * r2_rad);
            const double h_xz = cp.scale * (dpx * py * dpz * r0 + (dm0 * dz + dm2 * dx) * r1 + m * dx * dz * r2_rad);
            const double h_yy = cp.scale * (px * d2py * pz * r0 + (2.0 * dm1 * dy + m) * r1 + m * dy * dy * r2_rad);
            const double h_yz = cp.scale * (px * dpy * dpz * r0 + (dm1 * dz + dm2 * dy) * r1 + m * dy * dz * r2_rad);
            const double h_zz = cp.scale * (px * py * d2pz * r0 + (2.0 * dm2 * dz + m) * r1 + m * dz * dz * r2_rad);

            const int mu = sh.ao_offset + ic;
            const double* pa_row = pa_mat + (size_t)mu * (size_t)n_ao;
            const double* pb_row = is_rks ? nullptr : (pb_mat + (size_t)mu * (size_t)n_ao);

            double sa = 0.0, gpax = 0.0, gpay = 0.0, gpaz = 0.0;
            double sb = 0.0, gpbx = 0.0, gpby = 0.0, gpbz = 0.0;

            if (!overflow) {
                for (int j = 0; j < n_act; ++j) {
                    int mj = act_mu[j];
                    double pa_v = pa_row[mj];
                    double jv = act_val[j], jgx = act_gx[j], jgy = act_gy[j], jgz = act_gz[j];
                    sa += pa_v * jv;
                    gpax += pa_v * jgx;
                    gpay += pa_v * jgy;
                    gpaz += pa_v * jgz;
                    if (!is_rks) {
                        double pb_v = pb_row[mj];
                        sb += pb_v * jv;
                        gpbx += pb_v * jgx;
                        gpby += pb_v * jgy;
                        gpbz += pb_v * jgz;
                    }
                }
            } else {
                for (int cj = c_start; cj < c_end; ++cj) {
                    const AoShellGpu sh_j = shells[cand_shells[cj]];
                    const double jdx = pt.x - sh_j.center[0];
                    const double jdy = pt.y - sh_j.center[1];
                    const double jdz = pt.z - sh_j.center[2];
                    const double jr2 = jdx * jdx + jdy * jdy + jdz * jdz;
                    if (jr2 > sh_j.r2_cutoff) continue;
                    double jr0 = 0.0, jr1 = 0.0, jr2_rad = 0.0;
                    for (int pi = 0; pi < sh_j.n_prims; ++pi) {
                        const AoPrimGpu pr = prims[sh_j.prim_start + pi];
                        const double e = pr.weighted_norm * exp(-pr.exponent * jr2);
                        jr0 += e;
                        jr1 -= 2.0 * pr.exponent * e;
                        jr2_rad += 4.0 * pr.exponent * pr.exponent * e;
                    }
                    if (fabs(jr0) < 1e-18 && fabs(jr1) < 1e-18 && fabs(jr2_rad) < 1e-18) continue;
                    for (int jc = 0; jc < sh_j.n_funcs; ++jc) {
                        const AoCompGpu jcp = comps[sh_j.comp_start + jc];
                        double jpx, jdpx, jd2px, jpy, jdpy, jd2py, jpz, jdpz, jd2pz;
                        pow_d0_d1_d2_dev(jdx, jcp.lx, jpx, jdpx, jd2px);
                        pow_d0_d1_d2_dev(jdy, jcp.ly, jpy, jdpy, jd2py);
                        pow_d0_d1_d2_dev(jdz, jcp.lz, jpz, jdpz, jd2pz);
                        const double jm = jpx * jpy * jpz;
                        const double jv = jcp.scale * jm * jr0;
                        const double jgx = jcp.scale * (jdpx * jpy * jpz * jr0 + jm * jdx * jr1);
                        const double jgy = jcp.scale * (jpx * jdpy * jpz * jr0 + jm * jdy * jr1);
                        const double jgz = jcp.scale * (jpx * jpy * jdpz * jr0 + jm * jdz * jr1);
                        int mj = sh_j.ao_offset + jc;
                        double pa_v = pa_row[mj];
                        sa += pa_v * jv;
                        gpax += pa_v * jgx;
                        gpay += pa_v * jgy;
                        gpaz += pa_v * jgz;
                        if (!is_rks) {
                            double pb_v = pb_row[mj];
                            sb += pb_v * jv;
                            gpbx += pb_v * jgx;
                            gpby += pb_v * jgy;
                            gpbz += pb_v * jgz;
                        }
                    }
                }
            }

            if (is_rks) {
                sb = sa;
                gpbx = gpax;
                gpby = gpay;
                gpbz = gpaz;
            }

            const double ua_gpa = w_uax * gpax + w_uay * gpay + w_uaz * gpaz;
            const double ub_gpb = w_ubx * gpbx + w_uby * gpby + w_ubz * gpbz;

            const double g_arr[3] = {gx, gy, gz};
            const double h_rows[3][3] = {
                {h_xx, h_xy, h_xz},
                {h_xy, h_yy, h_yz},
                {h_xz, h_yz, h_zz}
            };
            for (int q = 0; q < 3; ++q) {
                double dphi = g_arr[q];
                double ta = w_vra * dphi * sa
                          + (w_uax * h_rows[q][0] + w_uay * h_rows[q][1] + w_uaz * h_rows[q][2]) * sa
                          + dphi * ua_gpa;
                double tb = w_vrb * dphi * sb
                          + (w_ubx * h_rows[q][0] + w_uby * h_rows[q][1] + w_ubz * h_rows[q][2]) * sb
                          + dphi * ub_gpb;
                double f_aq = -2.0 * (ta + tb);
                atomicAdd(&grad_out[(size_t)sh.atom_index * 3 + (size_t)q], f_aq);
                sum_ao_force[q] += f_aq;
            }
        }
    }

    for (int q = 0; q < 3; ++q) {
        atomicAdd(&grad_out[(size_t)pt.host_atom * 3 + (size_t)q], -sum_ao_force[q]);
    }
}

extern "C" __global__ void vxc_grad_force_mgga_kernel(
    const AoShellGpu* __restrict__ shells,
    const AoPrimGpu* __restrict__ prims,
    const AoCompGpu* __restrict__ comps,
    const GridPtGpu* __restrict__ pts,
    const int* __restrict__ cand_offsets,
    const int* __restrict__ cand_shells,
    const double* __restrict__ pa_mat,
    const double* __restrict__ pb_mat,
    const double* __restrict__ wxc_in, // [n_pts * 10]: w*vra, w*uax, w*uay, w*uaz, 0.5*w*vta, w*vrb, w*ubx, w*uby, w*ubz, 0.5*w*vtb
    double* __restrict__ grad_out,
    int n_pts,
    int n_ao,
    int is_rks
) {
    int g = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (g >= n_pts) return;

    size_t wo = (size_t)g * 10;
    const double w_vra = wxc_in[wo], w_uax = wxc_in[wo + 1], w_uay = wxc_in[wo + 2], w_uaz = wxc_in[wo + 3], w_vta = wxc_in[wo + 4];
    const double w_vrb = wxc_in[wo + 5], w_ubx = wxc_in[wo + 6], w_uby = wxc_in[wo + 7], w_ubz = wxc_in[wo + 8], w_vtb = wxc_in[wo + 9];
    if (w_vra == 0.0 && w_uax == 0.0 && w_uay == 0.0 && w_uaz == 0.0 && w_vta == 0.0
        && w_vrb == 0.0 && w_ubx == 0.0 && w_uby == 0.0 && w_ubz == 0.0 && w_vtb == 0.0) {
        return;
    }

    const GridPtGpu pt = pts[g];
    const int c_start = cand_offsets[pt.batch_id];
    const int c_end = cand_offsets[pt.batch_id + 1];

    int act_mu[VXC_GRAD_MAX_ACTIVE_AO];
    double act_val[VXC_GRAD_MAX_ACTIVE_AO];
    double act_gx[VXC_GRAD_MAX_ACTIVE_AO];
    double act_gy[VXC_GRAD_MAX_ACTIVE_AO];
    double act_gz[VXC_GRAD_MAX_ACTIVE_AO];
    int n_act = 0;
    bool overflow = false;

    for (int ci = c_start; ci < c_end && !overflow; ++ci) {
        const AoShellGpu sh = shells[cand_shells[ci]];
        const double dx = pt.x - sh.center[0];
        const double dy = pt.y - sh.center[1];
        const double dz = pt.z - sh.center[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > sh.r2_cutoff) continue;
        double r0 = 0.0, r1 = 0.0, r2_rad = 0.0;
        for (int pi = 0; pi < sh.n_prims; ++pi) {
            const AoPrimGpu pr = prims[sh.prim_start + pi];
            const double e = pr.weighted_norm * exp(-pr.exponent * r2);
            r0 += e;
            r1 -= 2.0 * pr.exponent * e;
            r2_rad += 4.0 * pr.exponent * pr.exponent * e;
        }
        if (fabs(r0) < 1e-18 && fabs(r1) < 1e-18 && fabs(r2_rad) < 1e-18) continue;
        for (int ic = 0; ic < sh.n_funcs; ++ic) {
            const AoCompGpu cp = comps[sh.comp_start + ic];
            double px, dpx, d2px, py, dpy, d2py, pz, dpz, d2pz;
            pow_d0_d1_d2_dev(dx, cp.lx, px, dpx, d2px);
            pow_d0_d1_d2_dev(dy, cp.ly, py, dpy, d2py);
            pow_d0_d1_d2_dev(dz, cp.lz, pz, dpz, d2pz);
            const double m = px * py * pz;
            const double val = cp.scale * m * r0;
            const double gx = cp.scale * (dpx * py * pz * r0 + m * dx * r1);
            const double gy = cp.scale * (px * dpy * pz * r0 + m * dy * r1);
            const double gz = cp.scale * (px * py * dpz * r0 + m * dz * r1);
            if (n_act >= VXC_GRAD_MAX_ACTIVE_AO) {
                overflow = true;
                break;
            }
            act_mu[n_act] = sh.ao_offset + ic;
            act_val[n_act] = val;
            act_gx[n_act] = gx;
            act_gy[n_act] = gy;
            act_gz[n_act] = gz;
            n_act++;
        }
    }

    if (n_act == 0 && !overflow) return;
    double sum_ao_force[3] = {0.0, 0.0, 0.0};

    for (int ci = c_start; ci < c_end; ++ci) {
        const AoShellGpu sh = shells[cand_shells[ci]];
        const double dx = pt.x - sh.center[0];
        const double dy = pt.y - sh.center[1];
        const double dz = pt.z - sh.center[2];
        const double r2 = dx * dx + dy * dy + dz * dz;
        if (r2 > sh.r2_cutoff) continue;
        double r0 = 0.0, r1 = 0.0, r2_rad = 0.0;
        for (int pi = 0; pi < sh.n_prims; ++pi) {
            const AoPrimGpu pr = prims[sh.prim_start + pi];
            const double e = pr.weighted_norm * exp(-pr.exponent * r2);
            r0 += e;
            r1 -= 2.0 * pr.exponent * e;
            r2_rad += 4.0 * pr.exponent * pr.exponent * e;
        }
        if (fabs(r0) < 1e-18 && fabs(r1) < 1e-18 && fabs(r2_rad) < 1e-18) continue;

        for (int ic = 0; ic < sh.n_funcs; ++ic) {
            const AoCompGpu cp = comps[sh.comp_start + ic];
            double px, dpx, d2px, py, dpy, d2py, pz, dpz, d2pz;
            pow_d0_d1_d2_dev(dx, cp.lx, px, dpx, d2px);
            pow_d0_d1_d2_dev(dy, cp.ly, py, dpy, d2py);
            pow_d0_d1_d2_dev(dz, cp.lz, pz, dpz, d2pz);
            const double m = px * py * pz;
            const double dm0 = dpx * py * pz, dm1 = px * dpy * pz, dm2 = px * py * dpz;
            const double gx = cp.scale * (dm0 * r0 + m * dx * r1);
            const double gy = cp.scale * (dm1 * r0 + m * dy * r1);
            const double gz = cp.scale * (dm2 * r0 + m * dz * r1);
            const double h_xx = cp.scale * (d2px * py * pz * r0 + (2.0 * dm0 * dx + m) * r1 + m * dx * dx * r2_rad);
            const double h_xy = cp.scale * (dpx * dpy * pz * r0 + (dm0 * dy + dm1 * dx) * r1 + m * dx * dy * r2_rad);
            const double h_xz = cp.scale * (dpx * py * dpz * r0 + (dm0 * dz + dm2 * dx) * r1 + m * dx * dz * r2_rad);
            const double h_yy = cp.scale * (px * d2py * pz * r0 + (2.0 * dm1 * dy + m) * r1 + m * dy * dy * r2_rad);
            const double h_yz = cp.scale * (px * dpy * dpz * r0 + (dm1 * dz + dm2 * dy) * r1 + m * dy * dz * r2_rad);
            const double h_zz = cp.scale * (px * py * d2pz * r0 + (2.0 * dm2 * dz + m) * r1 + m * dz * dz * r2_rad);

            const int mu = sh.ao_offset + ic;
            const double* pa_row = pa_mat + (size_t)mu * (size_t)n_ao;
            const double* pb_row = is_rks ? nullptr : (pb_mat + (size_t)mu * (size_t)n_ao);
            double sa = 0.0, gpax = 0.0, gpay = 0.0, gpaz = 0.0;
            double sb = 0.0, gpbx = 0.0, gpby = 0.0, gpbz = 0.0;
            if (!overflow) {
                for (int j = 0; j < n_act; ++j) {
                    int mj = act_mu[j];
                    double pa_v = pa_row[mj];
                    double jv = act_val[j], jgx = act_gx[j], jgy = act_gy[j], jgz = act_gz[j];
                    sa += pa_v * jv; gpax += pa_v * jgx; gpay += pa_v * jgy; gpaz += pa_v * jgz;
                    if (!is_rks) {
                        double pb_v = pb_row[mj];
                        sb += pb_v * jv; gpbx += pb_v * jgx; gpby += pb_v * jgy; gpbz += pb_v * jgz;
                    }
                }
            } else {
                for (int cj = c_start; cj < c_end; ++cj) {
                    const AoShellGpu sh_j = shells[cand_shells[cj]];
                    const double jdx = pt.x - sh_j.center[0];
                    const double jdy = pt.y - sh_j.center[1];
                    const double jdz = pt.z - sh_j.center[2];
                    const double jr2 = jdx * jdx + jdy * jdy + jdz * jdz;
                    if (jr2 > sh_j.r2_cutoff) continue;
                    double jr0 = 0.0, jr1 = 0.0;
                    for (int pi = 0; pi < sh_j.n_prims; ++pi) {
                        const AoPrimGpu pr = prims[sh_j.prim_start + pi];
                        const double e = pr.weighted_norm * exp(-pr.exponent * jr2);
                        jr0 += e; jr1 -= 2.0 * pr.exponent * e;
                    }
                    if (fabs(jr0) < 1e-18 && fabs(jr1) < 1e-18) continue;
                    for (int jc = 0; jc < sh_j.n_funcs; ++jc) {
                        const AoCompGpu jcp = comps[sh_j.comp_start + jc];
                        double jpx, jdpx, jpy, jdpy, jpz, jdpz;
                        pow_d0_d1_dev(jdx, jcp.lx, jpx, jdpx);
                        pow_d0_d1_dev(jdy, jcp.ly, jpy, jdpy);
                        pow_d0_d1_dev(jdz, jcp.lz, jpz, jdpz);
                        const double jm = jpx * jpy * jpz;
                        const double jv = jcp.scale * jm * jr0;
                        const double jgx = jcp.scale * (jdpx * jpy * jpz * jr0 + jm * jdx * jr1);
                        const double jgy = jcp.scale * (jpx * jdpy * jpz * jr0 + jm * jdy * jr1);
                        const double jgz = jcp.scale * (jpx * jpy * jdpz * jr0 + jm * jdz * jr1);
                        int mj = sh_j.ao_offset + jc;
                        double pa_v = pa_row[mj];
                        sa += pa_v * jv; gpax += pa_v * jgx; gpay += pa_v * jgy; gpaz += pa_v * jgz;
                        if (!is_rks) {
                            double pb_v = pb_row[mj];
                            sb += pb_v * jv; gpbx += pb_v * jgx; gpby += pb_v * jgy; gpbz += pb_v * jgz;
                        }
                    }
                }
            }
            if (is_rks) { sb = sa; gpbx = gpax; gpby = gpay; gpbz = gpaz; }
            const double ua_gpa = w_uax * gpax + w_uay * gpay + w_uaz * gpaz;
            const double ub_gpb = w_ubx * gpbx + w_uby * gpby + w_ubz * gpbz;
            const double g_arr[3] = {gx, gy, gz};
            const double h_rows[3][3] = {{h_xx, h_xy, h_xz}, {h_xy, h_yy, h_yz}, {h_xz, h_yz, h_zz}};
            for (int q = 0; q < 3; ++q) {
                double dphi = g_arr[q];
                double ta = w_vra * dphi * sa
                          + (w_uax * h_rows[q][0] + w_uay * h_rows[q][1] + w_uaz * h_rows[q][2]) * sa
                          + dphi * ua_gpa
                          + w_vta * (h_rows[q][0] * gpax + h_rows[q][1] * gpay + h_rows[q][2] * gpaz);
                double tb = w_vrb * dphi * sb
                          + (w_ubx * h_rows[q][0] + w_uby * h_rows[q][1] + w_ubz * h_rows[q][2]) * sb
                          + dphi * ub_gpb
                          + w_vtb * (h_rows[q][0] * gpbx + h_rows[q][1] * gpby + h_rows[q][2] * gpbz);
                double f_aq = -2.0 * (ta + tb);
                atomicAdd(&grad_out[(size_t)sh.atom_index * 3 + (size_t)q], f_aq);
                sum_ao_force[q] += f_aq;
            }
        }
    }
    for (int q = 0; q < 3; ++q) {
        atomicAdd(&grad_out[(size_t)pt.host_atom * 3 + (size_t)q], -sum_ao_force[q]);
    }
}

extern "C" __global__ void rij_grad_v_kernel(
    const Grad3cAuxShellGpu* __restrict__ aux_shells,
    const Grad3cAuxPrimGpu* __restrict__ aux_prims,
    const Grad3cShellPairGpu* __restrict__ shell_pairs,
    const Grad3cPrimPairGpu* __restrict__ prim_pairs,
    const double* __restrict__ p_mat,
    double* __restrict__ v_out,
    int n_aux_shells,
    int n_shell_pairs,
    int n_ao
) {
    int sp_idx = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    int p_idx = (int)blockIdx.y;
    if (sp_idx >= n_shell_pairs || p_idx >= n_aux_shells) return;

    const Grad3cAuxShellGpu aux = aux_shells[p_idx];
    const Grad3cShellPairGpu sp = shell_pairs[sp_idx];
    if (aux.bound * sp.q_ij < 1e-12) return;

    const int lp = aux.lp;
    const int li = sp.li;
    const int lj = sp.lj;
    const int np = (lp == 0) ? 1 : ((lp == 1) ? 3 : ((lp == 2) ? 6 : 10));
    const int ni = (li == 0) ? 1 : ((li == 1) ? 3 : 6);
    const int nj = (lj == 0) ? 1 : ((lj == 1) ? 3 : 6);

    double acc[360];
    const int blk_len = np * ni * nj;
    for (int k = 0; k < blk_len; ++k) acc[k] = 0.0;

    const int max_m = lp + li + lj;
    const int l_ket = li + lj;
    const int n_ket = (l_ket + 1) * (l_ket + 2) * (l_ket + 3) / 6;
    const double rp0 = aux.center[0];
    const double rp1 = aux.center[1];
    const double rp2 = aux.center[2];
    const int D_K[6] = {0, 0, 0, 1, 1, 2};
    const int D_L[6] = {0, 1, 2, 1, 2, 2};
    const int comp_off_i = (li == 0) ? 0 : ((li == 1) ? 1 : 4);

    for (int pp_i = 0; pp_i < aux.n_prims; ++pp_i) {
        const Grad3cAuxPrimGpu ap = aux_prims[aux.prim_start + pp_i];
        const double p = ap.gamma_p;
        const double inv_2p = 0.5 / p;

        for (int ij_i = 0; ij_i < sp.n_prims; ++ij_i) {
            const Grad3cPrimPairGpu pp = prim_pairs[sp.prim_start + ij_i];
            const double q = pp.q;
            const double zeta = p + q;
            const double inv_zeta = 1.0 / zeta;
            const double inv_2zeta = 0.5 * inv_zeta;
            const double rho = p * q * inv_zeta;
            const double dx = rp0 - pp.p_center[0];
            const double dy = rp1 - pp.p_center[1];
            const double dz = rp2 - pp.p_center[2];
            const double pq2 = dx * dx + dy * dy + dz * dz;

            double boys[8];
            boys_batch_dev(max_m, rho * pq2, boys);
            const double pref = pp.two_pi25_kab_w_over_q * ap.cp_lead / (p * sqrt(zeta));

            const double wx = (p * rp0 + q * pp.p_center[0]) * inv_zeta;
            const double wy = (p * rp1 + q * pp.p_center[1]) * inv_zeta;
            const double wz = (p * rp2 + q * pp.p_center[2]) * inv_zeta;
            const double wp[3] = {wx - rp0, wy - rp1, wz - rp2};
            const double wq[3] = {wx - pp.p_center[0], wy - pp.p_center[1], wz - pp.p_center[2]};
            const double inv_2q = 0.5 / q;
            const double rho_over_q = rho / q;
            const double rho_over_p = rho / p;

            double V0[35][8];
            for (int m = 0; m <= max_m; ++m) V0[0][m] = pref * boys[m];
            for (int idx = 1; idx < n_ket; ++idx) {
                const Comp3C& c = COMPS_3C[idx];
                int axis = c.axis, idx1 = c.idx1, idx2 = c.idx2, n_k = c.n_k;
                for (int m = 0; m <= max_m - c.L; ++m) {
                    double val = pp.qc[axis] * V0[idx1][m] + wq[axis] * V0[idx1][m + 1];
                    if (n_k > 0) val += (double)n_k * inv_2q * (V0[idx2][m] - rho_over_q * V0[idx2][m + 1]);
                    V0[idx][m] = val;
                }
            }

            double V_P[10][35];
            if (lp == 0) {
                for (int idx = 0; idx < n_ket; ++idx) V_P[0][idx] = V0[idx][0];
            } else if (lp == 1) {
                for (int u = 0; u < 3; ++u) {
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        double val = wp[u] * V0[idx][1];
                        int sub_idx = c.sub[u];
                        if (sub_idx >= 0) {
                            int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                            val += (double)cu * inv_2zeta * V0[sub_idx][1];
                        }
                        V_P[u][idx] = val;
                    }
                }
            } else if (lp == 2) {
                double V1[3][35][2];
                for (int u = 0; u < 3; ++u) {
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        int sub_idx = c.sub[u];
                        int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                        for (int m_sub = 0; m_sub < 2; ++m_sub) {
                            double val = wp[u] * V0[idx][m_sub + 1];
                            if (sub_idx >= 0) val += (double)cu * inv_2zeta * V0[sub_idx][m_sub + 1];
                            V1[u][idx][m_sub] = val;
                        }
                    }
                }
                for (int kl = 0; kl < 6; ++kl) {
                    int u = D_K[kl], v = D_L[kl];
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        double val = wp[u] * V1[v][idx][1];
                        if (u == v) val += inv_2p * (V0[idx][0] - rho_over_p * V0[idx][1]);
                        int sub_idx = c.sub[u];
                        if (sub_idx >= 0) {
                            int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                            val += (double)cu * inv_2zeta * V1[v][sub_idx][1];
                        }
                        V_P[kl][idx] = val;
                    }
                }
            } else {
                double V1[3][35][3];
                for (int u = 0; u < 3; ++u) {
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        int sub_idx = c.sub[u];
                        int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                        for (int m_sub = 0; m_sub < 3; ++m_sub) {
                            double val = wp[u] * V0[idx][m_sub + 1];
                            if (sub_idx >= 0) val += (double)cu * inv_2zeta * V0[sub_idx][m_sub + 1];
                            V1[u][idx][m_sub] = val;
                        }
                    }
                }
                double V_D[6][35];
                for (int kl = 0; kl < 6; ++kl) {
                    int u = D_K[kl], v = D_L[kl];
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        double val = wp[u] * V1[v][idx][2];
                        if (u == v) val += inv_2p * (V0[idx][1] - rho_over_p * V0[idx][2]);
                        int sub_idx = c.sub[u];
                        if (sub_idx >= 0) {
                            int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                            val += (double)cu * inv_2zeta * V1[v][sub_idx][2];
                        }
                        V_D[kl][idx] = val;
                    }
                }
                for (int pf = 0; pf < 10; ++pf) {
                    const Comp3C& cp_f = COMPS_3C[10 + pf];
                    int u = cp_f.axis, d_idx = cp_f.idx1 - 4, p_idx_v1 = cp_f.idx2 - 1, n_k = cp_f.n_k;
                    for (int idx = 0; idx < n_ket; ++idx) {
                        const Comp3C& c = COMPS_3C[idx];
                        double val = wp[u] * V_D[d_idx][idx];
                        if (n_k > 0) val += (double)n_k * inv_2p * (V1[p_idx_v1][idx][0] - rho_over_p * V1[p_idx_v1][idx][1]);
                        int sub_idx = c.sub[u];
                        if (sub_idx >= 0) {
                            int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                            val += (double)cu * inv_2zeta * V_D[d_idx][sub_idx];
                        }
                        V_P[pf][idx] = val;
                    }
                }
            }

            for (int pf = 0; pf < np; ++pf) {
                int p_blk = pf * ni * nj;
                for (int a = 0; a < ni; ++a) {
                    int a_idx = comp_off_i + a;
                    for (int b = 0; b < nj; ++b) {
                        double val;
                        if (lj == 0) {
                            val = V_P[pf][a_idx];
                        } else if (lj == 1) {
                            int k = b;
                            int a_k = ADD_AXIS_3C[a_idx][k];
                            val = V_P[pf][a_k] + sp.ab_vec[k] * V_P[pf][a_idx];
                        } else {
                            int k = D_K[b], l = D_L[b];
                            int a_k = ADD_AXIS_3C[a_idx][k];
                            int a_kl = ADD_AXIS_3C[a_k][l];
                            int a_l = ADD_AXIS_3C[a_idx][l];
                            double t1 = V_P[pf][a_kl] + sp.ab_vec[l] * V_P[pf][a_k];
                            double t2 = V_P[pf][a_l] + sp.ab_vec[l] * V_P[pf][a_idx];
                            val = t1 + sp.ab_vec[k] * t2;
                        }
                        acc[p_blk + a * nj + b] += val;
                    }
                }
            }
        }
    }

    const double deg = sp.same_shell ? 1.0 : 2.0;
    for (int pf = 0; pf < np; ++pf) {
        double p_sum = 0.0;
        int p_blk = pf * ni * nj;
        for (int mu = 0; mu < ni; ++mu) {
            const double* p_row = p_mat + (size_t)(sp.ao_off_i + mu) * (size_t)n_ao;
            double si = sp.comp_scales_i[mu];
            for (int nu = 0; nu < nj; ++nu) {
                p_sum += acc[p_blk + mu * nj + nu] * si * sp.comp_scales_j[nu] * p_row[sp.ao_off_j + nu];
            }
        }
        double contrib = deg * aux.comp_scales[pf] * p_sum;
        if (contrib != 0.0) {
            atomicAdd(&v_out[aux.ao_offset + pf], contrib);
        }
    }
}

template <typename T>
__device__ __forceinline__ T hrr_ket_stride_dev(
    const Comp6* __restrict__ comps7,
    const T* __restrict__ row,
    int c_idx,
    int dx, int dy, int dz,
    const T* __restrict__ cd_vec
) {
    static const double BINOM5[5][5] = {
        {1.0, 0.0, 0.0, 0.0, 0.0},
        {1.0, 1.0, 0.0, 0.0, 0.0},
        {1.0, 2.0, 1.0, 0.0, 0.0},
        {1.0, 3.0, 3.0, 1.0, 0.0},
        {1.0, 4.0, 6.0, 4.0, 1.0}
    };
    T px[5], py[5], pz[5];
    px[0] = (T)1.0; for (int k = 1; k <= dx; ++k) px[k] = px[k - 1] * cd_vec[0];
    py[0] = (T)1.0; for (int k = 1; k <= dy; ++k) py[k] = py[k - 1] * cd_vec[1];
    pz[0] = (T)1.0; for (int k = 1; k <= dz; ++k) pz[k] = pz[k - 1] * cd_vec[2];

    T sum = (T)0.0;
    int cx_idx = c_idx;
    for (int ux = 0; ux <= dx; ++ux) {
        T wx = (T)BINOM5[dx][ux] * px[dx - ux];
        int cy_idx = cx_idx;
        for (int uy = 0; uy <= dy; ++uy) {
            T wxy = wx * (T)BINOM5[dy][uy] * py[dy - uy];
            int cz_idx = cy_idx;
            for (int uz = 0; uz <= dz; ++uz) {
                sum += (wxy * (T)BINOM5[dz][uz] * pz[dz - uz]) * row[cz_idx];
                if (uz < dz) cz_idx = comps7[cz_idx].add[2];
            }
            if (uy < dy) cy_idx = comps7[cy_idx].add[1];
        }
        if (ux < dx) cx_idx = comps7[cx_idx].add[0];
    }
    return sum;
}

template <typename T>
__device__ __forceinline__ T hrr_bra_stride_dev(
    const Comp6* __restrict__ comps7,
    const T* __restrict__ vrr_cont,
    int row_stride,
    int a_idx,
    int bx, int by, int bz,
    int c_idx,
    int dx, int dy, int dz,
    const T* __restrict__ ab_vec,
    const T* __restrict__ cd_vec
) {
    static const double BINOM5[5][5] = {
        {1.0, 0.0, 0.0, 0.0, 0.0},
        {1.0, 1.0, 0.0, 0.0, 0.0},
        {1.0, 2.0, 1.0, 0.0, 0.0},
        {1.0, 3.0, 3.0, 1.0, 0.0},
        {1.0, 4.0, 6.0, 4.0, 1.0}
    };
    T px[5], py[5], pz[5];
    px[0] = (T)1.0; for (int k = 1; k <= bx; ++k) px[k] = px[k - 1] * ab_vec[0];
    py[0] = (T)1.0; for (int k = 1; k <= by; ++k) py[k] = py[k - 1] * ab_vec[1];
    pz[0] = (T)1.0; for (int k = 1; k <= bz; ++k) pz[k] = pz[k - 1] * ab_vec[2];

    T sum = (T)0.0;
    int ax_idx = a_idx;
    for (int ux = 0; ux <= bx; ++ux) {
        T wx = (T)BINOM5[bx][ux] * px[bx - ux];
        int ay_idx = ax_idx;
        for (int uy = 0; uy <= by; ++uy) {
            T wxy = wx * (T)BINOM5[by][uy] * py[by - uy];
            int az_idx = ay_idx;
            for (int uz = 0; uz <= bz; ++uz) {
                T w = wxy * (T)BINOM5[bz][uz] * pz[bz - uz];
                sum += w * hrr_ket_stride_dev<T>(
                    comps7,
                    vrr_cont + (size_t)az_idx * (size_t)row_stride,
                    c_idx, dx, dy, dz, cd_vec
                );
                if (uz < bz) az_idx = comps7[az_idx].add[2];
            }
            if (uy < by) ay_idx = comps7[ay_idx].add[1];
        }
        if (ux < bx) ax_idx = comps7[ax_idx].add[0];
    }
    return sum;
}

// 1 warp per (sp_idx, p_idx), 2 warps (64 threads) per block.
// Shared memory per warp: 1512 doubles = 12,096 bytes (24,192 bytes/block).
#define RIJ_G3C_V0_OFF 0
#define RIJ_G3C_V1_OFF (56 * 9)
#define RIJ_G3C_VD_OFF (56 * 9 + 3 * 56 * 3)
#define RIJ_G3C_U0_OFF (56 * 9 + 3 * 56 * 3 + 6 * 56)
#define RIJ_G3C_UA_OFF (RIJ_G3C_U0_OFF + 56)
#define RIJ_G3C_UB_OFF (RIJ_G3C_U0_OFF + 112)
#define RIJ_G3C_STRIDE 1512

extern "C" __global__ void rij_grad_3c_kernel(
    const Grad3cAuxShellGpu* __restrict__ aux_shells,
    const Grad3cAuxPrimGpu* __restrict__ aux_prims,
    const Grad3cShellPairGpu* __restrict__ shell_pairs,
    const Grad3cPrimPairGpu* __restrict__ prim_pairs,
    const Comp6* __restrict__ comps7,
    const double* __restrict__ x_vec,
    const double* __restrict__ p_mat,
    double* __restrict__ grad_out,
    int n_aux_shells,
    int n_shell_pairs,
    int n_ao
) {
    __shared__ double smem[2 * RIJ_G3C_STRIDE];
    const int warp_in_blk = (int)(threadIdx.x >> 5);
    const int lane = (int)(threadIdx.x & 31);
    const int sp_idx = (int)blockIdx.x * 2 + warp_in_blk;
    const int p_idx = (int)blockIdx.y;
    if (sp_idx >= n_shell_pairs || p_idx >= n_aux_shells) return;

    const Grad3cAuxShellGpu aux = aux_shells[p_idx];
    const Grad3cShellPairGpu sp = shell_pairs[sp_idx];
    if (aux.bound * sp.q_ij < 1e-12) return;
    if (aux.atom_index == sp.atom_i && sp.atom_i == sp.atom_j) return;

    const int lp = aux.lp;
    const int li = sp.li;
    const int lj = sp.lj;
    const int np = (lp == 0) ? 1 : ((lp == 1) ? 3 : ((lp == 2) ? 6 : 10));
    const int ni = (li == 0) ? 1 : ((li == 1) ? 3 : 6);
    const int nj = (lj == 0) ? 1 : ((lj == 1) ? 3 : 6);

    double w_p_eff[10];
    double max_xp = 0.0;
    for (int pf = 0; pf < np; ++pf) {
        double v = x_vec[aux.ao_offset + pf] * aux.comp_scales[pf];
        w_p_eff[pf] = v;
        double av = fabs(v);
        if (av > max_xp) max_xp = av;
    }
    if (max_xp < 1e-18) return;

    const int L_START[7] = {0, 1, 4, 10, 20, 35, 56};
    const int max_ab = li + lj + 1; // <= 5
    const int max_m = lp + max_ab;  // <= 8
    const int n_ket = L_START[max_ab + 1]; // <= 56

    double* wmem = smem + warp_in_blk * RIJ_G3C_STRIDE;
    double* V0  = wmem + RIJ_G3C_V0_OFF;
    double* V1  = wmem + RIJ_G3C_V1_OFF;
    double* V_D = wmem + RIJ_G3C_VD_OFF;
    double* U0  = wmem + RIJ_G3C_U0_OFF;
    double* Ua  = wmem + RIJ_G3C_UA_OFF;
    double* Ub  = wmem + RIJ_G3C_UB_OFF;

    for (int k = lane; k < n_ket; k += 32) {
        U0[k] = 0.0;
        Ua[k] = 0.0;
        Ub[k] = 0.0;
    }
    __syncwarp();

    const int D_K[6] = {0, 0, 0, 1, 1, 2};
    const int D_L[6] = {0, 1, 2, 1, 2, 2};
    const double rp0 = aux.center[0], rp1 = aux.center[1], rp2 = aux.center[2];

    for (int pp_i = 0; pp_i < aux.n_prims; ++pp_i) {
        const Grad3cAuxPrimGpu ap = aux_prims[aux.prim_start + pp_i];
        const double p = ap.gamma_p;
        const double inv_2p = 0.5 / p;
        const double cp_lead = ap.cp_lead;

        for (int ij_i = 0; ij_i < sp.n_prims; ++ij_i) {
            const Grad3cPrimPairGpu pp = prim_pairs[sp.prim_start + ij_i];
            const double q = pp.q;
            const double zeta = p + q;
            const double inv_zeta = 1.0 / zeta;
            const double inv_2zeta = 0.5 * inv_zeta;
            const double rho = p * q * inv_zeta;
            const double inv_2q = 0.5 / q;
            const double rho_over_q = rho / q;
            const double rho_over_p = rho / p;
            const double dx = rp0 - pp.p_center[0];
            const double dy = rp1 - pp.p_center[1];
            const double dz = rp2 - pp.p_center[2];
            const double pq2 = dx * dx + dy * dy + dz * dz;
            const double pref = pp.two_pi25_kab_w_over_q / (p * sqrt(zeta));

            if (lane == 0) {
                double boys[9];
                boys_batch_dev(max_m, rho * pq2, boys);
                for (int m = 0; m <= max_m; ++m) V0[m] = pref * boys[m];
            }
            __syncwarp();

            const double wx = (p * rp0 + q * pp.p_center[0]) * inv_zeta;
            const double wy = (p * rp1 + q * pp.p_center[1]) * inv_zeta;
            const double wz = (p * rp2 + q * pp.p_center[2]) * inv_zeta;
            const double wp[3] = {wx - rp0, wy - rp1, wz - rp2};
            const double wq[3] = {wx - pp.p_center[0], wy - pp.p_center[1], wz - pp.p_center[2]};

            for (int l_cur = 1; l_cur <= max_ab; ++l_cur) {
                int k_beg = L_START[l_cur], k_end = L_START[l_cur + 1];
                for (int k = k_beg + lane; k < k_end; k += 32) {
                    const Comp6 c = comps7[k];
                    int axis = c.axis, i1 = c.idx1, i2 = c.idx2, nk = c.n_k;
                    for (int m = 0; m <= max_m - l_cur; ++m) {
                        double val = pp.qc[axis] * V0[i1 * 9 + m] + wq[axis] * V0[i1 * 9 + m + 1];
                        if (nk > 0) val += (double)nk * inv_2q * (V0[i2 * 9 + m] - rho_over_q * V0[i2 * 9 + m + 1]);
                        V0[k * 9 + m] = val;
                    }
                }
                __syncwarp();
            }

            if (lp == 0) {
                for (int k = lane; k < n_ket; k += 32) {
                    double s = w_p_eff[0] * V0[k * 9 + 0];
                    double w0 = cp_lead * s;
                    U0[k] += w0;
                    Ua[k] += (2.0 * pp.alpha) * w0;
                    Ub[k] += (2.0 * pp.beta) * w0;
                }
            } else if (lp == 1) {
                for (int k = lane; k < n_ket; k += 32) {
                    const Comp6 c = comps7[k];
                    double s = 0.0;
                    for (int u = 0; u < 3; ++u) {
                        double val = wp[u] * V0[k * 9 + 1];
                        int sub_idx = c.sub[u];
                        if (sub_idx >= 0) {
                            int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                            val += (double)cu * inv_2zeta * V0[sub_idx * 9 + 1];
                        }
                        s += w_p_eff[u] * val;
                    }
                    double w0 = cp_lead * s;
                    U0[k] += w0;
                    Ua[k] += (2.0 * pp.alpha) * w0;
                    Ub[k] += (2.0 * pp.beta) * w0;
                }
            } else if (lp == 2) {
                for (int k = lane; k < n_ket; k += 32) {
                    const Comp6 c = comps7[k];
                    for (int u = 0; u < 3; ++u) {
                        int sub_idx = c.sub[u];
                        int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                        double val = wp[u] * V0[k * 9 + 2];
                        if (sub_idx >= 0) val += (double)cu * inv_2zeta * V0[sub_idx * 9 + 2];
                        V1[(u * 56 + k) * 3 + 1] = val;
                    }
                }
                __syncwarp();
                for (int k = lane; k < n_ket; k += 32) {
                    const Comp6 c = comps7[k];
                    double s = 0.0;
                    for (int kl = 0; kl < 6; ++kl) {
                        int u = D_K[kl], v = D_L[kl];
                        double val = wp[u] * V1[(v * 56 + k) * 3 + 1];
                        if (u == v) val += inv_2p * (V0[k * 9 + 0] - rho_over_p * V0[k * 9 + 1]);
                        int sub_idx = c.sub[u];
                        if (sub_idx >= 0) {
                            int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                            val += (double)cu * inv_2zeta * V1[(v * 56 + sub_idx) * 3 + 1];
                        }
                        s += w_p_eff[kl] * val;
                    }
                    double w0 = cp_lead * s;
                    U0[k] += w0;
                    Ua[k] += (2.0 * pp.alpha) * w0;
                    Ub[k] += (2.0 * pp.beta) * w0;
                }
            } else { // lp == 3
                for (int k = lane; k < n_ket; k += 32) {
                    const Comp6 c = comps7[k];
                    for (int u = 0; u < 3; ++u) {
                        int sub_idx = c.sub[u];
                        int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                        for (int m_sub = 0; m_sub < 3; ++m_sub) {
                            double val = wp[u] * V0[k * 9 + m_sub + 1];
                            if (sub_idx >= 0) val += (double)cu * inv_2zeta * V0[sub_idx * 9 + m_sub + 1];
                            V1[(u * 56 + k) * 3 + m_sub] = val;
                        }
                    }
                }
                __syncwarp();
                for (int k = lane; k < n_ket; k += 32) {
                    const Comp6 c = comps7[k];
                    for (int kl = 0; kl < 6; ++kl) {
                        int u = D_K[kl], v = D_L[kl];
                        double val = wp[u] * V1[(v * 56 + k) * 3 + 2];
                        if (u == v) val += inv_2p * (V0[k * 9 + 1] - rho_over_p * V0[k * 9 + 2]);
                        int sub_idx = c.sub[u];
                        if (sub_idx >= 0) {
                            int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                            val += (double)cu * inv_2zeta * V1[(v * 56 + sub_idx) * 3 + 2];
                        }
                        V_D[kl * 56 + k] = val;
                    }
                }
                __syncwarp();
                for (int k = lane; k < n_ket; k += 32) {
                    const Comp6 c = comps7[k];
                    double s = 0.0;
                    for (int pf = 0; pf < 10; ++pf) {
                        const Comp3C& cp_f = COMPS_3C[10 + pf];
                        int u = cp_f.axis, d_idx = cp_f.idx1 - 4, p_idx_v1 = cp_f.idx2 - 1, nk = cp_f.n_k;
                        double val = wp[u] * V_D[d_idx * 56 + k];
                        if (nk > 0) {
                            val += (double)nk * inv_2p * (V1[(p_idx_v1 * 56 + k) * 3 + 0]
                                - rho_over_p * V1[(p_idx_v1 * 56 + k) * 3 + 1]);
                        }
                        int sub_idx = c.sub[u];
                        if (sub_idx >= 0) {
                            int cu = (u == 0) ? c.x : ((u == 1) ? c.y : c.z);
                            val += (double)cu * inv_2zeta * V_D[d_idx * 56 + sub_idx];
                        }
                        s += w_p_eff[pf] * val;
                    }
                    double w0 = cp_lead * s;
                    U0[k] += w0;
                    Ua[k] += (2.0 * pp.alpha) * w0;
                    Ub[k] += (2.0 * pp.beta) * w0;
                }
            }
            __syncwarp();
        }
    }

    const int nij = ni * nj;
    const double deg = sp.same_shell ? 1.0 : 2.0;
    double loc_i[3] = {0.0, 0.0, 0.0};
    double loc_j[3] = {0.0, 0.0, 0.0};

    for (int ab = lane; ab < nij; ab += 32) {
        int mu = ab / nj;
        int nu = ab - mu * nj;
        double d_mn = p_mat[(size_t)(sp.ao_off_i + mu) * (size_t)n_ao + (size_t)(sp.ao_off_j + nu)];
        double w = deg * d_mn * sp.comp_scales_i[mu] * sp.comp_scales_j[nu];
        if (fabs(w) <= 1e-30) continue;

        int i_idx = L_START[li] + mu;
        const Comp6 ci = comps7[i_idx];
        const Comp6 cj = comps7[L_START[lj] + nu];

        for (int q = 0; q < 3; ++q) {
            int i_p = ci.add[q];
            double di = hrr_ket_stride_dev(comps7, Ua, i_p, cj.x, cj.y, cj.z, sp.ab_vec);
            int ci_q = (q == 0) ? ci.x : ((q == 1) ? ci.y : ci.z);
            if (ci_q > 0) {
                di -= (double)ci_q * hrr_ket_stride_dev(comps7, U0, ci.sub[q], cj.x, cj.y, cj.z, sp.ab_vec);
            }

            int jxp = cj.x + (q == 0 ? 1 : 0);
            int jyp = cj.y + (q == 1 ? 1 : 0);
            int jzp = cj.z + (q == 2 ? 1 : 0);
            double dj = hrr_ket_stride_dev(comps7, Ub, i_idx, jxp, jyp, jzp, sp.ab_vec);
            int cj_q = (q == 0) ? cj.x : ((q == 1) ? cj.y : cj.z);
            if (cj_q > 0) {
                int jxm = cj.x - (q == 0 ? 1 : 0);
                int jym = cj.y - (q == 1 ? 1 : 0);
                int jzm = cj.z - (q == 2 ? 1 : 0);
                dj -= (double)cj_q * hrr_ket_stride_dev(comps7, U0, i_idx, jxm, jym, jzm, sp.ab_vec);
            }

            loc_i[q] += w * di;
            loc_j[q] += w * dj;
        }
    }

    unsigned mask = 0xffffffffu;
    for (int q = 0; q < 3; ++q) {
        double vi = loc_i[q];
        double vj = loc_j[q];
        for (int off = 16; off > 0; off >>= 1) {
            vi += __shfl_down_sync(mask, vi, off);
            vj += __shfl_down_sync(mask, vj, off);
        }
        if (lane == 0) {
            double vp = -(vi + vj);
            if (vi != 0.0) atomicAdd(&grad_out[(size_t)sp.atom_i * 3 + (size_t)q], vi);
            if (vj != 0.0) atomicAdd(&grad_out[(size_t)sp.atom_j * 3 + (size_t)q], vj);
            if (vp != 0.0) atomicAdd(&grad_out[(size_t)aux.atom_index * 3 + (size_t)q], vp);
        }
    }
}

#define WL_GRAD_SSSS  0
#define WL_GRAD_SP    1
#define WL_GRAD_D     2
#define WL_GRAD_F     3
#define WL_GRAD_SP_32 4
#define WL_GRAD_D_32  5
#define NUM_GRAD_WL_BUCKETS 6

extern "C" __global__ void grad4c_filter_worklist_kernel(
    const Grad4cShellGpu* __restrict__ shells,
    const Grad4cShellPairGpu* __restrict__ pairs,
    const int* __restrict__ ends,
    const double* __restrict__ d_tot_max,
    const double* __restrict__ d_spin_max,
    WorkItem* __restrict__ worklists,
    uint32_t wl_stride,
    int* __restrict__ wl_counts,
    int pi_start,
    int n_active,
    int n_shells,
    int do_coul,
    double exx,
    double thresh,
    double fp32_cut,
    int qi_start,
    int qi_end_override
) {
    int rel_pi = (int)blockIdx.x;
    if (rel_pi >= n_active) return;
    int pi = pi_start + rel_pi;
    const Grad4cShellPairGpu bra = pairs[pi];
    const int end_raw = ends[pi];
    const int end = (qi_end_override >= 0 && qi_end_override < end_raw) ? qi_end_override : end_raw;
    const int i = bra.shell_i;
    const int j = bra.shell_j;
    const int la = shells[i].l;
    const int lb = shells[j].l;
    const int aa = shells[i].atom_index;
    const int ab = shells[j].atom_index;
    const double b_ij = bra.bound;
    const double exx_abs = fabs(exx);
    const double d_ij = do_coul ? d_tot_max[i * n_shells + j] : 0.0;

    for (int qi = qi_start + (int)threadIdx.x; qi < end; qi += (int)blockDim.x) {
        const Grad4cShellPairGpu ket = pairs[qi];
        const int k = ket.shell_i;
        const int l = ket.shell_j;
        const int ac = shells[k].atom_index;
        const int ad = shells[l].atom_index;
        if (aa == ab && ab == ac && ac == ad) continue;

        const double b_ijkl = b_ij * ket.bound;
        const double d_coul = do_coul ? (d_ij * d_tot_max[k * n_shells + l]) : 0.0;
        const double d_exch = d_spin_max[i * n_shells + k] * d_spin_max[j * n_shells + l]
                            + d_spin_max[i * n_shells + l] * d_spin_max[j * n_shells + k];
        const double d_upper = 4.0 * (d_coul + exx_abs * d_exch);
        const double bound_eff = b_ijkl * d_upper;
        if (bound_eff < thresh) continue;

        const int lc = shells[k].l;
        const int ld = shells[l].l;
        const int max_l = max(max(la, lb), max(lc, ld));
        const bool use_fp32 = (fp32_cut > 0.0 && bound_eff < fp32_cut);
        int bucket;
        if (max_l == 0) {
            bucket = WL_GRAD_SSSS;
        } else if (max_l == 1) {
            bucket = use_fp32 ? WL_GRAD_SP_32 : WL_GRAD_SP;
        } else if (max_l == 2) {
            bucket = use_fp32 ? WL_GRAD_D_32 : WL_GRAD_D;
        } else {
            bucket = WL_GRAD_F;
        }
        int pos = atomicAdd(&wl_counts[bucket], 1);
        worklists[(size_t)bucket * (size_t)wl_stride + (size_t)pos] = {(uint32_t)pi, (uint32_t)qi};
    }
}

extern "C" __global__ void grad4c_eval_ssss_f64_kernel(
    const Grad4cShellGpu* __restrict__ shells,
    const Grad4cShellPairGpu* __restrict__ pairs,
    const Grad4cPrimPairGpu* __restrict__ prims,
    const WorkItem* __restrict__ wl,
    int count,
    int n,
    int do_coul,
    double exx,
    double omega,
    int has_omega,
    const double* __restrict__ d_boys_f64,
    const double* __restrict__ pt,
    const double* __restrict__ pa,
    const double* __restrict__ pb,
    double* __restrict__ grad_out
) {
    int qid = (int)(blockIdx.x * blockDim.x + threadIdx.x);
    if (qid >= count) return;
    const WorkItem item = wl[qid];
    const Grad4cShellPairGpu bra = pairs[item.pi];
    const Grad4cShellPairGpu ket = pairs[item.qi];
    const int i = bra.shell_i, j = bra.shell_j;
    const int k = ket.shell_i, l = ket.shell_j;
    const Grad4cShellGpu sh_a = shells[i], sh_b = shells[j];
    const Grad4cShellGpu sh_c = shells[k], sh_d = shells[l];

    const int aa = sh_a.atom_index, ab = sh_b.atom_index;
    const int ac = sh_c.atom_index, ad = sh_d.atom_index;
    if (aa == ab && ab == ac && ac == ad) return;

    const int a = sh_a.ao_offset, b = sh_b.ao_offset;
    const int c = sh_c.ao_offset, d = sh_d.ao_offset;
    const int mult = (i == j ? 1 : 2) * (k == l ? 1 : 2) * ((i == k && j == l) ? 1 : 2);
    const double weight = 0.5 * (double)mult;
    const double coul = do_coul ? (pt[a * n + b] * pt[c * n + d]) : 0.0;
    const double exch = (fabs(exx) > 1e-15)
        ? 0.5 * (pa[a * n + c] * pa[b * n + d] + pb[a * n + c] * pb[b * n + d]
               + pa[a * n + d] * pa[b * n + c] + pb[a * n + d] * pb[b * n + c])
        : 0.0;
    const double gamma_ao = weight * (coul - exx * exch)
        * sh_a.comp_scales[0] * sh_b.comp_scales[0] * sh_c.comp_scales[0] * sh_d.comp_scales[0];
    if (fabs(gamma_ao) <= 1e-30) return;

    const int need_a = (aa != ad), need_b = (ab != ad), need_c = (ac != ad);
    const int max_ab = (need_a || need_b) ? 1 : 0;
    const int max_cd = need_c ? 1 : 0;
    const int max_m = max_ab + max_cd;
    const double two_pi25 = 34.986836655249725693;

    double v2a[3] = {0.0, 0.0, 0.0};
    double v2b[4] = {0.0, 0.0, 0.0, 0.0}; // [0]=v_000, [1..3]=v_100
    double v2c[3] = {0.0, 0.0, 0.0};

    for (int pab_i = 0; pab_i < bra.n_prim_pairs; ++pab_i) {
        const Grad4cPrimPairGpu pab = prims[bra.prim_pair_start + pab_i];
        const double p = pab.gamma;
        const double two_a = 2.0 * pab.alpha;
        const double two_b = 2.0 * pab.beta;
        for (int pcd_i = 0; pcd_i < ket.n_prim_pairs; ++pcd_i) {
            const Grad4cPrimPairGpu pcd = prims[ket.prim_pair_start + pcd_i];
            const double q = pcd.gamma;
            const double two_c = 2.0 * pcd.alpha;
            const double zeta = p + q;
            const double inv_zeta = 1.0 / zeta;
            const double rho = p * q * inv_zeta;
            const double w0 = (p * pab.p[0] + q * pcd.p[0]) * inv_zeta;
            const double w1 = (p * pab.p[1] + q * pcd.p[1]) * inv_zeta;
            const double w2 = (p * pab.p[2] + q * pcd.p[2]) * inv_zeta;
            const double wp[3] = {w0 - pab.p[0], w1 - pab.p[1], w2 - pab.p[2]};
            const double wq[3] = {w0 - pcd.p[0], w1 - pcd.p[1], w2 - pcd.p[2]};
            const double dx = pab.p[0] - pcd.p[0];
            const double dy = pab.p[1] - pcd.p[1];
            const double dz = pab.p[2] - pcd.p[2];
            const double pq2 = dx * dx + dy * dy + dz * dz;

            double boys[3];
            boys_batch_table_f64(max_m, rho, pq2, omega, has_omega, d_boys_f64, boys);
            const double scale = two_pi25 / (p * q * sqrt(zeta)) * pab.kab_w * pcd.kab_w;
            const double g0 = scale * boys[0];
            const double g1 = (max_m >= 1) ? (scale * boys[1]) : 0.0;

            if (need_b) v2b[0] += two_b * g0;
            if (need_a || need_b) {
                for (int u = 0; u < 3; ++u) {
                    double v_a = pab.pa[u] * g0 + wp[u] * g1;
                    if (need_a) v2a[u] += two_a * v_a;
                    if (need_b) v2b[1 + u] += two_b * v_a;
                }
            }
            if (need_c) {
                for (int u = 0; u < 3; ++u) {
                    double v_c = pcd.pa[u] * g0 + wq[u] * g1;
                    v2c[u] += two_c * v_c;
                }
            }
        }
    }

    const double ab_vec[3] = {
        sh_a.center[0] - sh_b.center[0],
        sh_a.center[1] - sh_b.center[1],
        sh_a.center[2] - sh_b.center[2]
    };
    for (int q = 0; q < 3; ++q) {
        double da = need_a ? (gamma_ao * v2a[q]) : 0.0;
        double db = need_b ? (gamma_ao * (v2b[1 + q] + ab_vec[q] * v2b[0])) : 0.0;
        double dc = need_c ? (gamma_ao * v2c[q]) : 0.0;
        double dd = -(da + db + dc);
        if (need_a && da != 0.0) atomicAdd(&grad_out[(size_t)aa * 3 + (size_t)q], da);
        if (need_b && db != 0.0) atomicAdd(&grad_out[(size_t)ab * 3 + (size_t)q], db);
        if (need_c && dc != 0.0) atomicAdd(&grad_out[(size_t)ac * 3 + (size_t)q], dc);
        if (dd != 0.0) atomicAdd(&grad_out[(size_t)ad * 3 + (size_t)q], dd);
    }
}

template <typename T, int STRIDE, int MAX_M1>
__device__ __forceinline__ void grad4c_eval_general_dev(
    const Grad4cShellGpu* __restrict__ shells,
    const Grad4cShellPairGpu* __restrict__ pairs,
    const Grad4cPrimPairGpu* __restrict__ prims,
    const WorkItem* __restrict__ wl,
    int count,
    int n,
    int do_coul,
    double exx,
    double omega,
    int has_omega,
    const double* __restrict__ d_boys_f64,
    const float* __restrict__ d_boys_f32,
    const Comp6* __restrict__ comps7,
    T* __restrict__ blk_scratch, // stride*stride*(4 + MAX_M1) elements of T per block
    const double* __restrict__ pt,
    const double* __restrict__ pa,
    const double* __restrict__ pb,
    double* __restrict__ grad_out
) {
    const int tid = (int)threadIdx.x;
    const int ss = STRIDE * STRIDE;
    T* vrr_0  = blk_scratch;
    T* vrr_2a = vrr_0 + ss;
    T* vrr_2b = vrr_2a + ss;
    T* vrr_2c = vrr_2b + ss;
    T* V      = vrr_2c + ss; // [STRIDE * STRIDE * MAX_M1]

    const int L_START[9] = {0, 1, 4, 10, 20, 35, 56, 84, 120};
    const int has_exch = (fabs(exx) > 1e-15) ? 1 : 0;

    for (int qid = (int)blockIdx.x; qid < count; qid += (int)gridDim.x) {
        const WorkItem item = wl[qid];
        const Grad4cShellPairGpu bra = pairs[item.pi];
        const Grad4cShellPairGpu ket = pairs[item.qi];
        const int i = bra.shell_i, j = bra.shell_j;
        const int k = ket.shell_i, l = ket.shell_j;
        const Grad4cShellGpu sh_a = shells[i], sh_b = shells[j];
        const Grad4cShellGpu sh_c = shells[k], sh_d = shells[l];
        const int aa = sh_a.atom_index, ab = sh_b.atom_index;
        const int ac = sh_c.atom_index, ad = sh_d.atom_index;
        if (aa == ab && ab == ac && ac == ad) continue;

        const int need_a = (aa != ad) ? 1 : 0;
        const int need_b = (ab != ad) ? 1 : 0;
        const int need_c = (ac != ad) ? 1 : 0;

        const int la = sh_a.l, lb = sh_b.l, lc = sh_c.l, ld = sh_d.l;
        const int na = sh_a.n_funcs, nb = sh_b.n_funcs, nc = sh_c.n_funcs, nd = sh_d.n_funcs;
        const int max_ab = la + lb + ((need_a || need_b) ? 1 : 0);
        const int max_cd = lc + ld + (need_c ? 1 : 0);
        const int max_m = max_ab + max_cd;
        const int n_a = L_START[max_ab + 1];
        const int n_c = L_START[max_cd + 1];

        for (int idx = tid; idx < n_a * STRIDE; idx += (int)blockDim.x) {
            vrr_0[idx] = (T)0.0;
            if (need_a) vrr_2a[idx] = (T)0.0;
            if (need_b) vrr_2b[idx] = (T)0.0;
            if (need_c) vrr_2c[idx] = (T)0.0;
        }
        __syncthreads();

        const T two_pi25 = (T)34.986836655249725693;
        for (int pab_i = 0; pab_i < bra.n_prim_pairs; ++pab_i) {
            const Grad4cPrimPairGpu pab = prims[bra.prim_pair_start + pab_i];
            const T p = (T)pab.gamma;
            const T inv_2p = (T)0.5 / p;
            const T two_a = (T)(2.0 * pab.alpha);
            const T two_b = (T)(2.0 * pab.beta);

            for (int pcd_i = 0; pcd_i < ket.n_prim_pairs; ++pcd_i) {
                const Grad4cPrimPairGpu pcd = prims[ket.prim_pair_start + pcd_i];
                const T q = (T)pcd.gamma;
                const T inv_2q = (T)0.5 / q;
                const T two_c = (T)(2.0 * pcd.alpha);
                const T zeta = p + q;
                const T inv_zeta = (T)1.0 / zeta;
                const T inv_2zeta = (T)0.5 * inv_zeta;
                const T rho = p * q * inv_zeta;
                const T w0 = (p * (T)pab.p[0] + q * (T)pcd.p[0]) * inv_zeta;
                const T w1 = (p * (T)pab.p[1] + q * (T)pcd.p[1]) * inv_zeta;
                const T w2 = (p * (T)pab.p[2] + q * (T)pcd.p[2]) * inv_zeta;
                const T wp[3] = {w0 - (T)pab.p[0], w1 - (T)pab.p[1], w2 - (T)pab.p[2]};
                const T wq[3] = {w0 - (T)pcd.p[0], w1 - (T)pcd.p[1], w2 - (T)pcd.p[2]};
                const T dx = (T)(pab.p[0] - pcd.p[0]);
                const T dy = (T)(pab.p[1] - pcd.p[1]);
                const T dz = (T)(pab.p[2] - pcd.p[2]);
                const T pq2 = dx * dx + dy * dy + dz * dz;
                const T rho_over_p = rho / p;
                const T rho_over_q = rho / q;
                const T scale = two_pi25 / (p * q * (T)sqrt((double)zeta)) * (T)(pab.kab_w * pcd.kab_w);

                if (tid == 0) {
                    if constexpr (sizeof(T) == 8) {
                        double boys[16];
                        boys_batch_table_f64(max_m, (double)rho, (double)pq2, omega, has_omega, d_boys_f64, boys);
                        for (int m = 0; m <= max_m; ++m) V[m] = scale * (T)boys[m];
                    } else {
                        float boys[16];
                        boys_batch_table_f32(max_m, (float)rho, (float)pq2, (float)omega, has_omega, d_boys_f32, boys);
                        for (int m = 0; m <= max_m; ++m) V[m] = scale * (T)boys[m];
                    }
                }
                __syncthreads();

                for (int la_cur = 1; la_cur <= max_ab; ++la_cur) {
                    int a_beg = L_START[la_cur], a_end = L_START[la_cur + 1];
                    for (int a = a_beg + tid; a < a_end; a += (int)blockDim.x) {
                        const Comp6 ca = comps7[a];
                        int u = ca.axis, i1 = ca.idx1, i2 = ca.idx2, nk = ca.n_k;
                        const T pa_u = (T)pab.pa[u];
                        for (int m = 0; m <= max_m - la_cur; ++m) {
                            T val = pa_u  * V[(size_t)i1 * STRIDE * MAX_M1 + m]
                                  + wp[u] * V[(size_t)i1 * STRIDE * MAX_M1 + m + 1];
                            if (nk > 0) {
                                val += (T)nk * inv_2p * (V[(size_t)i2 * STRIDE * MAX_M1 + m]
                                    - rho_over_p * V[(size_t)i2 * STRIDE * MAX_M1 + m + 1]);
                            }
                            V[(size_t)a * STRIDE * MAX_M1 + m] = val;
                        }
                    }
                    __syncthreads();
                }

                for (int lc_cur = 1; lc_cur <= max_cd; ++lc_cur) {
                    int c_beg = L_START[lc_cur], c_end = L_START[lc_cur + 1];
                    int n_c_lvl = c_end - c_beg;
                    int total_ac = n_a * n_c_lvl;
                    for (int ac_i = tid; ac_i < total_ac; ac_i += (int)blockDim.x) {
                        int a = ac_i / n_c_lvl;
                        int c = c_beg + (ac_i - a * n_c_lvl);
                        const Comp6 ca = comps7[a];
                        const Comp6 cc = comps7[c];
                        int w = cc.axis, c1 = cc.idx1, c2 = cc.idx2, nk = cc.n_k;
                        int sub_a = ca.sub[w];
                        int aw = (w == 0) ? ca.x : ((w == 1) ? ca.y : ca.z);
                        int m_top = max_m - ca.L - lc_cur;
                        const T qc_w = (T)pcd.pa[w];
                        for (int m = 0; m <= m_top; ++m) {
                            T val = qc_w  * V[((size_t)a * STRIDE + c1) * MAX_M1 + m]
                                  + wq[w] * V[((size_t)a * STRIDE + c1) * MAX_M1 + m + 1];
                            if (nk > 0) {
                                val += (T)nk * inv_2q * (V[((size_t)a * STRIDE + c2) * MAX_M1 + m]
                                    - rho_over_q * V[((size_t)a * STRIDE + c2) * MAX_M1 + m + 1]);
                            }
                            if (sub_a >= 0) {
                                val += (T)aw * inv_2zeta * V[((size_t)sub_a * STRIDE + c1) * MAX_M1 + m + 1];
                            }
                            V[((size_t)a * STRIDE + c) * MAX_M1 + m] = val;
                        }
                    }
                    __syncthreads();
                }

                for (int idx = tid; idx < n_a * n_c; idx += (int)blockDim.x) {
                    int a = idx / n_c;
                    int c = idx - a * n_c;
                    T val = V[((size_t)a * STRIDE + c) * MAX_M1 + 0];
                    int dst = a * STRIDE + c;
                    vrr_0[dst] += val;
                    if (need_a) vrr_2a[dst] += two_a * val;
                    if (need_b) vrr_2b[dst] += two_b * val;
                    if (need_c) vrr_2c[dst] += two_c * val;
                }
                __syncthreads();
            }
        }

        const T ab_vec[3] = {
            (T)(sh_a.center[0] - sh_b.center[0]),
            (T)(sh_a.center[1] - sh_b.center[1]),
            (T)(sh_a.center[2] - sh_b.center[2])
        };
        const T cd_vec[3] = {
            (T)(sh_c.center[0] - sh_d.center[0]),
            (T)(sh_c.center[1] - sh_d.center[1]),
            (T)(sh_c.center[2] - sh_d.center[2])
        };
        const int mult = (i == j ? 1 : 2) * (k == l ? 1 : 2) * ((i == k && j == l) ? 1 : 2);
        const double weight = 0.5 * (double)mult;
        const int n_cd = nc * nd;
        const int n_bcd = nb * n_cd;
        const int total_abcd = na * n_bcd;

        double loc_a[3] = {0.0, 0.0, 0.0};
        double loc_b[3] = {0.0, 0.0, 0.0};
        double loc_c[3] = {0.0, 0.0, 0.0};

        for (int abcd = tid; abcd < total_abcd; abcd += (int)blockDim.x) {
            int ia = abcd / n_bcd;
            int rem = abcd - ia * n_bcd;
            int ib = rem / n_cd;
            rem -= ib * n_cd;
            int ic = rem / nd;
            int id = rem - ic * nd;

            int a = sh_a.ao_offset + ia;
            int b = sh_b.ao_offset + ib;
            int c = sh_c.ao_offset + ic;
            int d = sh_d.ao_offset + id;

            double coul = do_coul ? (pt[a * n + b] * pt[c * n + d]) : 0.0;
            double exch = has_exch
                ? 0.5 * (pa[a * n + c] * pa[b * n + d] + pb[a * n + c] * pb[b * n + d]
                       + pa[a * n + d] * pa[b * n + c] + pb[a * n + d] * pb[b * n + c])
                : 0.0;
            double gamma_ao = weight * (coul - exx * exch)
                * sh_a.comp_scales[ia] * sh_b.comp_scales[ib] * sh_c.comp_scales[ic] * sh_d.comp_scales[id];
            if (fabs(gamma_ao) <= 1e-30) continue;

            int ca_idx = L_START[la] + ia;
            int cb_idx = L_START[lb] + ib;
            int cc_idx = L_START[lc] + ic;
            int cd_idx = L_START[ld] + id;
            const Comp6 ca = comps7[ca_idx];
            const Comp6 cb = comps7[cb_idx];
            const Comp6 cc = comps7[cc_idx];
            const Comp6 cd = comps7[cd_idx];

            if (need_a) {
                for (int q = 0; q < 3; ++q) {
                    int ca_p = ca.add[q];
                    double dv = (double)hrr_bra_stride_dev<T>(comps7, vrr_2a, STRIDE, ca_p, cb.x, cb.y, cb.z, cc_idx, cd.x, cd.y, cd.z, ab_vec, cd_vec);
                    int ca_q = (q == 0) ? ca.x : ((q == 1) ? ca.y : ca.z);
                    if (ca_q > 0) {
                        dv -= (double)ca_q * (double)hrr_bra_stride_dev<T>(comps7, vrr_0, STRIDE, ca.sub[q], cb.x, cb.y, cb.z, cc_idx, cd.x, cd.y, cd.z, ab_vec, cd_vec);
                    }
                    loc_a[q] += gamma_ao * dv;
                }
            }
            if (need_b) {
                for (int q = 0; q < 3; ++q) {
                    int bxp = cb.x + (q == 0 ? 1 : 0);
                    int byp = cb.y + (q == 1 ? 1 : 0);
                    int bzp = cb.z + (q == 2 ? 1 : 0);
                    double dv = (double)hrr_bra_stride_dev<T>(comps7, vrr_2b, STRIDE, ca_idx, bxp, byp, bzp, cc_idx, cd.x, cd.y, cd.z, ab_vec, cd_vec);
                    int cb_q = (q == 0) ? cb.x : ((q == 1) ? cb.y : cb.z);
                    if (cb_q > 0) {
                        int bxm = cb.x - (q == 0 ? 1 : 0);
                        int bym = cb.y - (q == 1 ? 1 : 0);
                        int bzm = cb.z - (q == 2 ? 1 : 0);
                        dv -= (double)cb_q * (double)hrr_bra_stride_dev<T>(comps7, vrr_0, STRIDE, ca_idx, bxm, bym, bzm, cc_idx, cd.x, cd.y, cd.z, ab_vec, cd_vec);
                    }
                    loc_b[q] += gamma_ao * dv;
                }
            }
            if (need_c) {
                for (int q = 0; q < 3; ++q) {
                    int cc_p = cc.add[q];
                    double dv = (double)hrr_bra_stride_dev<T>(comps7, vrr_2c, STRIDE, ca_idx, cb.x, cb.y, cb.z, cc_p, cd.x, cd.y, cd.z, ab_vec, cd_vec);
                    int cc_q = (q == 0) ? cc.x : ((q == 1) ? cc.y : cc.z);
                    if (cc_q > 0) {
                        dv -= (double)cc_q * (double)hrr_bra_stride_dev<T>(comps7, vrr_0, STRIDE, ca_idx, cb.x, cb.y, cb.z, cc.sub[q], cd.x, cd.y, cd.z, ab_vec, cd_vec);
                    }
                    loc_c[q] += gamma_ao * dv;
                }
            }
        }

        // Warp reduction -> 1 atomicAdd per warp per center
        const int lane = tid & 31;
        unsigned mask = 0xffffffffu;
        for (int q = 0; q < 3; ++q) {
            double va = loc_a[q], vb = loc_b[q], vc = loc_c[q];
            for (int off = 16; off > 0; off >>= 1) {
                va += __shfl_down_sync(mask, va, off);
                vb += __shfl_down_sync(mask, vb, off);
                vc += __shfl_down_sync(mask, vc, off);
            }
            if (lane == 0) {
                double vd = -(va + vb + vc);
                if (need_a && va != 0.0) atomicAdd(&grad_out[(size_t)aa * 3 + (size_t)q], va);
                if (need_b && vb != 0.0) atomicAdd(&grad_out[(size_t)ab * 3 + (size_t)q], vb);
                if (need_c && vc != 0.0) atomicAdd(&grad_out[(size_t)ac * 3 + (size_t)q], vc);
                if (vd != 0.0) atomicAdd(&grad_out[(size_t)ad * 3 + (size_t)q], vd);
            }
        }
        __syncthreads();
    }
}

extern "C" __global__ void grad4c_eval_sp_f64_kernel(
    const Grad4cShellGpu* __restrict__ shells,
    const Grad4cShellPairGpu* __restrict__ pairs,
    const Grad4cPrimPairGpu* __restrict__ prims,
    const WorkItem* __restrict__ wl,
    int count, int n, int do_coul, double exx, double omega, int has_omega,
    const double* __restrict__ d_boys_f64, const Comp6* __restrict__ comps7,
    const double* __restrict__ pt, const double* __restrict__ pa, const double* __restrict__ pb,
    double* __restrict__ grad_out
) {
    // 20 * 20 * (4 + 7) = 4400 doubles = 35,200 bytes dynamic shared memory
    extern __shared__ double sp_smem[];
    grad4c_eval_general_dev<double, 20, 7>(
        shells, pairs, prims, wl, count, n, do_coul, exx, omega, has_omega,
        d_boys_f64, nullptr, comps7, sp_smem, pt, pa, pb, grad_out
    );
}

extern "C" __global__ void grad4c_eval_sp_f32_kernel(
    const Grad4cShellGpu* __restrict__ shells,
    const Grad4cShellPairGpu* __restrict__ pairs,
    const Grad4cPrimPairGpu* __restrict__ prims,
    const WorkItem* __restrict__ wl,
    int count, int n, int do_coul, double exx, double omega, int has_omega,
    const float* __restrict__ d_boys_f32, const Comp6* __restrict__ comps7,
    const double* __restrict__ pt, const double* __restrict__ pa, const double* __restrict__ pb,
    double* __restrict__ grad_out
) {
    // 20 * 20 * (4 + 7) = 4400 floats = 17,600 bytes dynamic shared memory
    extern __shared__ float sp_smem_f32[];
    grad4c_eval_general_dev<float, 20, 7>(
        shells, pairs, prims, wl, count, n, do_coul, exx, omega, has_omega,
        nullptr, d_boys_f32, comps7, sp_smem_f32, pt, pa, pb, grad_out
    );
}

extern "C" __global__ void grad4c_eval_d_f64_kernel(
    const Grad4cShellGpu* __restrict__ shells,
    const Grad4cShellPairGpu* __restrict__ pairs,
    const Grad4cPrimPairGpu* __restrict__ prims,
    const WorkItem* __restrict__ wl,
    int count, int n, int do_coul, double exx, double omega, int has_omega,
    const double* __restrict__ d_boys_f64, const Comp6* __restrict__ comps7,
    double* __restrict__ d_grad_scratch, // gridDim.x * 56 * 56 * 15
    const double* __restrict__ pt, const double* __restrict__ pa, const double* __restrict__ pb,
    double* __restrict__ grad_out
) {
    double* blk_scratch = d_grad_scratch + (size_t)blockIdx.x * (size_t)(56 * 56 * 15);
    grad4c_eval_general_dev<double, 56, 11>(
        shells, pairs, prims, wl, count, n, do_coul, exx, omega, has_omega,
        d_boys_f64, nullptr, comps7, blk_scratch, pt, pa, pb, grad_out
    );
}

extern "C" __global__ void grad4c_eval_d_f32_kernel(
    const Grad4cShellGpu* __restrict__ shells,
    const Grad4cShellPairGpu* __restrict__ pairs,
    const Grad4cPrimPairGpu* __restrict__ prims,
    const WorkItem* __restrict__ wl,
    int count, int n, int do_coul, double exx, double omega, int has_omega,
    const float* __restrict__ d_boys_f32, const Comp6* __restrict__ comps7,
    float* __restrict__ d_grad_scratch, // gridDim.x * 56 * 56 * 15 floats
    const double* __restrict__ pt, const double* __restrict__ pa, const double* __restrict__ pb,
    double* __restrict__ grad_out
) {
    float* blk_scratch = d_grad_scratch + (size_t)blockIdx.x * (size_t)(56 * 56 * 15);
    grad4c_eval_general_dev<float, 56, 11>(
        shells, pairs, prims, wl, count, n, do_coul, exx, omega, has_omega,
        nullptr, d_boys_f32, comps7, blk_scratch, pt, pa, pb, grad_out
    );
}

extern "C" __global__ void grad4c_eval_f_f64_kernel(
    const Grad4cShellGpu* __restrict__ shells,
    const Grad4cShellPairGpu* __restrict__ pairs,
    const Grad4cPrimPairGpu* __restrict__ prims,
    const WorkItem* __restrict__ wl,
    int count, int n, int do_coul, double exx, double omega, int has_omega,
    const double* __restrict__ d_boys_f64, const Comp6* __restrict__ comps7,
    double* __restrict__ f_grad_scratch, // gridDim.x * 120 * 120 * 19
    const double* __restrict__ pt, const double* __restrict__ pa, const double* __restrict__ pb,
    double* __restrict__ grad_out
) {
    double* blk_scratch = f_grad_scratch + (size_t)blockIdx.x * (size_t)(120 * 120 * 19);
    grad4c_eval_general_dev<double, 120, 15>(
        shells, pairs, prims, wl, count, n, do_coul, exx, omega, has_omega,
        d_boys_f64, nullptr, comps7, blk_scratch, pt, pa, pb, grad_out
    );
}

#ifdef CALCHEM_USE_RUST_FATBIN
extern "C" const unsigned char* calchem_rust_fatbin_ptr();
#elif defined(HAVE_CALCHEM_CUBIN_H)
#include "calchem_cubin.h"
#endif

// Fallback PTX (ISA 8.0, sm_75) for pre-Blackwell architectures if needed
static const char CALCHEM_PTX_FALLBACK[] =
".version 8.0\n"
".target sm_75\n"
".address_size 64\n"
".visible .entry rij_accumulate_kernel(\n"
"    .param .u64 param_b,\n"
"    .param .u64 param_x,\n"
"    .param .u64 param_j,\n"
"    .param .u32 param_np,\n"
"    .param .u32 param_naosq\n"
")\n"
"{\n"
"    .reg .pred %p<3>;\n"
"    .reg .b32 %r<6>;\n"
"    .reg .b64 %rd<14>;\n"
"    .reg .f64 %fd<5>;\n"
"    ld.param.u64 %rd1, [param_b];\n"
"    ld.param.u64 %rd2, [param_x];\n"
"    ld.param.u64 %rd3, [param_j];\n"
"    ld.param.u32 %r1, [param_np];\n"
"    ld.param.u32 %r2, [param_naosq];\n"
"    mov.u32 %r3, %ctaid.x;\n"
"    mov.u32 %r4, %ntid.x;\n"
"    mov.u32 %r5, %tid.x;\n"
"    mul.wide.u32 %rd4, %r3, %r4;\n"
"    cvt.u64.u32 %rd5, %r5;\n"
"    add.u64 %rd6, %rd4, %rd5;\n"
"    cvt.u64.u32 %rd7, %r2;\n"
"    setp.ge.u64 %p1, %rd6, %rd7;\n"
"    @%p1 bra DONE;\n"
"    cvta.to.global.u64 %rd8, %rd1;\n"
"    cvta.to.global.u64 %rd9, %rd2;\n"
"    cvta.to.global.u64 %rd10, %rd3;\n"
"    mov.f64 %fd1, 0d0000000000000000;\n"
"    mov.u32 %r3, 0;\n"
"    setp.le.s32 %p2, %r1, 0;\n"
"    @%p2 bra STORE;\n"
"LOOP:\n"
"    cvt.u64.u32 %rd11, %r3;\n"
"    shl.b64 %rd12, %rd11, 3;\n"
"    add.u64 %rd12, %rd9, %rd12;\n"
"    ld.global.f64 %fd2, [%rd12];\n"
"    mul.lo.u64 %rd13, %rd11, %rd7;\n"
"    add.u64 %rd13, %rd13, %rd6;\n"
"    shl.b64 %rd13, %rd13, 3;\n"
"    add.u64 %rd13, %rd8, %rd13;\n"
"    ld.global.f64 %fd3, [%rd13];\n"
"    fma.rn.f64 %fd1, %fd2, %fd3, %fd1;\n"
"    add.s32 %r3, %r3, 1;\n"
"    setp.lt.s32 %p2, %r3, %r1;\n"
"    @%p2 bra LOOP;\n"
"STORE:\n"
"    shl.b64 %rd12, %rd6, 3;\n"
"    add.u64 %rd12, %rd10, %rd12;\n"
"    ld.global.f64 %fd4, [%rd12];\n"
"    add.f64 %fd4, %fd4, %fd1;\n"
"    st.global.f64 [%rd12], %fd4;\n"
"DONE:\n"
"    ret;\n"
"}\n"
".visible .entry rij_contract_v_kernel(\n"
"    .param .u64 rij_contract_v_kernel_param_0,\n"
"    .param .u64 rij_contract_v_kernel_param_1,\n"
"    .param .u64 rij_contract_v_kernel_param_2,\n"
"    .param .u32 rij_contract_v_kernel_param_3,\n"
"    .param .u32 rij_contract_v_kernel_param_4\n"
")\n"
"{\n"
"    .reg .pred %p<18>;\n"
"    .reg .b32 %r<36>;\n"
"    .reg .f64 %fd<29>;\n"
"    .reg .b64 %rd<22>;\n"
"    .shared .align 8 .b8 _ZZ21rij_contract_v_kernelE5sdata[2048];\n"
"    ld.param.u64 %rd10, [rij_contract_v_kernel_param_0];\n"
"    ld.param.u64 %rd11, [rij_contract_v_kernel_param_1];\n"
"    ld.param.u64 %rd12, [rij_contract_v_kernel_param_2];\n"
"    ld.param.u32 %r5, [rij_contract_v_kernel_param_3];\n"
"    ld.param.u32 %r4, [rij_contract_v_kernel_param_4];\n"
"    mov.u32 %r1, %ctaid.x;\n"
"    setp.ge.s32 %p1, %r1, %r5;\n"
"    @%p1 bra $L__BB1_11;\n"
"    mov.u32 %r2, %tid.x;\n"
"    cvt.s64.s32 %rd1, %r4;\n"
"    cvt.s64.s32 %rd2, %r1;\n"
"    setp.ge.u32 %p2, %r2, %r4;\n"
"    mov.f64 %fd28, 0d0000000000000000;\n"
"    @%p2 bra $L__BB1_4;\n"
"    cvt.s64.s32 %rd21, %r2;\n"
"    mov.u32 %r6, %ntid.x;\n"
"    cvt.u64.u32 %rd4, %r6;\n"
"    cvta.to.global.u64 %rd5, %rd11;\n"
"    cvta.to.global.u64 %rd6, %rd10;\n"
"    mul.lo.s64 %rd7, %rd1, %rd2;\n"
"    mov.f64 %fd28, 0d0000000000000000;\n"
"$L__BB1_3:\n"
"    add.s64 %rd13, %rd21, %rd7;\n"
"    shl.b64 %rd14, %rd13, 3;\n"
"    add.s64 %rd15, %rd6, %rd14;\n"
"    shl.b64 %rd16, %rd21, 3;\n"
"    add.s64 %rd17, %rd5, %rd16;\n"
"    ld.global.nc.f64 %fd7, [%rd17];\n"
"    ld.global.nc.f64 %fd8, [%rd15];\n"
"    fma.rn.f64 %fd28, %fd8, %fd7, %fd28;\n"
"    add.s64 %rd21, %rd21, %rd4;\n"
"    setp.lt.u64 %p3, %rd21, %rd1;\n"
"    @%p3 bra $L__BB1_3;\n"
"$L__BB1_4:\n"
"    shl.b32 %r7, %r2, 3;\n"
"    mov.u32 %r8, _ZZ21rij_contract_v_kernelE5sdata;\n"
"    add.s32 %r3, %r8, %r7;\n"
"    st.shared.f64 [%r3], %fd28;\n"
"    bar.sync 0;\n"
"    setp.gt.s32 %p4, %r2, 127;\n"
"    @%p4 bra $L__BB1_6;\n"
"    ld.shared.f64 %fd9, [%r3];\n"
"    ld.shared.f64 %fd10, [%r3+1024];\n"
"    add.f64 %fd11, %fd10, %fd9;\n"
"    st.shared.f64 [%r3], %fd11;\n"
"$L__BB1_6:\n"
"    bar.sync 0;\n"
"    setp.gt.s32 %p5, %r2, 63;\n"
"    @%p5 bra $L__BB1_8;\n"
"    ld.shared.f64 %fd12, [%r3];\n"
"    ld.shared.f64 %fd13, [%r3+512];\n"
"    add.f64 %fd14, %fd13, %fd12;\n"
"    st.shared.f64 [%r3], %fd14;\n"
"$L__BB1_8:\n"
"    bar.sync 0;\n"
"    setp.gt.s32 %p6, %r2, 31;\n"
"    @%p6 bra $L__BB1_11;\n"
"    ld.shared.f64 %fd25, [%r3];\n"
"    ld.shared.f64 %fd26, [%r3+256];\n"
"    add.f64 %fd15, %fd25, %fd26;\n"
"    mov.b64 {%r9,%r10}, %fd15;\n"
"    mov.u32 %r29, 2;\n"
"    mov.u32 %r30, 31;\n"
"    mov.u32 %r31, 16;\n"
"    mov.u32 %r32, -1;\n"
"    shfl.sync.down.b32 %r12|%p7, %r10, %r31, %r30, %r32;\n"
"    shfl.sync.down.b32 %r11|%p8, %r9, %r31, %r30, %r32;\n"
"    mov.b64 %fd16, {%r11,%r12};\n"
"    add.f64 %fd17, %fd15, %fd16;\n"
"    mov.b64 {%r13,%r14}, %fd17;\n"
"    mov.u32 %r33, 8;\n"
"    shfl.sync.down.b32 %r16|%p9, %r14, %r33, %r30, %r32;\n"
"    shfl.sync.down.b32 %r15|%p10, %r13, %r33, %r30, %r32;\n"
"    mov.b64 %fd18, {%r15,%r16};\n"
"    add.f64 %fd19, %fd17, %fd18;\n"
"    mov.b64 {%r17,%r18}, %fd19;\n"
"    mov.u32 %r34, 4;\n"
"    shfl.sync.down.b32 %r20|%p11, %r18, %r34, %r30, %r32;\n"
"    shfl.sync.down.b32 %r19|%p12, %r17, %r34, %r30, %r32;\n"
"    mov.b64 %fd20, {%r19,%r20};\n"
"    add.f64 %fd21, %fd19, %fd20;\n"
"    mov.b64 {%r21,%r22}, %fd21;\n"
"    shfl.sync.down.b32 %r24|%p13, %r22, %r29, %r30, %r32;\n"
"    shfl.sync.down.b32 %r23|%p14, %r21, %r29, %r30, %r32;\n"
"    mov.b64 %fd22, {%r23,%r24};\n"
"    add.f64 %fd23, %fd21, %fd22;\n"
"    mov.b64 {%r25,%r26}, %fd23;\n"
"    mov.u32 %r35, 1;\n"
"    shfl.sync.down.b32 %r28|%p15, %r26, %r35, %r30, %r32;\n"
"    shfl.sync.down.b32 %r27|%p16, %r25, %r35, %r30, %r32;\n"
"    mov.b64 %fd24, {%r27,%r28};\n"
"    add.f64 %fd4, %fd23, %fd24;\n"
"    setp.ne.s32 %p17, %r2, 0;\n"
"    @%p17 bra $L__BB1_11;\n"
"    cvta.to.global.u64 %rd18, %rd12;\n"
"    shl.b64 %rd19, %rd2, 3;\n"
"    add.s64 %rd20, %rd18, %rd19;\n"
"    st.global.f64 [%rd20], %fd4;\n"
"$L__BB1_11:\n"
"    ret;\n"
"}\n";

static std::mutex rij_mutex;

static double host_kummer_scaled(int n, double t) {
    double term = 1.0 / (2.0 * (double)n + 1.0);
    double sum = term;
    double corr = 0.0;
    for (int k = 1; k < 10000; ++k) {
        term *= t / ((double)n + (double)k + 0.5);
        double y = term - corr;
        double next = sum + y;
        corr = (next - sum) - y;
        sum = next;
        if (term <= sum * 5e-17) break;
    }
    return sum;
}

static void host_boys_row(double t, double* row26) {
    const int max_n = 25;
    if (t < 1e-14) {
        for (int n = 0; n <= max_n; ++n) {
            double nf = (double)n;
            row26[n] = 1.0 / (2.0 * nf + 1.0) - t / (2.0 * nf + 3.0) + 0.5 * t * t / (2.0 * nf + 5.0);
        }
        return;
    }
    double et = exp(-t);
    if (t > (double)max_n + 40.0) {
        row26[0] = 0.5 * sqrt(3.14159265358979323846 / t) * erf(sqrt(t));
        int last_up = (max_n < (int)t) ? max_n : (int)t;
        for (int n = 1; n <= last_up; ++n) {
            row26[n] = ((double)(2 * n - 1) * row26[n - 1] - et) * (0.5 / t);
        }
        for (int n = last_up + 1; n <= max_n; ++n) {
            row26[n] = et * host_kummer_scaled(n, t);
        }
        return;
    }
    row26[max_n] = et * host_kummer_scaled(max_n, t);
    for (int n = max_n; n >= 1; --n) {
        row26[n - 1] = (2.0 * t * row26[n] + et) / (double)(2 * n - 1);
    }
}

static void build_host_comps6(Comp6* out120) {
    int idx = 0;
    for (int L = 0; L <= 7; ++L) {
        for (int x = L; x >= 0; --x) {
            for (int y = L - x; y >= 0; --y) {
                int z = L - x - y;
                Comp6 c{};
                c.x = (signed char)x;
                c.y = (signed char)y;
                c.z = (signed char)z;
                c.L = (signed char)L;
                c.axis = (x > 0) ? 0 : ((y > 0) ? 1 : ((z > 0) ? 2 : 0));
                c.n_k = 0;
                c.idx1 = -1;
                c.idx2 = -1;
                c.sub[0] = c.sub[1] = c.sub[2] = -1;
                c.add[0] = c.add[1] = c.add[2] = -1;
                out120[idx++] = c;
            }
        }
    }
    auto find_comp = [&](int x, int y, int z) -> signed char {
        if (x < 0 || y < 0 || z < 0 || x + y + z > 7) return -1;
        for (int k = 0; k < 120; ++k) {
            if (out120[k].x == x && out120[k].y == y && out120[k].z == z) return (signed char)k;
        }
        return -1;
    };
    for (int k = 0; k < 120; ++k) {
        int x = out120[k].x, y = out120[k].y, z = out120[k].z;
        out120[k].sub[0] = find_comp(x - 1, y, z);
        out120[k].sub[1] = find_comp(x, y - 1, z);
        out120[k].sub[2] = find_comp(x, y, z - 1);
        out120[k].add[0] = find_comp(x + 1, y, z);
        out120[k].add[1] = find_comp(x, y + 1, z);
        out120[k].add[2] = find_comp(x, y, z + 1);
        if (out120[k].L > 0) {
            int ax = out120[k].axis;
            int dx = (ax == 0) ? 1 : 0;
            int dy = (ax == 1) ? 1 : 0;
            int dz = (ax == 2) ? 1 : 0;
            out120[k].idx1 = find_comp(x - dx, y - dy, z - dz);
            int c1 = (ax == 0) ? (x - 1) : ((ax == 1) ? (y - 1) : (z - 1));
            out120[k].n_k = (signed char)(c1 > 0 ? c1 : 0);
            if (c1 > 0) {
                out120[k].idx2 = find_comp(x - 2 * dx, y - 2 * dy, z - 2 * dz);
            }
        }
    }
}

#ifdef _WIN32
#include <windows.h>
typedef int (__stdcall *PFN_cuInit)(unsigned int);
typedef int (__stdcall *PFN_cuDriverGetVersion)(int*);
typedef int (__stdcall *PFN_cuDeviceGetCount)(int*);
typedef int (__stdcall *PFN_cuDeviceGet)(int*, int);
typedef int (__stdcall *PFN_cuDevicePrimaryCtxRetain)(void**, int);
typedef int (__stdcall *PFN_cuDevicePrimaryCtxRelease)(int);
typedef int (__stdcall *PFN_cuCtxSetCurrent)(void*);
typedef int (__stdcall *PFN_cuMemGetInfo_v2)(size_t*, size_t*);
typedef int (__stdcall *PFN_cuMemAlloc_v2)(uint64_t*, size_t);
typedef int (__stdcall *PFN_cuMemFree_v2)(uint64_t);
typedef int (__stdcall *PFN_cuMemcpyHtoD_v2)(uint64_t, const void*, size_t);
typedef int (__stdcall *PFN_cuMemcpyDtoH_v2)(void*, uint64_t, size_t);
typedef int (__stdcall *PFN_cuMemsetD8_v2)(uint64_t, unsigned char, size_t);
typedef int (__stdcall *PFN_cuModuleLoadData)(void**, const void*);
typedef int (__stdcall *PFN_cuModuleUnload)(void*);
typedef int (__stdcall *PFN_cuModuleGetFunction)(void**, void*, const char*);
typedef int (__stdcall *PFN_cuFuncSetAttribute)(void*, int, int);
typedef int (__stdcall *PFN_cuLaunchKernel)(
    void*, unsigned int, unsigned int, unsigned int,
    unsigned int, unsigned int, unsigned int,
    unsigned int, void*, void**, void**
);
typedef int (__stdcall *PFN_cuCtxSynchronize)(void);

struct VxcGridEntry {
    int n_pts = 0;
    int n_ao = 0;
    size_t bytes = 0;
    size_t memory_limit_bytes = 0;
    bool use_batch_accum = false;
    std::vector<int> batch_pt_offsets;
    std::vector<int> batch_c_starts;
    std::vector<int> batch_c_ends;
    std::vector<int> batch_ao_counts;
    uint64_t d_shells = 0;
    uint64_t d_prims = 0;
    uint64_t d_comps = 0;
    uint64_t d_pts = 0;
    uint64_t d_cand_off = 0;
    uint64_t d_cand_sh = 0;
    uint64_t d_p = 0;
    uint64_t d_v = 0;
    uint64_t d_rg = 0;
    uint64_t d_wv = 0;
    uint64_t d_ovf = 0;
    uint64_t d_fxc_s = 0;
    uint64_t d_fxc_t = 0;
    size_t fxc_bytes = 0;
    int fxc_stride = 7;
    uint64_t d_weights = 0;
    uint64_t d_exc = 0;
    size_t weights_bytes = 0;
    uint64_t d_tau = 0;
    uint64_t d_wv_tau = 0;
    size_t tau_bytes = 0;

    void free_all(PFN_cuMemFree_v2 cuMemFree) {
        if (cuMemFree) {
            if (d_shells) cuMemFree(d_shells);
            if (d_prims) cuMemFree(d_prims);
            if (d_comps) cuMemFree(d_comps);
            if (d_pts) cuMemFree(d_pts);
            if (d_cand_off) cuMemFree(d_cand_off);
            if (d_cand_sh) cuMemFree(d_cand_sh);
            if (d_p) cuMemFree(d_p);
            if (d_v) cuMemFree(d_v);
            if (d_rg) cuMemFree(d_rg);
            if (d_wv) cuMemFree(d_wv);
            if (d_ovf) cuMemFree(d_ovf);
            if (d_fxc_s) cuMemFree(d_fxc_s);
            if (d_fxc_t) cuMemFree(d_fxc_t);
            if (d_weights) cuMemFree(d_weights);
            if (d_exc) cuMemFree(d_exc);
            if (d_tau) cuMemFree(d_tau);
            if (d_wv_tau) cuMemFree(d_wv_tau);
        }
        d_shells = d_prims = d_comps = d_pts = 0;
        d_cand_off = d_cand_sh = 0;
        d_p = d_v = d_rg = d_wv = d_ovf = 0;
        d_fxc_s = d_fxc_t = 0;
        fxc_bytes = 0;
        fxc_stride = 7;
        d_weights = d_exc = 0;
        weights_bytes = 0;
        d_tau = d_wv_tau = 0;
        tau_bytes = 0;
        n_pts = 0;
        n_ao = 0;
        bytes = 0;
        memory_limit_bytes = 0;
        use_batch_accum = false;
        batch_pt_offsets.clear();
        batch_c_starts.clear();
        batch_c_ends.clear();
        batch_ao_counts.clear();
    }
};

struct RijTensorEntry {
    uint64_t b_ptr = 0;
    size_t b_bytes = 0;
    const double* h_b = nullptr;
    int n_p = 0;
    int n_ao_sq = 0;
    bool device_only = false;
    bool is_f32 = false;

    void free_all(PFN_cuMemFree_v2 cuMemFree) {
        if (b_ptr && cuMemFree) cuMemFree(b_ptr);
        b_ptr = 0;
        b_bytes = 0;
        h_b = nullptr;
        n_p = 0;
        n_ao_sq = 0;
        device_only = false;
        is_f32 = false;
    }
};

struct RijStreamEntry {
    size_t bytes = 0;
    uint64_t d_aux_sh = 0;
    uint64_t d_aux_pr = 0;
    uint64_t d_sp = 0;
    uint64_t d_pp = 0;
    uint64_t d_b_chunk = 0;
    uint64_t d_p = 0;
    uint64_t d_v = 0;
    uint64_t d_x = 0;
    uint64_t d_j = 0;
    int max_chunk_n_aux = 0;
    int width = 0;
    int n_shell_pairs = 0;
    int n_aux_shells = 0;
    bool p_uploaded = false;
    std::vector<AuxShellGpu> aux_shells;

    void free_all(PFN_cuMemFree_v2 cuMemFree) {
        if (cuMemFree) {
            if (d_aux_sh) cuMemFree(d_aux_sh);
            if (d_aux_pr) cuMemFree(d_aux_pr);
            if (d_sp) cuMemFree(d_sp);
            if (d_pp) cuMemFree(d_pp);
            if (d_b_chunk) cuMemFree(d_b_chunk);
            if (d_p) cuMemFree(d_p);
            if (d_v) cuMemFree(d_v);
            if (d_x) cuMemFree(d_x);
            if (d_j) cuMemFree(d_j);
        }
        d_aux_sh = d_aux_pr = d_sp = d_pp = 0;
        d_b_chunk = d_p = d_v = d_x = d_j = 0;
        bytes = 0;
        max_chunk_n_aux = 0;
        width = 0;
        n_shell_pairs = 0;
        n_aux_shells = 0;
        p_uploaded = false;
        aux_shells.clear();
    }
};

struct DirectContext {
    int n_ao = 0;
    int n_shells = 0;
    int n_pairs = 0;
    size_t bytes = 0;
    size_t memory_limit_bytes = 0;
    uint64_t d_shells = 0;
    uint64_t d_pairs = 0;
    uint64_t d_prims = 0;
    uint64_t d_prefix = 0;
    uint64_t d_cache = 0;
    uint64_t d_valid = 0;
    uint64_t d_pa = 0;
    uint64_t d_pb = 0;
    uint64_t d_dt = 0;
    uint64_t d_da = 0;
    uint64_t d_db = 0;
    uint64_t d_ends = 0;
    uint64_t d_out_a = 0;
    uint64_t d_out_b = 0;
    uint64_t d_wl = 0;
    uint32_t wl_stride = 0;
    uint64_t d_wl_counts = 0;
    uint64_t d_stats = 0;

    // Lazy batched TD-DFT scratch buffers
    uint64_t d_td_sym = 0;
    size_t td_sym_cap_bytes = 0;
    uint64_t d_td_anti = 0;
    size_t td_anti_cap_bytes = 0;
    uint64_t d_td_out_j = 0;
    size_t td_out_j_cap_bytes = 0;
    uint64_t d_td_out_ks = 0;
    size_t td_out_ks_cap_bytes = 0;
    uint64_t d_td_out_ka = 0;
    size_t td_out_ka_cap_bytes = 0;

    size_t td_scratch_bytes() const {
        return td_sym_cap_bytes + td_anti_cap_bytes
             + td_out_j_cap_bytes + td_out_ks_cap_bytes + td_out_ka_cap_bytes;
    }

    size_t total_entry_bytes() const {
        return bytes + td_scratch_bytes();
    }

    void free_td_scratch(PFN_cuMemFree_v2 cuMemFree) {
        if (cuMemFree) {
            if (d_td_sym) cuMemFree(d_td_sym);
            if (d_td_anti) cuMemFree(d_td_anti);
            if (d_td_out_j) cuMemFree(d_td_out_j);
            if (d_td_out_ks) cuMemFree(d_td_out_ks);
            if (d_td_out_ka) cuMemFree(d_td_out_ka);
        }
        d_td_sym = d_td_anti = d_td_out_j = d_td_out_ks = d_td_out_ka = 0;
        td_sym_cap_bytes = td_anti_cap_bytes = 0;
        td_out_j_cap_bytes = td_out_ks_cap_bytes = td_out_ka_cap_bytes = 0;
    }

    void free_all(PFN_cuMemFree_v2 cuMemFree) {
        free_td_scratch(cuMemFree);
        if (cuMemFree) {
            if (d_shells) cuMemFree(d_shells);
            if (d_pairs) cuMemFree(d_pairs);
            if (d_prims) cuMemFree(d_prims);
            if (d_prefix) cuMemFree(d_prefix);
            if (d_cache) cuMemFree(d_cache);
            if (d_valid) cuMemFree(d_valid);
            if (d_pa) cuMemFree(d_pa);
            if (d_pb) cuMemFree(d_pb);
            if (d_dt) cuMemFree(d_dt);
            if (d_da) cuMemFree(d_da);
            if (d_db) cuMemFree(d_db);
            if (d_ends) cuMemFree(d_ends);
            if (d_out_a) cuMemFree(d_out_a);
            if (d_out_b) cuMemFree(d_out_b);
            if (d_wl) cuMemFree(d_wl);
            if (d_wl_counts) cuMemFree(d_wl_counts);
            if (d_stats) cuMemFree(d_stats);
        }
        d_shells = d_pairs = d_prims = d_prefix = 0;
        d_cache = d_valid = 0;
        d_pa = d_pb = d_dt = d_da = d_db = d_ends = 0;
        d_out_a = d_out_b = d_wl = d_wl_counts = d_stats = 0;
        n_ao = n_shells = n_pairs = 0;
        bytes = 0;
        memory_limit_bytes = 0;
        wl_stride = 0;
    }
};

struct CosxContextEntry {
    int n_ao = 0;
    int n_pairs = 0;
    int n_sp = 0;
    int n_d = 0;
    int n_f = 0;
    size_t bytes = 0;
    size_t ws_bytes = 0;
    int ws_pts_cap = 0;
    size_t ws_fg_cap_elems = 0;
    size_t memory_limit_bytes = 0;
    uint64_t d_pairs = 0;
    uint64_t d_prims = 0;
    uint64_t d_hcoeff = 0;
    uint64_t d_hcoeff_f32 = 0;
    uint64_t d_coords = 0;
    uint64_t d_f = 0;
    uint64_t d_g = 0;
    uint64_t d_ao_max = 0;
    uint64_t d_grid_coords = 0;
    uint64_t d_grid_cx_f32 = 0;
    uint64_t d_grid_cy_f32 = 0;
    uint64_t d_grid_cz_f32 = 0;
    uint64_t d_tile_bounds = 0;
    uint64_t d_grid_x_f32 = 0;
    uint64_t d_grid_x_lo_f32 = 0;
    int total_grid_pts = 0;
    size_t grid_bytes = 0;

    size_t total_entry_bytes() const {
        return bytes + ws_bytes + grid_bytes;
    }

    void free_grid(PFN_cuMemFree_v2 cuMemFree) {
        if (cuMemFree) {
            if (d_grid_coords) cuMemFree(d_grid_coords);
            if (d_grid_cx_f32) cuMemFree(d_grid_cx_f32);
            if (d_grid_cy_f32) cuMemFree(d_grid_cy_f32);
            if (d_grid_cz_f32) cuMemFree(d_grid_cz_f32);
            if (d_tile_bounds) cuMemFree(d_tile_bounds);
            if (d_grid_x_f32) cuMemFree(d_grid_x_f32);
            if (d_grid_x_lo_f32) cuMemFree(d_grid_x_lo_f32);
        }
        d_grid_coords = d_grid_cx_f32 = d_grid_cy_f32 = d_grid_cz_f32 = d_tile_bounds = d_grid_x_f32 = d_grid_x_lo_f32 = 0;
        total_grid_pts = 0;
        grid_bytes = 0;
    }

    void free_ws(PFN_cuMemFree_v2 cuMemFree) {
        if (cuMemFree) {
            if (d_coords) cuMemFree(d_coords);
            if (d_f) cuMemFree(d_f);
            if (d_g) cuMemFree(d_g);
            if (d_ao_max) cuMemFree(d_ao_max);
        }
        d_coords = d_f = d_g = d_ao_max = 0;
        ws_pts_cap = 0;
        ws_fg_cap_elems = 0;
        ws_bytes = 0;
    }

    void free_all(PFN_cuMemFree_v2 cuMemFree) {
        free_ws(cuMemFree);
        free_grid(cuMemFree);
        if (cuMemFree) {
            if (d_pairs) cuMemFree(d_pairs);
            if (d_prims) cuMemFree(d_prims);
            if (d_hcoeff) cuMemFree(d_hcoeff);
            if (d_hcoeff_f32) cuMemFree(d_hcoeff_f32);
        }
        d_pairs = d_prims = d_hcoeff = d_hcoeff_f32 = 0;
        n_ao = n_pairs = n_sp = n_d = n_f = 0;
        bytes = 0;
        memory_limit_bytes = 0;
    }
};

struct CudaDriverApi {
    HMODULE hMod = nullptr;
    PFN_cuInit cuInit = nullptr;
    PFN_cuDriverGetVersion cuDriverGetVersion = nullptr;
    PFN_cuDeviceGetCount cuDeviceGetCount = nullptr;
    PFN_cuDeviceGet cuDeviceGet = nullptr;
    PFN_cuDevicePrimaryCtxRetain cuDevicePrimaryCtxRetain = nullptr;
    PFN_cuDevicePrimaryCtxRelease cuDevicePrimaryCtxRelease = nullptr;
    PFN_cuCtxSetCurrent cuCtxSetCurrent = nullptr;
    PFN_cuMemGetInfo_v2 cuMemGetInfo = nullptr;
    PFN_cuMemAlloc_v2 cuMemAlloc = nullptr;
    PFN_cuMemFree_v2 cuMemFree = nullptr;
    PFN_cuMemcpyHtoD_v2 cuMemcpyHtoD = nullptr;
    PFN_cuMemcpyDtoH_v2 cuMemcpyDtoH = nullptr;
    PFN_cuMemsetD8_v2 cuMemsetD8 = nullptr;
    PFN_cuModuleLoadData cuModuleLoadData = nullptr;
    PFN_cuModuleUnload cuModuleUnload = nullptr;
    PFN_cuModuleGetFunction cuModuleGetFunction = nullptr;
    PFN_cuFuncSetAttribute cuFuncSetAttribute = nullptr;
    PFN_cuLaunchKernel cuLaunchKernel = nullptr;
    PFN_cuCtxSynchronize cuCtxSynchronize = nullptr;
    void* primaryCtx = nullptr;
    int primaryDev = 0;
    bool attempted = false;
    bool initialized = false;
    void* rij_mod = nullptr;

    void* fn_rij_accum = nullptr;
    void* fn_rij_v = nullptr;
    void* fn_eri3c = nullptr;
    void* fn_eri3c_pass1_fused = nullptr;
    void* fn_eri3c_pass2_fused = nullptr;
    void* fn_eri3c_pass1_small_f32 = nullptr;
    void* fn_eri3c_pass1_highl_f32 = nullptr;
    void* fn_eri3c_pass1_small_f64 = nullptr;
    void* fn_eri3c_pass1_exact_f64 = nullptr;
    void* fn_eri3c_pass2_small_f32 = nullptr;
    void* fn_eri3c_pass2_highl_f32 = nullptr;
    void* fn_eri3c_pass2_small_f64 = nullptr;
    void* fn_eri3c_pass2_exact_f64 = nullptr;
    void* fn_eri3c_f32 = nullptr;
    void* fn_rij_accum_f32 = nullptr;
    void* fn_rij_v_f32 = nullptr;
    void* fn_zero_doubles = nullptr;
    void* fn_vxc_rho = nullptr;
    void* fn_vxc_accum = nullptr;
    void* fn_vxc_eval_batch = nullptr;
    void* fn_vxc_accum_batch = nullptr;
    void* fn_vxc_eval_rho_batch = nullptr;
    void* fn_vxc_contract_rho_batch = nullptr;
    void* fn_fxc_build_z = nullptr;
    void* fn_vxc_eval_rho_batch_f32 = nullptr;
    void* fn_vxc_contract_rho_batch_f32 = nullptr;
    void* fn_fxc_build_z_f32 = nullptr;
    void* fn_fxc_build_z_mgga = nullptr;
    void* fn_fxc_build_z_mgga_f32 = nullptr;
    void* fn_vxc_accum_batch_f32 = nullptr;
    void* fn_vxc_local_rks = nullptr;
    void* fn_vxc_local_mgga_rks = nullptr;
    void* fn_vxc_rho_tau = nullptr;
    void* fn_vxc_accum_tau = nullptr;
    void* fn_vxc_contract_rho_tau_batch = nullptr;
    void* fn_vxc_contract_rho_tau_batch_f32 = nullptr;
    void* fn_vxc_accum_tau_batch = nullptr;
    void* fn_vxc_accum_tau_batch_f32 = nullptr;
    void* fn_vxc_build_z = nullptr;
    void* fn_vxc_build_z_f32 = nullptr;
    void* fn_direct_filter = nullptr;
    void* fn_direct_cached = nullptr;
    void* fn_direct_ssss_64 = nullptr;
    void* fn_direct_ssss_32 = nullptr;
    void* fn_direct_sp_64 = nullptr;
    void* fn_direct_sp_32 = nullptr;
    void* fn_direct_d_low_64 = nullptr;
    void* fn_direct_d_low_32 = nullptr;
    void* fn_direct_d_64 = nullptr;
    void* fn_direct_d_32 = nullptr;
    void* fn_direct_f_64 = nullptr;
    void* fn_direct_f_low_64 = nullptr;
    void* fn_direct_f_low_32 = nullptr;
    void* fn_direct_cached_td = nullptr;
    void* fn_direct_ssss_td_64 = nullptr;
    void* fn_direct_ssss_td_32 = nullptr;
    void* fn_direct_sp_td_64 = nullptr;
    void* fn_direct_sp_td_32 = nullptr;
    void* fn_direct_d_low_td_64 = nullptr;
    void* fn_direct_d_low_td_32 = nullptr;
    void* fn_direct_d_td_64 = nullptr;
    void* fn_direct_d_td_32 = nullptr;
    void* fn_direct_f_td_64 = nullptr;
    void* fn_direct_f_low_td_64 = nullptr;
    void* fn_direct_f_low_td_32 = nullptr;
    void* fn_vxc_grad_force = nullptr;
    void* fn_vxc_grad_force_mgga = nullptr;
    void* fn_rij_grad_v = nullptr;
    void* fn_rij_grad_3c = nullptr;
    void* fn_grad4c_filter = nullptr;
    void* fn_grad4c_ssss = nullptr;
    void* fn_grad4c_sp = nullptr;
    void* fn_grad4c_sp_f32 = nullptr;
    void* fn_grad4c_d = nullptr;
    void* fn_grad4c_d_f32 = nullptr;
    void* fn_grad4c_f = nullptr;
    void* fn_cosx_contract_sp = nullptr;
    void* fn_cosx_contract_d = nullptr;
    void* fn_cosx_contract_f = nullptr;
    void* fn_cosx_contract_sp_pair = nullptr;
    void* fn_cosx_contract_d_pair = nullptr;
    void* fn_cosx_contract_batch_sp = nullptr;
    void* fn_cosx_contract_batch_d = nullptr;
    void* fn_cosx_gemm_f_f32 = nullptr;
    void* fn_cosx_gemm_f_df = nullptr;
    void* fn_cosx_ao_max = nullptr;
    void* fn_cosx_gemm_khat_f32 = nullptr;
    void* fn_cosx_gemm_khat_df = nullptr;
    void* fn_cosx_grad_term_a = nullptr;
    void* fn_cosx_contract_sp_f32 = nullptr;
    void* fn_cosx_contract_d_f32 = nullptr;
    void* fn_cosx_gemm_f_f32_out_f32 = nullptr;
    void* fn_cosx_ao_max_f32 = nullptr;
    void* fn_cosx_gemm_khat_f32_in_f32 = nullptr;
    void* fn_zero_floats = nullptr;

    // L2-cached static tables
    uint64_t d_boys_f64 = 0;
    uint64_t d_boys_f32 = 0;
    uint64_t d_comps6 = 0;
    size_t static_table_bytes = 0;

    // Multi-context maps keyed by handle ID
    std::unordered_map<uint64_t, VxcGridEntry> vxc_grids;
    std::unordered_map<uint64_t, RijTensorEntry> rij_tensors;
    std::unordered_map<uint64_t, RijStreamEntry> rij_streams;
    std::unordered_map<uint64_t, DirectContext> direct_contexts;
    std::unordered_map<uint64_t, CosxContextEntry> cosx_contexts;

    // Shared transient RI-J contraction scratch (serialized by rij_mutex)
    uint64_t scratch_p_ptr = 0;
    size_t scratch_p_cap = 0;
    uint64_t scratch_ao_ptr = 0;
    size_t scratch_ao_cap = 0;

    // Shared F_BLOCK scratch across DirectContexts (serialized by rij_mutex, freed when direct_contexts.empty())
    uint64_t d_dir_f_scratch = 0;
    size_t dir_f_scratch_bytes = 0;
    size_t transient_grad_bytes = 0;
    size_t transient_vxc_bytes = 0;
    size_t transient_cosx_bytes = 0;

    size_t scratch_bytes() const {
        return (scratch_p_cap + scratch_ao_cap) * sizeof(double);
    }

    size_t total_allocated_bytes() const {
        size_t total = static_table_bytes + scratch_bytes() + dir_f_scratch_bytes
                     + transient_grad_bytes + transient_vxc_bytes + transient_cosx_bytes;
        for (const auto& kv : vxc_grids) total += kv.second.bytes + kv.second.fxc_bytes + kv.second.weights_bytes + kv.second.tau_bytes;
        for (const auto& kv : rij_tensors) total += kv.second.b_bytes;
        for (const auto& kv : rij_streams) total += kv.second.bytes;
        for (const auto& kv : direct_contexts) total += kv.second.total_entry_bytes();
        for (const auto& kv : cosx_contexts) total += kv.second.total_entry_bytes();
        return total;
    }

    void release_vxc_resources() {
        for (auto& kv : vxc_grids) kv.second.free_all(cuMemFree);
        vxc_grids.clear();
    }

    void release_rij_scratch_if_idle() {
        if (rij_tensors.empty()) {
            if (scratch_p_ptr && cuMemFree) cuMemFree(scratch_p_ptr);
            scratch_p_ptr = 0;
            scratch_p_cap = 0;
            if (scratch_ao_ptr && cuMemFree) cuMemFree(scratch_ao_ptr);
            scratch_ao_ptr = 0;
            scratch_ao_cap = 0;
        }
    }

    void release_rij_cache() {
        for (auto& kv : rij_tensors) kv.second.free_all(cuMemFree);
        rij_tensors.clear();
        release_rij_scratch_if_idle();
    }

    void release_stream_resources() {
        for (auto& kv : rij_streams) kv.second.free_all(cuMemFree);
        rij_streams.clear();
    }

    void release_direct_resources() {
        for (auto& kv : direct_contexts) kv.second.free_all(cuMemFree);
        direct_contexts.clear();
        if (d_dir_f_scratch && cuMemFree) cuMemFree(d_dir_f_scratch);
        d_dir_f_scratch = 0;
        dir_f_scratch_bytes = 0;
    }

    void release_cosx_resources() {
        for (auto& kv : cosx_contexts) kv.second.free_all(cuMemFree);
        cosx_contexts.clear();
    }

    void release_cached_resources() {
        release_rij_cache();
        if (scratch_p_ptr && cuMemFree) cuMemFree(scratch_p_ptr);
        scratch_p_ptr = 0;
        scratch_p_cap = 0;
        if (scratch_ao_ptr && cuMemFree) cuMemFree(scratch_ao_ptr);
        scratch_ao_ptr = 0;
        scratch_ao_cap = 0;
        release_stream_resources();
        release_vxc_resources();
        release_direct_resources();
        release_cosx_resources();
        if (cuMemFree) {
            if (d_boys_f64) cuMemFree(d_boys_f64);
            if (d_boys_f32) cuMemFree(d_boys_f32);
            if (d_comps6) cuMemFree(d_comps6);
        }
        d_boys_f64 = d_boys_f32 = d_comps6 = 0;
        static_table_bytes = 0;
        if (rij_mod && cuModuleUnload) {
            cuModuleUnload(rij_mod);
        }
        rij_mod = nullptr;
        fn_rij_accum = fn_rij_v = fn_eri3c = fn_eri3c_pass1_fused = fn_eri3c_pass2_fused = fn_eri3c_pass1_small_f32 = fn_eri3c_pass1_highl_f32 = fn_eri3c_pass1_small_f64 = fn_eri3c_pass1_exact_f64 = fn_eri3c_pass2_small_f32 = fn_eri3c_pass2_small_f64 = fn_eri3c_pass2_highl_f32 = fn_eri3c_pass2_exact_f64 = fn_eri3c_f32 = fn_rij_accum_f32 = fn_rij_v_f32 = fn_zero_doubles = nullptr;
        fn_vxc_rho = fn_vxc_accum = fn_vxc_eval_batch = fn_vxc_accum_batch = nullptr;
        fn_vxc_eval_rho_batch = fn_vxc_contract_rho_batch = fn_fxc_build_z = nullptr;
        fn_fxc_build_z_f32 = fn_fxc_build_z_mgga = fn_fxc_build_z_mgga_f32 = nullptr;
        fn_vxc_local_rks = fn_vxc_local_mgga_rks = fn_vxc_rho_tau = fn_vxc_accum_tau = nullptr;
        fn_vxc_contract_rho_tau_batch = fn_vxc_contract_rho_tau_batch_f32 = nullptr;
        fn_vxc_accum_tau_batch = fn_vxc_accum_tau_batch_f32 = nullptr;
        fn_vxc_build_z = fn_vxc_build_z_f32 = nullptr;
        fn_direct_filter = fn_direct_cached = nullptr;
        fn_direct_ssss_64 = fn_direct_ssss_32 = nullptr;
        fn_direct_sp_64 = fn_direct_sp_32 = nullptr;
        fn_direct_d_low_64 = fn_direct_d_low_32 = nullptr;
        fn_direct_d_64 = fn_direct_d_32 = fn_direct_f_64 = fn_direct_f_low_64 = fn_direct_f_low_32 = nullptr;
        fn_direct_cached_td = nullptr;
        fn_direct_ssss_td_64 = fn_direct_ssss_td_32 = nullptr;
        fn_direct_sp_td_64 = fn_direct_sp_td_32 = nullptr;
        fn_direct_d_low_td_64 = fn_direct_d_low_td_32 = nullptr;
        fn_direct_d_td_64 = fn_direct_d_td_32 = fn_direct_f_td_64 = fn_direct_f_low_td_64 = fn_direct_f_low_td_32 = nullptr;
        fn_vxc_grad_force = fn_vxc_grad_force_mgga = fn_rij_grad_v = fn_rij_grad_3c = nullptr;
        fn_grad4c_filter = fn_grad4c_ssss = fn_grad4c_sp = fn_grad4c_sp_f32 = fn_grad4c_d = fn_grad4c_d_f32 = fn_grad4c_f = nullptr;
        fn_cosx_contract_sp = fn_cosx_contract_d = fn_cosx_contract_f = nullptr;
        fn_cosx_contract_sp_pair = fn_cosx_contract_d_pair = nullptr;
        fn_cosx_contract_batch_sp = fn_cosx_contract_batch_d = nullptr;
    }

    ~CudaDriverApi() {
        release_cached_resources();
        if (primaryCtx && cuDevicePrimaryCtxRelease) {
            cuDevicePrimaryCtxRelease(primaryDev);
            primaryCtx = nullptr;
        }
        if (hMod) {
            FreeLibrary(hMod);
            hMod = nullptr;
        }
    }

    bool fail_cleanup() {
        release_cached_resources();
        if (primaryCtx && cuDevicePrimaryCtxRelease) {
            cuDevicePrimaryCtxRelease(primaryDev);
            primaryCtx = nullptr;
        }
        if (hMod) {
            FreeLibrary(hMod);
            hMod = nullptr;
        }
        return false;
    }

    bool init() {
        if (initialized) return true;
        if (attempted) return false;
        attempted = true;
        hMod = LoadLibraryA("nvcuda.dll");
        if (!hMod) return false;
        cuInit = (PFN_cuInit)GetProcAddress(hMod, "cuInit");
        cuDriverGetVersion = (PFN_cuDriverGetVersion)GetProcAddress(hMod, "cuDriverGetVersion");
        cuDeviceGetCount = (PFN_cuDeviceGetCount)GetProcAddress(hMod, "cuDeviceGetCount");
        cuDeviceGet = (PFN_cuDeviceGet)GetProcAddress(hMod, "cuDeviceGet");
        cuDevicePrimaryCtxRetain = (PFN_cuDevicePrimaryCtxRetain)GetProcAddress(hMod, "cuDevicePrimaryCtxRetain");
        cuDevicePrimaryCtxRelease = (PFN_cuDevicePrimaryCtxRelease)GetProcAddress(hMod, "cuDevicePrimaryCtxRelease");
        if (!cuDevicePrimaryCtxRelease) {
            cuDevicePrimaryCtxRelease = (PFN_cuDevicePrimaryCtxRelease)GetProcAddress(hMod, "cuDevicePrimaryCtxRelease_v2");
        }
        cuCtxSetCurrent = (PFN_cuCtxSetCurrent)GetProcAddress(hMod, "cuCtxSetCurrent");
        cuMemGetInfo = (PFN_cuMemGetInfo_v2)GetProcAddress(hMod, "cuMemGetInfo_v2");
        if (!cuMemGetInfo) cuMemGetInfo = (PFN_cuMemGetInfo_v2)GetProcAddress(hMod, "cuMemGetInfo");
        cuMemAlloc = (PFN_cuMemAlloc_v2)GetProcAddress(hMod, "cuMemAlloc_v2");
        if (!cuMemAlloc) cuMemAlloc = (PFN_cuMemAlloc_v2)GetProcAddress(hMod, "cuMemAlloc");
        cuMemFree = (PFN_cuMemFree_v2)GetProcAddress(hMod, "cuMemFree_v2");
        if (!cuMemFree) cuMemFree = (PFN_cuMemFree_v2)GetProcAddress(hMod, "cuMemFree");
        cuMemcpyHtoD = (PFN_cuMemcpyHtoD_v2)GetProcAddress(hMod, "cuMemcpyHtoD_v2");
        if (!cuMemcpyHtoD) cuMemcpyHtoD = (PFN_cuMemcpyHtoD_v2)GetProcAddress(hMod, "cuMemcpyHtoD");
        cuMemcpyDtoH = (PFN_cuMemcpyDtoH_v2)GetProcAddress(hMod, "cuMemcpyDtoH_v2");
        if (!cuMemcpyDtoH) cuMemcpyDtoH = (PFN_cuMemcpyDtoH_v2)GetProcAddress(hMod, "cuMemcpyDtoH");
        cuMemsetD8 = (PFN_cuMemsetD8_v2)GetProcAddress(hMod, "cuMemsetD8_v2");
        if (!cuMemsetD8) cuMemsetD8 = (PFN_cuMemsetD8_v2)GetProcAddress(hMod, "cuMemsetD8");
        cuModuleLoadData = (PFN_cuModuleLoadData)GetProcAddress(hMod, "cuModuleLoadData");
        cuModuleUnload = (PFN_cuModuleUnload)GetProcAddress(hMod, "cuModuleUnload");
        cuModuleGetFunction = (PFN_cuModuleGetFunction)GetProcAddress(hMod, "cuModuleGetFunction");
        cuFuncSetAttribute = (PFN_cuFuncSetAttribute)GetProcAddress(hMod, "cuFuncSetAttribute");
        cuLaunchKernel = (PFN_cuLaunchKernel)GetProcAddress(hMod, "cuLaunchKernel");
        cuCtxSynchronize = (PFN_cuCtxSynchronize)GetProcAddress(hMod, "cuCtxSynchronize");

        if (!cuInit || !cuDriverGetVersion || !cuDeviceGetCount || !cuDeviceGet ||
            !cuDevicePrimaryCtxRetain || !cuDevicePrimaryCtxRelease || !cuCtxSetCurrent || !cuMemGetInfo ||
            !cuMemAlloc || !cuMemFree || !cuMemcpyHtoD || !cuMemcpyDtoH || !cuMemsetD8 ||
            !cuModuleLoadData || !cuModuleUnload || !cuModuleGetFunction ||
            !cuLaunchKernel || !cuCtxSynchronize) {
            return fail_cleanup();
        }
        if (cuInit(0) != 0) return fail_cleanup();
        int driverVersion = 0;
        if (cuDriverGetVersion(&driverVersion) != 0 || driverVersion < 11000) return fail_cleanup();
        int count = 0;
        if (cuDeviceGetCount(&count) != 0 || count <= 0) return fail_cleanup();
        int dev = 0;
        if (cuDeviceGet(&dev, 0) != 0) return fail_cleanup();
        primaryDev = dev;
        if (cuDevicePrimaryCtxRetain(&primaryCtx, dev) != 0 || !primaryCtx) return fail_cleanup();
        if (cuCtxSetCurrent(primaryCtx) != 0) return fail_cleanup();
        initialized = true;
        return true;
    }

    bool bind_context() {
        if (!init()) return false;
        return cuCtxSetCurrent(primaryCtx) == 0;
    }

    bool ensure_static_tables() {
        if (d_boys_f64 && d_boys_f32 && d_comps6) return true;
        const size_t n_entries = 441 * 26;
        double* h_f64 = (double*)malloc(n_entries * sizeof(double));
        float* h_f32 = (float*)malloc(n_entries * sizeof(float));
        Comp6 h_comps[120];
        if (!h_f64 || !h_f32) {
            if (h_f64) free(h_f64);
            if (h_f32) free(h_f32);
            return false;
        }
        for (int i = 0; i <= 440; ++i) {
            double* row = h_f64 + (size_t)i * 26;
            host_boys_row((double)i * 0.125, row);
            for (int m = 0; m < 26; ++m) {
                h_f32[(size_t)i * 26 + m] = (float)row[m];
            }
        }
        build_host_comps6(h_comps);

        size_t b64 = n_entries * sizeof(double);
        size_t b32 = n_entries * sizeof(float);
        size_t bc6 = sizeof(h_comps);
        if (cuMemAlloc(&d_boys_f64, b64) != 0
            || cuMemAlloc(&d_boys_f32, b32) != 0
            || cuMemAlloc(&d_comps6, bc6) != 0
            || cuMemcpyHtoD(d_boys_f64, h_f64, b64) != 0
            || cuMemcpyHtoD(d_boys_f32, h_f32, b32) != 0
            || cuMemcpyHtoD(d_comps6, h_comps, bc6) != 0) {
            if (d_boys_f64) cuMemFree(d_boys_f64);
            if (d_boys_f32) cuMemFree(d_boys_f32);
            if (d_comps6) cuMemFree(d_comps6);
            d_boys_f64 = d_boys_f32 = d_comps6 = 0;
            free(h_f64);
            free(h_f32);
            return false;
        }
        static_table_bytes = b64 + b32 + bc6;
        free(h_f64);
        free(h_f32);
        return true;
    }

    bool ensure_kernels() {
        if (rij_mod && fn_rij_accum && fn_rij_v) return ensure_static_tables();
        if (rij_mod) {
            cuModuleUnload(rij_mod);
            rij_mod = nullptr;
            fn_rij_accum = nullptr;
            fn_rij_v = nullptr;
        }
#ifdef CALCHEM_USE_RUST_FATBIN
        if (const unsigned char* fb = calchem_rust_fatbin_ptr()) {
            if (cuModuleLoadData(&rij_mod, fb) != 0) {
                rij_mod = nullptr;
            }
        }
#elif defined(HAVE_CALCHEM_CUBIN_H)
        if (cuModuleLoadData(&rij_mod, CALCHEM_SM120_CUBIN) != 0) {
            rij_mod = nullptr;
        }
#endif
        if (!rij_mod) {
            if (cuModuleLoadData(&rij_mod, CALCHEM_PTX_FALLBACK) != 0 || !rij_mod) {
                rij_mod = nullptr;
                return false;
            }
        }
        if (cuModuleGetFunction(&fn_rij_accum, rij_mod, "rij_accumulate_kernel") != 0
            || !fn_rij_accum
            || cuModuleGetFunction(&fn_rij_v, rij_mod, "rij_contract_v_kernel") != 0
            || !fn_rij_v) {
            cuModuleUnload(rij_mod);
            rij_mod = nullptr;
            fn_rij_accum = fn_rij_v = fn_eri3c = nullptr;
            return false;
        }
        cuModuleGetFunction(&fn_eri3c, rij_mod, "eri3c_build_packed_kernel");
        cuModuleGetFunction(&fn_eri3c_pass1_fused, rij_mod, "eri3c_stream_pass1_fused_kernel");
        cuModuleGetFunction(&fn_eri3c_pass2_fused, rij_mod, "eri3c_stream_pass2_fused_kernel");
        cuModuleGetFunction(&fn_eri3c_pass1_small_f32, rij_mod, "eri3c_stream_pass1_small_f32_kernel");
        cuModuleGetFunction(&fn_eri3c_pass1_highl_f32, rij_mod, "eri3c_stream_pass1_highl_f32_kernel");
        cuModuleGetFunction(&fn_eri3c_pass1_small_f64, rij_mod, "eri3c_stream_pass1_small_f64_kernel");
        cuModuleGetFunction(&fn_eri3c_pass1_exact_f64, rij_mod, "eri3c_stream_pass1_exact_f64_kernel");
        cuModuleGetFunction(&fn_eri3c_pass2_small_f32, rij_mod, "eri3c_stream_pass2_small_f32_kernel");
        cuModuleGetFunction(&fn_eri3c_pass2_highl_f32, rij_mod, "eri3c_stream_pass2_highl_f32_kernel");
        cuModuleGetFunction(&fn_eri3c_pass2_small_f64, rij_mod, "eri3c_stream_pass2_small_f64_kernel");
        cuModuleGetFunction(&fn_eri3c_pass2_exact_f64, rij_mod, "eri3c_stream_pass2_exact_f64_kernel");
        cuModuleGetFunction(&fn_eri3c_f32, rij_mod, "eri3c_build_packed_f32_kernel");
        cuModuleGetFunction(&fn_rij_accum_f32, rij_mod, "rij_accumulate_f32_kernel");
        cuModuleGetFunction(&fn_rij_v_f32, rij_mod, "rij_contract_v_f32_kernel");
        cuModuleGetFunction(&fn_zero_doubles, rij_mod, "zero_doubles_kernel");
        cuModuleGetFunction(&fn_vxc_rho, rij_mod, "vxc_rho_grad_kernel");
        cuModuleGetFunction(&fn_vxc_accum, rij_mod, "vxc_accum_kernel");
        cuModuleGetFunction(&fn_vxc_eval_batch, rij_mod, "vxc_eval_batch_phi_z_kernel");
        cuModuleGetFunction(&fn_vxc_accum_batch, rij_mod, "vxc_accum_batch_syr2k_kernel");
        cuModuleGetFunction(&fn_vxc_eval_rho_batch, rij_mod, "vxc_eval_batch_ao_grad_kernel");
        cuModuleGetFunction(&fn_vxc_contract_rho_batch, rij_mod, "vxc_contract_batch_rho_grad_kernel");
        cuModuleGetFunction(&fn_fxc_build_z, rij_mod, "fxc_build_z_from_ao_kernel");
        cuModuleGetFunction(&fn_vxc_eval_rho_batch_f32, rij_mod, "vxc_eval_batch_ao_grad_f32_kernel");
        cuModuleGetFunction(&fn_vxc_contract_rho_batch_f32, rij_mod, "vxc_contract_batch_rho_grad_f32_kernel");
        cuModuleGetFunction(&fn_fxc_build_z_f32, rij_mod, "fxc_build_z_from_ao_f32_kernel");
        cuModuleGetFunction(&fn_fxc_build_z_mgga, rij_mod, "fxc_build_z_mgga_from_ao_kernel");
        cuModuleGetFunction(&fn_fxc_build_z_mgga_f32, rij_mod, "fxc_build_z_mgga_from_ao_f32_kernel");
        cuModuleGetFunction(&fn_vxc_accum_batch_f32, rij_mod, "vxc_accum_batch_syr2k_f32_kernel");
        cuModuleGetFunction(&fn_vxc_local_rks, rij_mod, "vxc_eval_local_xc_rks_kernel");
        cuModuleGetFunction(&fn_vxc_local_mgga_rks, rij_mod, "vxc_eval_local_xc_mgga_rks_kernel");
        cuModuleGetFunction(&fn_vxc_rho_tau, rij_mod, "vxc_rho_grad_tau_kernel");
        cuModuleGetFunction(&fn_vxc_accum_tau, rij_mod, "vxc_accum_tau_kernel");
        cuModuleGetFunction(&fn_vxc_contract_rho_tau_batch, rij_mod, "vxc_contract_batch_rho_grad_tau_kernel");
        cuModuleGetFunction(&fn_vxc_contract_rho_tau_batch_f32, rij_mod, "vxc_contract_batch_rho_grad_tau_f32_kernel");
        cuModuleGetFunction(&fn_vxc_accum_tau_batch, rij_mod, "vxc_accum_batch_tau_kernel");
        cuModuleGetFunction(&fn_vxc_accum_tau_batch_f32, rij_mod, "vxc_accum_batch_tau_f32_kernel");
        cuModuleGetFunction(&fn_vxc_build_z, rij_mod, "vxc_build_z_from_wv_kernel");
        cuModuleGetFunction(&fn_vxc_build_z_f32, rij_mod, "vxc_build_z_from_wv_f32_kernel");
        cuModuleGetFunction(&fn_direct_filter, rij_mod, "direct_filter_worklist_kernel");
        cuModuleGetFunction(&fn_direct_cached, rij_mod, "direct_contract_cached_kernel");
        cuModuleGetFunction(&fn_direct_ssss_64, rij_mod, "direct_eval_ssss_f64_kernel");
        cuModuleGetFunction(&fn_direct_ssss_32, rij_mod, "direct_eval_ssss_f32_kernel");
        cuModuleGetFunction(&fn_direct_sp_64, rij_mod, "direct_eval_sp_f64_kernel");
        cuModuleGetFunction(&fn_direct_sp_32, rij_mod, "direct_eval_sp_f32_kernel");
        cuModuleGetFunction(&fn_direct_d_low_64, rij_mod, "direct_eval_d_low_f64_kernel");
        cuModuleGetFunction(&fn_direct_d_low_32, rij_mod, "direct_eval_d_low_f32_kernel");
        cuModuleGetFunction(&fn_direct_d_64, rij_mod, "direct_eval_d_f64_kernel");
        cuModuleGetFunction(&fn_direct_d_32, rij_mod, "direct_eval_d_f32_kernel");
        cuModuleGetFunction(&fn_direct_f_64, rij_mod, "direct_eval_f_f64_kernel");
        cuModuleGetFunction(&fn_direct_f_low_64, rij_mod, "direct_eval_f_lowket_f64_kernel");
        cuModuleGetFunction(&fn_direct_f_low_32, rij_mod, "direct_eval_f_lowket_f32_kernel");
        cuModuleGetFunction(&fn_direct_cached_td, rij_mod, "direct_contract_cached_td_kernel");
        cuModuleGetFunction(&fn_direct_ssss_td_64, rij_mod, "direct_eval_ssss_td_f64_kernel");
        cuModuleGetFunction(&fn_direct_ssss_td_32, rij_mod, "direct_eval_ssss_td_f32_kernel");
        cuModuleGetFunction(&fn_direct_sp_td_64, rij_mod, "direct_eval_sp_td_f64_kernel");
        cuModuleGetFunction(&fn_direct_sp_td_32, rij_mod, "direct_eval_sp_td_f32_kernel");
        cuModuleGetFunction(&fn_direct_d_low_td_64, rij_mod, "direct_eval_d_low_td_f64_kernel");
        cuModuleGetFunction(&fn_direct_d_low_td_32, rij_mod, "direct_eval_d_low_td_f32_kernel");
        cuModuleGetFunction(&fn_direct_d_td_64, rij_mod, "direct_eval_d_td_f64_kernel");
        cuModuleGetFunction(&fn_direct_d_td_32, rij_mod, "direct_eval_d_td_f32_kernel");
        cuModuleGetFunction(&fn_direct_f_td_64, rij_mod, "direct_eval_f_td_f64_kernel");
        cuModuleGetFunction(&fn_direct_f_low_td_64, rij_mod, "direct_eval_f_lowket_td_f64_kernel");
        cuModuleGetFunction(&fn_direct_f_low_td_32, rij_mod, "direct_eval_f_lowket_td_f32_kernel");
        cuModuleGetFunction(&fn_vxc_grad_force, rij_mod, "vxc_grad_force_kernel");
        cuModuleGetFunction(&fn_vxc_grad_force_mgga, rij_mod, "vxc_grad_force_mgga_kernel");
        cuModuleGetFunction(&fn_rij_grad_v, rij_mod, "rij_grad_v_kernel");
        cuModuleGetFunction(&fn_rij_grad_3c, rij_mod, "rij_grad_3c_kernel");
        cuModuleGetFunction(&fn_grad4c_filter, rij_mod, "grad4c_filter_worklist_kernel");
        cuModuleGetFunction(&fn_grad4c_ssss, rij_mod, "grad4c_eval_ssss_f64_kernel");
        cuModuleGetFunction(&fn_grad4c_sp, rij_mod, "grad4c_eval_sp_f64_kernel");
        cuModuleGetFunction(&fn_grad4c_sp_f32, rij_mod, "grad4c_eval_sp_f32_kernel");
        cuModuleGetFunction(&fn_grad4c_d, rij_mod, "grad4c_eval_d_f64_kernel");
        cuModuleGetFunction(&fn_grad4c_d_f32, rij_mod, "grad4c_eval_d_f32_kernel");
        cuModuleGetFunction(&fn_grad4c_f, rij_mod, "grad4c_eval_f_f64_kernel");
        cuModuleGetFunction(&fn_cosx_contract_sp, rij_mod, "cosx_contract_sp_kernel");
        cuModuleGetFunction(&fn_cosx_contract_d, rij_mod, "cosx_contract_d_kernel");
        cuModuleGetFunction(&fn_cosx_contract_f, rij_mod, "cosx_contract_f_kernel");
        cuModuleGetFunction(&fn_cosx_contract_sp_pair, rij_mod, "cosx_contract_sp_pair_kernel");
        cuModuleGetFunction(&fn_cosx_contract_d_pair, rij_mod, "cosx_contract_d_pair_kernel");
        cuModuleGetFunction(&fn_cosx_contract_batch_sp, rij_mod, "cosx_contract_batch_sp_kernel");
        cuModuleGetFunction(&fn_cosx_contract_batch_d, rij_mod, "cosx_contract_batch_d_kernel");
        cuModuleGetFunction(&fn_cosx_gemm_f_f32, rij_mod, "cosx_gemm_f_f32_kernel");
        cuModuleGetFunction(&fn_cosx_gemm_f_df, rij_mod, "cosx_gemm_f_df_kernel");
        cuModuleGetFunction(&fn_cosx_ao_max, rij_mod, "cosx_ao_max_kernel");
        cuModuleGetFunction(&fn_cosx_gemm_khat_f32, rij_mod, "cosx_gemm_khat_f32_kernel");
        cuModuleGetFunction(&fn_cosx_gemm_khat_df, rij_mod, "cosx_gemm_khat_df_kernel");
        cuModuleGetFunction(&fn_cosx_grad_term_a, rij_mod, "cosx_grad_term_a_kernel");
        cuModuleGetFunction(&fn_cosx_contract_sp_f32, rij_mod, "cosx_contract_sp_f32_kernel");
        cuModuleGetFunction(&fn_cosx_contract_d_f32, rij_mod, "cosx_contract_d_f32_kernel");
        cuModuleGetFunction(&fn_cosx_gemm_f_f32_out_f32, rij_mod, "cosx_gemm_f_f32_out_f32_kernel");
        cuModuleGetFunction(&fn_cosx_ao_max_f32, rij_mod, "cosx_ao_max_f32_kernel");
        cuModuleGetFunction(&fn_cosx_gemm_khat_f32_in_f32, rij_mod, "cosx_gemm_khat_f32_in_f32_kernel");
        cuModuleGetFunction(&fn_zero_floats, rij_mod, "zero_floats_kernel");

        if (cuFuncSetAttribute) {
            // CU_FUNC_ATTRIBUTE_MAX_DYNAMIC_SHARED_SIZE_BYTES == 8
            if (fn_direct_d_64) cuFuncSetAttribute(fn_direct_d_64, 8, 65536);
            if (fn_direct_d_32) cuFuncSetAttribute(fn_direct_d_32, 8, 65536);
            if (fn_direct_f_64) cuFuncSetAttribute(fn_direct_f_64, 8, 65536);
            if (fn_direct_d_td_64) cuFuncSetAttribute(fn_direct_d_td_64, 8, 65536);
            if (fn_direct_d_td_32) cuFuncSetAttribute(fn_direct_d_td_32, 8, 65536);
            if (fn_direct_f_td_64) cuFuncSetAttribute(fn_direct_f_td_64, 8, 65536);
        }
        return ensure_static_tables();
    }

    bool check_budget_for_replace(size_t alloc_needed, size_t will_free_bytes, size_t memory_limit_bytes, int* err_out) {
        size_t cur = total_allocated_bytes();
        size_t base = (cur >= will_free_bytes) ? (cur - will_free_bytes) : 0;
        if (alloc_needed > memory_limit_bytes || base > memory_limit_bytes - alloc_needed) {
            *err_out = -2;
            return false;
        }
        if (alloc_needed > 0) {
            size_t free_mem = 0, total_mem = 0;
            if (cuMemGetInfo(&free_mem, &total_mem) != 0) {
                *err_out = -3;
                return false;
            }
            size_t effective_free = free_mem + will_free_bytes;
            if (effective_free < alloc_needed || effective_free - alloc_needed < 64ULL * 1024ULL * 1024ULL) {
                *err_out = -3;
                return false;
            }
        }
        return true;
    }

    bool check_budget_and_free(size_t alloc_needed, size_t memory_limit_bytes, int* err_out) {
        return check_budget_for_replace(alloc_needed, 0, memory_limit_bytes, err_out);
    }

    int ensure_b_and_scratch(const double* h_b_block, int n_p, int n_ao_sq, size_t memory_limit_bytes, uint64_t tensor_id) {
        size_t b_count = (size_t)n_p * (size_t)n_ao_sq;
        auto it = rij_tensors.find(tensor_id);
        bool has_entry = (it != rij_tensors.end());
        bool same_shape = has_entry && it->second.b_ptr && it->second.n_p == n_p && it->second.n_ao_sq == n_ao_sq;
        bool b_hit = same_shape && tensor_id != 0
            && (h_b_block == nullptr ? it->second.device_only : (it->second.h_b == h_b_block));
        if (h_b_block == nullptr && !b_hit) {
            return -2;
        }

        size_t alloc_needed = 0;
        size_t will_free = 0;
        if (!same_shape) {
            if (has_entry) will_free += it->second.b_bytes;
            alloc_needed += b_count * sizeof(double);
        }
        bool grow_p = (size_t)n_p > scratch_p_cap;
        bool grow_ao = (size_t)n_ao_sq > scratch_ao_cap;
        if (grow_p) {
            will_free += scratch_p_cap * sizeof(double);
            alloc_needed += (size_t)n_p * sizeof(double);
        }
        if (grow_ao) {
            will_free += scratch_ao_cap * sizeof(double);
            alloc_needed += (size_t)n_ao_sq * sizeof(double);
        }

        int budget_err = -3;
        if (!check_budget_for_replace(alloc_needed, will_free, memory_limit_bytes, &budget_err)) {
            return budget_err;
        }

        if (!same_shape && has_entry) {
            it->second.free_all(cuMemFree);
            rij_tensors.erase(it);
            has_entry = false;
        }
        if (grow_p) {
            if (scratch_p_ptr) {
                cuMemFree(scratch_p_ptr);
                scratch_p_ptr = 0;
                scratch_p_cap = 0;
            }
            if (cuMemAlloc(&scratch_p_ptr, (size_t)n_p * sizeof(double)) != 0) {
                scratch_p_ptr = 0;
                release_rij_scratch_if_idle();
                return -4;
            }
            scratch_p_cap = (size_t)n_p;
        }
        if (grow_ao) {
            if (scratch_ao_ptr) {
                cuMemFree(scratch_ao_ptr);
                scratch_ao_ptr = 0;
                scratch_ao_cap = 0;
            }
            if (cuMemAlloc(&scratch_ao_ptr, (size_t)n_ao_sq * sizeof(double)) != 0) {
                scratch_ao_ptr = 0;
                release_rij_scratch_if_idle();
                return -4;
            }
            scratch_ao_cap = (size_t)n_ao_sq;
        }

        if (!b_hit) {
            size_t b_bytes = b_count * sizeof(double);
            RijTensorEntry& entry = rij_tensors[tensor_id];
            if (!same_shape) {
                if (cuMemAlloc(&entry.b_ptr, b_bytes) != 0) {
                    entry.b_ptr = 0;
                    entry.b_bytes = 0;
                    rij_tensors.erase(tensor_id);
                    release_rij_scratch_if_idle();
                    return -4;
                }
                entry.b_bytes = b_bytes;
            }
            if (cuMemcpyHtoD(entry.b_ptr, h_b_block, b_bytes) != 0) {
                entry.free_all(cuMemFree);
                rij_tensors.erase(tensor_id);
                release_rij_scratch_if_idle();
                return -5;
            }
            entry.h_b = h_b_block;
            entry.n_p = n_p;
            entry.n_ao_sq = n_ao_sq;
            entry.device_only = false;
        }
        return 0;
    }
};

static CudaDriverApi g_drv;
#endif

extern "C" {

int calchem_cuda_is_available() {
    std::lock_guard<std::mutex> lock(rij_mutex);
#ifdef _WIN32
    return g_drv.bind_context() ? 1 : 0;
#else
    int count = 0;
    cudaError_t err = cudaGetDeviceCount(&count);
    return (err == cudaSuccess && count > 0) ? 1 : 0;
#endif
}

int calchem_cuda_get_memory_info(size_t* free_bytes, size_t* total_bytes) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (!free_bytes || !total_bytes) return -1;
#ifdef _WIN32
    if (!g_drv.bind_context()) return -1;
    return g_drv.cuMemGetInfo(free_bytes, total_bytes);
#else
    cudaError_t err = cudaMemGetInfo(free_bytes, total_bytes);
    return (err == cudaSuccess) ? 0 : (int)err;
#endif
}

size_t calchem_cuda_total_allocated_bytes() {
    std::lock_guard<std::mutex> lock(rij_mutex);
#ifdef _WIN32
    return g_drv.total_allocated_bytes();
#else
    return 0;
#endif
}

static bool safe_mul_sz(size_t a, size_t b, size_t* out) {
    if (a != 0 && b > SIZE_MAX / a) return false;
    *out = a * b;
    return true;
}

static bool safe_add_sz(size_t a, size_t b, size_t* out) {
    if (a > SIZE_MAX - b) return false;
    *out = a + b;
    return true;
}

static int check_rij_budget(int n_p, int n_ao_sq, size_t memory_limit_bytes) {
    size_t b_count = (size_t)n_p * (size_t)n_ao_sq;
    if (n_ao_sq > 0 && b_count / (size_t)n_ao_sq != (size_t)n_p) return -2;
    if (b_count > SIZE_MAX / sizeof(double) - (size_t)n_p - (size_t)n_ao_sq) return -2;
    size_t req_bytes = (b_count + (size_t)n_p + (size_t)n_ao_sq) * sizeof(double);
    if (req_bytes > memory_limit_bytes) {
        return -2;
    }
    return 0;
}

int calchem_cuda_rij_contract_coulomb_tagged(
    const double* h_b_block,
    const double* h_x_block,
    double* h_j,
    int n_p,
    int n_ao_sq,
    size_t memory_limit_bytes,
    uint64_t tensor_id
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if ((!h_b_block && tensor_id == 0) || !h_x_block || !h_j || n_p <= 0 || n_ao_sq <= 0) {
        return -1;
    }
    bool existing_f32 = false;
#ifdef _WIN32
    if (tensor_id != 0) {
        auto it_chk = g_drv.rij_tensors.find(tensor_id);
        if (it_chk != g_drv.rij_tensors.end() && it_chk->second.is_f32) existing_f32 = true;
    }
#endif
    if (!existing_f32) {
        int budget_rc = check_rij_budget(n_p, n_ao_sq, memory_limit_bytes);
        if (budget_rc != 0) return budget_rc;
    }

#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    if (!g_drv.ensure_kernels()) return -5;
    struct TransientRijGuard {
        uint64_t id;
        ~TransientRijGuard() {
            if (id == 0) {
                auto it = g_drv.rij_tensors.find(0);
                if (it != g_drv.rij_tensors.end()) {
                    it->second.free_all(g_drv.cuMemFree);
                    g_drv.rij_tensors.erase(it);
                }
                g_drv.release_rij_scratch_if_idle();
            }
        }
    } transient_guard{tensor_id};
    int prep = g_drv.ensure_b_and_scratch(h_b_block, n_p, n_ao_sq, memory_limit_bytes, tensor_id);
    if (prep != 0) return prep;

    auto it = g_drv.rij_tensors.find(tensor_id);
    if (it == g_drv.rij_tensors.end() || !it->second.b_ptr) return -2;
    uint64_t b_ptr = it->second.b_ptr;

    size_t j_bytes = (size_t)n_ao_sq * sizeof(double);
    if (g_drv.cuMemcpyHtoD(g_drv.scratch_p_ptr, h_x_block, (size_t)n_p * sizeof(double)) != 0
        || g_drv.cuMemcpyHtoD(g_drv.scratch_ao_ptr, h_j, j_bytes) != 0) {
        return -5;
    }

    unsigned int block_size = 256;
    unsigned int grid_size = (unsigned int)(((size_t)n_ao_sq + block_size - 1) / block_size);
    void* params[5] = {
        &b_ptr,
        &g_drv.scratch_p_ptr,
        &g_drv.scratch_ao_ptr,
        &n_p,
        &n_ao_sq
    };
    void* fn_acc = (it->second.is_f32 && g_drv.fn_rij_accum_f32) ? g_drv.fn_rij_accum_f32 : g_drv.fn_rij_accum;
    if (g_drv.cuLaunchKernel(
            fn_acc, grid_size, 1, 1, block_size, 1, 1, 0, nullptr, params, nullptr) != 0) {
        return -5;
    }
    if (g_drv.cuCtxSynchronize() != 0) {
        return -5;
    }
    return (g_drv.cuMemcpyDtoH(h_j, g_drv.scratch_ao_ptr, j_bytes) == 0) ? 0 : -5;
#else
    return -5;
#endif
}

int calchem_cuda_rij_contract_v_tagged(
    const double* h_b_block,
    const double* h_p_block,
    double* h_v,
    int n_p,
    int n_ao_sq,
    size_t memory_limit_bytes,
    uint64_t tensor_id
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if ((!h_b_block && tensor_id == 0) || !h_p_block || !h_v || n_p <= 0 || n_ao_sq <= 0) {
        return -1;
    }
    bool existing_f32 = false;
#ifdef _WIN32
    if (tensor_id != 0) {
        auto it_chk = g_drv.rij_tensors.find(tensor_id);
        if (it_chk != g_drv.rij_tensors.end() && it_chk->second.is_f32) existing_f32 = true;
    }
#endif
    if (!existing_f32) {
        int budget_rc = check_rij_budget(n_p, n_ao_sq, memory_limit_bytes);
        if (budget_rc != 0) return budget_rc;
    }

#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    if (!g_drv.ensure_kernels()) return -5;
    struct TransientRijGuard {
        uint64_t id;
        ~TransientRijGuard() {
            if (id == 0) {
                auto it = g_drv.rij_tensors.find(0);
                if (it != g_drv.rij_tensors.end()) {
                    it->second.free_all(g_drv.cuMemFree);
                    g_drv.rij_tensors.erase(it);
                }
                g_drv.release_rij_scratch_if_idle();
            }
        }
    } transient_guard{tensor_id};
    int prep = g_drv.ensure_b_and_scratch(h_b_block, n_p, n_ao_sq, memory_limit_bytes, tensor_id);
    if (prep != 0) return prep;

    auto it = g_drv.rij_tensors.find(tensor_id);
    if (it == g_drv.rij_tensors.end() || !it->second.b_ptr) return -2;
    uint64_t b_ptr = it->second.b_ptr;

    size_t p_bytes = (size_t)n_ao_sq * sizeof(double);
    size_t v_bytes = (size_t)n_p * sizeof(double);
    if (g_drv.cuMemcpyHtoD(g_drv.scratch_ao_ptr, h_p_block, p_bytes) != 0) {
        return -5;
    }

    const unsigned int block_size = 256;
    unsigned int grid_size = (unsigned int)n_p;
    void* params[5] = {
        &b_ptr,
        &g_drv.scratch_ao_ptr,
        &g_drv.scratch_p_ptr,
        &n_p,
        &n_ao_sq
    };
    void* fn_v = (it->second.is_f32 && g_drv.fn_rij_v_f32) ? g_drv.fn_rij_v_f32 : g_drv.fn_rij_v;
    if (g_drv.cuLaunchKernel(
            fn_v, grid_size, 1, 1, block_size, 1, 1, 0, nullptr, params, nullptr) != 0) {
        return -5;
    }
    if (g_drv.cuCtxSynchronize() != 0) {
        return -5;
    }
    return (g_drv.cuMemcpyDtoH(h_v, g_drv.scratch_p_ptr, v_bytes) == 0) ? 0 : -5;
#else
    return -5;
#endif
}

int calchem_cuda_rij_contract_coulomb(const double* b, const double* x, double* j,
                                      int n, int width, size_t limit) {
    return calchem_cuda_rij_contract_coulomb_tagged(b, x, j, n, width, limit, 0);
}

int calchem_cuda_rij_contract_v(const double* b, const double* p, double* v,
                                int n, int width, size_t limit) {
    return calchem_cuda_rij_contract_v_tagged(b, p, v, n, width, limit, 0);
}

static int aux_n_funcs_host(int lp) {
    switch (lp) {
        case 0: return 1;
        case 1: return 3;
        case 2: return 6;
        case 3: return 10;
        default: return 0;
    }
}

int calchem_cuda_build_eri3c_packed(
    const AuxShellGpu* h_aux_shells,
    int n_aux_shells,
    const AuxPrimGpu* h_aux_prims,
    int n_aux_prims,
    const ShellPair3CGpu* h_shell_pairs,
    int n_shell_pairs,
    const PrimPair3CGpu* h_prim_pairs,
    int n_prim_pairs,
    double* h_b_out,
    int n_aux,
    int width,
    size_t memory_limit_bytes,
    uint64_t tensor_id
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (!h_aux_shells || !h_aux_prims || !h_shell_pairs || !h_prim_pairs
        || n_aux_shells <= 0 || n_aux_prims <= 0 || n_shell_pairs <= 0 || n_prim_pairs <= 0
        || n_aux <= 0 || width <= 0) {
        return -1;
    }
    for (int i = 0; i < n_aux_shells; ++i) {
        int np = aux_n_funcs_host(h_aux_shells[i].lp);
        if (np <= 0 || h_aux_shells[i].ao_offset < 0
            || h_aux_shells[i].prim_start < 0 || h_aux_shells[i].n_prims <= 0
            || (size_t)h_aux_shells[i].ao_offset + (size_t)np > (size_t)n_aux
            || (size_t)h_aux_shells[i].prim_start + (size_t)h_aux_shells[i].n_prims > (size_t)n_aux_prims) {
            return -1;
        }
    }
    size_t b_cnt = 0, b_bytes_f64 = 0, b_bytes_f32 = 0;
    size_t aux_sh_bytes = 0, aux_pr_bytes = 0, sp_bytes = 0, pp_bytes = 0;
    size_t meta_bytes = 0;
    if (!safe_mul_sz((size_t)n_aux, (size_t)width, &b_cnt)
        || !safe_mul_sz(b_cnt, sizeof(double), &b_bytes_f64)
        || !safe_mul_sz(b_cnt, sizeof(float), &b_bytes_f32)
        || !safe_mul_sz((size_t)n_aux_shells, sizeof(AuxShellGpu), &aux_sh_bytes)
        || !safe_mul_sz((size_t)n_aux_prims, sizeof(AuxPrimGpu), &aux_pr_bytes)
        || !safe_mul_sz((size_t)n_shell_pairs, sizeof(ShellPair3CGpu), &sp_bytes)
        || !safe_mul_sz((size_t)n_prim_pairs, sizeof(PrimPair3CGpu), &pp_bytes)
        || !safe_add_sz(aux_sh_bytes, aux_pr_bytes, &meta_bytes)
        || !safe_add_sz(meta_bytes, sp_bytes, &meta_bytes)
        || !safe_add_sz(meta_bytes, pp_bytes, &meta_bytes)) {
        return -2;
    }

#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    if (!g_drv.ensure_kernels() || !g_drv.fn_eri3c) return -5;

    bool use_f32 = false;
    size_t b_bytes = b_bytes_f64;
    if (h_b_out != nullptr) {
        int budget_rc = check_rij_budget(n_aux, width, memory_limit_bytes);
        if (budget_rc != 0) return budget_rc;
    }

    auto it = g_drv.rij_tensors.find(tensor_id);
    bool has_entry = (it != g_drv.rij_tensors.end());
    bool same_shape = has_entry && it->second.b_ptr && it->second.n_p == n_aux && it->second.n_ao_sq == width && !it->second.is_f32;
    size_t will_free = (!same_shape && has_entry) ? it->second.b_bytes : 0;
    size_t alloc_needed = 0;
    if (!safe_add_sz(meta_bytes, same_shape ? 0 : b_bytes, &alloc_needed)) {
        return -2;
    }

    int budget_err = -3;
    if (!g_drv.check_budget_for_replace(alloc_needed, will_free, memory_limit_bytes, &budget_err)) {
        if (h_b_out == nullptr && g_drv.fn_eri3c_f32 && g_drv.fn_rij_accum_f32 && g_drv.fn_rij_v_f32) {
            use_f32 = true;
            b_bytes = b_bytes_f32;
            same_shape = false;
            will_free = has_entry ? it->second.b_bytes : 0;
            if (!safe_add_sz(meta_bytes, b_bytes, &alloc_needed)
                || !g_drv.check_budget_for_replace(alloc_needed, will_free, memory_limit_bytes, &budget_err)) {
                return budget_err;
            }
        } else {
            return budget_err;
        }
    }
    if (!same_shape && has_entry) {
        it->second.free_all(g_drv.cuMemFree);
        g_drv.rij_tensors.erase(it);
        has_entry = false;
    }

    RijTensorEntry& entry = g_drv.rij_tensors[tensor_id];
    if (!same_shape) {
        if (g_drv.cuMemAlloc(&entry.b_ptr, b_bytes) != 0) {
            entry.b_ptr = 0;
            entry.b_bytes = 0;
            g_drv.rij_tensors.erase(tensor_id);
            return -4;
        }
        entry.b_bytes = b_bytes;
    }

    uint64_t d_aux_sh = 0, d_aux_pr = 0, d_sp = 0, d_pp = 0;
    auto cleanup_meta = [&]() {
        if (d_aux_sh) g_drv.cuMemFree(d_aux_sh);
        if (d_aux_pr) g_drv.cuMemFree(d_aux_pr);
        if (d_sp) g_drv.cuMemFree(d_sp);
        if (d_pp) g_drv.cuMemFree(d_pp);
    };
    if (g_drv.cuMemAlloc(&d_aux_sh, aux_sh_bytes) != 0
        || g_drv.cuMemAlloc(&d_aux_pr, aux_pr_bytes) != 0
        || g_drv.cuMemAlloc(&d_sp, sp_bytes) != 0
        || g_drv.cuMemAlloc(&d_pp, pp_bytes) != 0) {
        cleanup_meta();
        entry.free_all(g_drv.cuMemFree);
        g_drv.rij_tensors.erase(tensor_id);
        return -4;
    }
    if (g_drv.cuMemcpyHtoD(d_aux_sh, h_aux_shells, aux_sh_bytes) != 0
        || g_drv.cuMemcpyHtoD(d_aux_pr, h_aux_prims, aux_pr_bytes) != 0
        || g_drv.cuMemcpyHtoD(d_sp, h_shell_pairs, sp_bytes) != 0
        || g_drv.cuMemcpyHtoD(d_pp, h_prim_pairs, pp_bytes) != 0) {
        cleanup_meta();
        entry.free_all(g_drv.cuMemFree);
        g_drv.rij_tensors.erase(tensor_id);
        return -5;
    }

    const unsigned int block_x = 128;
    unsigned int grid_x = ((unsigned int)n_shell_pairs + block_x - 1) / block_x;
    unsigned int grid_y = (unsigned int)n_aux_shells;
    int aux_ao_base = 0;
    void* params[10] = {
        &d_aux_sh, &d_aux_pr, &d_sp, &d_pp, &entry.b_ptr,
        &n_aux_shells, &n_shell_pairs, &width, &aux_ao_base, &n_aux
    };
    void* fn_build = use_f32 ? g_drv.fn_eri3c_f32 : g_drv.fn_eri3c;
    int rc = g_drv.cuLaunchKernel(
        fn_build, grid_x, grid_y, 1, block_x, 1, 1, 0, nullptr, params, nullptr);
    if (rc == 0) rc = g_drv.cuCtxSynchronize();
    cleanup_meta();
    if (rc != 0) {
        entry.free_all(g_drv.cuMemFree);
        g_drv.rij_tensors.erase(tensor_id);
        return -5;
    }

    if (h_b_out != nullptr) {
        if (g_drv.cuMemcpyDtoH(h_b_out, entry.b_ptr, b_bytes) != 0) {
            entry.free_all(g_drv.cuMemFree);
            g_drv.rij_tensors.erase(tensor_id);
            return -5;
        }
        entry.h_b = h_b_out;
        entry.device_only = false;
    } else {
        entry.h_b = nullptr;
        entry.device_only = true;
    }
    entry.n_p = n_aux;
    entry.n_ao_sq = width;
    entry.is_f32 = use_f32;
    return 0;
#else
    return -5;
#endif
}

int calchem_cuda_rij_release(uint64_t tensor_id) {
    std::lock_guard<std::mutex> lock(rij_mutex);
#ifdef _WIN32
    auto it = g_drv.rij_tensors.find(tensor_id);
    if (it != g_drv.rij_tensors.end()) {
        it->second.free_all(g_drv.cuMemFree);
        g_drv.rij_tensors.erase(it);
    }
    g_drv.release_rij_scratch_if_idle();
    return 0;
#else
    (void)tensor_id;
    return 0;
#endif
}

#ifdef _WIN32
static bool validate_rij_stream_chunk_host(
    const RijStreamEntry& entry,
    int shell_start,
    int chunk_n_shells,
    int ao_start,
    int chunk_n_aux
) {
    if (shell_start < 0 || chunk_n_shells <= 0 || ao_start < 0 || chunk_n_aux <= 0) return false;
    if (chunk_n_aux > entry.max_chunk_n_aux) return false;
    if ((size_t)shell_start + (size_t)chunk_n_shells > entry.aux_shells.size()) return false;
    if (entry.aux_shells[(size_t)shell_start].ao_offset != ao_start) return false;
    size_t ao_end = (size_t)ao_start + (size_t)chunk_n_aux;
    size_t max_end = (size_t)ao_start;
    size_t sum_np = 0;
    for (int i = 0; i < chunk_n_shells; ++i) {
        const AuxShellGpu& sh = entry.aux_shells[(size_t)shell_start + (size_t)i];
        int np = aux_n_funcs_host(sh.lp);
        if (np <= 0 || sh.ao_offset < ao_start) return false;
        size_t end = (size_t)sh.ao_offset + (size_t)np;
        if (end > ao_end) return false;
        if (end > max_end) max_end = end;
        sum_np += (size_t)np;
    }
    return (max_end - (size_t)ao_start == (size_t)chunk_n_aux) && (sum_np == (size_t)chunk_n_aux);
}
#endif

int calchem_cuda_rij_stream_upload(
    const AuxShellGpu* h_aux_shells,
    int n_aux_shells,
    const AuxPrimGpu* h_aux_prims,
    int n_aux_prims,
    const ShellPair3CGpu* h_shell_pairs,
    int n_shell_pairs,
    const PrimPair3CGpu* h_prim_pairs,
    int n_prim_pairs,
    int max_chunk_n_aux,
    int width,
    size_t memory_limit_bytes,
    uint64_t stream_id
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (!h_aux_shells || !h_aux_prims || !h_shell_pairs || !h_prim_pairs
        || n_aux_shells <= 0 || n_aux_prims <= 0 || n_shell_pairs <= 0 || n_prim_pairs <= 0
        || max_chunk_n_aux <= 0 || width <= 0 || stream_id == 0) {
        return -1;
    }
    for (int i = 0; i < n_aux_shells; ++i) {
        int np = aux_n_funcs_host(h_aux_shells[i].lp);
        if (np <= 0 || h_aux_shells[i].ao_offset < 0
            || h_aux_shells[i].prim_start < 0 || h_aux_shells[i].n_prims <= 0
            || (size_t)h_aux_shells[i].prim_start + (size_t)h_aux_shells[i].n_prims > (size_t)n_aux_prims) {
            return -1;
        }
    }
#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    if (!g_drv.ensure_kernels() || !g_drv.fn_eri3c || !g_drv.fn_zero_doubles) return -5;
    if (g_drv.rij_streams.find(stream_id) != g_drv.rij_streams.end()) {
        return -2;
    }

    size_t ash_b = 0, apr_b = 0, sp_b = 0, pp_b = 0, chk_cnt = 0, chk_b = 0, w_b = 0, a_b = 0;
    size_t w2_b = 0, a2_b = 0, total_req = 0;
    const bool use_fused = (g_drv.fn_eri3c_pass1_fused != nullptr && g_drv.fn_eri3c_pass2_fused != nullptr);
    if (!safe_mul_sz((size_t)n_aux_shells, sizeof(AuxShellGpu), &ash_b)
        || !safe_mul_sz((size_t)n_aux_prims, sizeof(AuxPrimGpu), &apr_b)
        || !safe_mul_sz((size_t)n_shell_pairs, sizeof(ShellPair3CGpu), &sp_b)
        || !safe_mul_sz((size_t)n_prim_pairs, sizeof(PrimPair3CGpu), &pp_b)
        || (!use_fused && (!safe_mul_sz((size_t)max_chunk_n_aux, (size_t)width, &chk_cnt)
            || !safe_mul_sz(chk_cnt, sizeof(double), &chk_b)))
        || !safe_mul_sz((size_t)width, sizeof(double), &w_b)
        || !safe_mul_sz((size_t)max_chunk_n_aux, sizeof(double), &a_b)
        || !safe_mul_sz(2, w_b, &w2_b)
        || !safe_mul_sz(2, a_b, &a2_b)
        || !safe_add_sz(ash_b, apr_b, &total_req)
        || !safe_add_sz(total_req, sp_b, &total_req)
        || !safe_add_sz(total_req, pp_b, &total_req)
        || !safe_add_sz(total_req, chk_b, &total_req)
        || !safe_add_sz(total_req, w2_b, &total_req)
        || !safe_add_sz(total_req, a2_b, &total_req)) {
        return -2;
    }

    int budget_err = -3;
    if (!g_drv.check_budget_and_free(total_req, memory_limit_bytes, &budget_err)) {
        return budget_err;
    }

    RijStreamEntry entry;
    if (g_drv.cuMemAlloc(&entry.d_aux_sh, ash_b) != 0
        || g_drv.cuMemAlloc(&entry.d_aux_pr, apr_b) != 0
        || g_drv.cuMemAlloc(&entry.d_sp, sp_b) != 0
        || g_drv.cuMemAlloc(&entry.d_pp, pp_b) != 0
        || (!use_fused && g_drv.cuMemAlloc(&entry.d_b_chunk, chk_b) != 0)
        || g_drv.cuMemAlloc(&entry.d_p, w_b) != 0
        || g_drv.cuMemAlloc(&entry.d_j, w_b) != 0
        || g_drv.cuMemAlloc(&entry.d_v, a_b) != 0
        || g_drv.cuMemAlloc(&entry.d_x, a_b) != 0) {
        entry.free_all(g_drv.cuMemFree);
        return -4;
    }
    if (g_drv.cuMemcpyHtoD(entry.d_aux_sh, h_aux_shells, ash_b) != 0
        || g_drv.cuMemcpyHtoD(entry.d_aux_pr, h_aux_prims, apr_b) != 0
        || g_drv.cuMemcpyHtoD(entry.d_sp, h_shell_pairs, sp_b) != 0
        || g_drv.cuMemcpyHtoD(entry.d_pp, h_prim_pairs, pp_b) != 0) {
        entry.free_all(g_drv.cuMemFree);
        return -5;
    }
    entry.bytes = total_req;
    entry.max_chunk_n_aux = max_chunk_n_aux;
    entry.width = width;
    entry.n_shell_pairs = n_shell_pairs;
    entry.n_aux_shells = n_aux_shells;
    entry.p_uploaded = false;
    entry.aux_shells.assign(h_aux_shells, h_aux_shells + n_aux_shells);
    g_drv.rij_streams.emplace(stream_id, std::move(entry));
    return 0;
#else
    return -5;
#endif
}

int calchem_cuda_rij_stream_pass1_begin(uint64_t stream_id, const double* h_p_packed, int width) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (!h_p_packed || stream_id == 0 || width <= 0) return -1;
#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    auto it = g_drv.rij_streams.find(stream_id);
    if (it == g_drv.rij_streams.end() || it->second.width != width) return -2;
    RijStreamEntry& entry = it->second;
    if (g_drv.cuMemcpyHtoD(entry.d_p, h_p_packed, (size_t)width * sizeof(double)) != 0) {
        entry.p_uploaded = false;
        return -5;
    }
    entry.p_uploaded = true;
    return 0;
#else
    return -5;
#endif
}

int calchem_cuda_rij_stream_pass1_v(
    uint64_t stream_id,
    const double* h_p_packed,
    int width,
    int shell_start,
    int chunk_n_shells,
    int ao_start,
    int chunk_n_aux,
    double* h_v_out
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (!h_v_out || stream_id == 0 || width <= 0 || shell_start < 0 || chunk_n_shells <= 0
        || ao_start < 0 || chunk_n_aux <= 0) {
        return -1;
    }
#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    auto it = g_drv.rij_streams.find(stream_id);
    if (it == g_drv.rij_streams.end() || it->second.width != width
        || !validate_rij_stream_chunk_host(it->second, shell_start, chunk_n_shells, ao_start, chunk_n_aux)) {
        return -2;
    }
    RijStreamEntry& entry = it->second;
    if (h_p_packed != nullptr) {
        if (g_drv.cuMemcpyHtoD(entry.d_p, h_p_packed, (size_t)width * sizeof(double)) != 0) {
            entry.p_uploaded = false;
            return -5;
        }
        entry.p_uploaded = true;
    } else if (!entry.p_uploaded) {
        return -2;
    }
    uint64_t d_aux_sh_slice = entry.d_aux_sh + (size_t)shell_start * sizeof(AuxShellGpu);
    const unsigned int block_x = 128;
    unsigned int grid_x = ((unsigned int)entry.n_shell_pairs + block_x - 1) / block_x;
    unsigned int grid_y = (unsigned int)chunk_n_shells;
    if (g_drv.fn_eri3c_pass1_fused) {
        size_t v_len = (size_t)chunk_n_aux;
        const unsigned int z_block = 256;
        unsigned int z_grid = (unsigned int)((v_len + z_block - 1) / z_block);
        void* p_z[2] = { &entry.d_v, &v_len };
        if (g_drv.cuLaunchKernel(g_drv.fn_zero_doubles, z_grid, 1, 1, z_block, 1, 1, 0, nullptr, p_z, nullptr) != 0) {
            return -5;
        }
        void* p_f1[11] = {
            &d_aux_sh_slice, &entry.d_aux_pr, &entry.d_sp, &entry.d_pp,
            &entry.d_p, &entry.d_v, &chunk_n_shells, &entry.n_shell_pairs, &width, &ao_start, &chunk_n_aux
        };
        if (g_drv.fn_eri3c_pass1_small_f32 && g_drv.fn_eri3c_pass1_highl_f32 && g_drv.fn_eri3c_pass1_small_f64 && g_drv.fn_eri3c_pass1_exact_f64) {
            if (g_drv.cuLaunchKernel(g_drv.fn_eri3c_pass1_small_f32, grid_x, grid_y, 1, block_x, 1, 1, 0, nullptr, p_f1, nullptr) != 0
                || g_drv.cuLaunchKernel(g_drv.fn_eri3c_pass1_highl_f32, grid_x, grid_y, 1, block_x, 1, 1, 0, nullptr, p_f1, nullptr) != 0
                || g_drv.cuLaunchKernel(g_drv.fn_eri3c_pass1_small_f64, grid_x, grid_y, 1, block_x, 1, 1, 0, nullptr, p_f1, nullptr) != 0
                || g_drv.cuLaunchKernel(g_drv.fn_eri3c_pass1_exact_f64, grid_x, grid_y, 1, block_x, 1, 1, 0, nullptr, p_f1, nullptr) != 0
                || g_drv.cuCtxSynchronize() != 0) {
                return -5;
            }
        } else if (g_drv.cuLaunchKernel(g_drv.fn_eri3c_pass1_fused, grid_x, grid_y, 1, block_x, 1, 1, 0, nullptr, p_f1, nullptr) != 0
            || g_drv.cuCtxSynchronize() != 0) {
            return -5;
        }
    } else {
        void* p_eri[10] = {
            &d_aux_sh_slice, &entry.d_aux_pr, &entry.d_sp, &entry.d_pp,
            &entry.d_b_chunk, &chunk_n_shells, &entry.n_shell_pairs, &width, &ao_start, &chunk_n_aux
        };
        if (g_drv.cuLaunchKernel(g_drv.fn_eri3c, grid_x, grid_y, 1, block_x, 1, 1, 0, nullptr, p_eri, nullptr) != 0) {
            return -5;
        }
        const unsigned int v_block = 256;
        unsigned int v_grid = (unsigned int)chunk_n_aux;
        void* p_v[5] = {
            &entry.d_b_chunk, &entry.d_p, &entry.d_v, &chunk_n_aux, &width
        };
        if (g_drv.cuLaunchKernel(g_drv.fn_rij_v, v_grid, 1, 1, v_block, 1, 1, 0, nullptr, p_v, nullptr) != 0
            || g_drv.cuCtxSynchronize() != 0) {
            return -5;
        }
    }
    return (g_drv.cuMemcpyDtoH(h_v_out, entry.d_v, (size_t)chunk_n_aux * sizeof(double)) == 0) ? 0 : -5;
#else
    return -5;
#endif
}

int calchem_cuda_rij_stream_pass2_begin(uint64_t stream_id, int width) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (stream_id == 0 || width <= 0) return -1;
#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    auto it = g_drv.rij_streams.find(stream_id);
    if (it == g_drv.rij_streams.end() || it->second.width != width) return -2;
    RijStreamEntry& entry = it->second;
    entry.p_uploaded = false;
    size_t len = (size_t)width;
    const unsigned int block = 256;
    unsigned int grid = (unsigned int)((len + block - 1) / block);
    void* params[2] = { &entry.d_j, &len };
    return (g_drv.cuLaunchKernel(g_drv.fn_zero_doubles, grid, 1, 1, block, 1, 1, 0, nullptr, params, nullptr) == 0) ? 0 : -5;
#else
    return -5;
#endif
}

int calchem_cuda_rij_stream_pass2_accum(
    uint64_t stream_id,
    const double* h_x_chunk,
    int shell_start,
    int chunk_n_shells,
    int ao_start,
    int chunk_n_aux,
    int width
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (!h_x_chunk || stream_id == 0 || width <= 0 || shell_start < 0 || chunk_n_shells <= 0
        || ao_start < 0 || chunk_n_aux <= 0) return -1;
#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    auto it = g_drv.rij_streams.find(stream_id);
    if (it == g_drv.rij_streams.end() || it->second.width != width
        || !validate_rij_stream_chunk_host(it->second, shell_start, chunk_n_shells, ao_start, chunk_n_aux)) {
        return -2;
    }
    RijStreamEntry& entry = it->second;
    if (g_drv.cuMemcpyHtoD(entry.d_x, h_x_chunk, (size_t)chunk_n_aux * sizeof(double)) != 0) {
        return -5;
    }
    uint64_t d_aux_sh_slice = entry.d_aux_sh + (size_t)shell_start * sizeof(AuxShellGpu);
    const unsigned int block_x = 128;
    unsigned int grid_x = ((unsigned int)entry.n_shell_pairs + block_x - 1) / block_x;
    if (g_drv.fn_eri3c_pass2_fused) {
        void* p_f2[11] = {
            &d_aux_sh_slice, &entry.d_aux_pr, &entry.d_sp, &entry.d_pp,
            &entry.d_x, &entry.d_j, &chunk_n_shells, &entry.n_shell_pairs, &width, &ao_start, &chunk_n_aux
        };
        if (g_drv.fn_eri3c_pass2_small_f32 && g_drv.fn_eri3c_pass2_highl_f32 && g_drv.fn_eri3c_pass2_small_f64 && g_drv.fn_eri3c_pass2_exact_f64) {
            if (g_drv.cuLaunchKernel(g_drv.fn_eri3c_pass2_small_f32, grid_x, 1, 1, block_x, 1, 1, 0, nullptr, p_f2, nullptr) != 0
                || g_drv.cuLaunchKernel(g_drv.fn_eri3c_pass2_highl_f32, grid_x, 1, 1, block_x, 1, 1, 0, nullptr, p_f2, nullptr) != 0
                || g_drv.cuLaunchKernel(g_drv.fn_eri3c_pass2_small_f64, grid_x, 1, 1, block_x, 1, 1, 0, nullptr, p_f2, nullptr) != 0
                || g_drv.cuLaunchKernel(g_drv.fn_eri3c_pass2_exact_f64, grid_x, 1, 1, block_x, 1, 1, 0, nullptr, p_f2, nullptr) != 0) {
                return -5;
            }
        } else if (g_drv.cuLaunchKernel(g_drv.fn_eri3c_pass2_fused, grid_x, 1, 1, block_x, 1, 1, 0, nullptr, p_f2, nullptr) != 0
            || g_drv.cuCtxSynchronize() != 0) {
            return -5;
        }
    } else {
        unsigned int grid_y = (unsigned int)chunk_n_shells;
        void* p_eri[10] = {
            &d_aux_sh_slice, &entry.d_aux_pr, &entry.d_sp, &entry.d_pp,
            &entry.d_b_chunk, &chunk_n_shells, &entry.n_shell_pairs, &width, &ao_start, &chunk_n_aux
        };
        if (g_drv.cuLaunchKernel(g_drv.fn_eri3c, grid_x, grid_y, 1, block_x, 1, 1, 0, nullptr, p_eri, nullptr) != 0) {
            return -5;
        }
        const unsigned int a_block = 256;
        unsigned int a_grid = (unsigned int)(((size_t)width + a_block - 1) / a_block);
        void* p_acc[5] = {
            &entry.d_b_chunk, &entry.d_x, &entry.d_j, &chunk_n_aux, &width
        };
        if (g_drv.cuLaunchKernel(g_drv.fn_rij_accum, a_grid, 1, 1, a_block, 1, 1, 0, nullptr, p_acc, nullptr) != 0
            || g_drv.cuCtxSynchronize() != 0) {
            return -5;
        }
    }
    return 0;
#else
    return -5;
#endif
}

int calchem_cuda_rij_stream_pass2_finish(uint64_t stream_id, double* h_j_packed, int width) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (!h_j_packed || stream_id == 0 || width <= 0) return -1;
#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    auto it = g_drv.rij_streams.find(stream_id);
    if (it == g_drv.rij_streams.end() || it->second.width != width) return -2;
    if (g_drv.cuCtxSynchronize() != 0) return -5;
    return (g_drv.cuMemcpyDtoH(h_j_packed, it->second.d_j, (size_t)width * sizeof(double)) == 0) ? 0 : -5;
#else
    return -5;
#endif
}

int calchem_cuda_rij_stream_release(uint64_t stream_id) {
    std::lock_guard<std::mutex> lock(rij_mutex);
#ifdef _WIN32
    if (stream_id != 0) {
        auto it = g_drv.rij_streams.find(stream_id);
        if (it != g_drv.rij_streams.end()) {
            it->second.free_all(g_drv.cuMemFree);
            g_drv.rij_streams.erase(it);
        }
    }
    return 0;
#else
    (void)stream_id;
    return 0;
#endif
}

int calchem_cuda_vxc_upload_grid(
    const AoShellGpu* h_shells,
    int n_shells,
    const AoPrimGpu* h_prims,
    int n_prims,
    const AoCompGpu* h_comps,
    int n_comps,
    const GridPtGpu* h_pts,
    int n_pts,
    const int* h_cand_offsets,
    int n_cand_offsets,
    const int* h_cand_shells,
    int n_cand_shells,
    int n_ao,
    uint64_t grid_id,
    size_t memory_limit_bytes
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (!h_shells || !h_prims || !h_comps || !h_pts || !h_cand_offsets || !h_cand_shells
        || n_shells <= 0 || n_prims <= 0 || n_comps <= 0 || n_pts <= 0
        || n_cand_offsets <= 1 || n_cand_shells <= 0 || n_ao <= 0 || grid_id == 0) {
        return -1;
    }
#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    if (!g_drv.ensure_kernels() || !g_drv.fn_vxc_rho || !g_drv.fn_vxc_accum || !g_drv.fn_zero_doubles) {
        return -5;
    }
    auto it = g_drv.vxc_grids.find(grid_id);
    if (it != g_drv.vxc_grids.end()) {
        if (it->second.n_pts == n_pts && it->second.n_ao == n_ao) return 0;
        return -2;
    }

    size_t sh_b = 0, pr_b = 0, cp_b = 0, pt_b = 0, co_b = 0, cs_b = 0;
    size_t nn = 0, mat_b = 0, mat2_b = 0, pts4 = 0, rg_b = 0, rg2_b = 0, total_req = 0;
    if (!safe_mul_sz((size_t)n_shells, sizeof(AoShellGpu), &sh_b)
        || !safe_mul_sz((size_t)n_prims, sizeof(AoPrimGpu), &pr_b)
        || !safe_mul_sz((size_t)n_comps, sizeof(AoCompGpu), &cp_b)
        || !safe_mul_sz((size_t)n_pts, sizeof(GridPtGpu), &pt_b)
        || !safe_mul_sz((size_t)n_cand_offsets, sizeof(int), &co_b)
        || !safe_mul_sz((size_t)n_cand_shells, sizeof(int), &cs_b)
        || !safe_mul_sz((size_t)n_ao, (size_t)n_ao, &nn)
        || !safe_mul_sz(nn, sizeof(double), &mat_b)
        || !safe_mul_sz(2, mat_b, &mat2_b)
        || !safe_mul_sz((size_t)n_pts, 4, &pts4)
        || !safe_mul_sz(pts4, sizeof(double), &rg_b)
        || !safe_mul_sz(2, rg_b, &rg2_b)
        || !safe_add_sz(sh_b, pr_b, &total_req)
        || !safe_add_sz(total_req, cp_b, &total_req)
        || !safe_add_sz(total_req, pt_b, &total_req)
        || !safe_add_sz(total_req, co_b, &total_req)
        || !safe_add_sz(total_req, cs_b, &total_req)
        || !safe_add_sz(total_req, mat2_b, &total_req)
        || !safe_add_sz(total_req, rg2_b, &total_req)
        || !safe_add_sz(total_req, sizeof(int), &total_req)) {
        return -2;
    }

    int budget_err = -3;
    if (!g_drv.check_budget_and_free(total_req, memory_limit_bytes, &budget_err)) {
        return budget_err;
    }

    VxcGridEntry entry;
    if (g_drv.cuMemAlloc(&entry.d_shells, sh_b) != 0
        || g_drv.cuMemAlloc(&entry.d_prims, pr_b) != 0
        || g_drv.cuMemAlloc(&entry.d_comps, cp_b) != 0
        || g_drv.cuMemAlloc(&entry.d_pts, pt_b) != 0
        || g_drv.cuMemAlloc(&entry.d_cand_off, co_b) != 0
        || g_drv.cuMemAlloc(&entry.d_cand_sh, cs_b) != 0
        || g_drv.cuMemAlloc(&entry.d_p, mat_b) != 0
        || g_drv.cuMemAlloc(&entry.d_v, mat_b) != 0
        || g_drv.cuMemAlloc(&entry.d_rg, rg_b) != 0
        || g_drv.cuMemAlloc(&entry.d_wv, rg_b) != 0
        || g_drv.cuMemAlloc(&entry.d_ovf, sizeof(int)) != 0) {
        entry.free_all(g_drv.cuMemFree);
        return -4;
    }
    if (g_drv.cuMemcpyHtoD(entry.d_shells, h_shells, sh_b) != 0
        || g_drv.cuMemcpyHtoD(entry.d_prims, h_prims, pr_b) != 0
        || g_drv.cuMemcpyHtoD(entry.d_comps, h_comps, cp_b) != 0
        || g_drv.cuMemcpyHtoD(entry.d_pts, h_pts, pt_b) != 0
        || g_drv.cuMemcpyHtoD(entry.d_cand_off, h_cand_offsets, co_b) != 0
        || g_drv.cuMemcpyHtoD(entry.d_cand_sh, h_cand_shells, cs_b) != 0) {
        entry.free_all(g_drv.cuMemFree);
        return -5;
    }
    entry.n_pts = n_pts;
    entry.n_ao = n_ao;
    entry.bytes = total_req;
    entry.memory_limit_bytes = memory_limit_bytes;
    int n_batches = n_cand_offsets - 1;
    entry.batch_pt_offsets.assign((size_t)n_batches + 1, 0);
    bool batch_ok = (n_batches > 0);
    int cur_b = 0;
    for (int g = 0; g < n_pts && batch_ok; ++g) {
        int b = h_pts[g].batch_id;
        if (b < cur_b || b >= n_batches) {
            batch_ok = false;
            break;
        }
        while (cur_b < b) {
            entry.batch_pt_offsets[(size_t)(cur_b + 1)] = g;
            cur_b++;
        }
    }
    if (batch_ok) {
        while (cur_b < n_batches) {
            entry.batch_pt_offsets[(size_t)(cur_b + 1)] = n_pts;
            cur_b++;
        }
        entry.batch_c_starts.resize((size_t)n_batches);
        entry.batch_c_ends.resize((size_t)n_batches);
        entry.batch_ao_counts.resize((size_t)n_batches);
        for (int b = 0; b < n_batches && batch_ok; ++b) {
            int pt_cnt = entry.batch_pt_offsets[(size_t)b + 1] - entry.batch_pt_offsets[(size_t)b];
            int cs = h_cand_offsets[b];
            int ce = h_cand_offsets[b + 1];
            if (pt_cnt <= 0 || pt_cnt > 128 || cs < 0 || ce <= cs || ce > n_cand_shells) {
                batch_ok = false;
                break;
            }
            int m_ao = 0;
            for (int ci = cs; ci < ce; ++ci) {
                int si = h_cand_shells[ci];
                if (si < 0 || si >= n_shells) {
                    batch_ok = false;
                    break;
                }
                m_ao += h_shells[si].n_funcs;
            }
            if (!batch_ok || m_ao <= 0 || m_ao > n_ao) {
                batch_ok = false;
                break;
            }
            entry.batch_c_starts[(size_t)b] = cs;
            entry.batch_c_ends[(size_t)b] = ce;
            entry.batch_ao_counts[(size_t)b] = m_ao;
        }
    }
    if (!batch_ok) {
        entry.batch_pt_offsets.clear();
        entry.batch_c_starts.clear();
        entry.batch_c_ends.clear();
        entry.batch_ao_counts.clear();
    }
    entry.use_batch_accum = batch_ok;
    g_drv.vxc_grids.emplace(grid_id, std::move(entry));
    return 0;
#else
    return -5;
#endif
}

static int ensure_vxc_tau_buffers(VxcGridEntry& entry) {
#ifdef _WIN32
    if (entry.d_tau && entry.d_wv_tau) return 0;
    size_t one_b = 0, both_b = 0;
    if (!safe_mul_sz((size_t)entry.n_pts, sizeof(double), &one_b)
        || !safe_mul_sz(2, one_b, &both_b)) {
        return -2;
    }
    int budget_err = -3;
    if (!g_drv.check_budget_and_free(both_b, entry.memory_limit_bytes, &budget_err)) {
        return budget_err;
    }
    if (g_drv.cuMemAlloc(&entry.d_tau, one_b) != 0
        || g_drv.cuMemAlloc(&entry.d_wv_tau, one_b) != 0) {
        if (entry.d_tau) { g_drv.cuMemFree(entry.d_tau); entry.d_tau = 0; }
        if (entry.d_wv_tau) { g_drv.cuMemFree(entry.d_wv_tau); entry.d_wv_tau = 0; }
        return -4;
    }
    entry.tau_bytes = both_b;
    return 0;
#else
    (void)entry;
    return -5;
#endif
}

static int vxc_eval_rho_impl(
    uint64_t grid_id,
    const double* h_p_mat,
    double* h_rho_grad_out,
    double* h_tau_out,
    int n_pts,
    int n_ao
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (!h_p_mat || !h_rho_grad_out || n_pts <= 0 || n_ao <= 0 || grid_id == 0) return -1;
#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    auto it = g_drv.vxc_grids.find(grid_id);
    if (it == g_drv.vxc_grids.end() || it->second.n_pts != n_pts || it->second.n_ao != n_ao) return -2;
    VxcGridEntry& entry = it->second;
    const bool want_tau = (h_tau_out != nullptr);
    if (want_tau) {
        int err = ensure_vxc_tau_buffers(entry);
        if (err != 0) return err;
        if (!g_drv.fn_vxc_rho_tau) return -5;
    }

    size_t mat_b = (size_t)n_ao * (size_t)n_ao * sizeof(double);
    size_t rg_len = (size_t)n_pts * 4;
    size_t rg_b = rg_len * sizeof(double);
    size_t tau_len = (size_t)n_pts;
    size_t tau_b = tau_len * sizeof(double);
    int zero_ovf = 0;
    if (g_drv.cuMemcpyHtoD(entry.d_p, h_p_mat, mat_b) != 0
        || g_drv.cuMemcpyHtoD(entry.d_ovf, &zero_ovf, sizeof(int)) != 0) {
        return -5;
    }

    bool batch_done = false;
    void* fn_crho = want_tau ? g_drv.fn_vxc_contract_rho_tau_batch : g_drv.fn_vxc_contract_rho_batch;
    if (entry.use_batch_accum && g_drv.fn_vxc_eval_rho_batch && fn_crho && g_drv.fn_zero_doubles) {
        size_t free_mem = 0, total_mem = 0;
        if (g_drv.cuMemGetInfo(&free_mem, &total_mem) == 0) {
            size_t cur_alloc = g_drv.total_allocated_bytes();
            size_t lim_avail = (entry.memory_limit_bytes > cur_alloc) ? (entry.memory_limit_bytes - cur_alloc) : 0;
            size_t free_avail = (free_mem > 64ULL * 1024ULL * 1024ULL) ? (free_mem - 64ULL * 1024ULL * 1024ULL) : 0;
            size_t ws_cap = 64ULL * 1024ULL * 1024ULL;
            if (lim_avail < ws_cap) ws_cap = lim_avail;
            if (free_avail < ws_cap) ws_cap = free_avail;

            int n_batches = (int)entry.batch_ao_counts.size();
            struct ChunkRange { int b0, b1, n_tiles, n_ao_sum; size_t mat_elems; };
            std::vector<ChunkRange> chunks;
            bool ws_possible = (ws_cap > 0 && n_batches > 0);
            int b = 0;
            while (b < n_batches && ws_possible) {
                ChunkRange ch{b, b, 0, 0, 0};
                size_t ch_bytes = 0;
                while (b < n_batches) {
                    int pt_cnt = entry.batch_pt_offsets[(size_t)b + 1] - entry.batch_pt_offsets[(size_t)b];
                    int m_ao = entry.batch_ao_counts[(size_t)b];
                    int nt_b = (m_ao + 15) / 16;
                    size_t batch_mat = (size_t)m_ao * (size_t)pt_cnt;
                    size_t add_b = sizeof(VxcBatchAccumMeta)
                                 + (size_t)nt_b * sizeof(VxcTileItem)
                                 + (size_t)m_ao * sizeof(int)
                                 + 4 * batch_mat * sizeof(double);
                    if (ch.b1 > ch.b0 && ch_bytes + add_b > ws_cap) break;
                    if (ch.b1 == ch.b0 && add_b > ws_cap) { ws_possible = false; break; }
                    ch.b1++;
                    ch.n_tiles += nt_b;
                    ch.n_ao_sum += m_ao;
                    ch.mat_elems += batch_mat;
                    ch_bytes += add_b;
                    b++;
                }
                if (ws_possible) chunks.push_back(ch);
            }

            if (ws_possible && !chunks.empty()) {
                int max_cb = 0, max_tiles = 0, max_aos = 0;
                size_t max_mat = 0;
                for (const auto& ch : chunks) {
                    if (ch.b1 - ch.b0 > max_cb) max_cb = ch.b1 - ch.b0;
                    if (ch.n_tiles > max_tiles) max_tiles = ch.n_tiles;
                    if (ch.n_ao_sum > max_aos) max_aos = ch.n_ao_sum;
                    if (ch.mat_elems > max_mat) max_mat = ch.mat_elems;
                }
                size_t metas_b = (size_t)max_cb * sizeof(VxcBatchAccumMeta);
                size_t tiles_b = (size_t)max_tiles * sizeof(VxcTileItem);
                size_t aomu_b = (size_t)max_aos * sizeof(int);
                size_t buf_b = max_mat * sizeof(double);
                size_t peak_b = metas_b + tiles_b + aomu_b + 4 * buf_b;

                int budget_err = -3;
                if (g_drv.check_budget_and_free(peak_b, entry.memory_limit_bytes, &budget_err)) {
                    struct VxcRhoWsGuard {
                        uint64_t d_metas = 0, d_tiles = 0, d_aomu = 0;
                        uint64_t d_phi = 0, d_gx = 0, d_gy = 0, d_gz = 0;
                        ~VxcRhoWsGuard() {
                            if (g_drv.cuMemFree) {
                                if (d_metas) g_drv.cuMemFree(d_metas);
                                if (d_tiles) g_drv.cuMemFree(d_tiles);
                                if (d_aomu) g_drv.cuMemFree(d_aomu);
                                if (d_phi) g_drv.cuMemFree(d_phi);
                                if (d_gx) g_drv.cuMemFree(d_gx);
                                if (d_gy) g_drv.cuMemFree(d_gy);
                                if (d_gz) g_drv.cuMemFree(d_gz);
                            }
                            g_drv.transient_vxc_bytes = 0;
                        }
                    } ws;
                    if (g_drv.cuMemAlloc(&ws.d_metas, metas_b) == 0
                        && g_drv.cuMemAlloc(&ws.d_tiles, tiles_b) == 0
                        && g_drv.cuMemAlloc(&ws.d_aomu, aomu_b) == 0
                        && g_drv.cuMemAlloc(&ws.d_phi, buf_b) == 0
                        && g_drv.cuMemAlloc(&ws.d_gx, buf_b) == 0
                        && g_drv.cuMemAlloc(&ws.d_gy, buf_b) == 0
                        && g_drv.cuMemAlloc(&ws.d_gz, buf_b) == 0) {
                        g_drv.transient_vxc_bytes = peak_b;

                        const unsigned int z_block = 256;
                        unsigned int z_grid = (unsigned int)((rg_len + z_block - 1) / z_block);
                        void* z_params[2] = { &entry.d_rg, &rg_len };
                        if (g_drv.cuLaunchKernel(g_drv.fn_zero_doubles, z_grid, 1, 1, z_block, 1, 1, 0, nullptr, z_params, nullptr) != 0) {
                            return -5;
                        }
                        if (want_tau) {
                            unsigned int t_grid = (unsigned int)((tau_len + z_block - 1) / z_block);
                            void* z_tparams[2] = { &entry.d_tau, &tau_len };
                            if (g_drv.cuLaunchKernel(g_drv.fn_zero_doubles, t_grid, 1, 1, z_block, 1, 1, 0, nullptr, z_tparams, nullptr) != 0) {
                                return -5;
                            }
                        }

                        std::vector<VxcBatchAccumMeta> h_metas;
                        std::vector<VxcTileItem> h_tiles;
                        h_metas.reserve((size_t)max_cb);
                        h_tiles.reserve((size_t)max_tiles);

                        bool ok_run = true;
                        for (const auto& ch : chunks) {
                            h_metas.clear();
                            h_tiles.clear();
                            int ao_off = 0;
                            uint64_t mat_off = 0;
                            int n_cb = ch.b1 - ch.b0;
                            for (int cb = 0; cb < n_cb; ++cb) {
                                int bi = ch.b0 + cb;
                                int pt0 = entry.batch_pt_offsets[(size_t)bi];
                                int pt_cnt = entry.batch_pt_offsets[(size_t)bi + 1] - pt0;
                                int m_ao = entry.batch_ao_counts[(size_t)bi];
                                h_metas.push_back(VxcBatchAccumMeta{
                                    pt0, pt_cnt,
                                    entry.batch_c_starts[(size_t)bi],
                                    entry.batch_c_ends[(size_t)bi],
                                    m_ao, ao_off, mat_off
                                });
                                for (int i0 = 0; i0 < m_ao; i0 += 16) h_tiles.push_back(VxcTileItem{cb, i0, 0});
                                ao_off += m_ao;
                                mat_off += (uint64_t)m_ao * (uint64_t)pt_cnt;
                            }
                            int n_tiles = (int)h_tiles.size();
                            if (g_drv.cuMemcpyHtoD(ws.d_metas, h_metas.data(), (size_t)n_cb * sizeof(VxcBatchAccumMeta)) != 0
                                || g_drv.cuMemcpyHtoD(ws.d_tiles, h_tiles.data(), (size_t)n_tiles * sizeof(VxcTileItem)) != 0) {
                                ok_run = false; break;
                            }
                            void* p_eval[11] = {
                                &entry.d_shells, &entry.d_prims, &entry.d_comps,
                                &entry.d_pts, &entry.d_cand_sh, &ws.d_metas, &ws.d_aomu,
                                &ws.d_phi, &ws.d_gx, &ws.d_gy, &ws.d_gz
                            };
                            if (g_drv.cuLaunchKernel(g_drv.fn_vxc_eval_rho_batch, (unsigned int)n_cb, 1, 1, 128, 1, 1, 0, nullptr, p_eval, nullptr) != 0) {
                                ok_run = false; break;
                            }
                            if (want_tau) {
                                void* p_contract[12] = {
                                    &ws.d_metas, &ws.d_tiles, &ws.d_aomu,
                                    &entry.d_p, &ws.d_phi, &ws.d_gx, &ws.d_gy, &ws.d_gz,
                                    &entry.d_rg, &entry.d_tau, &n_tiles, &n_ao
                                };
                                if (g_drv.cuLaunchKernel(fn_crho, (unsigned int)n_tiles, 1, 1, 16, 16, 1, 0, nullptr, p_contract, nullptr) != 0) {
                                    ok_run = false; break;
                                }
                            } else {
                                void* p_contract[11] = {
                                    &ws.d_metas, &ws.d_tiles, &ws.d_aomu,
                                    &entry.d_p, &ws.d_phi, &ws.d_gx, &ws.d_gy, &ws.d_gz,
                                    &entry.d_rg, &n_tiles, &n_ao
                                };
                                if (g_drv.cuLaunchKernel(fn_crho, (unsigned int)n_tiles, 1, 1, 16, 16, 1, 0, nullptr, p_contract, nullptr) != 0) {
                                    ok_run = false; break;
                                }
                            }
                        }
                        if (ok_run && g_drv.cuCtxSynchronize() != 0) ok_run = false;
                        if (!ok_run) return -5;
                        batch_done = true;
                    }
                }
            }
        }
    }

    if (!batch_done) {
        const unsigned int block = 128;
        unsigned int grid = ((unsigned int)n_pts + block - 1) / block;
        if (want_tau) {
            void* params[12] = {
                &entry.d_shells, &entry.d_prims, &entry.d_comps,
                &entry.d_pts, &entry.d_cand_off, &entry.d_cand_sh,
                &entry.d_p, &entry.d_rg, &entry.d_tau, &entry.d_ovf,
                &n_pts, &n_ao
            };
            if (g_drv.cuLaunchKernel(g_drv.fn_vxc_rho_tau, grid, 1, 1, block, 1, 1, 0, nullptr, params, nullptr) != 0
                || g_drv.cuCtxSynchronize() != 0) {
                return -5;
            }
        } else {
            void* params[11] = {
                &entry.d_shells, &entry.d_prims, &entry.d_comps,
                &entry.d_pts, &entry.d_cand_off, &entry.d_cand_sh,
                &entry.d_p, &entry.d_rg, &entry.d_ovf,
                &n_pts, &n_ao
            };
            if (g_drv.cuLaunchKernel(g_drv.fn_vxc_rho, grid, 1, 1, block, 1, 1, 0, nullptr, params, nullptr) != 0
                || g_drv.cuCtxSynchronize() != 0) {
                return -5;
            }
        }
        int ovf = 0;
        if (g_drv.cuMemcpyDtoH(&ovf, entry.d_ovf, sizeof(int)) != 0 || ovf != 0) return -6;
    }
    if (g_drv.cuMemcpyDtoH(h_rho_grad_out, entry.d_rg, rg_b) != 0) return -5;
    if (want_tau && g_drv.cuMemcpyDtoH(h_tau_out, entry.d_tau, tau_b) != 0) return -5;
    return 0;
#else
    (void)h_tau_out;
    return -5;
#endif
}

int calchem_cuda_vxc_eval_rho(
    uint64_t grid_id,
    const double* h_p_mat,
    double* h_rho_grad_out,
    int n_pts,
    int n_ao
) {
    return vxc_eval_rho_impl(grid_id, h_p_mat, h_rho_grad_out, nullptr, n_pts, n_ao);
}

int calchem_cuda_vxc_eval_rho_tau(
    uint64_t grid_id,
    const double* h_p_mat,
    double* h_rho_grad_out,
    double* h_tau_out,
    int n_pts,
    int n_ao
) {
    if (!h_tau_out) return -1;
    return vxc_eval_rho_impl(grid_id, h_p_mat, h_rho_grad_out, h_tau_out, n_pts, n_ao);
}

static int vxc_accum_impl(
    uint64_t grid_id,
    const double* h_wv_in,
    const double* h_wv_tau_in,
    double* h_vxc_out,
    int n_pts,
    int n_ao
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (!h_wv_in || !h_vxc_out || n_pts <= 0 || n_ao <= 0 || grid_id == 0) return -1;
#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    auto it = g_drv.vxc_grids.find(grid_id);
    if (it == g_drv.vxc_grids.end() || it->second.n_pts != n_pts || it->second.n_ao != n_ao) return -2;
    VxcGridEntry& entry = it->second;
    const bool has_tau = (h_wv_tau_in != nullptr);
    if (has_tau) {
        int err = ensure_vxc_tau_buffers(entry);
        if (err != 0) return err;
        if (!g_drv.fn_vxc_accum_tau) return -5;
    }

    size_t mat_len = (size_t)n_ao * (size_t)n_ao;
    size_t mat_b = mat_len * sizeof(double);
    size_t wv_b = (size_t)n_pts * 4 * sizeof(double);
    size_t tau_b = (size_t)n_pts * sizeof(double);
    int zero_ovf = 0;
    if (g_drv.cuMemcpyHtoD(entry.d_wv, h_wv_in, wv_b) != 0
        || (has_tau && g_drv.cuMemcpyHtoD(entry.d_wv_tau, h_wv_tau_in, tau_b) != 0)
        || g_drv.cuMemcpyHtoD(entry.d_ovf, &zero_ovf, sizeof(int)) != 0) {
        return -5;
    }
    const unsigned int z_block = 256;
    unsigned int z_grid = (unsigned int)((mat_len + z_block - 1) / z_block);
    void* z_params[2] = { &entry.d_v, &mat_len };
    if (g_drv.cuLaunchKernel(g_drv.fn_zero_doubles, z_grid, 1, 1, z_block, 1, 1, 0, nullptr, z_params, nullptr) != 0) {
        return -5;
    }

    bool batch_done = false;
    const bool can_batch = has_tau
        ? (entry.use_batch_accum && g_drv.fn_vxc_eval_rho_batch && g_drv.fn_vxc_build_z && g_drv.fn_vxc_accum_batch && g_drv.fn_vxc_accum_tau_batch)
        : (entry.use_batch_accum && g_drv.fn_vxc_eval_batch && g_drv.fn_vxc_accum_batch);
    if (can_batch) {
        size_t free_mem = 0, total_mem = 0;
        if (g_drv.cuMemGetInfo(&free_mem, &total_mem) == 0) {
            size_t cur_alloc = g_drv.total_allocated_bytes();
            size_t lim_avail = (entry.memory_limit_bytes > cur_alloc) ? (entry.memory_limit_bytes - cur_alloc) : 0;
            size_t free_avail = (free_mem > 64ULL * 1024ULL * 1024ULL) ? (free_mem - 64ULL * 1024ULL * 1024ULL) : 0;
            size_t ws_cap = 64ULL * 1024ULL * 1024ULL;
            if (lim_avail < ws_cap) ws_cap = lim_avail;
            if (free_avail < ws_cap) ws_cap = free_avail;

            int n_batches = (int)entry.batch_ao_counts.size();
            struct ChunkRange { int b0, b1, n_tiles, n_ao_sum; size_t mat_elems; };
            std::vector<ChunkRange> chunks;
            bool ws_possible = (ws_cap > 0 && n_batches > 0);
            int b = 0;
            size_t mat_mult = has_tau ? 5 : 2;
            while (b < n_batches && ws_possible) {
                ChunkRange ch{b, b, 0, 0, 0};
                size_t ch_bytes = 0;
                while (b < n_batches) {
                    int pt_cnt = entry.batch_pt_offsets[(size_t)b + 1] - entry.batch_pt_offsets[(size_t)b];
                    int m_ao = entry.batch_ao_counts[(size_t)b];
                    int nt1 = (m_ao + 15) / 16;
                    int nt_b = nt1 * (nt1 + 1) / 2;
                    size_t mat_el = (size_t)m_ao * (size_t)pt_cnt;
                    size_t add_b = sizeof(VxcBatchAccumMeta)
                                 + (size_t)nt_b * sizeof(VxcTileItem)
                                 + (size_t)m_ao * sizeof(int)
                                 + mat_mult * mat_el * sizeof(double);
                    if (ch.b1 > ch.b0 && ch_bytes + add_b > ws_cap) break;
                    if (ch.b1 == ch.b0 && add_b > ws_cap) { ws_possible = false; break; }
                    ch.b1++; ch.n_tiles += nt_b; ch.n_ao_sum += m_ao; ch.mat_elems += mat_el; ch_bytes += add_b; b++;
                }
                if (ws_possible) chunks.push_back(ch);
            }

            if (ws_possible && !chunks.empty()) {
                int max_cb = 0, max_tiles = 0, max_aos = 0;
                size_t max_mat = 0;
                for (const auto& ch : chunks) {
                    if (ch.b1 - ch.b0 > max_cb) max_cb = ch.b1 - ch.b0;
                    if (ch.n_tiles > max_tiles) max_tiles = ch.n_tiles;
                    if (ch.n_ao_sum > max_aos) max_aos = ch.n_ao_sum;
                    if (ch.mat_elems > max_mat) max_mat = ch.mat_elems;
                }
                size_t metas_b = (size_t)max_cb * sizeof(VxcBatchAccumMeta);
                size_t tiles_b = (size_t)max_tiles * sizeof(VxcTileItem);
                size_t aomu_b = (size_t)max_aos * sizeof(int);
                size_t buf_b = max_mat * sizeof(double);
                size_t peak_b = metas_b + tiles_b + aomu_b + mat_mult * buf_b;

                int budget_err = -3;
                if (g_drv.check_budget_and_free(peak_b, entry.memory_limit_bytes, &budget_err)) {
                    struct VxcWsGuard {
                        uint64_t d_metas = 0, d_tiles = 0, d_aomu = 0, d_phi = 0, d_z = 0;
                        uint64_t d_gx = 0, d_gy = 0, d_gz = 0;
                        ~VxcWsGuard() {
                            if (g_drv.cuMemFree) {
                                if (d_metas) g_drv.cuMemFree(d_metas);
                                if (d_tiles) g_drv.cuMemFree(d_tiles);
                                if (d_aomu) g_drv.cuMemFree(d_aomu);
                                if (d_phi) g_drv.cuMemFree(d_phi);
                                if (d_z) g_drv.cuMemFree(d_z);
                                if (d_gx) g_drv.cuMemFree(d_gx);
                                if (d_gy) g_drv.cuMemFree(d_gy);
                                if (d_gz) g_drv.cuMemFree(d_gz);
                            }
                            g_drv.transient_vxc_bytes = 0;
                        }
                    } ws;
                    bool alloc_ok = (g_drv.cuMemAlloc(&ws.d_metas, metas_b) == 0
                        && g_drv.cuMemAlloc(&ws.d_tiles, tiles_b) == 0
                        && g_drv.cuMemAlloc(&ws.d_aomu, aomu_b) == 0
                        && g_drv.cuMemAlloc(&ws.d_phi, buf_b) == 0
                        && g_drv.cuMemAlloc(&ws.d_z, buf_b) == 0);
                    if (alloc_ok && has_tau) {
                        alloc_ok = (g_drv.cuMemAlloc(&ws.d_gx, buf_b) == 0
                            && g_drv.cuMemAlloc(&ws.d_gy, buf_b) == 0
                            && g_drv.cuMemAlloc(&ws.d_gz, buf_b) == 0);
                    }
                    if (alloc_ok) {
                        g_drv.transient_vxc_bytes = peak_b;
                        std::vector<VxcBatchAccumMeta> h_metas;
                        std::vector<VxcTileItem> h_tiles;
                        h_metas.reserve((size_t)max_cb);
                        h_tiles.reserve((size_t)max_tiles);

                        bool ok_run = true;
                        int is_gga_one = 1;
                        for (const auto& ch : chunks) {
                            h_metas.clear(); h_tiles.clear();
                            int ao_off = 0; uint64_t mat_off = 0; int n_cb = ch.b1 - ch.b0;
                            for (int cb = 0; cb < n_cb; ++cb) {
                                int bi = ch.b0 + cb;
                                int pt0 = entry.batch_pt_offsets[(size_t)bi];
                                int pt_cnt = entry.batch_pt_offsets[(size_t)bi + 1] - pt0;
                                int m_ao = entry.batch_ao_counts[(size_t)bi];
                                h_metas.push_back(VxcBatchAccumMeta{
                                    pt0, pt_cnt, entry.batch_c_starts[(size_t)bi], entry.batch_c_ends[(size_t)bi],
                                    m_ao, ao_off, mat_off
                                });
                                for (int i0 = 0; i0 < m_ao; i0 += 16)
                                    for (int j0 = 0; j0 <= i0; j0 += 16) h_tiles.push_back(VxcTileItem{cb, i0, j0});
                                ao_off += m_ao;
                                mat_off += (uint64_t)m_ao * (uint64_t)pt_cnt;
                            }
                            int n_tiles = (int)h_tiles.size();
                            if (g_drv.cuMemcpyHtoD(ws.d_metas, h_metas.data(), (size_t)n_cb * sizeof(VxcBatchAccumMeta)) != 0
                                || g_drv.cuMemcpyHtoD(ws.d_tiles, h_tiles.data(), (size_t)n_tiles * sizeof(VxcTileItem)) != 0) {
                                ok_run = false; break;
                            }
                            if (has_tau) {
                                void* p_eval[11] = {
                                    &entry.d_shells, &entry.d_prims, &entry.d_comps,
                                    &entry.d_pts, &entry.d_cand_sh, &ws.d_metas, &ws.d_aomu,
                                    &ws.d_phi, &ws.d_gx, &ws.d_gy, &ws.d_gz
                                };
                                void* p_bz[8] = {
                                    &ws.d_metas, &entry.d_wv, &ws.d_phi, &ws.d_gx, &ws.d_gy, &ws.d_gz, &ws.d_z, &is_gga_one
                                };
                                void* p_syr2k[8] = { &ws.d_metas, &ws.d_tiles, &ws.d_aomu, &ws.d_phi, &ws.d_z, &entry.d_v, &n_tiles, &n_ao };
                                void* p_tau[10] = {
                                    &ws.d_metas, &ws.d_tiles, &ws.d_aomu,
                                    &ws.d_gx, &ws.d_gy, &ws.d_gz, &entry.d_wv_tau, &entry.d_v, &n_tiles, &n_ao
                                };
                                if (g_drv.cuLaunchKernel(g_drv.fn_vxc_eval_rho_batch, (unsigned int)n_cb, 1, 1, 128, 1, 1, 0, nullptr, p_eval, nullptr) != 0
                                    || g_drv.cuLaunchKernel(g_drv.fn_vxc_build_z, (unsigned int)n_cb, 1, 1, 128, 1, 1, 0, nullptr, p_bz, nullptr) != 0
                                    || g_drv.cuLaunchKernel(g_drv.fn_vxc_accum_batch, (unsigned int)n_tiles, 1, 1, 16, 16, 1, 0, nullptr, p_syr2k, nullptr) != 0
                                    || g_drv.cuLaunchKernel(g_drv.fn_vxc_accum_tau_batch, (unsigned int)n_tiles, 1, 1, 16, 16, 1, 0, nullptr, p_tau, nullptr) != 0) {
                                    ok_run = false; break;
                                }
                            } else {
                                void* p_eval[10] = {
                                    &entry.d_shells, &entry.d_prims, &entry.d_comps,
                                    &entry.d_pts, &entry.d_cand_sh, &entry.d_wv,
                                    &ws.d_metas, &ws.d_aomu, &ws.d_phi, &ws.d_z
                                };
                                void* p_syr2k[8] = { &ws.d_metas, &ws.d_tiles, &ws.d_aomu, &ws.d_phi, &ws.d_z, &entry.d_v, &n_tiles, &n_ao };
                                if (g_drv.cuLaunchKernel(g_drv.fn_vxc_eval_batch, (unsigned int)n_cb, 1, 1, 128, 1, 1, 0, nullptr, p_eval, nullptr) != 0
                                    || g_drv.cuLaunchKernel(g_drv.fn_vxc_accum_batch, (unsigned int)n_tiles, 1, 1, 16, 16, 1, 0, nullptr, p_syr2k, nullptr) != 0) {
                                    ok_run = false; break;
                                }
                            }
                        }
                        if (ok_run && g_drv.cuCtxSynchronize() != 0) ok_run = false;
                        if (!ok_run) return -5;
                        batch_done = true;
                    }
                }
            }
        }
    }

    if (!batch_done) {
        const unsigned int block = 128;
        unsigned int grid = ((unsigned int)n_pts + block - 1) / block;
        if (has_tau) {
            void* params[12] = {
                &entry.d_shells, &entry.d_prims, &entry.d_comps,
                &entry.d_pts, &entry.d_cand_off, &entry.d_cand_sh,
                &entry.d_wv, &entry.d_wv_tau, &entry.d_v, &entry.d_ovf,
                &n_pts, &n_ao
            };
            if (g_drv.cuLaunchKernel(g_drv.fn_vxc_accum_tau, grid, 1, 1, block, 1, 1, 0, nullptr, params, nullptr) != 0
                || g_drv.cuCtxSynchronize() != 0) return -5;
        } else {
            void* params[11] = {
                &entry.d_shells, &entry.d_prims, &entry.d_comps,
                &entry.d_pts, &entry.d_cand_off, &entry.d_cand_sh,
                &entry.d_wv, &entry.d_v, &entry.d_ovf,
                &n_pts, &n_ao
            };
            if (g_drv.cuLaunchKernel(g_drv.fn_vxc_accum, grid, 1, 1, block, 1, 1, 0, nullptr, params, nullptr) != 0
                || g_drv.cuCtxSynchronize() != 0) return -5;
        }
        int ovf = 0;
        if (g_drv.cuMemcpyDtoH(&ovf, entry.d_ovf, sizeof(int)) != 0 || ovf != 0) return -6;
    }
    return (g_drv.cuMemcpyDtoH(h_vxc_out, entry.d_v, mat_b) == 0) ? 0 : -5;
#else
    (void)h_wv_tau_in;
    return -5;
#endif
}

int calchem_cuda_vxc_accum(
    uint64_t grid_id,
    const double* h_wv_in,
    double* h_vxc_out,
    int n_pts,
    int n_ao
) {
    return vxc_accum_impl(grid_id, h_wv_in, nullptr, h_vxc_out, n_pts, n_ao);
}

int calchem_cuda_vxc_accum_tau(
    uint64_t grid_id,
    const double* h_wv_in,
    const double* h_wv_tau_in,
    double* h_vxc_out,
    int n_pts,
    int n_ao
) {
    if (!h_wv_tau_in) return -1;
    return vxc_accum_impl(grid_id, h_wv_in, h_wv_tau_in, h_vxc_out, n_pts, n_ao);
}

static int vxc_upload_fxc_impl(
    uint64_t grid_id,
    const double* h_fxc_singlet,
    const double* h_fxc_triplet,
    int n_pts,
    int stride
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (grid_id == 0 || !h_fxc_singlet || !h_fxc_triplet || n_pts <= 0 || (stride != 7 && stride != 10)) return -1;
#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    auto it = g_drv.vxc_grids.find(grid_id);
    if (it == g_drv.vxc_grids.end() || it->second.n_pts != n_pts) return -2;
    VxcGridEntry& entry = it->second;

    size_t inv_elems = 0, inv_b = 0, tot_b = 0;
    if (!safe_mul_sz((size_t)n_pts, (size_t)stride, &inv_elems)
        || !safe_mul_sz(inv_elems, sizeof(double), &inv_b)
        || !safe_mul_sz(2, inv_b, &tot_b)) {
        return -2;
    }
    int budget_err = -3;
    if (!g_drv.check_budget_for_replace(tot_b, entry.fxc_bytes, entry.memory_limit_bytes, &budget_err)) {
        return budget_err;
    }
    if (entry.d_fxc_s) { g_drv.cuMemFree(entry.d_fxc_s); entry.d_fxc_s = 0; }
    if (entry.d_fxc_t) { g_drv.cuMemFree(entry.d_fxc_t); entry.d_fxc_t = 0; }
    entry.fxc_bytes = 0;
    entry.fxc_stride = stride;

    if (g_drv.cuMemAlloc(&entry.d_fxc_s, inv_b) != 0
        || g_drv.cuMemAlloc(&entry.d_fxc_t, inv_b) != 0) {
        if (entry.d_fxc_s) { g_drv.cuMemFree(entry.d_fxc_s); entry.d_fxc_s = 0; }
        if (entry.d_fxc_t) { g_drv.cuMemFree(entry.d_fxc_t); entry.d_fxc_t = 0; }
        return -3;
    }
    if (g_drv.cuMemcpyHtoD(entry.d_fxc_s, h_fxc_singlet, inv_b) != 0
        || g_drv.cuMemcpyHtoD(entry.d_fxc_t, h_fxc_triplet, inv_b) != 0) {
        g_drv.cuMemFree(entry.d_fxc_s); entry.d_fxc_s = 0;
        g_drv.cuMemFree(entry.d_fxc_t); entry.d_fxc_t = 0;
        return -5;
    }
    entry.fxc_bytes = tot_b;
    return 0;
#else
    return -5;
#endif
}

int calchem_cuda_vxc_upload_fxc(
    uint64_t grid_id,
    const double* h_fxc_singlet,
    const double* h_fxc_triplet,
    int n_pts
) {
    return vxc_upload_fxc_impl(grid_id, h_fxc_singlet, h_fxc_triplet, n_pts, 7);
}

int calchem_cuda_vxc_upload_fxc_mgga(
    uint64_t grid_id,
    const double* h_fxc_singlet,
    const double* h_fxc_triplet,
    int n_pts
) {
    return vxc_upload_fxc_impl(grid_id, h_fxc_singlet, h_fxc_triplet, n_pts, 10);
}

int calchem_cuda_fxc_contract_batch(
    uint64_t grid_id,
    int n_vecs,
    const double* h_d_sym_packed,
    int triplet,
    int is_gga,
    double* h_v_out_packed,
    int n_pts,
    int n_ao
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (grid_id == 0 || n_vecs <= 0 || !h_d_sym_packed || !h_v_out_packed || n_pts <= 0 || n_ao <= 0) return -1;
#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    auto it = g_drv.vxc_grids.find(grid_id);
    if (it == g_drv.vxc_grids.end() || it->second.n_pts != n_pts || it->second.n_ao != n_ao) return -2;
    VxcGridEntry& entry = it->second;
    if (!entry.use_batch_accum || !entry.d_fxc_s || !entry.d_fxc_t) return -3;
    const bool is_mgga = (entry.fxc_stride == 10);
    if (is_mgga) {
        int err = ensure_vxc_tau_buffers(entry);
        if (err != 0) return err;
    }

    char fxc_fp64_buf[8] = {};
    const bool use_fp64 = (GetEnvironmentVariableA("CALCHEM_FXC_FP64", fxc_fp64_buf, sizeof(fxc_fp64_buf)) > 0);
    const size_t elem_sz = use_fp64 ? sizeof(double) : sizeof(float);
    if (use_fp64) {
        if (!g_drv.fn_vxc_eval_rho_batch
            || (is_mgga ? !g_drv.fn_vxc_contract_rho_tau_batch : !g_drv.fn_vxc_contract_rho_batch)
            || (is_mgga ? !g_drv.fn_fxc_build_z_mgga : !g_drv.fn_fxc_build_z)
            || !g_drv.fn_vxc_accum_batch
            || (is_mgga && !g_drv.fn_vxc_accum_tau_batch)
            || !g_drv.fn_zero_doubles) {
            return -5;
        }
    } else {
        if (!g_drv.fn_vxc_eval_rho_batch_f32
            || (is_mgga ? !g_drv.fn_vxc_contract_rho_tau_batch_f32 : !g_drv.fn_vxc_contract_rho_batch_f32)
            || (is_mgga ? !g_drv.fn_fxc_build_z_mgga_f32 : !g_drv.fn_fxc_build_z_f32)
            || !g_drv.fn_vxc_accum_batch_f32
            || (is_mgga && !g_drv.fn_vxc_accum_tau_batch_f32)
            || !g_drv.fn_zero_doubles) {
            return -5;
        }
    }

    size_t nn = 0, mat_b_in = 0, mat_b_out = 0, all_mat_b_in = 0, all_mat_b_out = 0, rg_len = 0;
    if (!safe_mul_sz((size_t)n_ao, (size_t)n_ao, &nn)
        || !safe_mul_sz(nn, elem_sz, &mat_b_in)
        || !safe_mul_sz(nn, sizeof(double), &mat_b_out)
        || !safe_mul_sz((size_t)n_vecs, mat_b_in, &all_mat_b_in)
        || !safe_mul_sz((size_t)n_vecs, mat_b_out, &all_mat_b_out)
        || !safe_mul_sz((size_t)n_pts, 4, &rg_len)) {
        return -2;
    }

    size_t free_mem = 0, total_mem = 0;
    if (g_drv.cuMemGetInfo(&free_mem, &total_mem) != 0) return -3;
    size_t cur_alloc = g_drv.total_allocated_bytes();
    size_t lim_avail = (entry.memory_limit_bytes > cur_alloc) ? (entry.memory_limit_bytes - cur_alloc) : 0;
    size_t free_avail = (free_mem > 64ULL * 1024ULL * 1024ULL) ? (free_mem - 64ULL * 1024ULL * 1024ULL) : 0;
    size_t avail = (lim_avail < free_avail) ? lim_avail : free_avail;
    if (avail <= all_mat_b_in + all_mat_b_out) return -3;
    size_t ws_cap = avail - (all_mat_b_in + all_mat_b_out);
    if (ws_cap > 128ULL * 1024ULL * 1024ULL) ws_cap = 128ULL * 1024ULL * 1024ULL;

    int n_batches = (int)entry.batch_ao_counts.size();
    struct FxcChunk { int b0, b1, n_tiles_rho, n_tiles_acc, n_ao_sum, pt0, pt1; size_t mat_elems; };
    std::vector<FxcChunk> chunks;
    int b = 0;
    while (b < n_batches) {
        FxcChunk ch{b, b, 0, 0, 0, entry.batch_pt_offsets[(size_t)b], entry.batch_pt_offsets[(size_t)b], 0};
        size_t ch_b = 0;
        while (b < n_batches) {
            int pt_cnt = entry.batch_pt_offsets[(size_t)b + 1] - entry.batch_pt_offsets[(size_t)b];
            int m_ao = entry.batch_ao_counts[(size_t)b];
            int nt_r = (m_ao + 15) / 16;
            int nt_a = nt_r * (nt_r + 1) / 2;
            size_t m_el = (size_t)m_ao * (size_t)pt_cnt;
            size_t add_b = sizeof(VxcBatchAccumMeta)
                         + (size_t)(nt_r + nt_a) * sizeof(VxcTileItem)
                         + (size_t)m_ao * sizeof(int)
                         + 5 * m_el * elem_sz;
            if (ch.b1 > ch.b0 && ch_b + add_b > ws_cap) break;
            if (ch.b1 == ch.b0 && add_b > ws_cap) return -3;
            ch.b1++;
            ch.n_tiles_rho += nt_r;
            ch.n_tiles_acc += nt_a;
            ch.n_ao_sum += m_ao;
            ch.pt1 = entry.batch_pt_offsets[(size_t)b + 1];
            ch.mat_elems += m_el;
            ch_b += add_b;
            b++;
        }
        chunks.push_back(ch);
    }
    if (chunks.empty()) return -3;

    int max_cb = 0, max_tr = 0, max_ta = 0, max_aos = 0;
    size_t max_mat = 0;
    for (const auto& ch : chunks) {
        if (ch.b1 - ch.b0 > max_cb) max_cb = ch.b1 - ch.b0;
        if (ch.n_tiles_rho > max_tr) max_tr = ch.n_tiles_rho;
        if (ch.n_tiles_acc > max_ta) max_ta = ch.n_tiles_acc;
        if (ch.n_ao_sum > max_aos) max_aos = ch.n_ao_sum;
        if (ch.mat_elems > max_mat) max_mat = ch.mat_elems;
    }
    size_t metas_b = (size_t)max_cb * sizeof(VxcBatchAccumMeta);
    size_t tr_b = (size_t)max_tr * sizeof(VxcTileItem);
    size_t ta_b = (size_t)max_ta * sizeof(VxcTileItem);
    size_t aomu_b = (size_t)max_aos * sizeof(int);
    size_t buf_b = max_mat * elem_sz;
    size_t peak_b = all_mat_b_in + all_mat_b_out + metas_b + tr_b + ta_b + aomu_b + 5 * buf_b;
    int budget_err = -3;
    if (!g_drv.check_budget_and_free(peak_b, entry.memory_limit_bytes, &budget_err)) {
        return budget_err;
    }

    struct FxcWsGuard {
        uint64_t d_p_all = 0, d_v_all = 0;
        uint64_t d_metas = 0, d_tr = 0, d_ta = 0, d_aomu = 0;
        uint64_t d_phi = 0, d_gx = 0, d_gy = 0, d_gz = 0, d_z = 0;
        ~FxcWsGuard() {
            if (g_drv.cuMemFree) {
                if (d_p_all) g_drv.cuMemFree(d_p_all);
                if (d_v_all) g_drv.cuMemFree(d_v_all);
                if (d_metas) g_drv.cuMemFree(d_metas);
                if (d_tr) g_drv.cuMemFree(d_tr);
                if (d_ta) g_drv.cuMemFree(d_ta);
                if (d_aomu) g_drv.cuMemFree(d_aomu);
                if (d_phi) g_drv.cuMemFree(d_phi);
                if (d_gx) g_drv.cuMemFree(d_gx);
                if (d_gy) g_drv.cuMemFree(d_gy);
                if (d_gz) g_drv.cuMemFree(d_gz);
                if (d_z) g_drv.cuMemFree(d_z);
            }
            g_drv.transient_vxc_bytes = 0;
        }
    } ws;

    if (g_drv.cuMemAlloc(&ws.d_p_all, all_mat_b_in) != 0
        || g_drv.cuMemAlloc(&ws.d_v_all, all_mat_b_out) != 0
        || g_drv.cuMemAlloc(&ws.d_metas, metas_b) != 0
        || g_drv.cuMemAlloc(&ws.d_tr, tr_b) != 0
        || g_drv.cuMemAlloc(&ws.d_ta, ta_b) != 0
        || g_drv.cuMemAlloc(&ws.d_aomu, aomu_b) != 0
        || g_drv.cuMemAlloc(&ws.d_phi, buf_b) != 0
        || g_drv.cuMemAlloc(&ws.d_gx, buf_b) != 0
        || g_drv.cuMemAlloc(&ws.d_gy, buf_b) != 0
        || g_drv.cuMemAlloc(&ws.d_gz, buf_b) != 0
        || g_drv.cuMemAlloc(&ws.d_z, buf_b) != 0) {
        return -4;
    }
    g_drv.transient_vxc_bytes = peak_b;

    size_t v_all_elems = (size_t)n_vecs * nn;
    if (use_fp64) {
        if (g_drv.cuMemcpyHtoD(ws.d_p_all, h_d_sym_packed, all_mat_b_in) != 0) return -5;
    } else {
        std::vector<float> h_p_f32(v_all_elems);
        for (size_t i = 0; i < v_all_elems; ++i) h_p_f32[i] = (float)h_d_sym_packed[i];
        if (g_drv.cuMemcpyHtoD(ws.d_p_all, h_p_f32.data(), all_mat_b_in) != 0) return -5;
    }
    const unsigned int z_blk = 256;
    unsigned int z_grd = (unsigned int)((v_all_elems + z_blk - 1) / z_blk);
    void* z_vp[2] = { &ws.d_v_all, &v_all_elems };
    if (g_drv.cuLaunchKernel(g_drv.fn_zero_doubles, z_grd, 1, 1, z_blk, 1, 1, 0, nullptr, z_vp, nullptr) != 0) return -5;

    void* fn_eval = use_fp64 ? g_drv.fn_vxc_eval_rho_batch : g_drv.fn_vxc_eval_rho_batch_f32;
    void* fn_crho = is_mgga
        ? (use_fp64 ? g_drv.fn_vxc_contract_rho_tau_batch : g_drv.fn_vxc_contract_rho_tau_batch_f32)
        : (use_fp64 ? g_drv.fn_vxc_contract_rho_batch : g_drv.fn_vxc_contract_rho_batch_f32);
    void* fn_bz = is_mgga
        ? (use_fp64 ? g_drv.fn_fxc_build_z_mgga : g_drv.fn_fxc_build_z_mgga_f32)
        : (use_fp64 ? g_drv.fn_fxc_build_z : g_drv.fn_fxc_build_z_f32);
    void* fn_acc  = use_fp64 ? g_drv.fn_vxc_accum_batch : g_drv.fn_vxc_accum_batch_f32;
    void* fn_acct = use_fp64 ? g_drv.fn_vxc_accum_tau_batch : g_drv.fn_vxc_accum_tau_batch_f32;

    uint64_t d_fxc_inv = triplet ? entry.d_fxc_t : entry.d_fxc_s;
    std::vector<VxcBatchAccumMeta> h_metas;
    std::vector<VxcTileItem> h_tr, h_ta;
    h_metas.reserve((size_t)max_cb);
    h_tr.reserve((size_t)max_tr);
    h_ta.reserve((size_t)max_ta);

    for (const auto& ch : chunks) {
        h_metas.clear();
        h_tr.clear();
        h_ta.clear();
        int ao_off = 0;
        uint64_t mat_off = 0;
        int n_cb = ch.b1 - ch.b0;
        for (int cb = 0; cb < n_cb; ++cb) {
            int bi = ch.b0 + cb;
            int pt0 = entry.batch_pt_offsets[(size_t)bi];
            int pt_cnt = entry.batch_pt_offsets[(size_t)bi + 1] - pt0;
            int m_ao = entry.batch_ao_counts[(size_t)bi];
            h_metas.push_back(VxcBatchAccumMeta{
                pt0, pt_cnt,
                entry.batch_c_starts[(size_t)bi],
                entry.batch_c_ends[(size_t)bi],
                m_ao, ao_off, mat_off
            });
            for (int i0 = 0; i0 < m_ao; i0 += 16) {
                h_tr.push_back(VxcTileItem{cb, i0, 0});
                for (int j0 = 0; j0 <= i0; j0 += 16) {
                    h_ta.push_back(VxcTileItem{cb, i0, j0});
                }
            }
            ao_off += m_ao;
            mat_off += (uint64_t)m_ao * (uint64_t)pt_cnt;
        }
        int n_tr = (int)h_tr.size();
        int n_ta = (int)h_ta.size();
        if (g_drv.cuMemcpyHtoD(ws.d_metas, h_metas.data(), (size_t)n_cb * sizeof(VxcBatchAccumMeta)) != 0
            || g_drv.cuMemcpyHtoD(ws.d_tr, h_tr.data(), (size_t)n_tr * sizeof(VxcTileItem)) != 0
            || g_drv.cuMemcpyHtoD(ws.d_ta, h_ta.data(), (size_t)n_ta * sizeof(VxcTileItem)) != 0) {
            return -5;
        }

        // 1. Evaluate AO values & gradients ONCE for this chunk across ALL n_vecs
        void* p_eval[11] = {
            &entry.d_shells, &entry.d_prims, &entry.d_comps,
            &entry.d_pts, &entry.d_cand_sh,
            &ws.d_metas, &ws.d_aomu,
            &ws.d_phi, &ws.d_gx, &ws.d_gy, &ws.d_gz
        };
        if (g_drv.cuLaunchKernel(fn_eval, (unsigned int)n_cb, 1, 1, 128, 1, 1, 0, nullptr, p_eval, nullptr) != 0) {
            return -5;
        }

        uint64_t rg_chunk_ptr = entry.d_rg + (size_t)ch.pt0 * 4 * sizeof(double);
        size_t rg_chunk_len = (size_t)(ch.pt1 - ch.pt0) * 4;
        unsigned int rg_z_grd = (unsigned int)((rg_chunk_len + z_blk - 1) / z_blk);
        uint64_t tau_chunk_ptr = entry.d_tau + (size_t)ch.pt0 * sizeof(double);
        size_t tau_chunk_len = (size_t)(ch.pt1 - ch.pt0);
        unsigned int tau_z_grd = (unsigned int)((tau_chunk_len + z_blk - 1) / z_blk);

        // 2. Contract each vector reusing phi, gx, gy, gz directly in VRAM
        for (int v = 0; v < n_vecs; ++v) {
            uint64_t d_p_v = ws.d_p_all + (size_t)v * mat_b_in;
            uint64_t d_v_v = ws.d_v_all + (size_t)v * mat_b_out;

            void* z_rgp[2] = { &rg_chunk_ptr, &rg_chunk_len };
            if (g_drv.cuLaunchKernel(g_drv.fn_zero_doubles, rg_z_grd, 1, 1, z_blk, 1, 1, 0, nullptr, z_rgp, nullptr) != 0) {
                return -5;
            }
            if (is_mgga) {
                void* z_taup[2] = { &tau_chunk_ptr, &tau_chunk_len };
                if (g_drv.cuLaunchKernel(g_drv.fn_zero_doubles, tau_z_grd, 1, 1, z_blk, 1, 1, 0, nullptr, z_taup, nullptr) != 0) {
                    return -5;
                }
                void* p_crho_t[12] = {
                    &ws.d_metas, &ws.d_tr, &ws.d_aomu,
                    &d_p_v, &ws.d_phi, &ws.d_gx, &ws.d_gy, &ws.d_gz,
                    &entry.d_rg, &entry.d_tau, &n_tr, &n_ao
                };
                if (g_drv.cuLaunchKernel(fn_crho, (unsigned int)n_tr, 1, 1, 16, 16, 1, 0, nullptr, p_crho_t, nullptr) != 0) {
                    return -5;
                }
                void* p_bz_m[10] = {
                    &ws.d_metas, &entry.d_rg, &entry.d_tau, &d_fxc_inv,
                    &ws.d_phi, &ws.d_gx, &ws.d_gy, &ws.d_gz,
                    &ws.d_z, &entry.d_wv_tau
                };
                if (g_drv.cuLaunchKernel(fn_bz, (unsigned int)n_cb, 1, 1, 128, 1, 1, 0, nullptr, p_bz_m, nullptr) != 0) {
                    return -5;
                }
                void* p_acc[8] = {
                    &ws.d_metas, &ws.d_ta, &ws.d_aomu,
                    &ws.d_phi, &ws.d_z, &d_v_v, &n_ta, &n_ao
                };
                if (g_drv.cuLaunchKernel(fn_acc, (unsigned int)n_ta, 1, 1, 16, 16, 1, 0, nullptr, p_acc, nullptr) != 0) {
                    return -5;
                }
                void* p_acct[10] = {
                    &ws.d_metas, &ws.d_ta, &ws.d_aomu,
                    &ws.d_gx, &ws.d_gy, &ws.d_gz,
                    &entry.d_wv_tau, &d_v_v, &n_ta, &n_ao
                };
                if (g_drv.cuLaunchKernel(fn_acct, (unsigned int)n_ta, 1, 1, 16, 16, 1, 0, nullptr, p_acct, nullptr) != 0) {
                    return -5;
                }
            } else {
                void* p_crho[11] = {
                    &ws.d_metas, &ws.d_tr, &ws.d_aomu,
                    &d_p_v, &ws.d_phi, &ws.d_gx, &ws.d_gy, &ws.d_gz,
                    &entry.d_rg, &n_tr, &n_ao
                };
                if (g_drv.cuLaunchKernel(fn_crho, (unsigned int)n_tr, 1, 1, 16, 16, 1, 0, nullptr, p_crho, nullptr) != 0) {
                    return -5;
                }
                void* p_bz[9] = {
                    &ws.d_metas, &entry.d_rg, &d_fxc_inv,
                    &ws.d_phi, &ws.d_gx, &ws.d_gy, &ws.d_gz,
                    &ws.d_z, &is_gga
                };
                if (g_drv.cuLaunchKernel(fn_bz, (unsigned int)n_cb, 1, 1, 128, 1, 1, 0, nullptr, p_bz, nullptr) != 0) {
                    return -5;
                }
                void* p_acc[8] = {
                    &ws.d_metas, &ws.d_ta, &ws.d_aomu,
                    &ws.d_phi, &ws.d_z, &d_v_v, &n_ta, &n_ao
                };
                if (g_drv.cuLaunchKernel(fn_acc, (unsigned int)n_ta, 1, 1, 16, 16, 1, 0, nullptr, p_acc, nullptr) != 0) {
                    return -5;
                }
            }
        }
    }

    if (g_drv.cuCtxSynchronize() != 0) return -5;
    return (g_drv.cuMemcpyDtoH(h_v_out_packed, ws.d_v_all, all_mat_b_out) == 0) ? 0 : -5;
#else
    (void)triplet; (void)is_gga;
    return -5;
#endif
}

int calchem_cuda_vxc_upload_weights(
    uint64_t grid_id,
    const double* h_weights,
    int n_pts
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (grid_id == 0 || !h_weights || n_pts <= 0) return -1;
#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    auto it = g_drv.vxc_grids.find(grid_id);
    if (it == g_drv.vxc_grids.end() || it->second.n_pts != n_pts) return -2;
    VxcGridEntry& entry = it->second;
    size_t w_b = 0, tot_b = 0;
    if (!safe_mul_sz((size_t)n_pts, sizeof(double), &w_b)
        || !safe_add_sz(w_b, sizeof(double), &tot_b)) {
        return -2;
    }
    int budget_err = -3;
    if (!g_drv.check_budget_for_replace(tot_b, entry.weights_bytes, entry.memory_limit_bytes, &budget_err)) {
        return budget_err;
    }
    if (entry.d_weights) { g_drv.cuMemFree(entry.d_weights); entry.d_weights = 0; }
    if (entry.d_exc) { g_drv.cuMemFree(entry.d_exc); entry.d_exc = 0; }
    entry.weights_bytes = 0;
    if (g_drv.cuMemAlloc(&entry.d_weights, w_b) != 0
        || g_drv.cuMemAlloc(&entry.d_exc, sizeof(double)) != 0) {
        if (entry.d_weights) { g_drv.cuMemFree(entry.d_weights); entry.d_weights = 0; }
        if (entry.d_exc) { g_drv.cuMemFree(entry.d_exc); entry.d_exc = 0; }
        return -3;
    }
    if (g_drv.cuMemcpyHtoD(entry.d_weights, h_weights, w_b) != 0) {
        g_drv.cuMemFree(entry.d_weights); entry.d_weights = 0;
        g_drv.cuMemFree(entry.d_exc); entry.d_exc = 0;
        return -5;
    }
    entry.weights_bytes = tot_b;
    return 0;
#else
    return -5;
#endif
}

int calchem_cuda_vxc_eval_rks(
    uint64_t grid_id,
    const double* h_p_mat,
    int func_id,
    int is_gga,
    int use_fp64_req,
    double* h_vxc_out,
    double* h_exc_out,
    int n_pts,
    int n_ao
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (grid_id == 0 || !h_p_mat || !h_vxc_out || !h_exc_out || n_pts <= 0 || n_ao <= 0 || func_id < 0 || func_id > 12) return -1;
#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    const bool is_mgga = (func_id >= 9 && func_id <= 12);
    char vxc_fp64_buf[8] = {};
    const bool env_fp64 = (GetEnvironmentVariableA("CALCHEM_VXC_FP64", vxc_fp64_buf, sizeof(vxc_fp64_buf)) > 0);
    const bool use_fp64 = (use_fp64_req != 0) || env_fp64;
    const size_t elem_sz = use_fp64 ? sizeof(double) : sizeof(float);
    if (use_fp64) {
        if (!g_drv.fn_vxc_eval_rho_batch
            || (is_mgga ? !g_drv.fn_vxc_contract_rho_tau_batch : !g_drv.fn_vxc_contract_rho_batch)
            || (is_mgga ? !g_drv.fn_vxc_local_mgga_rks : !g_drv.fn_vxc_local_rks)
            || !g_drv.fn_vxc_build_z
            || !g_drv.fn_vxc_accum_batch
            || (is_mgga && !g_drv.fn_vxc_accum_tau_batch)
            || !g_drv.fn_zero_doubles) {
            return -5;
        }
    } else {
        if (!g_drv.fn_vxc_eval_rho_batch_f32
            || (is_mgga ? !g_drv.fn_vxc_contract_rho_tau_batch_f32 : !g_drv.fn_vxc_contract_rho_batch_f32)
            || (is_mgga ? !g_drv.fn_vxc_local_mgga_rks : !g_drv.fn_vxc_local_rks)
            || !g_drv.fn_vxc_build_z_f32
            || !g_drv.fn_vxc_accum_batch_f32
            || (is_mgga && !g_drv.fn_vxc_accum_tau_batch_f32)
            || !g_drv.fn_zero_doubles) {
            return -5;
        }
    }
    auto it = g_drv.vxc_grids.find(grid_id);
    if (it == g_drv.vxc_grids.end() || it->second.n_pts != n_pts || it->second.n_ao != n_ao) return -2;
    VxcGridEntry& entry = it->second;
    if (!entry.use_batch_accum || !entry.d_weights || !entry.d_exc) return -3;
    if (is_mgga) {
        int err = ensure_vxc_tau_buffers(entry);
        if (err != 0) return err;
    }

    size_t nn = 0, mat_b_in = 0, mat_b_out = 0;
    if (!safe_mul_sz((size_t)n_ao, (size_t)n_ao, &nn)
        || !safe_mul_sz(nn, elem_sz, &mat_b_in)
        || !safe_mul_sz(nn, sizeof(double), &mat_b_out)) {
        return -2;
    }

    size_t free_mem = 0, total_mem = 0;
    if (g_drv.cuMemGetInfo(&free_mem, &total_mem) != 0) return -3;
    size_t cur_alloc = g_drv.total_allocated_bytes();
    size_t lim_avail = (entry.memory_limit_bytes > cur_alloc) ? (entry.memory_limit_bytes - cur_alloc) : 0;
    size_t free_avail = (free_mem > 64ULL * 1024ULL * 1024ULL) ? (free_mem - 64ULL * 1024ULL * 1024ULL) : 0;
    size_t avail = (lim_avail < free_avail) ? lim_avail : free_avail;
    size_t p_extra = use_fp64 ? 0 : mat_b_in;
    if (avail <= p_extra) return -3;
    size_t ws_cap = avail - p_extra;
    if (ws_cap > 128ULL * 1024ULL * 1024ULL) ws_cap = 128ULL * 1024ULL * 1024ULL;

    int n_batches = (int)entry.batch_ao_counts.size();
    struct RksVxcChunk { int b0, b1, n_tiles_rho, n_tiles_acc, n_ao_sum, pt0, pt1; size_t mat_elems; };
    std::vector<RksVxcChunk> chunks;
    int b = 0;
    while (b < n_batches) {
        RksVxcChunk ch{b, b, 0, 0, 0, entry.batch_pt_offsets[(size_t)b], entry.batch_pt_offsets[(size_t)b], 0};
        size_t ch_b = 0;
        while (b < n_batches) {
            int pt_cnt = entry.batch_pt_offsets[(size_t)b + 1] - entry.batch_pt_offsets[(size_t)b];
            int m_ao = entry.batch_ao_counts[(size_t)b];
            int nt_r = (m_ao + 15) / 16;
            int nt_a = nt_r * (nt_r + 1) / 2;
            size_t m_el = (size_t)m_ao * (size_t)pt_cnt;
            size_t add_b = sizeof(VxcBatchAccumMeta)
                         + (size_t)(nt_r + nt_a) * sizeof(VxcTileItem)
                         + (size_t)m_ao * sizeof(int)
                         + 5 * m_el * elem_sz;
            if (ch.b1 > ch.b0 && ch_b + add_b > ws_cap) break;
            if (ch.b1 == ch.b0 && add_b > ws_cap) return -3;
            ch.b1++;
            ch.n_tiles_rho += nt_r;
            ch.n_tiles_acc += nt_a;
            ch.n_ao_sum += m_ao;
            ch.pt1 = entry.batch_pt_offsets[(size_t)b + 1];
            ch.mat_elems += m_el;
            ch_b += add_b;
            b++;
        }
        chunks.push_back(ch);
    }
    if (chunks.empty()) return -3;

    int max_cb = 0, max_tr = 0, max_ta = 0, max_aos = 0;
    size_t max_mat = 0;
    for (const auto& ch : chunks) {
        if (ch.b1 - ch.b0 > max_cb) max_cb = ch.b1 - ch.b0;
        if (ch.n_tiles_rho > max_tr) max_tr = ch.n_tiles_rho;
        if (ch.n_tiles_acc > max_ta) max_ta = ch.n_tiles_acc;
        if (ch.n_ao_sum > max_aos) max_aos = ch.n_ao_sum;
        if (ch.mat_elems > max_mat) max_mat = ch.mat_elems;
    }
    size_t metas_b = (size_t)max_cb * sizeof(VxcBatchAccumMeta);
    size_t tr_b = (size_t)max_tr * sizeof(VxcTileItem);
    size_t ta_b = (size_t)max_ta * sizeof(VxcTileItem);
    size_t aomu_b = (size_t)max_aos * sizeof(int);
    size_t buf_b = max_mat * elem_sz;
    size_t peak_b = p_extra + metas_b + tr_b + ta_b + aomu_b + 5 * buf_b;
    int budget_err = -3;
    if (!g_drv.check_budget_and_free(peak_b, entry.memory_limit_bytes, &budget_err)) {
        return budget_err;
    }

    struct RksVxcWsGuard {
        uint64_t d_p_f32 = 0;
        uint64_t d_metas = 0, d_tr = 0, d_ta = 0, d_aomu = 0;
        uint64_t d_phi = 0, d_gx = 0, d_gy = 0, d_gz = 0, d_z = 0;
        ~RksVxcWsGuard() {
            if (g_drv.cuMemFree) {
                if (d_p_f32) g_drv.cuMemFree(d_p_f32);
                if (d_metas) g_drv.cuMemFree(d_metas);
                if (d_tr) g_drv.cuMemFree(d_tr);
                if (d_ta) g_drv.cuMemFree(d_ta);
                if (d_aomu) g_drv.cuMemFree(d_aomu);
                if (d_phi) g_drv.cuMemFree(d_phi);
                if (d_gx) g_drv.cuMemFree(d_gx);
                if (d_gy) g_drv.cuMemFree(d_gy);
                if (d_gz) g_drv.cuMemFree(d_gz);
                if (d_z) g_drv.cuMemFree(d_z);
            }
            g_drv.transient_vxc_bytes = 0;
        }
    } ws;

    if ((!use_fp64 && g_drv.cuMemAlloc(&ws.d_p_f32, mat_b_in) != 0)
        || g_drv.cuMemAlloc(&ws.d_metas, metas_b) != 0
        || g_drv.cuMemAlloc(&ws.d_tr, tr_b) != 0
        || g_drv.cuMemAlloc(&ws.d_ta, ta_b) != 0
        || g_drv.cuMemAlloc(&ws.d_aomu, aomu_b) != 0
        || g_drv.cuMemAlloc(&ws.d_phi, buf_b) != 0
        || g_drv.cuMemAlloc(&ws.d_gx, buf_b) != 0
        || g_drv.cuMemAlloc(&ws.d_gy, buf_b) != 0
        || g_drv.cuMemAlloc(&ws.d_gz, buf_b) != 0
        || g_drv.cuMemAlloc(&ws.d_z, buf_b) != 0) {
        return -4;
    }
    g_drv.transient_vxc_bytes = peak_b;

    uint64_t d_p_use = use_fp64 ? entry.d_p : ws.d_p_f32;
    if (use_fp64) {
        if (g_drv.cuMemcpyHtoD(entry.d_p, h_p_mat, mat_b_in) != 0) return -5;
    } else {
        std::vector<float> h_p_f32(nn);
        for (size_t i = 0; i < nn; ++i) h_p_f32[i] = (float)h_p_mat[i];
        if (g_drv.cuMemcpyHtoD(ws.d_p_f32, h_p_f32.data(), mat_b_in) != 0) return -5;
    }
    double zero_exc = 0.0;
    if (g_drv.cuMemcpyHtoD(entry.d_exc, &zero_exc, sizeof(double)) != 0) return -5;

    const unsigned int z_blk = 256;
    unsigned int z_v_grd = (unsigned int)((nn + z_blk - 1) / z_blk);
    void* z_vp[2] = { &entry.d_v, &nn };
    if (g_drv.cuLaunchKernel(g_drv.fn_zero_doubles, z_v_grd, 1, 1, z_blk, 1, 1, 0, nullptr, z_vp, nullptr) != 0) return -5;

    void* fn_eval = use_fp64 ? g_drv.fn_vxc_eval_rho_batch : g_drv.fn_vxc_eval_rho_batch_f32;
    void* fn_crho = is_mgga
        ? (use_fp64 ? g_drv.fn_vxc_contract_rho_tau_batch : g_drv.fn_vxc_contract_rho_tau_batch_f32)
        : (use_fp64 ? g_drv.fn_vxc_contract_rho_batch : g_drv.fn_vxc_contract_rho_batch_f32);
    void* fn_bz   = use_fp64 ? g_drv.fn_vxc_build_z : g_drv.fn_vxc_build_z_f32;
    void* fn_acc  = use_fp64 ? g_drv.fn_vxc_accum_batch : g_drv.fn_vxc_accum_batch_f32;
    void* fn_acct = use_fp64 ? g_drv.fn_vxc_accum_tau_batch : g_drv.fn_vxc_accum_tau_batch_f32;

    std::vector<VxcBatchAccumMeta> h_metas;
    std::vector<VxcTileItem> h_tr, h_ta;
    h_metas.reserve((size_t)max_cb);
    h_tr.reserve((size_t)max_tr);
    h_ta.reserve((size_t)max_ta);

    for (const auto& ch : chunks) {
        h_metas.clear();
        h_tr.clear();
        h_ta.clear();
        int ao_off = 0;
        uint64_t mat_off = 0;
        int n_cb = ch.b1 - ch.b0;
        for (int cb = 0; cb < n_cb; ++cb) {
            int bi = ch.b0 + cb;
            int pt0 = entry.batch_pt_offsets[(size_t)bi];
            int pt_cnt = entry.batch_pt_offsets[(size_t)bi + 1] - pt0;
            int m_ao = entry.batch_ao_counts[(size_t)bi];
            h_metas.push_back(VxcBatchAccumMeta{
                pt0, pt_cnt,
                entry.batch_c_starts[(size_t)bi],
                entry.batch_c_ends[(size_t)bi],
                m_ao, ao_off, mat_off
            });
            for (int i0 = 0; i0 < m_ao; i0 += 16) {
                h_tr.push_back(VxcTileItem{cb, i0, 0});
                for (int j0 = 0; j0 <= i0; j0 += 16) {
                    h_ta.push_back(VxcTileItem{cb, i0, j0});
                }
            }
            ao_off += m_ao;
            mat_off += (uint64_t)m_ao * (uint64_t)pt_cnt;
        }
        int n_tr = (int)h_tr.size();
        int n_ta = (int)h_ta.size();
        if (g_drv.cuMemcpyHtoD(ws.d_metas, h_metas.data(), (size_t)n_cb * sizeof(VxcBatchAccumMeta)) != 0
            || g_drv.cuMemcpyHtoD(ws.d_tr, h_tr.data(), (size_t)n_tr * sizeof(VxcTileItem)) != 0
            || g_drv.cuMemcpyHtoD(ws.d_ta, h_ta.data(), (size_t)n_ta * sizeof(VxcTileItem)) != 0) {
            return -5;
        }

        // 1. Evaluate AO & grad ONCE per chunk
        void* p_eval[11] = {
            &entry.d_shells, &entry.d_prims, &entry.d_comps,
            &entry.d_pts, &entry.d_cand_sh,
            &ws.d_metas, &ws.d_aomu,
            &ws.d_phi, &ws.d_gx, &ws.d_gy, &ws.d_gz
        };
        if (g_drv.cuLaunchKernel(fn_eval, (unsigned int)n_cb, 1, 1, 128, 1, 1, 0, nullptr, p_eval, nullptr) != 0) return -5;

        // 2. Zero chunk rho_grad (and tau) and contract
        uint64_t rg_chunk_ptr = entry.d_rg + (size_t)ch.pt0 * 4 * sizeof(double);
        size_t rg_chunk_len = (size_t)(ch.pt1 - ch.pt0) * 4;
        unsigned int rg_z_grd = (unsigned int)((rg_chunk_len + z_blk - 1) / z_blk);
        void* z_rgp[2] = { &rg_chunk_ptr, &rg_chunk_len };
        if (g_drv.cuLaunchKernel(g_drv.fn_zero_doubles, rg_z_grd, 1, 1, z_blk, 1, 1, 0, nullptr, z_rgp, nullptr) != 0) return -5;

        if (is_mgga) {
            uint64_t t_chunk_ptr = entry.d_tau + (size_t)ch.pt0 * sizeof(double);
            size_t t_chunk_len = (size_t)(ch.pt1 - ch.pt0);
            unsigned int t_z_grd = (unsigned int)((t_chunk_len + z_blk - 1) / z_blk);
            void* z_tp[2] = { &t_chunk_ptr, &t_chunk_len };
            if (g_drv.cuLaunchKernel(g_drv.fn_zero_doubles, t_z_grd, 1, 1, z_blk, 1, 1, 0, nullptr, z_tp, nullptr) != 0) return -5;

            void* p_crho[12] = {
                &ws.d_metas, &ws.d_tr, &ws.d_aomu,
                &d_p_use, &ws.d_phi, &ws.d_gx, &ws.d_gy, &ws.d_gz,
                &entry.d_rg, &entry.d_tau, &n_tr, &n_ao
            };
            if (g_drv.cuLaunchKernel(fn_crho, (unsigned int)n_tr, 1, 1, 16, 16, 1, 0, nullptr, p_crho, nullptr) != 0) return -5;

            // 3. Evaluate local meta-GGA XC in VRAM (FP64) -> d_wv, d_wv_tau + atomicAdd(d_exc)
            int ch_pt0 = ch.pt0;
            int ch_pt_cnt = ch.pt1 - ch.pt0;
            unsigned int xc_grd = (unsigned int)((ch_pt_cnt + 255) / 256);
            void* p_xc[9] = {
                &entry.d_rg, &entry.d_tau, &entry.d_weights, &entry.d_wv, &entry.d_wv_tau, &entry.d_exc,
                &ch_pt0, &ch_pt_cnt, &func_id
            };
            if (g_drv.cuLaunchKernel(g_drv.fn_vxc_local_mgga_rks, xc_grd, 1, 1, 256, 1, 1, 0, nullptr, p_xc, nullptr) != 0) return -5;
        } else {
            void* p_crho[11] = {
                &ws.d_metas, &ws.d_tr, &ws.d_aomu,
                &d_p_use, &ws.d_phi, &ws.d_gx, &ws.d_gy, &ws.d_gz,
                &entry.d_rg, &n_tr, &n_ao
            };
            if (g_drv.cuLaunchKernel(fn_crho, (unsigned int)n_tr, 1, 1, 16, 16, 1, 0, nullptr, p_crho, nullptr) != 0) return -5;

            // 3. Evaluate local XC in VRAM (FP64) -> d_wv + atomicAdd(d_exc)
            int ch_pt0 = ch.pt0;
            int ch_pt_cnt = ch.pt1 - ch.pt0;
            unsigned int xc_grd = (unsigned int)((ch_pt_cnt + 255) / 256);
            void* p_xc[7] = {
                &entry.d_rg, &entry.d_weights, &entry.d_wv, &entry.d_exc,
                &ch_pt0, &ch_pt_cnt, &func_id
            };
            if (g_drv.cuLaunchKernel(g_drv.fn_vxc_local_rks, xc_grd, 1, 1, 256, 1, 1, 0, nullptr, p_xc, nullptr) != 0) return -5;
        }

        // 4. Build Z from d_wv and AO/grad in VRAM (mgga always needs grad terms)
        int bz_gga = is_mgga ? 1 : is_gga;
        void* p_bz[8] = {
            &ws.d_metas, &entry.d_wv,
            &ws.d_phi, &ws.d_gx, &ws.d_gy, &ws.d_gz,
            &ws.d_z, &bz_gga
        };
        if (g_drv.cuLaunchKernel(fn_bz, (unsigned int)n_cb, 1, 1, 128, 1, 1, 0, nullptr, p_bz, nullptr) != 0) return -5;

        // 5. SYR2K accumulate into FP64 entry.d_v (+ tau gradient dot products for meta-GGA)
        void* p_acc[8] = {
            &ws.d_metas, &ws.d_ta, &ws.d_aomu,
            &ws.d_phi, &ws.d_z, &entry.d_v, &n_ta, &n_ao
        };
        if (g_drv.cuLaunchKernel(fn_acc, (unsigned int)n_ta, 1, 1, 16, 16, 1, 0, nullptr, p_acc, nullptr) != 0) return -5;
        if (is_mgga) {
            void* p_acct[10] = {
                &ws.d_metas, &ws.d_ta, &ws.d_aomu,
                &ws.d_gx, &ws.d_gy, &ws.d_gz,
                &entry.d_wv_tau, &entry.d_v, &n_ta, &n_ao
            };
            if (g_drv.cuLaunchKernel(fn_acct, (unsigned int)n_ta, 1, 1, 16, 16, 1, 0, nullptr, p_acct, nullptr) != 0) return -5;
        }
    }

    if (g_drv.cuCtxSynchronize() != 0) return -5;
    if (g_drv.cuMemcpyDtoH(h_vxc_out, entry.d_v, mat_b_out) != 0
        || g_drv.cuMemcpyDtoH(h_exc_out, entry.d_exc, sizeof(double)) != 0) {
        return -5;
    }
    return 0;
#else
    (void)func_id; (void)is_gga; (void)use_fp64_req;
    return -5;
#endif
}

int calchem_cuda_vxc_release(uint64_t grid_id) {
    std::lock_guard<std::mutex> lock(rij_mutex);
#ifdef _WIN32
    if (grid_id != 0) {
        auto it = g_drv.vxc_grids.find(grid_id);
        if (it != g_drv.vxc_grids.end()) {
            it->second.free_all(g_drv.cuMemFree);
            g_drv.vxc_grids.erase(it);
        }
    }
    return 0;
#else
    (void)grid_id;
    return 0;
#endif
}

size_t calchem_cuda_direct_recommended_cache_bytes(
    size_t memory_limit_bytes,
    size_t max_cache_cap
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
#ifdef _WIN32
    if (!g_drv.bind_context()) return 0;
    size_t free_mem = 0, total_mem = 0;
    if (g_drv.cuMemGetInfo(&free_mem, &total_mem) != 0) return 0;
    size_t alloc_cur = g_drv.total_allocated_bytes();
    size_t reserve = 512ULL * 1024ULL * 1024ULL;
    size_t lim_avail = (memory_limit_bytes > alloc_cur + reserve)
        ? (memory_limit_bytes - alloc_cur - reserve) : 0;
    size_t free_avail = (free_mem > reserve) ? (free_mem - reserve) : 0;
    size_t best = max_cache_cap;
    if (lim_avail < best) best = lim_avail;
    if (free_avail < best) best = free_avail;
    return best;
#else
    (void)memory_limit_bytes;
    (void)max_cache_cap;
    return 0;
#endif
}

size_t calchem_cuda_direct_td_scratch_bytes(uint64_t direct_id) {
    std::lock_guard<std::mutex> lock(rij_mutex);
#ifdef _WIN32
    auto it = g_drv.direct_contexts.find(direct_id);
    if (it == g_drv.direct_contexts.end()) return 0;
    return it->second.td_scratch_bytes();
#else
    (void)direct_id;
    return 0;
#endif
}

int calchem_cuda_direct_upload(
    const DirectShellGpu* h_shells,
    int n_shells,
    const DirectShellPairGpu* h_pairs,
    int n_pairs,
    const DirectPrimPairGpu* h_prims,
    int n_prims,
    const uint64_t* h_pair_prefix,
    int n_prefix,
    int n_ao,
    size_t cache_elements,
    size_t valid_slots,
    size_t memory_limit_bytes,
    uint32_t wl_stride_override,
    uint64_t direct_id
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (!h_shells || !h_pairs || !h_prims || !h_pair_prefix
        || n_shells <= 0 || n_pairs <= 0 || n_prims <= 0 || n_prefix != n_pairs + 1
        || n_ao <= 0 || direct_id == 0) {
        return -1;
    }
#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    if (!g_drv.ensure_kernels() || !g_drv.fn_direct_filter || !g_drv.fn_direct_cached
        || !g_drv.fn_direct_ssss_64 || !g_drv.fn_direct_ssss_32
        || !g_drv.fn_direct_sp_64 || !g_drv.fn_direct_sp_32
        || !g_drv.fn_direct_d_low_64 || !g_drv.fn_direct_d_low_32
        || !g_drv.fn_direct_d_64 || !g_drv.fn_direct_d_32
        || !g_drv.fn_direct_f_64 || !g_drv.fn_direct_f_low_64 || !g_drv.fn_direct_f_low_32
        || !g_drv.fn_zero_doubles) {
        return -5;
    }
    if (g_drv.direct_contexts.find(direct_id) != g_drv.direct_contexts.end()) {
        return 0;
    }

    size_t sh_b = 0, pr_b = 0, pp_b = 0, px_b = 0;
    size_t nn = 0, mat_b = 0, mat4_b = 0, ss = 0, d_b = 0, d3_b = 0;
    size_t end_b = 0, c_b = 0, v_b = 0, cnt_b = 0, st_b = 0;
    if (!safe_mul_sz((size_t)n_shells, sizeof(DirectShellGpu), &sh_b)
        || !safe_mul_sz((size_t)n_pairs, sizeof(DirectShellPairGpu), &pr_b)
        || !safe_mul_sz((size_t)n_prims, sizeof(DirectPrimPairGpu), &pp_b)
        || !safe_mul_sz((size_t)n_prefix, sizeof(uint64_t), &px_b)
        || !safe_mul_sz((size_t)n_ao, (size_t)n_ao, &nn)
        || !safe_mul_sz(nn, sizeof(double), &mat_b)
        || !safe_mul_sz(4, mat_b, &mat4_b)
        || !safe_mul_sz((size_t)n_shells, (size_t)n_shells, &ss)
        || !safe_mul_sz(ss, sizeof(double), &d_b)
        || !safe_mul_sz(3, d_b, &d3_b)
        || !safe_mul_sz((size_t)n_pairs, sizeof(int), &end_b)
        || !safe_mul_sz(cache_elements, sizeof(double), &c_b)
        || !safe_mul_sz(valid_slots, sizeof(uint8_t), &v_b)
        || !safe_mul_sz((size_t)NUM_WL_BUCKETS, sizeof(int), &cnt_b)
        || !safe_mul_sz(6, sizeof(unsigned long long), &st_b)) {
        return -2;
    }

    // Choose worklist stride up to 2,000,000 items (max 128 MiB across 8 buckets)
    uint32_t wl_stride = 2000000u;
    if ((size_t)n_pairs <= 65536u) {
        size_t max_pairs_cand = (size_t)n_pairs * (size_t)(n_pairs + 1) / 2;
        if (max_pairs_cand < (size_t)wl_stride) {
            wl_stride = (uint32_t)(max_pairs_cand > 1024 ? max_pairs_cand : 1024);
        }
    }
    if (wl_stride_override > 0 && wl_stride_override < wl_stride) {
        wl_stride = wl_stride_override;
    }
    size_t base_req = 0;
    if (!safe_add_sz(sh_b, pr_b, &base_req)
        || !safe_add_sz(base_req, pp_b, &base_req)
        || !safe_add_sz(base_req, px_b, &base_req)
        || !safe_add_sz(base_req, mat4_b, &base_req)
        || !safe_add_sz(base_req, d3_b, &base_req)
        || !safe_add_sz(base_req, end_b, &base_req)
        || !safe_add_sz(base_req, c_b, &base_req)
        || !safe_add_sz(base_req, v_b, &base_req)
        || !safe_add_sz(base_req, cnt_b, &base_req)
        || !safe_add_sz(base_req, st_b, &base_req)) {
        return -2;
    }
    size_t wl_cnt = 0, wl_b = 0, total_req = 0;
    if (!safe_mul_sz((size_t)NUM_WL_BUCKETS, (size_t)wl_stride, &wl_cnt)
        || !safe_mul_sz(wl_cnt, sizeof(WorkItem), &wl_b)
        || !safe_add_sz(base_req, wl_b, &total_req)) {
        return -2;
    }

    int budget_err = -3;
    if (!g_drv.check_budget_and_free(total_req, memory_limit_bytes, &budget_err)) {
        if (wl_stride > 250000u) {
            wl_stride = 250000u;
            if (!safe_mul_sz((size_t)NUM_WL_BUCKETS, (size_t)wl_stride, &wl_cnt)
                || !safe_mul_sz(wl_cnt, sizeof(WorkItem), &wl_b)
                || !safe_add_sz(base_req, wl_b, &total_req)) {
                return -2;
            }
            if (!g_drv.check_budget_and_free(total_req, memory_limit_bytes, &budget_err)) {
                return budget_err;
            }
        } else {
            return budget_err;
        }
    }

    DirectContext ctx;
    if (g_drv.cuMemAlloc(&ctx.d_shells, sh_b) != 0
        || g_drv.cuMemAlloc(&ctx.d_pairs, pr_b) != 0
        || g_drv.cuMemAlloc(&ctx.d_prims, pp_b) != 0
        || g_drv.cuMemAlloc(&ctx.d_prefix, px_b) != 0
        || g_drv.cuMemAlloc(&ctx.d_pa, mat_b) != 0
        || g_drv.cuMemAlloc(&ctx.d_pb, mat_b) != 0
        || g_drv.cuMemAlloc(&ctx.d_out_a, mat_b) != 0
        || g_drv.cuMemAlloc(&ctx.d_out_b, mat_b) != 0
        || g_drv.cuMemAlloc(&ctx.d_dt, d_b) != 0
        || g_drv.cuMemAlloc(&ctx.d_da, d_b) != 0
        || g_drv.cuMemAlloc(&ctx.d_db, d_b) != 0
        || g_drv.cuMemAlloc(&ctx.d_ends, end_b) != 0
        || g_drv.cuMemAlloc(&ctx.d_wl_counts, cnt_b) != 0
        || g_drv.cuMemAlloc(&ctx.d_stats, st_b) != 0
        || g_drv.cuMemAlloc(&ctx.d_wl, wl_b) != 0
        || (c_b > 0 && g_drv.cuMemAlloc(&ctx.d_cache, c_b) != 0)
        || (v_b > 0 && g_drv.cuMemAlloc(&ctx.d_valid, v_b) != 0)) {
        ctx.free_all(g_drv.cuMemFree);
        return -4;
    }
    if (g_drv.cuMemcpyHtoD(ctx.d_shells, h_shells, sh_b) != 0
        || g_drv.cuMemcpyHtoD(ctx.d_pairs, h_pairs, pr_b) != 0
        || g_drv.cuMemcpyHtoD(ctx.d_prims, h_prims, pp_b) != 0
        || g_drv.cuMemcpyHtoD(ctx.d_prefix, h_pair_prefix, px_b) != 0
        || (v_b > 0 && g_drv.cuMemsetD8(ctx.d_valid, 0, v_b) != 0)) {
        ctx.free_all(g_drv.cuMemFree);
        return -5;
    }

    ctx.n_ao = n_ao;
    ctx.n_shells = n_shells;
    ctx.n_pairs = n_pairs;
    ctx.bytes = total_req;
    ctx.memory_limit_bytes = memory_limit_bytes;
    ctx.wl_stride = wl_stride;
    g_drv.direct_contexts.emplace(direct_id, ctx);
    return 0;
#else
    return -5;
#endif
}

int calchem_cuda_direct_contract(
    uint64_t direct_id,
    int mode,
    const double* h_p_a,
    const double* h_p_b,
    const double* h_d_t,
    const double* h_d_a,
    const double* h_d_b,
    int active_pairs,
    const int* h_ends,
    double exx,
    double omega,
    int has_omega,
    double thresh,
    double fp32_thresh,
    double* h_out_a,
    double* h_out_b,
    DirectStatsGpu* out_stats
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (direct_id == 0 || !h_p_a || !h_ends || !h_out_a || active_pairs <= 0) return -1;
    if ((mode == 2 || mode == 3) && (!h_p_b || !h_out_b)) return -1;
#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    auto it = g_drv.direct_contexts.find(direct_id);
    if (it == g_drv.direct_contexts.end() || active_pairs > it->second.n_pairs) return -2;
    DirectContext& ctx = it->second;

    for (int pi = 0; pi < active_pairs; ++pi) {
        if (h_ends[pi] < 0 || h_ends[pi] > ctx.n_pairs) return -1;
    }

    int n = ctx.n_ao;
    int n_sh = ctx.n_shells;
    size_t nn = (size_t)n * (size_t)n;
    size_t mat_b = nn * sizeof(double);
    size_t d_b = (size_t)n_sh * (size_t)n_sh * sizeof(double);

    if (g_drv.cuMemcpyHtoD(ctx.d_pa, h_p_a, mat_b) != 0) return -5;
    if ((mode == 2 || mode == 3) && g_drv.cuMemcpyHtoD(ctx.d_pb, h_p_b, mat_b) != 0) return -5;
    if (h_d_t && g_drv.cuMemcpyHtoD(ctx.d_dt, h_d_t, d_b) != 0) return -5;
    if (h_d_a && g_drv.cuMemcpyHtoD(ctx.d_da, h_d_a, d_b) != 0) return -5;
    if (h_d_b && g_drv.cuMemcpyHtoD(ctx.d_db, h_d_b, d_b) != 0) return -5;
    if (g_drv.cuMemcpyHtoD(ctx.d_ends, h_ends, (size_t)active_pairs * sizeof(int)) != 0) return -5;

    // Zero output buffers and stats
    const unsigned int z_block = 256;
    unsigned int z_grid = (unsigned int)((nn + z_block - 1) / z_block);
    void* z_pa[2] = { &ctx.d_out_a, &nn };
    if (g_drv.cuLaunchKernel(g_drv.fn_zero_doubles, z_grid, 1, 1, z_block, 1, 1, 0, nullptr, z_pa, nullptr) != 0) return -5;
    if (mode == 2 || mode == 3) {
        void* z_pb[2] = { &ctx.d_out_b, &nn };
        if (g_drv.cuLaunchKernel(g_drv.fn_zero_doubles, z_grid, 1, 1, z_block, 1, 1, 0, nullptr, z_pb, nullptr) != 0) return -5;
    }
    if (g_drv.cuMemsetD8(ctx.d_stats, 0, 6 * sizeof(unsigned long long)) != 0) return -5;

    double k_weight_dummy = 0.0;
    int pi_start = 0;
    while (pi_start < active_pairs) {
        uint64_t chunk_sum = 0;
        int pi_end = pi_start;
        while (pi_end < active_pairs) {
            uint64_t e = (uint64_t)(h_ends[pi_end] > 0 ? h_ends[pi_end] : 0);
            if (pi_end > pi_start && chunk_sum + e > (uint64_t)ctx.wl_stride) break;
            chunk_sum += e;
            pi_end++;
            if (chunk_sum > (uint64_t)ctx.wl_stride) break;
        }
        int n_act = pi_end - pi_start;
        if (chunk_sum == 0) {
            pi_start = pi_end;
            continue;
        }

        int total_ket_end = (n_act == 1 && chunk_sum > (uint64_t)ctx.wl_stride) ? (int)chunk_sum : -1;
        int qi_s = 0;
        do {
            int qi_e = -1;
            if (total_ket_end > 0) {
                int64_t next_e = (int64_t)qi_s + (int64_t)ctx.wl_stride;
                qi_e = (next_e < (int64_t)total_ket_end) ? (int)next_e : total_ket_end;
            }

            if (g_drv.cuMemsetD8(ctx.d_wl_counts, 0, NUM_WL_BUCKETS * sizeof(int)) != 0) return -5;
            void* f_params[22] = {
                &ctx.d_shells, &ctx.d_pairs, &ctx.d_ends,
                &ctx.d_dt, &ctx.d_da, &ctx.d_db,
                &ctx.d_valid, &ctx.d_wl, &ctx.wl_stride,
                &ctx.d_wl_counts, &ctx.d_stats,
                &pi_start, &n_act, &n_sh, &mode, &exx, &has_omega, &thresh, &fp32_thresh,
                &qi_s, &qi_e, &k_weight_dummy
            };
            if (g_drv.cuLaunchKernel(g_drv.fn_direct_filter, (unsigned int)n_act, 1, 1, 128, 1, 1, 0, nullptr, f_params, nullptr) != 0
                || g_drv.cuCtxSynchronize() != 0) {
                return -5;
            }
            int counts[NUM_WL_BUCKETS] = {};
            if (g_drv.cuMemcpyDtoH(counts, ctx.d_wl_counts, sizeof(counts)) != 0) return -5;

            if (counts[WL_HIT] > 0) {
                int nh = counts[WL_HIT];
                uint64_t wl_ptr = ctx.d_wl + (size_t)WL_HIT * (size_t)ctx.wl_stride * sizeof(WorkItem);
                const unsigned int blk = 128; // 4 warps
                unsigned int grd = ((unsigned int)nh + 3) / 4;
                void* p_hit[13] = {
                    &ctx.d_shells, &ctx.d_pairs, &ctx.d_prefix,
                    &ctx.d_cache, &wl_ptr, &nh, &n, &mode, &exx,
                    &ctx.d_pa, &ctx.d_pb, &ctx.d_out_a, &ctx.d_out_b
                };
                if (g_drv.cuLaunchKernel(g_drv.fn_direct_cached, grd, 1, 1, blk, 1, 1, 0, nullptr, p_hit, nullptr) != 0) return -5;
            }

            auto launch_bucket = [&](int b_idx, void* fn, int items_per_blk, int blk_threads, size_t dyn_smem) -> int {
                int cnt = counts[b_idx];
                if (cnt <= 0) return 0;
                if (!fn) return -5;
                uint64_t wl_ptr = ctx.d_wl + (size_t)b_idx * (size_t)ctx.wl_stride * sizeof(WorkItem);
                unsigned int grd = (unsigned int)((cnt + items_per_blk - 1) / items_per_blk);
                void* params[19] = {
                    &ctx.d_shells, &ctx.d_pairs, &ctx.d_prims, &ctx.d_prefix,
                    &ctx.d_cache, &ctx.d_valid, &wl_ptr, &cnt, &n, &mode,
                    &exx, &omega, &has_omega, &g_drv.d_boys_f64, &g_drv.d_boys_f32,
                    &ctx.d_pa, &ctx.d_pb, &ctx.d_out_a, &ctx.d_out_b
                };
                return (g_drv.cuLaunchKernel(fn, grd, 1, 1, (unsigned int)blk_threads, 1, 1, (unsigned int)dyn_smem, nullptr, params, nullptr) == 0) ? 0 : -5;
            };

            if (launch_bucket(WL_SSSS_64, g_drv.fn_direct_ssss_64, 128, 128, 0) != 0) return -5;
            if (launch_bucket(WL_SSSS_32, g_drv.fn_direct_ssss_32, 128, 128, 0) != 0) return -5;
            if (launch_bucket(WL_SP_64, g_drv.fn_direct_sp_64, 128, 128, 0) != 0) return -5;
            if (launch_bucket(WL_SP_32, g_drv.fn_direct_sp_32, 128, 128, 0) != 0) return -5;
            if (launch_bucket(WL_D_LOW_64, g_drv.fn_direct_d_low_64, 4, 128, (size_t)(4 * DLOW_STRIDE_T) * sizeof(double)) != 0) return -5;
            if (launch_bucket(WL_D_LOW_32, g_drv.fn_direct_d_low_32, 4, 128, (size_t)(4 * DLOW_STRIDE_T) * sizeof(float)) != 0) return -5;
            if (launch_bucket(WL_D_64, g_drv.fn_direct_d_64, 1, 32, (size_t)(1 * DWARP_STRIDE_T) * sizeof(double)) != 0) return -5;
            if (launch_bucket(WL_D_32, g_drv.fn_direct_d_32, 2, 64, (size_t)(2 * DWARP_STRIDE_T) * sizeof(float)) != 0) return -5;

            if (counts[WL_F_LOW_64] > 0) {
                if (!g_drv.fn_direct_f_low_64) return -5;
                int nfl = counts[WL_F_LOW_64];
                unsigned int fl_grid = (unsigned int)((nfl + 1) / 2);
                uint64_t wl_ptr = ctx.d_wl + (size_t)WL_F_LOW_64 * (size_t)ctx.wl_stride * sizeof(WorkItem);
                void* fl_arg[20] = {
                    &ctx.d_shells, &ctx.d_pairs, &ctx.d_prims, &ctx.d_prefix,
                    &ctx.d_cache, &ctx.d_valid, &wl_ptr, &nfl, &n, &mode,
                    &exx, &omega, &has_omega, &g_drv.d_boys_f64, &g_drv.d_boys_f32, &g_drv.d_comps6,
                    &ctx.d_pa, &ctx.d_pb, &ctx.d_out_a, &ctx.d_out_b
                };
                size_t fl_smem = (size_t)(2 * FLOW_STRIDE_T) * sizeof(double);
                if (g_drv.cuLaunchKernel(g_drv.fn_direct_f_low_64, fl_grid, 1, 1, 64, 1, 1, (unsigned int)fl_smem, nullptr, fl_arg, nullptr) != 0) return -5;
            }
            if (counts[WL_F_LOW_32] > 0) {
                if (!g_drv.fn_direct_f_low_32) return -5;
                int nfl = counts[WL_F_LOW_32];
                unsigned int fl_grid = (unsigned int)((nfl + 3) / 4);
                uint64_t wl_ptr = ctx.d_wl + (size_t)WL_F_LOW_32 * (size_t)ctx.wl_stride * sizeof(WorkItem);
                void* fl_arg[20] = {
                    &ctx.d_shells, &ctx.d_pairs, &ctx.d_prims, &ctx.d_prefix,
                    &ctx.d_cache, &ctx.d_valid, &wl_ptr, &nfl, &n, &mode,
                    &exx, &omega, &has_omega, &g_drv.d_boys_f64, &g_drv.d_boys_f32, &g_drv.d_comps6,
                    &ctx.d_pa, &ctx.d_pb, &ctx.d_out_a, &ctx.d_out_b
                };
                size_t fl_smem = (size_t)(4 * FLOW_STRIDE_T) * sizeof(float);
                if (g_drv.cuLaunchKernel(g_drv.fn_direct_f_low_32, fl_grid, 1, 1, 128, 1, 1, (unsigned int)fl_smem, nullptr, fl_arg, nullptr) != 0) return -5;
            }

            if (counts[WL_F_64] > 0) {
                if (!g_drv.fn_direct_f_64) return -5;
                int nf = counts[WL_F_64];
                unsigned int f_grid = (unsigned int)(nf < 256 ? nf : 256);
                const size_t block_f_bytes = (size_t)(84 * 84 * 13) * sizeof(double);
                size_t need_f = (size_t)f_grid * block_f_bytes;
                if (need_f > g_drv.dir_f_scratch_bytes) {
                    bool fit = false;
                    while (f_grid >= 1) {
                        need_f = (size_t)f_grid * block_f_bytes;
                        if (need_f <= g_drv.dir_f_scratch_bytes) {
                            fit = true;
                            break;
                        }
                        int budget_err = -3;
                        if (g_drv.check_budget_for_replace(need_f, g_drv.dir_f_scratch_bytes, ctx.memory_limit_bytes, &budget_err)) {
                            fit = true;
                            break;
                        }
                        if (f_grid == 1) break;
                        f_grid /= 2;
                    }
                    if (!fit) {
                        return -4;
                    }
                    if (need_f > g_drv.dir_f_scratch_bytes) {
                        if (g_drv.d_dir_f_scratch) {
                            g_drv.cuMemFree(g_drv.d_dir_f_scratch);
                            g_drv.d_dir_f_scratch = 0;
                            g_drv.dir_f_scratch_bytes = 0;
                        }
                        if (g_drv.cuMemAlloc(&g_drv.d_dir_f_scratch, need_f) != 0) {
                            g_drv.d_dir_f_scratch = 0;
                            return -4;
                        }
                        g_drv.dir_f_scratch_bytes = need_f;
                    }
                }
                uint64_t wl_ptr = ctx.d_wl + (size_t)WL_F_64 * (size_t)ctx.wl_stride * sizeof(WorkItem);
                void* f_arg[20] = {
                    &ctx.d_shells, &ctx.d_pairs, &ctx.d_prims, &ctx.d_prefix,
                    &ctx.d_cache, &ctx.d_valid, &wl_ptr, &nf, &n, &mode,
                    &exx, &omega, &has_omega, &g_drv.d_boys_f64, &g_drv.d_comps6, &g_drv.d_dir_f_scratch,
                    &ctx.d_pa, &ctx.d_pb, &ctx.d_out_a, &ctx.d_out_b
                };
                if (g_drv.cuLaunchKernel(g_drv.fn_direct_f_64, f_grid, 1, 1, 128, 1, 1, (unsigned int)(84 * 84 * sizeof(double)), nullptr, f_arg, nullptr) != 0) return -5;
            }

            if (g_drv.cuCtxSynchronize() != 0) return -5;
            if (total_ket_end > 0) {
                qi_s = qi_e;
            }
        } while (total_ket_end > 0 && qi_s < total_ket_end);

        pi_start = pi_end;
    }

    if (g_drv.cuMemcpyDtoH(h_out_a, ctx.d_out_a, mat_b) != 0) return -5;
    if ((mode == 2 || mode == 3) && g_drv.cuMemcpyDtoH(h_out_b, ctx.d_out_b, mat_b) != 0) return -5;
    if (out_stats) {
        unsigned long long raw_stats[6] = {};
        if (g_drv.cuMemcpyDtoH(raw_stats, ctx.d_stats, sizeof(raw_stats)) != 0) return -5;
        out_stats->computed_quartets = (uint64_t)raw_stats[0];
        out_stats->skipped_quartets = (uint64_t)raw_stats[1];
        out_stats->cache_hits = (uint64_t)raw_stats[2];
        out_stats->cache_misses = (uint64_t)raw_stats[3];
        out_stats->fp64_quartets = (uint64_t)raw_stats[4];
        out_stats->fp32_quartets = (uint64_t)raw_stats[5];
    }
    return 0;
#else
    return -5;
#endif
}

int calchem_cuda_direct_contract_tddft_batch(
    uint64_t direct_id,
    int b_sym,
    int b_anti,
    int do_j,
    int do_k_sym,
    int do_k_anti,
    const double* h_d_sym_packed,
    const double* h_d_anti_packed,
    const double* h_dj_env,
    const double* h_dk_env,
    int active_pairs,
    const int* h_ends,
    double j_weight,
    double k_weight,
    double omega,
    int has_omega,
    double thresh,
    double fp32_thresh,
    double* h_out_j_packed,
    double* h_out_ks_packed,
    double* h_out_ka_packed,
    DirectStatsGpu* out_stats
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (direct_id == 0 || !h_ends || active_pairs <= 0 || b_sym < 0 || b_anti < 0) return -1;
    int eff_do_j = (do_j && b_sym > 0) ? 1 : 0;
    int eff_do_ks = (do_k_sym && b_sym > 0) ? 1 : 0;
    int eff_do_ka = (do_k_anti && b_anti > 0) ? 1 : 0;
    if (!eff_do_j && !eff_do_ks && !eff_do_ka) {
        if (out_stats) memset(out_stats, 0, sizeof(DirectStatsGpu));
        return 0;
    }
    if ((eff_do_j || eff_do_ks) && !h_d_sym_packed) return -1;
    if (eff_do_ka && !h_d_anti_packed) return -1;
    if (eff_do_j && (!h_dj_env || !h_out_j_packed)) return -1;
    if (eff_do_ks && (!h_dk_env || !h_out_ks_packed)) return -1;
    if (eff_do_ka && (!h_dk_env || !h_out_ka_packed)) return -1;

#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    auto it = g_drv.direct_contexts.find(direct_id);
    if (it == g_drv.direct_contexts.end() || active_pairs > it->second.n_pairs) return -2;
    if (!g_drv.fn_direct_filter || !g_drv.fn_zero_doubles
        || !g_drv.fn_direct_cached_td
        || !g_drv.fn_direct_ssss_td_64 || !g_drv.fn_direct_ssss_td_32
        || !g_drv.fn_direct_sp_td_64 || !g_drv.fn_direct_sp_td_32
        || !g_drv.fn_direct_d_low_td_64 || !g_drv.fn_direct_d_low_td_32
        || !g_drv.fn_direct_d_td_64 || !g_drv.fn_direct_d_td_32
        || !g_drv.fn_direct_f_td_64 || !g_drv.fn_direct_f_low_td_64 || !g_drv.fn_direct_f_low_td_32) {
        return -5;
    }
    DirectContext& ctx = it->second;

    for (int pi = 0; pi < active_pairs; ++pi) {
        if (h_ends[pi] < 0 || h_ends[pi] > ctx.n_pairs) return -1;
    }

    int n = ctx.n_ao;
    int n_sh = ctx.n_shells;
    size_t nn = (size_t)n * (size_t)n;
    size_t mat_b = nn * sizeof(double);
    size_t d_b = (size_t)n_sh * (size_t)n_sh * sizeof(double);

    size_t sym_need_b    = (eff_do_j || eff_do_ks) ? ((size_t)b_sym * mat_b) : 0;
    size_t anti_need_b   = eff_do_ka ? ((size_t)b_anti * mat_b) : 0;
    size_t out_j_need_b  = eff_do_j  ? ((size_t)b_sym * mat_b) : 0;
    size_t out_ks_need_b = eff_do_ks ? ((size_t)b_sym * mat_b) : 0;
    size_t out_ka_need_b = eff_do_ka ? ((size_t)b_anti * mat_b) : 0;

    size_t will_free = 0;
    size_t alloc_needed = 0;
    if (sym_need_b > ctx.td_sym_cap_bytes) { will_free += ctx.td_sym_cap_bytes; alloc_needed += sym_need_b; }
    if (anti_need_b > ctx.td_anti_cap_bytes) { will_free += ctx.td_anti_cap_bytes; alloc_needed += anti_need_b; }
    if (out_j_need_b > ctx.td_out_j_cap_bytes) { will_free += ctx.td_out_j_cap_bytes; alloc_needed += out_j_need_b; }
    if (out_ks_need_b > ctx.td_out_ks_cap_bytes) { will_free += ctx.td_out_ks_cap_bytes; alloc_needed += out_ks_need_b; }
    if (out_ka_need_b > ctx.td_out_ka_cap_bytes) { will_free += ctx.td_out_ka_cap_bytes; alloc_needed += out_ka_need_b; }

    if (alloc_needed > 0) {
        int budget_err = -3;
        if (!g_drv.check_budget_for_replace(alloc_needed, will_free, ctx.memory_limit_bytes, &budget_err)) {
            return budget_err;
        }
        auto ensure_buf = [&](uint64_t& ptr, size_t& cap, size_t need) -> bool {
            if (need <= cap) return true;
            if (ptr) {
                g_drv.cuMemFree(ptr);
                ptr = 0;
                cap = 0;
            }
            if (g_drv.cuMemAlloc(&ptr, need) != 0) {
                ptr = 0;
                cap = 0;
                return false;
            }
            cap = need;
            return true;
        };
        if (!ensure_buf(ctx.d_td_sym, ctx.td_sym_cap_bytes, sym_need_b)
            || !ensure_buf(ctx.d_td_anti, ctx.td_anti_cap_bytes, anti_need_b)
            || !ensure_buf(ctx.d_td_out_j, ctx.td_out_j_cap_bytes, out_j_need_b)
            || !ensure_buf(ctx.d_td_out_ks, ctx.td_out_ks_cap_bytes, out_ks_need_b)
            || !ensure_buf(ctx.d_td_out_ka, ctx.td_out_ka_cap_bytes, out_ka_need_b)) {
            ctx.free_td_scratch(g_drv.cuMemFree);
            return -4;
        }
    }

    if (sym_need_b > 0 && g_drv.cuMemcpyHtoD(ctx.d_td_sym, h_d_sym_packed, sym_need_b) != 0) return -5;
    if (anti_need_b > 0 && g_drv.cuMemcpyHtoD(ctx.d_td_anti, h_d_anti_packed, anti_need_b) != 0) return -5;
    if (eff_do_j && g_drv.cuMemcpyHtoD(ctx.d_dt, h_dj_env, d_b) != 0) return -5;
    if ((eff_do_ks || eff_do_ka) && g_drv.cuMemcpyHtoD(ctx.d_da, h_dk_env, d_b) != 0) return -5;
    if (g_drv.cuMemcpyHtoD(ctx.d_ends, h_ends, (size_t)active_pairs * sizeof(int)) != 0) return -5;

    const unsigned int z_block = 256;
    if (eff_do_j) {
        size_t len = (size_t)b_sym * nn;
        unsigned int z_grid = (unsigned int)((len + z_block - 1) / z_block);
        void* z_p[2] = { &ctx.d_td_out_j, &len };
        if (g_drv.cuLaunchKernel(g_drv.fn_zero_doubles, z_grid, 1, 1, z_block, 1, 1, 0, nullptr, z_p, nullptr) != 0) return -5;
    }
    if (eff_do_ks) {
        size_t len = (size_t)b_sym * nn;
        unsigned int z_grid = (unsigned int)((len + z_block - 1) / z_block);
        void* z_p[2] = { &ctx.d_td_out_ks, &len };
        if (g_drv.cuLaunchKernel(g_drv.fn_zero_doubles, z_grid, 1, 1, z_block, 1, 1, 0, nullptr, z_p, nullptr) != 0) return -5;
    }
    if (eff_do_ka) {
        size_t len = (size_t)b_anti * nn;
        unsigned int z_grid = (unsigned int)((len + z_block - 1) / z_block);
        void* z_p[2] = { &ctx.d_td_out_ka, &len };
        if (g_drv.cuLaunchKernel(g_drv.fn_zero_doubles, z_grid, 1, 1, z_block, 1, 1, 0, nullptr, z_p, nullptr) != 0) return -5;
    }
    if (g_drv.cuMemsetD8(ctx.d_stats, 0, 6 * sizeof(unsigned long long)) != 0) return -5;

    int mode_td = 4;
    double filt_jw = eff_do_j ? j_weight : 0.0;
    double filt_kw = (eff_do_ks || eff_do_ka) ? k_weight : 0.0;
    int eff_b_sym = (eff_do_j || eff_do_ks) ? b_sym : 0;
    int eff_b_anti = eff_do_ka ? b_anti : 0;

    int pi_start = 0;
    while (pi_start < active_pairs) {
        uint64_t chunk_sum = 0;
        int pi_end = pi_start;
        while (pi_end < active_pairs) {
            uint64_t e = (uint64_t)(h_ends[pi_end] > 0 ? h_ends[pi_end] : 0);
            if (pi_end > pi_start && chunk_sum + e > (uint64_t)ctx.wl_stride) break;
            chunk_sum += e;
            pi_end++;
            if (chunk_sum > (uint64_t)ctx.wl_stride) break;
        }
        int n_act = pi_end - pi_start;
        if (chunk_sum == 0) {
            pi_start = pi_end;
            continue;
        }

        int total_ket_end = (n_act == 1 && chunk_sum > (uint64_t)ctx.wl_stride) ? (int)chunk_sum : -1;
        int qi_s = 0;
        do {
            int qi_e = -1;
            if (total_ket_end > 0) {
                int64_t next_e = (int64_t)qi_s + (int64_t)ctx.wl_stride;
                qi_e = (next_e < (int64_t)total_ket_end) ? (int)next_e : total_ket_end;
            }

            if (g_drv.cuMemsetD8(ctx.d_wl_counts, 0, NUM_WL_BUCKETS * sizeof(int)) != 0) return -5;
            void* f_params[22] = {
                &ctx.d_shells, &ctx.d_pairs, &ctx.d_ends,
                &ctx.d_dt, &ctx.d_da, &ctx.d_db,
                &ctx.d_valid, &ctx.d_wl, &ctx.wl_stride,
                &ctx.d_wl_counts, &ctx.d_stats,
                &pi_start, &n_act, &n_sh, &mode_td, &filt_jw, &has_omega, &thresh, &fp32_thresh,
                &qi_s, &qi_e, &filt_kw
            };
            if (g_drv.cuLaunchKernel(g_drv.fn_direct_filter, (unsigned int)n_act, 1, 1, 128, 1, 1, 0, nullptr, f_params, nullptr) != 0
                || g_drv.cuCtxSynchronize() != 0) {
                return -5;
            }
            int counts[NUM_WL_BUCKETS] = {};
            if (g_drv.cuMemcpyDtoH(counts, ctx.d_wl_counts, sizeof(counts)) != 0) return -5;

            if (counts[WL_HIT] > 0) {
                int nh = counts[WL_HIT];
                uint64_t wl_ptr = ctx.d_wl + (size_t)WL_HIT * (size_t)ctx.wl_stride * sizeof(WorkItem);
                const unsigned int blk = 128; // 4 warps
                unsigned int grd = ((unsigned int)nh + 3) / 4;
                void* p_hit[17] = {
                    &ctx.d_shells, &ctx.d_pairs, &ctx.d_prefix,
                    &ctx.d_cache, &wl_ptr, &nh, &n,
                    &eff_b_sym, &eff_b_anti, &eff_do_j, &eff_do_ks, &eff_do_ka,
                    &ctx.d_td_sym, &ctx.d_td_anti,
                    &ctx.d_td_out_j, &ctx.d_td_out_ks, &ctx.d_td_out_ka
                };
                if (g_drv.cuLaunchKernel(g_drv.fn_direct_cached_td, grd, 1, 1, blk, 1, 1, 0, nullptr, p_hit, nullptr) != 0) return -5;
            }

            auto launch_td_bucket = [&](int b_idx, void* fn, int items_per_blk, int blk_threads, size_t dyn_smem) -> int {
                int cnt = counts[b_idx];
                if (cnt <= 0) return 0;
                if (!fn) return -5;
                uint64_t wl_ptr = ctx.d_wl + (size_t)b_idx * (size_t)ctx.wl_stride * sizeof(WorkItem);
                unsigned int grd = (unsigned int)((cnt + items_per_blk - 1) / items_per_blk);
                void* params[23] = {
                    &ctx.d_shells, &ctx.d_pairs, &ctx.d_prims, &ctx.d_prefix,
                    &ctx.d_cache, &ctx.d_valid, &wl_ptr, &cnt, &n,
                    &eff_b_sym, &eff_b_anti, &eff_do_j, &eff_do_ks, &eff_do_ka,
                    &omega, &has_omega, &g_drv.d_boys_f64, &g_drv.d_boys_f32,
                    &ctx.d_td_sym, &ctx.d_td_anti,
                    &ctx.d_td_out_j, &ctx.d_td_out_ks, &ctx.d_td_out_ka
                };
                return (g_drv.cuLaunchKernel(fn, grd, 1, 1, (unsigned int)blk_threads, 1, 1, (unsigned int)dyn_smem, nullptr, params, nullptr) == 0) ? 0 : -5;
            };

            if (launch_td_bucket(WL_SSSS_64, g_drv.fn_direct_ssss_td_64, 128, 128, 0) != 0) return -5;
            if (launch_td_bucket(WL_SSSS_32, g_drv.fn_direct_ssss_td_32, 128, 128, 0) != 0) return -5;
            if (launch_td_bucket(WL_SP_64, g_drv.fn_direct_sp_td_64, 128, 128, 0) != 0) return -5;
            if (launch_td_bucket(WL_SP_32, g_drv.fn_direct_sp_td_32, 128, 128, 0) != 0) return -5;
            if (launch_td_bucket(WL_D_LOW_64, g_drv.fn_direct_d_low_td_64, 4, 128, (size_t)(4 * DLOW_STRIDE_T) * sizeof(double)) != 0) return -5;
            if (launch_td_bucket(WL_D_LOW_32, g_drv.fn_direct_d_low_td_32, 4, 128, (size_t)(4 * DLOW_STRIDE_T) * sizeof(float)) != 0) return -5;
            if (launch_td_bucket(WL_D_64, g_drv.fn_direct_d_td_64, 1, 32, (size_t)(1 * DWARP_STRIDE_T) * sizeof(double)) != 0) return -5;
            if (launch_td_bucket(WL_D_32, g_drv.fn_direct_d_td_32, 2, 64, (size_t)(2 * DWARP_STRIDE_T) * sizeof(float)) != 0) return -5;

            if (counts[WL_F_LOW_64] > 0) {
                if (!g_drv.fn_direct_f_low_td_64) return -5;
                int nfl = counts[WL_F_LOW_64];
                unsigned int fl_grid = (unsigned int)((nfl + 1) / 2);
                uint64_t wl_ptr = ctx.d_wl + (size_t)WL_F_LOW_64 * (size_t)ctx.wl_stride * sizeof(WorkItem);
                void* fl_arg[24] = {
                    &ctx.d_shells, &ctx.d_pairs, &ctx.d_prims, &ctx.d_prefix,
                    &ctx.d_cache, &ctx.d_valid, &wl_ptr, &nfl, &n,
                    &eff_b_sym, &eff_b_anti, &eff_do_j, &eff_do_ks, &eff_do_ka,
                    &omega, &has_omega, &g_drv.d_boys_f64, &g_drv.d_boys_f32, &g_drv.d_comps6,
                    &ctx.d_td_sym, &ctx.d_td_anti,
                    &ctx.d_td_out_j, &ctx.d_td_out_ks, &ctx.d_td_out_ka
                };
                size_t fl_smem = (size_t)(2 * FLOW_STRIDE_T) * sizeof(double);
                if (g_drv.cuLaunchKernel(g_drv.fn_direct_f_low_td_64, fl_grid, 1, 1, 64, 1, 1, (unsigned int)fl_smem, nullptr, fl_arg, nullptr) != 0) return -5;
            }
            if (counts[WL_F_LOW_32] > 0) {
                if (!g_drv.fn_direct_f_low_td_32) return -5;
                int nfl = counts[WL_F_LOW_32];
                unsigned int fl_grid = (unsigned int)((nfl + 3) / 4);
                uint64_t wl_ptr = ctx.d_wl + (size_t)WL_F_LOW_32 * (size_t)ctx.wl_stride * sizeof(WorkItem);
                void* fl_arg[24] = {
                    &ctx.d_shells, &ctx.d_pairs, &ctx.d_prims, &ctx.d_prefix,
                    &ctx.d_cache, &ctx.d_valid, &wl_ptr, &nfl, &n,
                    &eff_b_sym, &eff_b_anti, &eff_do_j, &eff_do_ks, &eff_do_ka,
                    &omega, &has_omega, &g_drv.d_boys_f64, &g_drv.d_boys_f32, &g_drv.d_comps6,
                    &ctx.d_td_sym, &ctx.d_td_anti,
                    &ctx.d_td_out_j, &ctx.d_td_out_ks, &ctx.d_td_out_ka
                };
                size_t fl_smem = (size_t)(4 * FLOW_STRIDE_T) * sizeof(float);
                if (g_drv.cuLaunchKernel(g_drv.fn_direct_f_low_td_32, fl_grid, 1, 1, 128, 1, 1, (unsigned int)fl_smem, nullptr, fl_arg, nullptr) != 0) return -5;
            }

            if (counts[WL_F_64] > 0) {
                int nf = counts[WL_F_64];
                unsigned int f_grid = (unsigned int)(nf < 256 ? nf : 256);
                const size_t block_f_bytes = (size_t)(84 * 84 * 13) * sizeof(double);
                size_t need_f = (size_t)f_grid * block_f_bytes;
                if (need_f > g_drv.dir_f_scratch_bytes) {
                    bool fit = false;
                    while (f_grid >= 1) {
                        need_f = (size_t)f_grid * block_f_bytes;
                        if (need_f <= g_drv.dir_f_scratch_bytes) {
                            fit = true;
                            break;
                        }
                        int budget_err = -3;
                        if (g_drv.check_budget_for_replace(need_f, g_drv.dir_f_scratch_bytes, ctx.memory_limit_bytes, &budget_err)) {
                            fit = true;
                            break;
                        }
                        if (f_grid == 1) break;
                        f_grid /= 2;
                    }
                    if (!fit) {
                        return -4;
                    }
                    if (need_f > g_drv.dir_f_scratch_bytes) {
                        if (g_drv.d_dir_f_scratch) {
                            g_drv.cuMemFree(g_drv.d_dir_f_scratch);
                            g_drv.d_dir_f_scratch = 0;
                            g_drv.dir_f_scratch_bytes = 0;
                        }
                        if (g_drv.cuMemAlloc(&g_drv.d_dir_f_scratch, need_f) != 0) {
                            g_drv.d_dir_f_scratch = 0;
                            return -4;
                        }
                        g_drv.dir_f_scratch_bytes = need_f;
                    }
                }
                uint64_t wl_ptr = ctx.d_wl + (size_t)WL_F_64 * (size_t)ctx.wl_stride * sizeof(WorkItem);
                void* f_arg[24] = {
                    &ctx.d_shells, &ctx.d_pairs, &ctx.d_prims, &ctx.d_prefix,
                    &ctx.d_cache, &ctx.d_valid, &wl_ptr, &nf, &n,
                    &eff_b_sym, &eff_b_anti, &eff_do_j, &eff_do_ks, &eff_do_ka,
                    &omega, &has_omega, &g_drv.d_boys_f64, &g_drv.d_comps6, &g_drv.d_dir_f_scratch,
                    &ctx.d_td_sym, &ctx.d_td_anti,
                    &ctx.d_td_out_j, &ctx.d_td_out_ks, &ctx.d_td_out_ka
                };
                if (g_drv.cuLaunchKernel(g_drv.fn_direct_f_td_64, f_grid, 1, 1, 128, 1, 1, (unsigned int)(84 * 84 * sizeof(double)), nullptr, f_arg, nullptr) != 0) return -5;
            }

            if (g_drv.cuCtxSynchronize() != 0) return -5;
            if (total_ket_end > 0) {
                qi_s = qi_e;
            }
        } while (total_ket_end > 0 && qi_s < total_ket_end);

        pi_start = pi_end;
    }

    if (eff_do_j && g_drv.cuMemcpyDtoH(h_out_j_packed, ctx.d_td_out_j, out_j_need_b) != 0) return -5;
    if (eff_do_ks && g_drv.cuMemcpyDtoH(h_out_ks_packed, ctx.d_td_out_ks, out_ks_need_b) != 0) return -5;
    if (eff_do_ka && g_drv.cuMemcpyDtoH(h_out_ka_packed, ctx.d_td_out_ka, out_ka_need_b) != 0) return -5;
    if (out_stats) {
        unsigned long long raw_stats[6] = {};
        if (g_drv.cuMemcpyDtoH(raw_stats, ctx.d_stats, sizeof(raw_stats)) != 0) return -5;
        out_stats->computed_quartets = (uint64_t)raw_stats[0];
        out_stats->skipped_quartets = (uint64_t)raw_stats[1];
        out_stats->cache_hits = (uint64_t)raw_stats[2];
        out_stats->cache_misses = (uint64_t)raw_stats[3];
        out_stats->fp64_quartets = (uint64_t)raw_stats[4];
        out_stats->fp32_quartets = (uint64_t)raw_stats[5];
    }
    return 0;
#else
    return -5;
#endif
}

int calchem_cuda_direct_release(uint64_t direct_id) {
    std::lock_guard<std::mutex> lock(rij_mutex);
#ifdef _WIN32
    if (direct_id != 0) {
        auto it = g_drv.direct_contexts.find(direct_id);
        if (it != g_drv.direct_contexts.end()) {
            it->second.free_all(g_drv.cuMemFree);
            g_drv.direct_contexts.erase(it);
        }
        if (g_drv.direct_contexts.empty() && g_drv.d_dir_f_scratch) {
            g_drv.cuMemFree(g_drv.d_dir_f_scratch);
            g_drv.d_dir_f_scratch = 0;
            g_drv.dir_f_scratch_bytes = 0;
        }
    }
    return 0;
#else
    (void)direct_id;
    return 0;
#endif
}

static int vxc_grad_force_impl(
    uint64_t grid_id,
    const double* h_pa,
    const double* h_pb,
    int is_rks,
    const double* h_wxc_in,
    double* h_grad_out,
    int n_pts,
    int n_ao,
    int n_atoms,
    size_t memory_limit_bytes,
    bool is_mgga
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (grid_id == 0 || !h_pa || (!is_rks && !h_pb) || !h_wxc_in || !h_grad_out
        || n_pts <= 0 || n_ao <= 0 || n_atoms <= 0) {
        return -1;
    }
#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    void* fn_force = is_mgga ? g_drv.fn_vxc_grad_force_mgga : g_drv.fn_vxc_grad_force;
    if (!g_drv.ensure_kernels() || !fn_force || !g_drv.fn_zero_doubles) return -5;
    auto it = g_drv.vxc_grids.find(grid_id);
    if (it == g_drv.vxc_grids.end() || it->second.n_pts != n_pts || it->second.n_ao != n_ao) return -2;
    VxcGridEntry& entry = it->second;

    size_t stride = is_mgga ? 10 : 8;
    size_t nn = 0, mat_b = 0, pts_wxc = 0, wxc_b = 0, grad_len = 0, grad_b = 0, tmp_req = 0;
    if (!safe_mul_sz((size_t)n_ao, (size_t)n_ao, &nn)
        || !safe_mul_sz(nn, sizeof(double), &mat_b)
        || !safe_mul_sz((size_t)n_pts, stride, &pts_wxc)
        || !safe_mul_sz(pts_wxc, sizeof(double), &wxc_b)
        || !safe_mul_sz((size_t)n_atoms, 3, &grad_len)
        || !safe_mul_sz(grad_len, sizeof(double), &grad_b)
        || !safe_add_sz(is_rks ? 0 : mat_b, wxc_b, &tmp_req)
        || !safe_add_sz(tmp_req, grad_b, &tmp_req)) {
        return -2;
    }

    int budget_err = -3;
    if (!g_drv.check_budget_and_free(tmp_req, memory_limit_bytes, &budget_err)) return budget_err;

    struct Guard {
        uint64_t d_pb = 0, d_wxc = 0, d_grad = 0;
        ~Guard() {
            if (g_drv.cuMemFree) {
                if (d_pb) g_drv.cuMemFree(d_pb);
                if (d_wxc) g_drv.cuMemFree(d_wxc);
                if (d_grad) g_drv.cuMemFree(d_grad);
            }
            g_drv.transient_grad_bytes = 0;
        }
    } g;

    if ((!is_rks && g_drv.cuMemAlloc(&g.d_pb, mat_b) != 0)
        || g_drv.cuMemAlloc(&g.d_wxc, wxc_b) != 0
        || g_drv.cuMemAlloc(&g.d_grad, grad_b) != 0) {
        return -4;
    }
    g_drv.transient_grad_bytes = tmp_req;

    if (g_drv.cuMemcpyHtoD(entry.d_p, h_pa, mat_b) != 0
        || (!is_rks && g_drv.cuMemcpyHtoD(g.d_pb, h_pb, mat_b) != 0)
        || g_drv.cuMemcpyHtoD(g.d_wxc, h_wxc_in, wxc_b) != 0) {
        return -5;
    }

    const unsigned int z_block = 256;
    unsigned int z_grid = (unsigned int)((grad_len + z_block - 1) / z_block);
    void* z_p[2] = { &g.d_grad, &grad_len };
    if (g_drv.cuLaunchKernel(g_drv.fn_zero_doubles, z_grid, 1, 1, z_block, 1, 1, 0, nullptr, z_p, nullptr) != 0) {
        return -5;
    }

    uint64_t pb_ptr = is_rks ? entry.d_p : g.d_pb;
    const unsigned int block = 128;
    unsigned int grid = ((unsigned int)n_pts + block - 1) / block;
    void* params[13] = {
        &entry.d_shells, &entry.d_prims, &entry.d_comps,
        &entry.d_pts, &entry.d_cand_off, &entry.d_cand_sh,
        &entry.d_p, &pb_ptr, &g.d_wxc, &g.d_grad,
        &n_pts, &n_ao, &is_rks
    };
    if (g_drv.cuLaunchKernel(fn_force, grid, 1, 1, block, 1, 1, 0, nullptr, params, nullptr) != 0
        || g_drv.cuCtxSynchronize() != 0) {
        return -5;
    }
    return (g_drv.cuMemcpyDtoH(h_grad_out, g.d_grad, grad_b) == 0) ? 0 : -5;
#else
    (void)is_mgga;
    return -5;
#endif
}

int calchem_cuda_vxc_grad_force(
    uint64_t grid_id,
    const double* h_pa,
    const double* h_pb,
    int is_rks,
    const double* h_wxc_in,
    double* h_grad_out,
    int n_pts,
    int n_ao,
    int n_atoms,
    size_t memory_limit_bytes
) {
    return vxc_grad_force_impl(
        grid_id, h_pa, h_pb, is_rks, h_wxc_in, h_grad_out,
        n_pts, n_ao, n_atoms, memory_limit_bytes, false
    );
}

int calchem_cuda_vxc_grad_force_mgga(
    uint64_t grid_id,
    const double* h_pa,
    const double* h_pb,
    int is_rks,
    const double* h_wxc_in,
    double* h_grad_out,
    int n_pts,
    int n_ao,
    int n_atoms,
    size_t memory_limit_bytes
) {
    return vxc_grad_force_impl(
        grid_id, h_pa, h_pb, is_rks, h_wxc_in, h_grad_out,
        n_pts, n_ao, n_atoms, memory_limit_bytes, true
    );
}

int calchem_cuda_rij_grad_v(
    const Grad3cAuxShellGpu* h_aux_shells,
    int n_aux_shells,
    const Grad3cAuxPrimGpu* h_aux_prims,
    int n_aux_prims,
    const Grad3cShellPairGpu* h_shell_pairs,
    int n_shell_pairs,
    const Grad3cPrimPairGpu* h_prim_pairs,
    int n_prim_pairs,
    const double* h_p_mat,
    double* h_v_out,
    int n_aux,
    int n_ao,
    size_t memory_limit_bytes
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (!h_aux_shells || !h_aux_prims || !h_shell_pairs || !h_prim_pairs || !h_p_mat || !h_v_out
        || n_aux_shells <= 0 || n_aux_prims <= 0 || n_shell_pairs <= 0 || n_prim_pairs <= 0
        || n_aux <= 0 || n_ao <= 0) {
        return -1;
    }
#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    if (!g_drv.ensure_kernels() || !g_drv.fn_rij_grad_v || !g_drv.fn_zero_doubles) return -5;

    size_t ash_b = 0, apr_b = 0, sp_b = 0, pp_b = 0, nn = 0, p_b = 0, v_b = 0, total_req = 0;
    size_t v_len = (size_t)n_aux;
    if (!safe_mul_sz((size_t)n_aux_shells, sizeof(Grad3cAuxShellGpu), &ash_b)
        || !safe_mul_sz((size_t)n_aux_prims, sizeof(Grad3cAuxPrimGpu), &apr_b)
        || !safe_mul_sz((size_t)n_shell_pairs, sizeof(Grad3cShellPairGpu), &sp_b)
        || !safe_mul_sz((size_t)n_prim_pairs, sizeof(Grad3cPrimPairGpu), &pp_b)
        || !safe_mul_sz((size_t)n_ao, (size_t)n_ao, &nn)
        || !safe_mul_sz(nn, sizeof(double), &p_b)
        || !safe_mul_sz(v_len, sizeof(double), &v_b)
        || !safe_add_sz(ash_b, apr_b, &total_req)
        || !safe_add_sz(total_req, sp_b, &total_req)
        || !safe_add_sz(total_req, pp_b, &total_req)
        || !safe_add_sz(total_req, p_b, &total_req)
        || !safe_add_sz(total_req, v_b, &total_req)) {
        return -2;
    }

    int budget_err = -3;
    if (!g_drv.check_budget_and_free(total_req, memory_limit_bytes, &budget_err)) {
        return budget_err;
    }

    struct Guard {
        uint64_t d_ash = 0, d_apr = 0, d_sp = 0, d_pp = 0, d_p = 0, d_v = 0;
        ~Guard() {
            if (g_drv.cuMemFree) {
                if (d_ash) g_drv.cuMemFree(d_ash);
                if (d_apr) g_drv.cuMemFree(d_apr);
                if (d_sp)  g_drv.cuMemFree(d_sp);
                if (d_pp)  g_drv.cuMemFree(d_pp);
                if (d_p)   g_drv.cuMemFree(d_p);
                if (d_v)   g_drv.cuMemFree(d_v);
            }
            g_drv.transient_grad_bytes = 0;
        }
    } g;

    if (g_drv.cuMemAlloc(&g.d_ash, ash_b) != 0
        || g_drv.cuMemAlloc(&g.d_apr, apr_b) != 0
        || g_drv.cuMemAlloc(&g.d_sp, sp_b) != 0
        || g_drv.cuMemAlloc(&g.d_pp, pp_b) != 0
        || g_drv.cuMemAlloc(&g.d_p, p_b) != 0
        || g_drv.cuMemAlloc(&g.d_v, v_b) != 0) {
        return -4;
    }
    g_drv.transient_grad_bytes = total_req;

    if (g_drv.cuMemcpyHtoD(g.d_ash, h_aux_shells, ash_b) != 0
        || g_drv.cuMemcpyHtoD(g.d_apr, h_aux_prims, apr_b) != 0
        || g_drv.cuMemcpyHtoD(g.d_sp, h_shell_pairs, sp_b) != 0
        || g_drv.cuMemcpyHtoD(g.d_pp, h_prim_pairs, pp_b) != 0
        || g_drv.cuMemcpyHtoD(g.d_p, h_p_mat, p_b) != 0) {
        return -5;
    }

    const unsigned int z_block = 256;
    unsigned int z_grid = (unsigned int)((v_len + z_block - 1) / z_block);
    void* z_p[2] = { &g.d_v, &v_len };
    if (g_drv.cuLaunchKernel(g_drv.fn_zero_doubles, z_grid, 1, 1, z_block, 1, 1, 0, nullptr, z_p, nullptr) != 0) {
        return -5;
    }

    const unsigned int block = 64;
    unsigned int grid_x = ((unsigned int)n_shell_pairs + block - 1) / block;
    unsigned int grid_y = (unsigned int)n_aux_shells;
    void* params[9] = {
        &g.d_ash, &g.d_apr, &g.d_sp, &g.d_pp, &g.d_p, &g.d_v,
        &n_aux_shells, &n_shell_pairs, &n_ao
    };
    if (g_drv.cuLaunchKernel(g_drv.fn_rij_grad_v, grid_x, grid_y, 1, block, 1, 1, 0, nullptr, params, nullptr) != 0
        || g_drv.cuCtxSynchronize() != 0) {
        return -5;
    }
    return (g_drv.cuMemcpyDtoH(h_v_out, g.d_v, v_b) == 0) ? 0 : -5;
#else
    return -5;
#endif
}

int calchem_cuda_rij_grad_3c(
    const Grad3cAuxShellGpu* h_aux_shells,
    int n_aux_shells,
    const Grad3cAuxPrimGpu* h_aux_prims,
    int n_aux_prims,
    const Grad3cShellPairGpu* h_shell_pairs,
    int n_shell_pairs,
    const Grad3cPrimPairGpu* h_prim_pairs,
    int n_prim_pairs,
    const double* h_x_vec,
    const double* h_p_mat,
    double* h_grad_out,
    int n_aux,
    int n_ao,
    int n_atoms,
    size_t memory_limit_bytes
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (!h_aux_shells || !h_aux_prims || !h_shell_pairs || !h_prim_pairs || !h_x_vec || !h_p_mat || !h_grad_out
        || n_aux_shells <= 0 || n_aux_prims <= 0 || n_shell_pairs <= 0 || n_prim_pairs <= 0
        || n_aux <= 0 || n_ao <= 0 || n_atoms <= 0) {
        return -1;
    }
#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    if (!g_drv.ensure_kernels() || !g_drv.fn_rij_grad_3c || !g_drv.fn_zero_doubles) return -5;

    size_t ash_b = 0, apr_b = 0, sp_b = 0, pp_b = 0, x_b = 0, nn = 0, p_b = 0, grad_len = 0, grad_b = 0, total_req = 0;
    if (!safe_mul_sz((size_t)n_aux_shells, sizeof(Grad3cAuxShellGpu), &ash_b)
        || !safe_mul_sz((size_t)n_aux_prims, sizeof(Grad3cAuxPrimGpu), &apr_b)
        || !safe_mul_sz((size_t)n_shell_pairs, sizeof(Grad3cShellPairGpu), &sp_b)
        || !safe_mul_sz((size_t)n_prim_pairs, sizeof(Grad3cPrimPairGpu), &pp_b)
        || !safe_mul_sz((size_t)n_aux, sizeof(double), &x_b)
        || !safe_mul_sz((size_t)n_ao, (size_t)n_ao, &nn)
        || !safe_mul_sz(nn, sizeof(double), &p_b)
        || !safe_mul_sz((size_t)n_atoms, 3, &grad_len)
        || !safe_mul_sz(grad_len, sizeof(double), &grad_b)
        || !safe_add_sz(ash_b, apr_b, &total_req)
        || !safe_add_sz(total_req, sp_b, &total_req)
        || !safe_add_sz(total_req, pp_b, &total_req)
        || !safe_add_sz(total_req, x_b, &total_req)
        || !safe_add_sz(total_req, p_b, &total_req)
        || !safe_add_sz(total_req, grad_b, &total_req)) {
        return -2;
    }

    int budget_err = -3;
    if (!g_drv.check_budget_and_free(total_req, memory_limit_bytes, &budget_err)) {
        return budget_err;
    }

    struct Guard {
        uint64_t d_ash = 0, d_apr = 0, d_sp = 0, d_pp = 0, d_x = 0, d_p = 0, d_grad = 0;
        ~Guard() {
            if (g_drv.cuMemFree) {
                if (d_ash)  g_drv.cuMemFree(d_ash);
                if (d_apr)  g_drv.cuMemFree(d_apr);
                if (d_sp)   g_drv.cuMemFree(d_sp);
                if (d_pp)   g_drv.cuMemFree(d_pp);
                if (d_x)    g_drv.cuMemFree(d_x);
                if (d_p)    g_drv.cuMemFree(d_p);
                if (d_grad) g_drv.cuMemFree(d_grad);
            }
            g_drv.transient_grad_bytes = 0;
        }
    } g;

    if (g_drv.cuMemAlloc(&g.d_ash, ash_b) != 0
        || g_drv.cuMemAlloc(&g.d_apr, apr_b) != 0
        || g_drv.cuMemAlloc(&g.d_sp, sp_b) != 0
        || g_drv.cuMemAlloc(&g.d_pp, pp_b) != 0
        || g_drv.cuMemAlloc(&g.d_x, x_b) != 0
        || g_drv.cuMemAlloc(&g.d_p, p_b) != 0
        || g_drv.cuMemAlloc(&g.d_grad, grad_b) != 0) {
        return -4;
    }
    g_drv.transient_grad_bytes = total_req;

    if (g_drv.cuMemcpyHtoD(g.d_ash, h_aux_shells, ash_b) != 0
        || g_drv.cuMemcpyHtoD(g.d_apr, h_aux_prims, apr_b) != 0
        || g_drv.cuMemcpyHtoD(g.d_sp, h_shell_pairs, sp_b) != 0
        || g_drv.cuMemcpyHtoD(g.d_pp, h_prim_pairs, pp_b) != 0
        || g_drv.cuMemcpyHtoD(g.d_x, h_x_vec, x_b) != 0
        || g_drv.cuMemcpyHtoD(g.d_p, h_p_mat, p_b) != 0) {
        return -5;
    }

    const unsigned int z_block = 256;
    unsigned int z_grid = (unsigned int)((grad_len + z_block - 1) / z_block);
    void* z_p[2] = { &g.d_grad, &grad_len };
    if (g_drv.cuLaunchKernel(g_drv.fn_zero_doubles, z_grid, 1, 1, z_block, 1, 1, 0, nullptr, z_p, nullptr) != 0) {
        return -5;
    }

    const unsigned int block = 64; // 2 warps per block
    unsigned int grid_x = ((unsigned int)n_shell_pairs + 1) / 2;
    unsigned int grid_y = (unsigned int)n_aux_shells;
    void* params[11] = {
        &g.d_ash, &g.d_apr, &g.d_sp, &g.d_pp, &g_drv.d_comps6,
        &g.d_x, &g.d_p, &g.d_grad,
        &n_aux_shells, &n_shell_pairs, &n_ao
    };
    if (g_drv.cuLaunchKernel(g_drv.fn_rij_grad_3c, grid_x, grid_y, 1, block, 1, 1, 0, nullptr, params, nullptr) != 0
        || g_drv.cuCtxSynchronize() != 0) {
        return -5;
    }
    return (g_drv.cuMemcpyDtoH(h_grad_out, g.d_grad, grad_b) == 0) ? 0 : -5;
#else
    return -5;
#endif
}

int calchem_cuda_grad4c_contract(
    const Grad4cShellGpu* h_shells,
    int n_shells,
    const Grad4cShellPairGpu* h_pairs,
    int n_pairs,
    const Grad4cPrimPairGpu* h_prims,
    int n_prims,
    const double* h_pt,
    const double* h_pa,
    const double* h_pb,
    const double* h_d_tot_max,
    const double* h_d_spin_max,
    const int* h_ends,
    int n_ao,
    int n_atoms,
    int do_coul,
    double exx,
    double omega,
    int has_omega,
    double thresh,
    double* h_grad_out,
    size_t memory_limit_bytes
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (!h_shells || !h_pairs || !h_prims || !h_pt || !h_pa || !h_pb
        || !h_d_tot_max || !h_d_spin_max || !h_ends || !h_grad_out
        || n_shells <= 0 || n_pairs <= 0 || n_prims <= 0
        || n_ao <= 0 || n_atoms <= 0) {
        return -1;
    }
    for (int pi = 0; pi < n_pairs; ++pi) {
        if (h_ends[pi] < 0 || h_ends[pi] > n_pairs) return -1;
    }
#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    if (!g_drv.ensure_kernels() || !g_drv.fn_grad4c_filter || !g_drv.fn_grad4c_ssss
        || !g_drv.fn_grad4c_sp || !g_drv.fn_grad4c_sp_f32
        || !g_drv.fn_grad4c_d || !g_drv.fn_grad4c_d_f32 || !g_drv.fn_grad4c_f
        || !g_drv.fn_zero_doubles) {
        return -5;
    }

    size_t sh_b = 0, pr_b = 0, pp_b = 0, nn = 0, mat_b = 0, mat3_b = 0;
    size_t ss = 0, d_b = 0, d2_b = 0, end_b = 0, grad_len = 0, grad_b = 0, cnt_b = 0;
    if (!safe_mul_sz((size_t)n_shells, sizeof(Grad4cShellGpu), &sh_b)
        || !safe_mul_sz((size_t)n_pairs, sizeof(Grad4cShellPairGpu), &pr_b)
        || !safe_mul_sz((size_t)n_prims, sizeof(Grad4cPrimPairGpu), &pp_b)
        || !safe_mul_sz((size_t)n_ao, (size_t)n_ao, &nn)
        || !safe_mul_sz(nn, sizeof(double), &mat_b)
        || !safe_mul_sz(3, mat_b, &mat3_b)
        || !safe_mul_sz((size_t)n_shells, (size_t)n_shells, &ss)
        || !safe_mul_sz(ss, sizeof(double), &d_b)
        || !safe_mul_sz(2, d_b, &d2_b)
        || !safe_mul_sz((size_t)n_pairs, sizeof(int), &end_b)
        || !safe_mul_sz((size_t)n_atoms, 3, &grad_len)
        || !safe_mul_sz(grad_len, sizeof(double), &grad_b)
        || !safe_mul_sz((size_t)NUM_GRAD_WL_BUCKETS, sizeof(int), &cnt_b)) {
        return -2;
    }

    uint32_t wl_stride = 2000000u;
    if ((size_t)n_pairs <= 65536u) {
        size_t max_pairs_cand = (size_t)n_pairs * (size_t)(n_pairs + 1) / 2;
        if (max_pairs_cand < (size_t)wl_stride) {
            wl_stride = (uint32_t)(max_pairs_cand > 1024 ? max_pairs_cand : 1024);
        }
    }
    size_t base_req = 0;
    if (!safe_add_sz(sh_b, pr_b, &base_req)
        || !safe_add_sz(base_req, pp_b, &base_req)
        || !safe_add_sz(base_req, mat3_b, &base_req)
        || !safe_add_sz(base_req, d2_b, &base_req)
        || !safe_add_sz(base_req, end_b, &base_req)
        || !safe_add_sz(base_req, grad_b, &base_req)
        || !safe_add_sz(base_req, cnt_b, &base_req)) {
        return -2;
    }
    size_t wl_cnt = 0, wl_b = 0, total_req = 0;
    if (!safe_mul_sz((size_t)NUM_GRAD_WL_BUCKETS, (size_t)wl_stride, &wl_cnt)
        || !safe_mul_sz(wl_cnt, sizeof(WorkItem), &wl_b)
        || !safe_add_sz(base_req, wl_b, &total_req)) {
        return -2;
    }

    int budget_err = -3;
    if (!g_drv.check_budget_and_free(total_req, memory_limit_bytes, &budget_err)) {
        if (wl_stride > 65536u) {
            wl_stride = 65536u;
            if (!safe_mul_sz((size_t)NUM_GRAD_WL_BUCKETS, (size_t)wl_stride, &wl_cnt)
                || !safe_mul_sz(wl_cnt, sizeof(WorkItem), &wl_b)
                || !safe_add_sz(base_req, wl_b, &total_req)) {
                return -2;
            }
            if (!g_drv.check_budget_and_free(total_req, memory_limit_bytes, &budget_err)) {
                return budget_err;
            }
        } else {
            return budget_err;
        }
    }

    struct Guard {
        uint64_t d_sh = 0, d_pr = 0, d_pp = 0;
        uint64_t d_pt = 0, d_pa = 0, d_pb = 0;
        uint64_t d_dt = 0, d_ds = 0, d_ends = 0;
        uint64_t d_grad = 0, d_wl = 0, d_wl_cnt = 0;
        uint64_t d_scr = 0;
        size_t scr_b = 0;
        size_t base_b = 0;
        ~Guard() {
            if (g_drv.cuMemFree) {
                if (d_sh)     g_drv.cuMemFree(d_sh);
                if (d_pr)     g_drv.cuMemFree(d_pr);
                if (d_pp)     g_drv.cuMemFree(d_pp);
                if (d_pt)     g_drv.cuMemFree(d_pt);
                if (d_pa)     g_drv.cuMemFree(d_pa);
                if (d_pb)     g_drv.cuMemFree(d_pb);
                if (d_dt)     g_drv.cuMemFree(d_dt);
                if (d_ds)     g_drv.cuMemFree(d_ds);
                if (d_ends)   g_drv.cuMemFree(d_ends);
                if (d_grad)   g_drv.cuMemFree(d_grad);
                if (d_wl)     g_drv.cuMemFree(d_wl);
                if (d_wl_cnt) g_drv.cuMemFree(d_wl_cnt);
                if (d_scr)    g_drv.cuMemFree(d_scr);
            }
            g_drv.transient_grad_bytes = 0;
        }
    } g;

    if (g_drv.cuMemAlloc(&g.d_sh, sh_b) != 0
        || g_drv.cuMemAlloc(&g.d_pr, pr_b) != 0
        || g_drv.cuMemAlloc(&g.d_pp, pp_b) != 0
        || g_drv.cuMemAlloc(&g.d_pt, mat_b) != 0
        || g_drv.cuMemAlloc(&g.d_pa, mat_b) != 0
        || g_drv.cuMemAlloc(&g.d_pb, mat_b) != 0
        || g_drv.cuMemAlloc(&g.d_dt, d_b) != 0
        || g_drv.cuMemAlloc(&g.d_ds, d_b) != 0
        || g_drv.cuMemAlloc(&g.d_ends, end_b) != 0
        || g_drv.cuMemAlloc(&g.d_grad, grad_b) != 0
        || g_drv.cuMemAlloc(&g.d_wl, wl_b) != 0
        || g_drv.cuMemAlloc(&g.d_wl_cnt, cnt_b) != 0) {
        return -4;
    }
    g.base_b = total_req;
    g_drv.transient_grad_bytes = total_req;

    if (g_drv.cuMemcpyHtoD(g.d_sh, h_shells, sh_b) != 0
        || g_drv.cuMemcpyHtoD(g.d_pr, h_pairs, pr_b) != 0
        || g_drv.cuMemcpyHtoD(g.d_pp, h_prims, pp_b) != 0
        || g_drv.cuMemcpyHtoD(g.d_pt, h_pt, mat_b) != 0
        || g_drv.cuMemcpyHtoD(g.d_pa, h_pa, mat_b) != 0
        || g_drv.cuMemcpyHtoD(g.d_pb, h_pb, mat_b) != 0
        || g_drv.cuMemcpyHtoD(g.d_dt, h_d_tot_max, d_b) != 0
        || g_drv.cuMemcpyHtoD(g.d_ds, h_d_spin_max, d_b) != 0
        || g_drv.cuMemcpyHtoD(g.d_ends, h_ends, end_b) != 0) {
        return -5;
    }

    const unsigned int z_block = 256;
    unsigned int z_grid = (unsigned int)((grad_len + z_block - 1) / z_block);
    void* z_p[2] = { &g.d_grad, &grad_len };
    if (g_drv.cuLaunchKernel(g_drv.fn_zero_doubles, z_grid, 1, 1, z_block, 1, 1, 0, nullptr, z_p, nullptr) != 0) {
        return -5;
    }

    auto ensure_grad_scratch = [&](size_t blk_bytes, int cnt, unsigned int max_grid, unsigned int& out_grid) -> int {
        unsigned int grd = (unsigned int)(cnt < (int)max_grid ? cnt : (int)max_grid);
        size_t need = (size_t)grd * blk_bytes;
        if (need <= g.scr_b) {
            out_grid = grd;
            return 0;
        }
        bool fit = false;
        while (grd >= 1) {
            need = (size_t)grd * blk_bytes;
            if (need <= g.scr_b) {
                fit = true;
                break;
            }
            int b_err = -3;
            if (g_drv.check_budget_for_replace(need, g.scr_b, memory_limit_bytes, &b_err)) {
                fit = true;
                break;
            }
            if (grd == 1) break;
            grd /= 2;
        }
        if (!fit) return -4;
        if (need > g.scr_b) {
            if (g.d_scr) {
                g_drv.cuMemFree(g.d_scr);
                g.d_scr = 0;
                g.scr_b = 0;
                g_drv.transient_grad_bytes = g.base_b;
            }
            if (g_drv.cuMemAlloc(&g.d_scr, need) != 0) {
                g.d_scr = 0;
                return -4;
            }
            g.scr_b = need;
            g_drv.transient_grad_bytes = g.base_b + need;
        }
        out_grid = grd;
        return 0;
    };

    int pi_start = 0;
    while (pi_start < n_pairs) {
        uint64_t chunk_sum = 0;
        int pi_end = pi_start;
        while (pi_end < n_pairs) {
            uint64_t e = (uint64_t)(h_ends[pi_end] > 0 ? h_ends[pi_end] : 0);
            if (pi_end > pi_start && chunk_sum + e > (uint64_t)wl_stride) break;
            chunk_sum += e;
            pi_end++;
            if (chunk_sum > (uint64_t)wl_stride) break;
        }
        int n_act = pi_end - pi_start;
        if (chunk_sum == 0) {
            pi_start = pi_end;
            continue;
        }

        int total_ket_end = (n_act == 1 && chunk_sum > (uint64_t)wl_stride) ? (int)chunk_sum : -1;
        int qi_s = 0;
        do {
            int qi_e = -1;
            if (total_ket_end > 0) {
                int64_t next_e = (int64_t)qi_s + (int64_t)wl_stride;
                qi_e = (next_e < (int64_t)total_ket_end) ? (int)next_e : total_ket_end;
            }

            double grad_fp32_cut = (thresh > 0.0) ? fmin(thresh * 1e9, 2e-3) : 0.0;
            if (const char* env_g32 = std::getenv("CALCHEM_GRAD4C_FP32_THRESH")) {
                char* endp = nullptr;
                double v = std::strtod(env_g32, &endp);
                if (endp != env_g32 && std::isfinite(v) && v >= 0.0) {
                    grad_fp32_cut = v;
                }
            }
            if (g_drv.cuMemsetD8(g.d_wl_cnt, 0, cnt_b) != 0) return -5;
            void* f_params[17] = {
                &g.d_sh, &g.d_pr, &g.d_ends,
                &g.d_dt, &g.d_ds,
                &g.d_wl, &wl_stride, &g.d_wl_cnt,
                &pi_start, &n_act, &n_shells, &do_coul, &exx, &thresh, &grad_fp32_cut,
                &qi_s, &qi_e
            };
            if (g_drv.cuLaunchKernel(g_drv.fn_grad4c_filter, (unsigned int)n_act, 1, 1, 128, 1, 1, 0, nullptr, f_params, nullptr) != 0
                || g_drv.cuCtxSynchronize() != 0) {
                return -5;
            }
            int counts[NUM_GRAD_WL_BUCKETS] = {};
            if (g_drv.cuMemcpyDtoH(counts, g.d_wl_cnt, sizeof(counts)) != 0) return -5;

            if (counts[WL_GRAD_SSSS] > 0) {
                int cnt = counts[WL_GRAD_SSSS];
                uint64_t wl_ptr = g.d_wl + (size_t)WL_GRAD_SSSS * (size_t)wl_stride * sizeof(WorkItem);
                const unsigned int blk = 128;
                unsigned int grd = ((unsigned int)cnt + blk - 1) / blk;
                void* p_s[15] = {
                    &g.d_sh, &g.d_pr, &g.d_pp, &wl_ptr, &cnt, &n_ao,
                    &do_coul, &exx, &omega, &has_omega, &g_drv.d_boys_f64,
                    &g.d_pt, &g.d_pa, &g.d_pb, &g.d_grad
                };
                if (g_drv.cuLaunchKernel(g_drv.fn_grad4c_ssss, grd, 1, 1, blk, 1, 1, 0, nullptr, p_s, nullptr) != 0) return -5;
            }

            if (counts[WL_GRAD_SP] > 0) {
                int cnt = counts[WL_GRAD_SP];
                uint64_t wl_ptr = g.d_wl + (size_t)WL_GRAD_SP * (size_t)wl_stride * sizeof(WorkItem);
                unsigned int smem_b = 20 * 20 * (4 + 7) * (unsigned int)sizeof(double);
                void* p_sp[16] = {
                    &g.d_sh, &g.d_pr, &g.d_pp, &wl_ptr, &cnt, &n_ao,
                    &do_coul, &exx, &omega, &has_omega, &g_drv.d_boys_f64, &g_drv.d_comps6,
                    &g.d_pt, &g.d_pa, &g.d_pb, &g.d_grad
                };
                if (g_drv.cuLaunchKernel(g_drv.fn_grad4c_sp, (unsigned int)cnt, 1, 1, 32, 1, 1, smem_b, nullptr, p_sp, nullptr) != 0) return -5;
            }

            if (counts[WL_GRAD_SP_32] > 0) {
                int cnt = counts[WL_GRAD_SP_32];
                uint64_t wl_ptr = g.d_wl + (size_t)WL_GRAD_SP_32 * (size_t)wl_stride * sizeof(WorkItem);
                unsigned int smem_b = 20 * 20 * (4 + 7) * (unsigned int)sizeof(float);
                void* p_sp[16] = {
                    &g.d_sh, &g.d_pr, &g.d_pp, &wl_ptr, &cnt, &n_ao,
                    &do_coul, &exx, &omega, &has_omega, &g_drv.d_boys_f32, &g_drv.d_comps6,
                    &g.d_pt, &g.d_pa, &g.d_pb, &g.d_grad
                };
                if (g_drv.cuLaunchKernel(g_drv.fn_grad4c_sp_f32, (unsigned int)cnt, 1, 1, 32, 1, 1, smem_b, nullptr, p_sp, nullptr) != 0) return -5;
            }

            if (counts[WL_GRAD_D] > 0) {
                int cnt = counts[WL_GRAD_D];
                unsigned int d_grid = 0;
                int scr_rc = ensure_grad_scratch((size_t)(56 * 56 * 15) * sizeof(double), cnt, 64, d_grid);
                if (scr_rc != 0) return scr_rc;
                uint64_t wl_ptr = g.d_wl + (size_t)WL_GRAD_D * (size_t)wl_stride * sizeof(WorkItem);
                void* p_d[17] = {
                    &g.d_sh, &g.d_pr, &g.d_pp, &wl_ptr, &cnt, &n_ao,
                    &do_coul, &exx, &omega, &has_omega, &g_drv.d_boys_f64, &g_drv.d_comps6,
                    &g.d_scr, &g.d_pt, &g.d_pa, &g.d_pb, &g.d_grad
                };
                if (g_drv.cuLaunchKernel(g_drv.fn_grad4c_d, d_grid, 1, 1, 64, 1, 1, 0, nullptr, p_d, nullptr) != 0) return -5;
            }

            if (counts[WL_GRAD_D_32] > 0) {
                int cnt = counts[WL_GRAD_D_32];
                unsigned int d_grid = 0;
                int scr_rc = ensure_grad_scratch((size_t)(56 * 56 * 15) * sizeof(float), cnt, 128, d_grid);
                if (scr_rc != 0) return scr_rc;
                uint64_t wl_ptr = g.d_wl + (size_t)WL_GRAD_D_32 * (size_t)wl_stride * sizeof(WorkItem);
                void* p_d[17] = {
                    &g.d_sh, &g.d_pr, &g.d_pp, &wl_ptr, &cnt, &n_ao,
                    &do_coul, &exx, &omega, &has_omega, &g_drv.d_boys_f32, &g_drv.d_comps6,
                    &g.d_scr, &g.d_pt, &g.d_pa, &g.d_pb, &g.d_grad
                };
                if (g_drv.cuLaunchKernel(g_drv.fn_grad4c_d_f32, d_grid, 1, 1, 64, 1, 1, 0, nullptr, p_d, nullptr) != 0) return -5;
            }

            if (counts[WL_GRAD_F] > 0) {
                int cnt = counts[WL_GRAD_F];
                unsigned int f_grid = 0;
                int scr_rc = ensure_grad_scratch((size_t)(120 * 120 * 19) * sizeof(double), cnt, 32, f_grid);
                if (scr_rc != 0) return scr_rc;
                uint64_t wl_ptr = g.d_wl + (size_t)WL_GRAD_F * (size_t)wl_stride * sizeof(WorkItem);
                void* p_f[17] = {
                    &g.d_sh, &g.d_pr, &g.d_pp, &wl_ptr, &cnt, &n_ao,
                    &do_coul, &exx, &omega, &has_omega, &g_drv.d_boys_f64, &g_drv.d_comps6,
                    &g.d_scr, &g.d_pt, &g.d_pa, &g.d_pb, &g.d_grad
                };
                if (g_drv.cuLaunchKernel(g_drv.fn_grad4c_f, f_grid, 1, 1, 64, 1, 1, 0, nullptr, p_f, nullptr) != 0) return -5;
            }

            if (g_drv.cuCtxSynchronize() != 0) return -5;
            if (total_ket_end > 0) {
                qi_s = qi_e;
            }
        } while (total_ket_end > 0 && qi_s < total_ket_end);

        pi_start = pi_end;
    }

    return (g_drv.cuMemcpyDtoH(h_grad_out, g.d_grad, grad_b) == 0) ? 0 : -5;
#else
    return -5;
#endif
}

int calchem_cuda_cosx_upload(
    const CosxShellPairGpu* h_pairs,
    int n_pairs,
    const CosxPrimPairGpu* h_prims,
    int n_prims,
    const double* h_hcoeff,
    size_t n_hcoeff,
    int n_ao,
    uint64_t cosx_id,
    size_t memory_limit_bytes
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (!h_pairs || !h_prims || !h_hcoeff || n_pairs <= 0 || n_prims <= 0 || n_hcoeff == 0 || n_ao <= 0 || cosx_id == 0) {
        return -1;
    }
    int n_sp = 0, n_d = 0, n_f = 0;
    int prev_bkt = 0;
    for (int i = 0; i < n_pairs; ++i) {
        const int ls = h_pairs[i].l_sum;
        const int max_nf = (h_pairs[i].na > h_pairs[i].nb) ? h_pairs[i].na : h_pairs[i].nb;
        if (ls < 0 || ls > 6 || h_pairs[i].na > 10 || h_pairs[i].nb > 10 || h_pairs[i].n_herm > 84) {
            return -1;
        }
        int bkt = (ls <= 2 && max_nf <= 3) ? 0 : ((ls <= 4 && max_nf <= 6) ? 1 : 2);
        if (bkt < prev_bkt) return -1;
        prev_bkt = bkt;
        if (bkt == 0) n_sp++;
        else if (bkt == 1) n_d++;
        else n_f++;
    }
#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    if (!g_drv.ensure_kernels() || !g_drv.fn_cosx_contract_sp || !g_drv.fn_cosx_contract_d || !g_drv.fn_cosx_contract_f
        || !g_drv.fn_cosx_contract_sp_pair || !g_drv.fn_cosx_contract_d_pair || !g_drv.fn_zero_doubles) return -5;
    auto old_it = g_drv.cosx_contexts.find(cosx_id);
    if (old_it != g_drv.cosx_contexts.end()) {
        old_it->second.free_all(g_drv.cuMemFree);
        g_drv.cosx_contexts.erase(old_it);
    }

    size_t pairs_b = (size_t)n_pairs * sizeof(CosxShellPairGpu);
    size_t prims_b = (size_t)n_prims * sizeof(CosxPrimPairGpu);
    size_t hc_b = n_hcoeff * sizeof(double);
    size_t hc_f32_b = n_hcoeff * sizeof(float);
    size_t total_b = pairs_b + prims_b + hc_b + hc_f32_b;

    int budget_err = -3;
    if (!g_drv.check_budget_and_free(total_b, memory_limit_bytes, &budget_err)) {
        return budget_err;
    }

    float* h_hcoeff_f32 = (float*)malloc(hc_f32_b);
    if (!h_hcoeff_f32) {
        return -4;
    }
    for (size_t i = 0; i < n_hcoeff; ++i) {
        h_hcoeff_f32[i] = (float)h_hcoeff[i];
    }

    CosxContextEntry entry;
    entry.n_ao = n_ao;
    entry.n_pairs = n_pairs;
    entry.n_sp = n_sp;
    entry.n_d = n_d;
    entry.n_f = n_f;
    entry.bytes = total_b;
    entry.memory_limit_bytes = memory_limit_bytes;
    if (g_drv.cuMemAlloc(&entry.d_pairs, pairs_b) != 0
        || g_drv.cuMemAlloc(&entry.d_prims, prims_b) != 0
        || g_drv.cuMemAlloc(&entry.d_hcoeff, hc_b) != 0
        || g_drv.cuMemAlloc(&entry.d_hcoeff_f32, hc_f32_b) != 0) {
        free(h_hcoeff_f32);
        entry.free_all(g_drv.cuMemFree);
        return -3;
    }
    if (g_drv.cuMemcpyHtoD(entry.d_pairs, h_pairs, pairs_b) != 0
        || g_drv.cuMemcpyHtoD(entry.d_prims, h_prims, prims_b) != 0
        || g_drv.cuMemcpyHtoD(entry.d_hcoeff, h_hcoeff, hc_b) != 0
        || g_drv.cuMemcpyHtoD(entry.d_hcoeff_f32, h_hcoeff_f32, hc_f32_b) != 0) {
        free(h_hcoeff_f32);
        entry.free_all(g_drv.cuMemFree);
        return -5;
    }
    free(h_hcoeff_f32);
    g_drv.cosx_contexts.emplace(cosx_id, entry);
    return 0;
#else
    (void)memory_limit_bytes;
    return -5;
#endif
}

int calchem_cuda_cosx_contract_rsh(
    uint64_t cosx_id,
    const double* h_coords,
    const double* h_f_in,
    const double* h_ao_max,
    double* h_g_out,
    int n_pts,
    int n_ao,
    int n_spin,
    double omega,
    int has_omega,
    double rsh_alpha,
    double rsh_beta,
    double thresh
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (!h_coords || !h_f_in || !h_ao_max || !h_g_out || n_pts <= 0 || n_ao <= 0 || (n_spin != 1 && n_spin != 2) || cosx_id == 0) return -1;
#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    if (!g_drv.fn_cosx_contract_sp || !g_drv.fn_cosx_contract_d || !g_drv.fn_cosx_contract_f
        || !g_drv.fn_cosx_contract_sp_pair || !g_drv.fn_cosx_contract_d_pair || !g_drv.fn_zero_doubles) return -5;
    auto it = g_drv.cosx_contexts.find(cosx_id);
    if (it == g_drv.cosx_contexts.end() || it->second.n_ao != n_ao) return -2;
    CosxContextEntry& entry = it->second;

    size_t coords_b = (size_t)n_pts * 3 * sizeof(double);
    size_t spin_elems = (size_t)n_ao * (size_t)n_pts;
    size_t fg_len = (size_t)n_spin * spin_elems;
    size_t fg_b = fg_len * sizeof(double);
    size_t ao_max_b = (size_t)n_ao * sizeof(double);

    if (n_pts > entry.ws_pts_cap || fg_len > entry.ws_fg_cap_elems) {
        int new_pts_cap = (n_pts > entry.ws_pts_cap) ? n_pts : entry.ws_pts_cap;
        size_t new_fg_cap = (fg_len > entry.ws_fg_cap_elems) ? fg_len : entry.ws_fg_cap_elems;
        size_t alloc_coords_b = (size_t)new_pts_cap * 3 * sizeof(double);
        size_t alloc_fg_b = new_fg_cap * sizeof(double);
        size_t new_ws_b = alloc_coords_b + 2 * alloc_fg_b + ao_max_b;
        int budget_err = -3;
        if (!g_drv.check_budget_for_replace(new_ws_b, entry.ws_bytes, entry.memory_limit_bytes, &budget_err)) {
            return budget_err;
        }
        entry.free_ws(g_drv.cuMemFree);
        if (g_drv.cuMemAlloc(&entry.d_coords, alloc_coords_b) != 0
            || g_drv.cuMemAlloc(&entry.d_f, alloc_fg_b) != 0
            || g_drv.cuMemAlloc(&entry.d_g, alloc_fg_b) != 0
            || g_drv.cuMemAlloc(&entry.d_ao_max, ao_max_b) != 0) {
            entry.free_ws(g_drv.cuMemFree);
            return -3;
        }
        entry.ws_pts_cap = new_pts_cap;
        entry.ws_fg_cap_elems = new_fg_cap;
        entry.ws_bytes = new_ws_b;
    }

    if (g_drv.cuMemcpyHtoD(entry.d_coords, h_coords, coords_b) != 0
        || g_drv.cuMemcpyHtoD(entry.d_f, h_f_in, fg_b) != 0
        || g_drv.cuMemcpyHtoD(entry.d_ao_max, h_ao_max, ao_max_b) != 0) {
        return -5;
    }

    const unsigned int z_block = 256;
    unsigned int z_grid = (unsigned int)((fg_len + z_block - 1) / z_block);
    void* z_params[2] = { &entry.d_g, &fg_len };
    if (g_drv.cuLaunchKernel(g_drv.fn_zero_doubles, z_grid, 1, 1, z_block, 1, 1, 0, nullptr, z_params, nullptr) != 0) {
        return -5;
    }

    struct CosxBucketSpec { void* fn; int offset; int count; };
    if (n_spin == 1) {
        CosxBucketSpec specs[3] = {
            { g_drv.fn_cosx_contract_sp, 0, entry.n_sp },
            { g_drv.fn_cosx_contract_d,  entry.n_sp, entry.n_d },
            { g_drv.fn_cosx_contract_f,  entry.n_sp + entry.n_d, entry.n_f }
        };
        for (int bi = 0; bi < 3; ++bi) {
            if (specs[bi].count <= 0) continue;
            int pair_off = specs[bi].offset;
            int bkt_cnt = specs[bi].count;
            uint64_t null_tb = 0; int zero_off = 0;
            void* params[21] = {
                (void*)&entry.d_pairs, (void*)&entry.d_prims, (void*)&entry.d_hcoeff, (void*)&entry.d_hcoeff_f32,
                &entry.d_coords, &entry.d_f, &entry.d_ao_max, &entry.d_g, &g_drv.d_boys_f64, &g_drv.d_boys_f32,
                &pair_off, &bkt_cnt, &n_pts, &n_ao, &omega, &has_omega, &rsh_alpha, &rsh_beta, &thresh,
                &null_tb, &zero_off
            };
            if (g_drv.cuLaunchKernel(specs[bi].fn, (unsigned int)bkt_cnt, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr) != 0) {
                return -5;
            }
        }
    } else {
        CosxBucketSpec specs[2] = {
            { g_drv.fn_cosx_contract_sp_pair, 0, entry.n_sp },
            { g_drv.fn_cosx_contract_d_pair,  entry.n_sp, entry.n_d }
        };
        for (int bi = 0; bi < 2; ++bi) {
            if (specs[bi].count <= 0) continue;
            int pair_off = specs[bi].offset;
            int bkt_cnt = specs[bi].count;
            uint64_t null_tb = 0; int zero_off = 0;
            void* params[21] = {
                (void*)&entry.d_pairs, (void*)&entry.d_prims, (void*)&entry.d_hcoeff, (void*)&entry.d_hcoeff_f32,
                &entry.d_coords, &entry.d_f, &entry.d_ao_max, &entry.d_g, &g_drv.d_boys_f64, &g_drv.d_boys_f32,
                &pair_off, &bkt_cnt, &n_pts, &n_ao, &omega, &has_omega, &rsh_alpha, &rsh_beta, &thresh,
                &null_tb, &zero_off
            };
            if (g_drv.cuLaunchKernel(specs[bi].fn, (unsigned int)bkt_cnt, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr) != 0) {
                return -5;
            }
        }
        if (entry.n_f > 0) {
            int pair_off = entry.n_sp + entry.n_d;
            int bkt_cnt = entry.n_f;
            size_t spin_bytes = spin_elems * sizeof(double);
            for (int sp_idx = 0; sp_idx < 2; ++sp_idx) {
                uint64_t f_ptr = entry.d_f + (size_t)sp_idx * spin_bytes;
                uint64_t g_ptr = entry.d_g + (size_t)sp_idx * spin_bytes;
                uint64_t null_tb = 0; int zero_off = 0;
                void* params[21] = {
                    (void*)&entry.d_pairs, (void*)&entry.d_prims, (void*)&entry.d_hcoeff, (void*)&entry.d_hcoeff_f32,
                    &entry.d_coords, &f_ptr, &entry.d_ao_max, &g_ptr, &g_drv.d_boys_f64, &g_drv.d_boys_f32,
                    &pair_off, &bkt_cnt, &n_pts, &n_ao, &omega, &has_omega, &rsh_alpha, &rsh_beta, &thresh,
                    &null_tb, &zero_off
                };
                if (g_drv.cuLaunchKernel(g_drv.fn_cosx_contract_f, (unsigned int)bkt_cnt, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr) != 0) {
                    return -5;
                }
            }
        }
    }
    if (g_drv.cuCtxSynchronize() != 0) {
        return -5;
    }
    return (g_drv.cuMemcpyDtoH(h_g_out, entry.d_g, fg_b) == 0) ? 0 : -5;
#else
    (void)omega; (void)has_omega; (void)thresh;
    return -5;
#endif
}

int calchem_cuda_cosx_contract(
    uint64_t cosx_id,
    const double* h_coords,
    const double* h_f_in,
    const double* h_ao_max,
    double* h_g_out,
    int n_pts,
    int n_ao,
    int n_spin,
    double omega,
    int has_omega,
    double thresh
) {
    return calchem_cuda_cosx_contract_rsh(
        cosx_id, h_coords, h_f_in, h_ao_max, h_g_out,
        n_pts, n_ao, n_spin, omega, has_omega,
        has_omega ? 0.0 : 1.0, has_omega ? 1.0 : 0.0, thresh
    );
}

int calchem_cuda_cosx_contract_batch(
    uint64_t cosx_id,
    const double* h_coords,
    const double* h_f_in,
    const double* h_ao_max,
    double* h_g_out,
    int n_pts,
    int n_ao,
    int n_vecs,
    double omega,
    int has_omega,
    double thresh
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (!h_coords || !h_f_in || !h_ao_max || !h_g_out || n_pts <= 0 || n_ao <= 0 || n_vecs <= 0 || cosx_id == 0) return -1;
#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    if (!g_drv.fn_cosx_contract_batch_sp || !g_drv.fn_cosx_contract_batch_d
        || !g_drv.fn_cosx_contract_f || !g_drv.fn_zero_doubles) return -5;
    auto it = g_drv.cosx_contexts.find(cosx_id);
    if (it == g_drv.cosx_contexts.end() || it->second.n_ao != n_ao) return -2;
    CosxContextEntry& entry = it->second;

    size_t coords_b = 0, vec_elems = 0, fg_len = 0, fg_b = 0, ao_max_b = 0;
    if (!safe_mul_sz((size_t)n_pts, 3 * sizeof(double), &coords_b)
        || !safe_mul_sz((size_t)n_ao, (size_t)n_pts, &vec_elems)
        || !safe_mul_sz((size_t)n_vecs, vec_elems, &fg_len)
        || !safe_mul_sz(fg_len, sizeof(double), &fg_b)
        || !safe_mul_sz((size_t)n_ao, sizeof(double), &ao_max_b)) {
        return -2;
    }

    if (n_pts > entry.ws_pts_cap || fg_len > entry.ws_fg_cap_elems) {
        int new_pts_cap = (n_pts > entry.ws_pts_cap) ? n_pts : entry.ws_pts_cap;
        size_t new_fg_cap = (fg_len > entry.ws_fg_cap_elems) ? fg_len : entry.ws_fg_cap_elems;
        size_t alloc_coords_b = (size_t)new_pts_cap * 3 * sizeof(double);
        size_t alloc_fg_b = 0, alloc_2fg_b = 0, new_ws_b = 0;
        if (!safe_mul_sz(new_fg_cap, sizeof(double), &alloc_fg_b)
            || !safe_mul_sz(2, alloc_fg_b, &alloc_2fg_b)
            || !safe_add_sz(alloc_coords_b, alloc_2fg_b, &new_ws_b)
            || !safe_add_sz(new_ws_b, ao_max_b, &new_ws_b)) {
            return -2;
        }
        int budget_err = -3;
        if (!g_drv.check_budget_for_replace(new_ws_b, entry.ws_bytes, entry.memory_limit_bytes, &budget_err)) {
            return budget_err;
        }
        entry.free_ws(g_drv.cuMemFree);
        if (g_drv.cuMemAlloc(&entry.d_coords, alloc_coords_b) != 0
            || g_drv.cuMemAlloc(&entry.d_f, alloc_fg_b) != 0
            || g_drv.cuMemAlloc(&entry.d_g, alloc_fg_b) != 0
            || g_drv.cuMemAlloc(&entry.d_ao_max, ao_max_b) != 0) {
            entry.free_ws(g_drv.cuMemFree);
            return -3;
        }
        entry.ws_pts_cap = new_pts_cap;
        entry.ws_fg_cap_elems = new_fg_cap;
        entry.ws_bytes = new_ws_b;
    }

    if (g_drv.cuMemcpyHtoD(entry.d_coords, h_coords, coords_b) != 0
        || g_drv.cuMemcpyHtoD(entry.d_f, h_f_in, fg_b) != 0
        || g_drv.cuMemcpyHtoD(entry.d_ao_max, h_ao_max, ao_max_b) != 0) {
        return -5;
    }

    const unsigned int z_block = 256;
    unsigned int z_grid = (unsigned int)((fg_len + z_block - 1) / z_block);
    void* z_params[2] = { &entry.d_g, &fg_len };
    if (g_drv.cuLaunchKernel(g_drv.fn_zero_doubles, z_grid, 1, 1, z_block, 1, 1, 0, nullptr, z_params, nullptr) != 0) {
        return -5;
    }

    double rsh_alpha = has_omega ? 0.0 : 1.0;
    double rsh_beta  = has_omega ? 1.0 : 0.0;
    if (entry.n_sp > 0) {
        int pair_off = 0;
        int bkt_cnt = entry.n_sp;
        void* params[20] = {
            (void*)&entry.d_pairs, (void*)&entry.d_prims, (void*)&entry.d_hcoeff, (void*)&entry.d_hcoeff_f32,
            &entry.d_coords, &entry.d_f, &entry.d_ao_max, &entry.d_g, &g_drv.d_boys_f64, &g_drv.d_boys_f32,
            &pair_off, &bkt_cnt, &n_pts, &n_ao, &n_vecs, &omega, &has_omega, &rsh_alpha, &rsh_beta, &thresh
        };
        if (g_drv.cuLaunchKernel(g_drv.fn_cosx_contract_batch_sp, (unsigned int)bkt_cnt, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr) != 0) {
            return -5;
        }
    }
    if (entry.n_d > 0) {
        int pair_off = entry.n_sp;
        int bkt_cnt = entry.n_d;
        void* params[20] = {
            (void*)&entry.d_pairs, (void*)&entry.d_prims, (void*)&entry.d_hcoeff, (void*)&entry.d_hcoeff_f32,
            &entry.d_coords, &entry.d_f, &entry.d_ao_max, &entry.d_g, &g_drv.d_boys_f64, &g_drv.d_boys_f32,
            &pair_off, &bkt_cnt, &n_pts, &n_ao, &n_vecs, &omega, &has_omega, &rsh_alpha, &rsh_beta, &thresh
        };
        if (g_drv.cuLaunchKernel(g_drv.fn_cosx_contract_batch_d, (unsigned int)bkt_cnt, 1, 1, 128, 1, 1, 0, nullptr, params, nullptr) != 0) {
            return -5;
        }
    }
    if (entry.n_f > 0) {
        int pair_off = entry.n_sp + entry.n_d;
        int bkt_cnt = entry.n_f;
        size_t vec_bytes = vec_elems * sizeof(double);
        for (int v = 0; v < n_vecs; ++v) {
            uint64_t f_ptr = entry.d_f + (size_t)v * vec_bytes;
            uint64_t g_ptr = entry.d_g + (size_t)v * vec_bytes;
            uint64_t null_tb = 0; int zero_off = 0;
            void* params[21] = {
                (void*)&entry.d_pairs, (void*)&entry.d_prims, (void*)&entry.d_hcoeff, (void*)&entry.d_hcoeff_f32,
                &entry.d_coords, &f_ptr, &entry.d_ao_max, &g_ptr, &g_drv.d_boys_f64, &g_drv.d_boys_f32,
                &pair_off, &bkt_cnt, &n_pts, &n_ao, &omega, &has_omega, &rsh_alpha, &rsh_beta, &thresh,
                &null_tb, &zero_off
            };
            if (g_drv.cuLaunchKernel(g_drv.fn_cosx_contract_f, (unsigned int)bkt_cnt, 1, 1, 256, 1, 1, 0, nullptr, params, nullptr) != 0) {
                return -5;
            }
        }
    }
    if (g_drv.cuCtxSynchronize() != 0) return -5;
    return (g_drv.cuMemcpyDtoH(h_g_out, entry.d_g, fg_b) == 0) ? 0 : -5;
#else
    (void)omega; (void)has_omega; (void)thresh;
    return -5;
#endif
}

int calchem_cuda_cosx_upload_grid_x(
    uint64_t cosx_id,
    const double* h_coords,
    const float* h_x_f32,
    int total_pts,
    int n_ao
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (cosx_id == 0 || !h_coords || !h_x_f32 || total_pts <= 0 || n_ao <= 0) return -1;
#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    auto it = g_drv.cosx_contexts.find(cosx_id);
    if (it == g_drv.cosx_contexts.end() || it->second.n_ao != n_ao) return -2;
    CosxContextEntry& entry = it->second;

    size_t coords_b = 0, x_elems = 0, x_b = 0, total_b = 0;
    if (!safe_mul_sz((size_t)total_pts, 3 * sizeof(double), &coords_b)
        || !safe_mul_sz((size_t)n_ao, (size_t)total_pts, &x_elems)
        || !safe_mul_sz(x_elems, sizeof(float), &x_b)
        || !safe_add_sz(coords_b, x_b, &total_b)) {
        return -2;
    }
    int budget_err = -3;
    if (!g_drv.check_budget_for_replace(total_b, entry.grid_bytes, entry.memory_limit_bytes, &budget_err)) {
        return budget_err;
    }
    entry.free_grid(g_drv.cuMemFree);
    if (g_drv.cuMemAlloc(&entry.d_grid_coords, coords_b) != 0
        || g_drv.cuMemAlloc(&entry.d_grid_x_f32, x_b) != 0) {
        entry.free_grid(g_drv.cuMemFree);
        return -3;
    }
    if (g_drv.cuMemcpyHtoD(entry.d_grid_coords, h_coords, coords_b) != 0
        || g_drv.cuMemcpyHtoD(entry.d_grid_x_f32, h_x_f32, x_b) != 0) {
        entry.free_grid(g_drv.cuMemFree);
        return -5;
    }
    // Build SoA float coords + 256-pt tile bounding spheres
    const size_t c1_b = (size_t)total_pts * sizeof(float);
    const int n_tiles_256 = (total_pts + 255) / 256;
    const size_t tb_b = (size_t)n_tiles_256 * 4 * sizeof(float);
    std::vector<float> h_cx(total_pts), h_cy(total_pts), h_cz(total_pts);
    std::vector<float> h_tb((size_t)n_tiles_256 * 4, 0.0f);
    for (int g = 0; g < total_pts; ++g) {
        h_cx[g] = (float)h_coords[(size_t)g * 3];
        h_cy[g] = (float)h_coords[(size_t)g * 3 + 1];
        h_cz[g] = (float)h_coords[(size_t)g * 3 + 2];
    }
    for (int t = 0; t < n_tiles_256; ++t) {
        const int g0 = t * 256;
        const int g1 = (g0 + 256 < total_pts) ? (g0 + 256) : total_pts;
        float mnx = h_cx[g0], mxx = h_cx[g0];
        float mny = h_cy[g0], mxy = h_cy[g0];
        float mnz = h_cz[g0], mxz = h_cz[g0];
        for (int g = g0 + 1; g < g1; ++g) {
            if (h_cx[g] < mnx) mnx = h_cx[g]; if (h_cx[g] > mxx) mxx = h_cx[g];
            if (h_cy[g] < mny) mny = h_cy[g]; if (h_cy[g] > mxy) mxy = h_cy[g];
            if (h_cz[g] < mnz) mnz = h_cz[g]; if (h_cz[g] > mxz) mxz = h_cz[g];
        }
        const float cx = 0.5f * (mnx + mxx), cy = 0.5f * (mny + mxy), cz = 0.5f * (mnz + mxz);
        float r2 = 0.0f;
        for (int g = g0; g < g1; ++g) {
            const float dx = h_cx[g] - cx, dy = h_cy[g] - cy, dz = h_cz[g] - cz;
            const float d2 = dx * dx + dy * dy + dz * dz;
            if (d2 > r2) r2 = d2;
        }
        h_tb[(size_t)t * 4] = cx;
        h_tb[(size_t)t * 4 + 1] = cy;
        h_tb[(size_t)t * 4 + 2] = cz;
        h_tb[(size_t)t * 4 + 3] = sqrtf(r2) + 1e-3f;
    }
    if (g_drv.cuMemAlloc(&entry.d_grid_cx_f32, c1_b) == 0
        && g_drv.cuMemAlloc(&entry.d_grid_cy_f32, c1_b) == 0
        && g_drv.cuMemAlloc(&entry.d_grid_cz_f32, c1_b) == 0
        && g_drv.cuMemAlloc(&entry.d_tile_bounds, tb_b) == 0
        && g_drv.cuMemcpyHtoD(entry.d_grid_cx_f32, h_cx.data(), c1_b) == 0
        && g_drv.cuMemcpyHtoD(entry.d_grid_cy_f32, h_cy.data(), c1_b) == 0
        && g_drv.cuMemcpyHtoD(entry.d_grid_cz_f32, h_cz.data(), c1_b) == 0
        && g_drv.cuMemcpyHtoD(entry.d_tile_bounds, h_tb.data(), tb_b) == 0) {
        total_b += 3 * c1_b + tb_b;
    } else {
        if (entry.d_grid_cx_f32) g_drv.cuMemFree(entry.d_grid_cx_f32);
        if (entry.d_grid_cy_f32) g_drv.cuMemFree(entry.d_grid_cy_f32);
        if (entry.d_grid_cz_f32) g_drv.cuMemFree(entry.d_grid_cz_f32);
        if (entry.d_tile_bounds) g_drv.cuMemFree(entry.d_tile_bounds);
        entry.d_grid_cx_f32 = entry.d_grid_cy_f32 = entry.d_grid_cz_f32 = entry.d_tile_bounds = 0;
    }
    entry.total_grid_pts = total_pts;
    entry.grid_bytes = total_b;
    return 0;
#else
    return -5;
#endif
}

extern "C" int calchem_cuda_cosx_upload_grid_x_lo(
    uint64_t cosx_id,
    const float* h_x_lo_f32,
    int total_pts,
    int n_ao
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (cosx_id == 0 || !h_x_lo_f32 || total_pts <= 0 || n_ao <= 0) return -1;
#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    auto it = g_drv.cosx_contexts.find(cosx_id);
    if (it == g_drv.cosx_contexts.end() || it->second.n_ao != n_ao || it->second.total_grid_pts != total_pts) return -2;
    CosxContextEntry& entry = it->second;
    if (!entry.d_grid_x_f32) return -3;

    size_t x_elems = 0, x_b = 0;
    if (!safe_mul_sz((size_t)n_ao, (size_t)total_pts, &x_elems)
        || !safe_mul_sz(x_elems, sizeof(float), &x_b)) {
        return -2;
    }
    if (x_b > 32ULL * 1024ULL * 1024ULL && total_pts < 30000) {
        return 0;
    }
    if (entry.d_grid_x_lo_f32) {
        g_drv.cuMemFree(entry.d_grid_x_lo_f32);
        entry.d_grid_x_lo_f32 = 0;
        if (entry.grid_bytes >= x_b) entry.grid_bytes -= x_b;
    }
    int budget_err = -3;
    if (!g_drv.check_budget_and_free(x_b, entry.memory_limit_bytes, &budget_err)) {
        return budget_err;
    }
    if (g_drv.cuMemAlloc(&entry.d_grid_x_lo_f32, x_b) != 0) {
        entry.d_grid_x_lo_f32 = 0;
        return -3;
    }
    if (g_drv.cuMemcpyHtoD(entry.d_grid_x_lo_f32, h_x_lo_f32, x_b) != 0) {
        g_drv.cuMemFree(entry.d_grid_x_lo_f32);
        entry.d_grid_x_lo_f32 = 0;
        return -5;
    }
    entry.grid_bytes += x_b;
    return 0;
#else
    return -5;
#endif
}

int calchem_cuda_cosx_build_k_batch_rsh(
    uint64_t cosx_id,
    const double* h_m_eff_packed,
    double* h_khat_packed,
    int n_ao,
    int n_vecs,
    double omega,
    int has_omega,
    double rsh_alpha,
    double rsh_beta,
    double thresh
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (cosx_id == 0 || !h_m_eff_packed || !h_khat_packed || n_ao <= 0 || n_vecs <= 0) return -1;
#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    if (!g_drv.fn_cosx_gemm_f_f32 || !g_drv.fn_cosx_ao_max || !g_drv.fn_cosx_gemm_khat_f32
        || !g_drv.fn_cosx_contract_sp || !g_drv.fn_cosx_contract_d || !g_drv.fn_cosx_contract_f
        || !g_drv.fn_cosx_contract_sp_pair || !g_drv.fn_cosx_contract_d_pair
        || !g_drv.fn_cosx_contract_batch_sp || !g_drv.fn_cosx_contract_batch_d
        || !g_drv.fn_zero_doubles) {
        return -5;
    }
    auto it = g_drv.cosx_contexts.find(cosx_id);
    if (it == g_drv.cosx_contexts.end() || it->second.n_ao != n_ao) return -2;
    CosxContextEntry& entry = it->second;
    if (!entry.d_grid_coords || !entry.d_grid_x_f32 || entry.total_grid_pts <= 0) return -3;

    size_t nn = 0, vec_nn = 0, m_f32_b = 0, k_f64_b = 0, ao_max_b = 0;
    if (!safe_mul_sz((size_t)n_ao, (size_t)n_ao, &nn)
        || !safe_mul_sz((size_t)n_vecs, nn, &vec_nn)
        || !safe_mul_sz(vec_nn, sizeof(float), &m_f32_b)
        || !safe_mul_sz(vec_nn, sizeof(double), &k_f64_b)
        || !safe_mul_sz((size_t)n_ao, sizeof(double), &ao_max_b)) {
        return -2;
    }

    size_t free_mem = 0, total_mem = 0;
    if (g_drv.cuMemGetInfo(&free_mem, &total_mem) != 0) return -3;
    size_t cur_alloc = g_drv.total_allocated_bytes();
    size_t lim_avail = (entry.memory_limit_bytes > cur_alloc) ? (entry.memory_limit_bytes - cur_alloc) : 0;
    size_t free_avail = (free_mem > 64ULL * 1024ULL * 1024ULL) ? (free_mem - 64ULL * 1024ULL * 1024ULL) : 0;
    size_t avail = (lim_avail < free_avail) ? lim_avail : free_avail;
    const bool use_df = (thresh < 5e-12 && n_vecs <= 2)
        && (entry.d_grid_x_lo_f32 != 0)
        && g_drv.fn_cosx_gemm_f_df && g_drv.fn_cosx_gemm_khat_df;
    const bool use_pure_f32 = (!use_df && thresh >= 5e-12 && n_vecs == 1 && entry.n_f == 0)
        && (entry.d_grid_cx_f32 != 0 && entry.d_tile_bounds != 0)
        && g_drv.fn_cosx_contract_sp_f32 && g_drv.fn_cosx_contract_d_f32
        && g_drv.fn_cosx_gemm_f_f32_out_f32 && g_drv.fn_cosx_ao_max_f32
        && g_drv.fn_cosx_gemm_khat_f32_in_f32 && g_drv.fn_zero_floats;
    size_t fixed_b = (use_df ? 2 * m_f32_b : m_f32_b) + k_f64_b + ao_max_b;
    if (avail <= fixed_b + 1024ULL * 1024ULL) return -3;
    size_t fg_cap_b = avail - fixed_b;
    if (fg_cap_b > 168ULL * 1024ULL * 1024ULL) fg_cap_b = 168ULL * 1024ULL * 1024ULL;
    const size_t fg_elem_sz = use_pure_f32 ? sizeof(float) : sizeof(double);
    size_t per_pt_b = 2ULL * (size_t)n_vecs * (size_t)n_ao * fg_elem_sz;
    int chunk_pts = (int)(fg_cap_b / (per_pt_b > 0 ? per_pt_b : 1));
    if (chunk_pts < 256) return -3;
    if (chunk_pts > 16384) chunk_pts = 16384;
    if (chunk_pts < entry.total_grid_pts) chunk_pts = (chunk_pts / 256) * 256;
    if (chunk_pts > entry.total_grid_pts) chunk_pts = entry.total_grid_pts;

    size_t fg_elems = (size_t)n_vecs * (size_t)n_ao * (size_t)chunk_pts;
    size_t fg_b = fg_elems * fg_elem_sz;
    size_t peak_b = fixed_b + 2 * fg_b;
    int budget_err = -3;
    if (!g_drv.check_budget_and_free(peak_b, entry.memory_limit_bytes, &budget_err)) {
        return budget_err;
    }

    struct CosxBatchWsGuard {
        uint64_t d_m = 0, d_m_lo = 0, d_k = 0, d_f = 0, d_g = 0, d_ao_max = 0;
        ~CosxBatchWsGuard() {
            if (g_drv.cuMemFree) {
                if (d_m) g_drv.cuMemFree(d_m);
                if (d_m_lo) g_drv.cuMemFree(d_m_lo);
                if (d_k) g_drv.cuMemFree(d_k);
                if (d_f) g_drv.cuMemFree(d_f);
                if (d_g) g_drv.cuMemFree(d_g);
                if (d_ao_max) g_drv.cuMemFree(d_ao_max);
            }
            g_drv.transient_cosx_bytes = 0;
        }
    } ws;

    if (g_drv.cuMemAlloc(&ws.d_m, m_f32_b) != 0
        || (use_df && g_drv.cuMemAlloc(&ws.d_m_lo, m_f32_b) != 0)
        || g_drv.cuMemAlloc(&ws.d_k, k_f64_b) != 0
        || g_drv.cuMemAlloc(&ws.d_f, fg_b) != 0
        || g_drv.cuMemAlloc(&ws.d_g, fg_b) != 0
        || g_drv.cuMemAlloc(&ws.d_ao_max, ao_max_b) != 0) {
        return -4;
    }
    g_drv.transient_cosx_bytes = peak_b;

    std::vector<float> h_m_f32(vec_nn);
    for (size_t i = 0; i < vec_nn; ++i) h_m_f32[i] = (float)h_m_eff_packed[i];
    if (g_drv.cuMemcpyHtoD(ws.d_m, h_m_f32.data(), m_f32_b) != 0) return -5;
    if (use_df) {
        std::vector<float> h_m_lo(vec_nn);
        for (size_t i = 0; i < vec_nn; ++i) h_m_lo[i] = (float)(h_m_eff_packed[i] - (double)h_m_f32[i]);
        if (g_drv.cuMemcpyHtoD(ws.d_m_lo, h_m_lo.data(), m_f32_b) != 0) return -5;
    }

    const unsigned int z_blk = 256;
    unsigned int z_k_grd = (unsigned int)((vec_nn + z_blk - 1) / z_blk);
    void* z_kp[2] = { &ws.d_k, &vec_nn };
    if (g_drv.cuLaunchKernel(g_drv.fn_zero_doubles, z_k_grd, 1, 1, z_blk, 1, 1, 0, nullptr, z_kp, nullptr) != 0) {
        return -5;
    }

    static int prof_cosx = (std::getenv("CALCHEM_PROFILE") != nullptr) ? 1 : 0;
    double ms_f = 0.0, ms_sp = 0.0, ms_d = 0.0, ms_fp = 0.0, ms_k = 0.0;
    auto clk_now = []() { return std::chrono::steady_clock::now(); };
    auto clk_ms = [](std::chrono::steady_clock::time_point t0) {
        return std::chrono::duration<double, std::milli>(std::chrono::steady_clock::now() - t0).count();
    };
    auto t_tot0 = clk_now();
    int total_pts = entry.total_grid_pts;
    for (int pt_off = 0; pt_off < total_pts; pt_off += chunk_pts) {
        int cur_pts = (pt_off + chunk_pts <= total_pts) ? chunk_pts : (total_pts - pt_off);
        size_t cur_vec_elems = (size_t)n_ao * (size_t)cur_pts;
        size_t cur_fg_elems = (size_t)n_vecs * cur_vec_elems;
        uint64_t coords_ptr = entry.d_grid_coords + (size_t)pt_off * 3 * sizeof(double);

        if (use_pure_f32) {
            if (prof_cosx) t_tot0 = clk_now();
            unsigned int gx_f = (unsigned int)((cur_pts + 63) / 64);
            unsigned int gy_f = (unsigned int)((n_ao + 63) / 64);
            void* pf[8] = {
                &ws.d_m, &entry.d_grid_x_f32, &ws.d_f,
                &n_ao, &cur_pts, &total_pts, &pt_off, &n_vecs
            };
            if (g_drv.cuLaunchKernel(g_drv.fn_cosx_gemm_f_f32_out_f32, gx_f, gy_f, 1, 16, 16, 1, 0, nullptr, pf, nullptr) != 0) return -5;
            if (prof_cosx) { g_drv.cuCtxSynchronize(); ms_f += clk_ms(t_tot0); t_tot0 = clk_now(); }

            void* pam[5] = { &ws.d_f, &ws.d_ao_max, &n_ao, &cur_pts, &n_vecs };
            if (g_drv.cuLaunchKernel(g_drv.fn_cosx_ao_max_f32, (unsigned int)n_ao, 1, 1, 256, 1, 1, 0, nullptr, pam, nullptr) != 0) return -5;

            unsigned int z_g_grd = (unsigned int)((cur_fg_elems + z_blk - 1) / z_blk);
            void* z_gp[2] = { &ws.d_g, &cur_fg_elems };
            if (g_drv.cuLaunchKernel(g_drv.fn_zero_floats, z_g_grd, 1, 1, z_blk, 1, 1, 0, nullptr, z_gp, nullptr) != 0) return -5;

            float f_omega = (float)omega, f_alpha = (float)rsh_alpha, f_beta = (float)rsh_beta, f_thresh = (float)thresh;
            if (entry.n_sp > 0) {
                int pair_off = 0, bkt_cnt = entry.n_sp;
                void* p[21] = {
                    (void*)&entry.d_pairs, (void*)&entry.d_prims, (void*)&entry.d_hcoeff_f32,
                    (void*)&entry.d_grid_cx_f32, (void*)&entry.d_grid_cy_f32, (void*)&entry.d_grid_cz_f32, (void*)&entry.d_tile_bounds,
                    &ws.d_f, &ws.d_ao_max, &ws.d_g, &g_drv.d_boys_f32,
                    &pair_off, &bkt_cnt, &cur_pts, &pt_off, &n_ao, &f_omega, &has_omega, &f_alpha, &f_beta, &f_thresh
                };
                if (g_drv.cuLaunchKernel(g_drv.fn_cosx_contract_sp_f32, (unsigned int)bkt_cnt, 1, 1, 256, 1, 1, 0, nullptr, p, nullptr) != 0) return -5;
            }
            if (prof_cosx) { g_drv.cuCtxSynchronize(); ms_sp += clk_ms(t_tot0); t_tot0 = clk_now(); }
            if (entry.n_d > 0) {
                int pair_off = entry.n_sp, bkt_cnt = entry.n_d;
                void* p[21] = {
                    (void*)&entry.d_pairs, (void*)&entry.d_prims, (void*)&entry.d_hcoeff_f32,
                    (void*)&entry.d_grid_cx_f32, (void*)&entry.d_grid_cy_f32, (void*)&entry.d_grid_cz_f32, (void*)&entry.d_tile_bounds,
                    &ws.d_f, &ws.d_ao_max, &ws.d_g, &g_drv.d_boys_f32,
                    &pair_off, &bkt_cnt, &cur_pts, &pt_off, &n_ao, &f_omega, &has_omega, &f_alpha, &f_beta, &f_thresh
                };
                if (g_drv.cuLaunchKernel(g_drv.fn_cosx_contract_d_f32, (unsigned int)bkt_cnt, 1, 1, 128, 1, 1, 0, nullptr, p, nullptr) != 0) return -5;
            }
            if (prof_cosx) { g_drv.cuCtxSynchronize(); ms_d += clk_ms(t_tot0); t_tot0 = clk_now(); }
            unsigned int g_k = (unsigned int)((n_ao + 63) / 64);
            void* pk[8] = {
                &ws.d_g, &entry.d_grid_x_f32, &ws.d_k,
                &n_ao, &cur_pts, &total_pts, &pt_off, &n_vecs
            };
            if (g_drv.cuLaunchKernel(g_drv.fn_cosx_gemm_khat_f32_in_f32, g_k, g_k, 1, 16, 16, 1, 0, nullptr, pk, nullptr) != 0) return -5;
            if (prof_cosx) { g_drv.cuCtxSynchronize(); ms_k += clk_ms(t_tot0); t_tot0 = clk_now(); }
            continue;
        }

        if (prof_cosx) t_tot0 = clk_now();
        // 1. F[v, mu, g] = M_eff[v, mu, :] * X[:, pt_off + g]
        unsigned int gx_f = (unsigned int)((cur_pts + 63) / 64);
        unsigned int gy_f = (unsigned int)((n_ao + 63) / 64);
        if (use_df) {
            void* pf_df[10] = {
                &ws.d_m, &ws.d_m_lo, &entry.d_grid_x_f32, &entry.d_grid_x_lo_f32, &ws.d_f,
                &n_ao, &cur_pts, &total_pts, &pt_off, &n_vecs
            };
            if (g_drv.cuLaunchKernel(g_drv.fn_cosx_gemm_f_df, gx_f, gy_f, (unsigned int)n_vecs, 16, 16, 1, 0, nullptr, pf_df, nullptr) != 0) {
                return -5;
            }
        } else {
            void* pf[8] = {
                &ws.d_m, &entry.d_grid_x_f32, &ws.d_f,
                &n_ao, &cur_pts, &total_pts, &pt_off, &n_vecs
            };
            if (g_drv.cuLaunchKernel(g_drv.fn_cosx_gemm_f_f32, gx_f, gy_f, (unsigned int)n_vecs, 16, 16, 1, 0, nullptr, pf, nullptr) != 0) {
                return -5;
            }
        }

        if (prof_cosx) { g_drv.cuCtxSynchronize(); ms_f += clk_ms(t_tot0); t_tot0 = clk_now(); }
        // 2. ao_max[mu] = max_{v, g} |F[v, mu, g]|
        void* pam[5] = { &ws.d_f, &ws.d_ao_max, &n_ao, &cur_pts, &n_vecs };
        if (g_drv.cuLaunchKernel(g_drv.fn_cosx_ao_max, (unsigned int)n_ao, 1, 1, 256, 1, 1, 0, nullptr, pam, nullptr) != 0) {
            return -5;
        }

        // 3. Zero G and run 3c1e COSX contraction
        unsigned int z_g_grd = (unsigned int)((cur_fg_elems + z_blk - 1) / z_blk);
        void* z_gp[2] = { &ws.d_g, &cur_fg_elems };
        if (g_drv.cuLaunchKernel(g_drv.fn_zero_doubles, z_g_grd, 1, 1, z_blk, 1, 1, 0, nullptr, z_gp, nullptr) != 0) {
            return -5;
        }

        if (n_vecs == 1 || n_vecs == 2) {
            void* fn_sp = (n_vecs == 2) ? g_drv.fn_cosx_contract_sp_pair : g_drv.fn_cosx_contract_sp;
            void* fn_d  = (n_vecs == 2) ? g_drv.fn_cosx_contract_d_pair  : g_drv.fn_cosx_contract_d;
            if (entry.n_sp > 0) {
                int pair_off = 0, bkt_cnt = entry.n_sp;
                void* p[21] = {
                    (void*)&entry.d_pairs, (void*)&entry.d_prims, (void*)&entry.d_hcoeff, (void*)&entry.d_hcoeff_f32,
                    &coords_ptr, &ws.d_f, &ws.d_ao_max, &ws.d_g, &g_drv.d_boys_f64, &g_drv.d_boys_f32,
                    &pair_off, &bkt_cnt, &cur_pts, &n_ao, &omega, &has_omega, &rsh_alpha, &rsh_beta, &thresh,
                    (void*)&entry.d_tile_bounds, &pt_off
                };
                if (g_drv.cuLaunchKernel(fn_sp, (unsigned int)bkt_cnt, 1, 1, 256, 1, 1, 0, nullptr, p, nullptr) != 0) return -5;
            }
            if (prof_cosx) { g_drv.cuCtxSynchronize(); ms_sp += clk_ms(t_tot0); t_tot0 = clk_now(); }
            if (entry.n_d > 0) {
                int pair_off = entry.n_sp, bkt_cnt = entry.n_d;
                void* p[21] = {
                    (void*)&entry.d_pairs, (void*)&entry.d_prims, (void*)&entry.d_hcoeff, (void*)&entry.d_hcoeff_f32,
                    &coords_ptr, &ws.d_f, &ws.d_ao_max, &ws.d_g, &g_drv.d_boys_f64, &g_drv.d_boys_f32,
                    &pair_off, &bkt_cnt, &cur_pts, &n_ao, &omega, &has_omega, &rsh_alpha, &rsh_beta, &thresh,
                    (void*)&entry.d_tile_bounds, &pt_off
                };
                if (g_drv.cuLaunchKernel(fn_d, (unsigned int)bkt_cnt, 1, 1, 128, 1, 1, 0, nullptr, p, nullptr) != 0) return -5;
            }
        } else {
            if (entry.n_sp > 0) {
                int pair_off = 0, bkt_cnt = entry.n_sp;
                void* p[20] = {
                    (void*)&entry.d_pairs, (void*)&entry.d_prims, (void*)&entry.d_hcoeff, (void*)&entry.d_hcoeff_f32,
                    &coords_ptr, &ws.d_f, &ws.d_ao_max, &ws.d_g, &g_drv.d_boys_f64, &g_drv.d_boys_f32,
                    &pair_off, &bkt_cnt, &cur_pts, &n_ao, &n_vecs, &omega, &has_omega, &rsh_alpha, &rsh_beta, &thresh
                };
                if (g_drv.cuLaunchKernel(g_drv.fn_cosx_contract_batch_sp, (unsigned int)bkt_cnt, 1, 1, 256, 1, 1, 0, nullptr, p, nullptr) != 0) return -5;
            }
            if (entry.n_d > 0) {
                int pair_off = entry.n_sp, bkt_cnt = entry.n_d;
                void* p[20] = {
                    (void*)&entry.d_pairs, (void*)&entry.d_prims, (void*)&entry.d_hcoeff, (void*)&entry.d_hcoeff_f32,
                    &coords_ptr, &ws.d_f, &ws.d_ao_max, &ws.d_g, &g_drv.d_boys_f64, &g_drv.d_boys_f32,
                    &pair_off, &bkt_cnt, &cur_pts, &n_ao, &n_vecs, &omega, &has_omega, &rsh_alpha, &rsh_beta, &thresh
                };
                if (g_drv.cuLaunchKernel(g_drv.fn_cosx_contract_batch_d, (unsigned int)bkt_cnt, 1, 1, 128, 1, 1, 0, nullptr, p, nullptr) != 0) return -5;
            }
        }
        if (prof_cosx) { g_drv.cuCtxSynchronize(); ms_d += clk_ms(t_tot0); t_tot0 = clk_now(); }
        if (entry.n_f > 0) {
            int pair_off = entry.n_sp + entry.n_d, bkt_cnt = entry.n_f;
            size_t vec_bytes = cur_vec_elems * sizeof(double);
            for (int v = 0; v < n_vecs; ++v) {
                uint64_t f_ptr = ws.d_f + (size_t)v * vec_bytes;
                uint64_t g_ptr = ws.d_g + (size_t)v * vec_bytes;
                void* p[21] = {
                    (void*)&entry.d_pairs, (void*)&entry.d_prims, (void*)&entry.d_hcoeff, (void*)&entry.d_hcoeff_f32,
                    &coords_ptr, &f_ptr, &ws.d_ao_max, &g_ptr, &g_drv.d_boys_f64, &g_drv.d_boys_f32,
                    &pair_off, &bkt_cnt, &cur_pts, &n_ao, &omega, &has_omega, &rsh_alpha, &rsh_beta, &thresh,
                    (void*)&entry.d_tile_bounds, &pt_off
                };
                if (g_drv.cuLaunchKernel(g_drv.fn_cosx_contract_f, (unsigned int)bkt_cnt, 1, 1, 256, 1, 1, 0, nullptr, p, nullptr) != 0) return -5;
            }
        }

        if (prof_cosx) { g_drv.cuCtxSynchronize(); ms_fp += clk_ms(t_tot0); t_tot0 = clk_now(); }
        // 4. Khat[v, mu, nu] += G[v, mu, :] * X[nu, pt_off..]^T
        unsigned int g_k = (unsigned int)((n_ao + 63) / 64);
        if (use_df) {
            void* pk_df[9] = {
                &ws.d_g, &entry.d_grid_x_f32, &entry.d_grid_x_lo_f32, &ws.d_k,
                &n_ao, &cur_pts, &total_pts, &pt_off, &n_vecs
            };
            if (g_drv.cuLaunchKernel(g_drv.fn_cosx_gemm_khat_df, g_k, g_k, (unsigned int)n_vecs, 16, 16, 1, 0, nullptr, pk_df, nullptr) != 0) {
                return -5;
            }
        } else {
            void* pk[8] = {
                &ws.d_g, &entry.d_grid_x_f32, &ws.d_k,
                &n_ao, &cur_pts, &total_pts, &pt_off, &n_vecs
            };
            if (g_drv.cuLaunchKernel(g_drv.fn_cosx_gemm_khat_f32, g_k, g_k, (unsigned int)n_vecs, 16, 16, 1, 0, nullptr, pk, nullptr) != 0) {
                return -5;
            }
        }
        if (prof_cosx) { g_drv.cuCtxSynchronize(); ms_k += clk_ms(t_tot0); t_tot0 = clk_now(); }
    }

    if (g_drv.cuCtxSynchronize() != 0) return -5;
    if (prof_cosx) {
        std::fprintf(stderr, "[cosx_gpu] pts=%d vecs=%d thresh=%.1e df=%d pf32=%d f=%.1fms sp=%.1fms d=%.1fms fp=%.1fms k=%.1fms sum=%.1fms\n",
            total_pts, n_vecs, thresh, use_df ? 1 : 0, use_pure_f32 ? 1 : 0, ms_f, ms_sp, ms_d, ms_fp, ms_k, ms_f + ms_sp + ms_d + ms_fp + ms_k);
    }
    return (g_drv.cuMemcpyDtoH(h_khat_packed, ws.d_k, k_f64_b) == 0) ? 0 : -5;
#else
    (void)omega; (void)has_omega; (void)thresh;
    return -5;
#endif
}

int calchem_cuda_cosx_build_k_batch(
    uint64_t cosx_id,
    const double* h_m_eff_packed,
    double* h_khat_packed,
    int n_ao,
    int n_vecs,
    double omega,
    int has_omega,
    double thresh
) {
    return calchem_cuda_cosx_build_k_batch_rsh(
        cosx_id, h_m_eff_packed, h_khat_packed, n_ao, n_vecs,
        omega, has_omega, has_omega ? 0.0 : 1.0, has_omega ? 1.0 : 0.0, thresh
    );
}

int calchem_cuda_cosx_release(uint64_t cosx_id) {
    std::lock_guard<std::mutex> lock(rij_mutex);
#ifdef _WIN32
    if (cosx_id != 0) {
        auto it = g_drv.cosx_contexts.find(cosx_id);
        if (it != g_drv.cosx_contexts.end()) {
            it->second.free_all(g_drv.cuMemFree);
            g_drv.cosx_contexts.erase(it);
        }
    }
    return 0;
#else
    (void)cosx_id;
    return 0;
#endif
}

}


struct CosxGradTermAEntry {
    int n_pairs = 0;
    int n_ao = 0;
    uint64_t d_pairs = 0;
    uint64_t d_prims = 0;
    uint64_t d_hcoeff = 0;
    uint64_t d_da_hx = 0;
    uint64_t d_da_hy = 0;
    uint64_t d_da_hz = 0;
    size_t bytes = 0;
    void free_all(PFN_cuMemFree_v2 fn_free) {
        if (fn_free) {
            if (d_pairs) fn_free(d_pairs);
            if (d_prims) fn_free(d_prims);
            if (d_hcoeff) fn_free(d_hcoeff);
            if (d_da_hx) fn_free(d_da_hx);
            if (d_da_hy) fn_free(d_da_hy);
            if (d_da_hz) fn_free(d_da_hz);
        }
        d_pairs = d_prims = d_hcoeff = d_da_hx = d_da_hy = d_da_hz = 0;
        bytes = 0;
    }
};

static std::unordered_map<uint64_t, CosxGradTermAEntry> g_cosx_grad_entries;
static uint64_t g_next_cosx_grad_id = 1;

extern "C" uint64_t calchem_cuda_cosx_grad_term_a_create(
    const CosxGradPairGpu* h_pairs,
    int n_pairs,
    const CosxGradPrimGpu* h_prims,
    int n_prims,
    const double* h_hcoeff,
    size_t n_hcoeff,
    const double* h_da_hx,
    const double* h_da_hy,
    const double* h_da_hz,
    size_t n_da,
    int n_ao
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (!h_pairs || n_pairs <= 0 || !h_prims || n_prims <= 0 || !h_hcoeff || n_hcoeff == 0 || n_ao <= 0) return 0;
#ifdef _WIN32
    if (!g_drv.bind_context()) return 0;
    if (!g_drv.fn_cosx_grad_term_a || !g_drv.fn_zero_doubles) return 0;
    size_t pb = (size_t)n_pairs * sizeof(CosxGradPairGpu);
    size_t prb = (size_t)n_prims * sizeof(CosxGradPrimGpu);
    size_t hb = n_hcoeff * sizeof(double);
    size_t dab = (n_da > 0 ? n_da : 1) * sizeof(double);
    size_t tot = pb + prb + hb + 3 * dab;
    int berr = 0;
    if (!g_drv.check_budget_and_free(tot, (7ULL * 1024ULL * 1024ULL * 1024ULL), &berr)) return 0;

    CosxGradTermAEntry e;
    e.n_pairs = n_pairs;
    e.n_ao = n_ao;
    e.bytes = tot;
    if (g_drv.cuMemAlloc(&e.d_pairs, pb) != 0
        || g_drv.cuMemAlloc(&e.d_prims, prb) != 0
        || g_drv.cuMemAlloc(&e.d_hcoeff, hb) != 0
        || g_drv.cuMemAlloc(&e.d_da_hx, dab) != 0
        || g_drv.cuMemAlloc(&e.d_da_hy, dab) != 0
        || g_drv.cuMemAlloc(&e.d_da_hz, dab) != 0) {
        e.free_all(g_drv.cuMemFree);
        return 0;
    }
    if (g_drv.cuMemcpyHtoD(e.d_pairs, h_pairs, pb) != 0
        || g_drv.cuMemcpyHtoD(e.d_prims, h_prims, prb) != 0
        || g_drv.cuMemcpyHtoD(e.d_hcoeff, h_hcoeff, hb) != 0) {
        e.free_all(g_drv.cuMemFree);
        return 0;
    }
    if (n_da > 0 && h_da_hx && h_da_hy && h_da_hz) {
        if (g_drv.cuMemcpyHtoD(e.d_da_hx, h_da_hx, dab) != 0
            || g_drv.cuMemcpyHtoD(e.d_da_hy, h_da_hy, dab) != 0
            || g_drv.cuMemcpyHtoD(e.d_da_hz, h_da_hz, dab) != 0) {
            e.free_all(g_drv.cuMemFree);
            return 0;
        }
    }
    uint64_t id = g_next_cosx_grad_id++;
    g_cosx_grad_entries.emplace(id, e);
    return id;
#else
    return 0;
#endif
}

extern "C" void calchem_cuda_cosx_grad_term_a_free(uint64_t id) {
    std::lock_guard<std::mutex> lock(rij_mutex);
#ifdef _WIN32
    auto it = g_cosx_grad_entries.find(id);
    if (it != g_cosx_grad_entries.end()) {
        if (g_drv.bind_context()) {
            it->second.free_all(g_drv.cuMemFree);
        }
        g_cosx_grad_entries.erase(it);
    }
#else
    (void)id;
#endif
}

extern "C" int calchem_cuda_cosx_grad_term_a_run(
    uint64_t id,
    const double* h_coords,
    const int* h_host_atoms,
    const double* h_f_spins,
    const double* h_ao_max,
    double eta0,
    double eta1,
    int n_spins,
    int n_pts,
    int n_atoms,
    double omega,
    int has_omega,
    double thresh,
    double* h_grad_out
) {
    std::lock_guard<std::mutex> lock(rij_mutex);
    if (id == 0 || !h_coords || !h_host_atoms || !h_f_spins || !h_ao_max || !h_grad_out || n_pts <= 0 || n_atoms <= 0 || n_spins <= 0 || n_spins > 2) return -1;
#ifdef _WIN32
    if (!g_drv.bind_context()) return -3;
    auto it = g_cosx_grad_entries.find(id);
    if (it == g_cosx_grad_entries.end()) return -2;
    CosxGradTermAEntry& e = it->second;

    size_t cb = (size_t)n_pts * 3 * sizeof(double);
    size_t hab = (size_t)n_pts * sizeof(int);
    size_t fb = (size_t)n_spins * (size_t)e.n_ao * (size_t)n_pts * sizeof(double);
    size_t amb = (size_t)e.n_ao * sizeof(double);
    size_t g_elems = (size_t)n_atoms * 3;
    size_t gb = g_elems * sizeof(double);

    struct Ws {
        uint64_t d_c = 0, d_ha = 0, d_f = 0, d_am = 0, d_g = 0;
        ~Ws() {
            if (g_drv.cuMemFree) {
                if (d_c) g_drv.cuMemFree(d_c);
                if (d_ha) g_drv.cuMemFree(d_ha);
                if (d_f) g_drv.cuMemFree(d_f);
                if (d_am) g_drv.cuMemFree(d_am);
                if (d_g) g_drv.cuMemFree(d_g);
            }
        }
    } ws;

    if (g_drv.cuMemAlloc(&ws.d_c, cb) != 0
        || g_drv.cuMemAlloc(&ws.d_ha, hab) != 0
        || g_drv.cuMemAlloc(&ws.d_f, fb) != 0
        || g_drv.cuMemAlloc(&ws.d_am, amb) != 0
        || g_drv.cuMemAlloc(&ws.d_g, gb) != 0) {
        return -4;
    }
    if (g_drv.cuMemcpyHtoD(ws.d_c, h_coords, cb) != 0
        || g_drv.cuMemcpyHtoD(ws.d_ha, h_host_atoms, hab) != 0
        || g_drv.cuMemcpyHtoD(ws.d_f, h_f_spins, fb) != 0
        || g_drv.cuMemcpyHtoD(ws.d_am, h_ao_max, amb) != 0) {
        return -5;
    }
    void* zp[2] = { &ws.d_g, &g_elems };
    unsigned int zgrd = (unsigned int)((g_elems + 255) / 256);
    if (g_drv.cuLaunchKernel(g_drv.fn_zero_doubles, zgrd, 1, 1, 256, 1, 1, 0, nullptr, zp, nullptr) != 0) return -5;

    void* kp[22] = {
        &e.d_pairs, &e.d_prims, &e.d_hcoeff, &e.d_da_hx, &e.d_da_hy, &e.d_da_hz,
        &ws.d_c, &ws.d_ha, &ws.d_f, &ws.d_am,
        &eta0, &eta1, &n_spins, &e.n_pairs, &n_pts, &e.n_ao,
        &omega, &has_omega, &thresh, &g_drv.d_boys_f64, &g_drv.d_boys_f32, &ws.d_g
    };
    if (g_drv.cuLaunchKernel(g_drv.fn_cosx_grad_term_a, (unsigned int)e.n_pairs, 1, 1, 128, 1, 1, 0, nullptr, kp, nullptr) != 0) return -5;
    if (g_drv.cuCtxSynchronize() != 0) return -5;
    if (g_drv.cuMemcpyDtoH(h_grad_out, ws.d_g, gb) != 0) return -5;
    return 0;
#else
    return -5;
#endif
}
