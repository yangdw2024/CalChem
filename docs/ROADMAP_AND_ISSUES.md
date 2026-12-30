# CalChem 全量问题台账与分阶段推进总规划

> **生效日期**：2026-12-30（`v0.10.0` 发版前收口封板版；`v1.0.0` P1 路线图冻结）  
> **当前基线**：`v0.10.0`（完成 M1–M4 + 4 项 P0 发版收口：`DLPNO-CCSD(T0)` 动态分批防 OOM、`2C-X2C snso` 条件数/正定性护栏、红线 R3/R2 清零、全链 `0.10.0` 同步与诚实 Experimental/Preview 边界标注）。  
> **强制前置约束**：本规划下的一切研发、测试、基准对比与汇报，必须无条件遵守仓库根目录最高执行铁律 [AGENTS.md](../AGENTS.md)。

---

## 0. `v0.10.0` → 真正 `v1.0.0` 三大 P1 准入门槛（本轮 `v0.10.0` 不动）

1. **M5（科学精度与鲁棒性清零）**：
   - 修复 `SFX2C-1e` `ch2br_uks` 梯度残差（`6.05e-5 -> <1e-5 Eh/Bohr`）与 `HI/AuH` 重核 DFT 格点收敛；
   - 解决 `CASSCF` `H2O(4,4)` 尾振与局部极小问题；
   - 为 `MECP` 补齐 `--root-track`（攻克 `C4H4S S1/T2`）及同自旋 `SA-CASSCF` 解析 NACV（攻克 `C2H4 CI`）；
   - 将 `DLPNO TightPNO` 在 `S66` π-π 二聚体上的残差从 `-0.30/-0.32 kcal/mol` 压至 `<0.15 kcal/mol`。
2. **M6（PBC / DLPNO / amfX2C 性能追平）**：
   - `PBC` 纯 CPU 8T 至少追平 PySCF 8T（消灭当前 `1.5×–10.5×` 落后），打通 `PBC --gpu` 真实加速并补齐周期性解析梯度与 `HSE06`；
   - 压低 `amfX2C` 2e 原子平均场积分耗时（解决 `HI` `126 s` 悬崖）；
   - 提升 `DLPNO --gpu` 在 24–50 原子体系上的端到端加速比。
3. **M7（架构拆巨石与 SemVer 1.0 API 冻结）**：
   - 拆分 4 个 >5,000 行巨石文件：`cuda_kernels.cu`（`26,898` 行）、`density_fitting.rs`（`7,742` 行）、`cosx.rs`（`6,963` 行）、`direct_fock.rs`（`5,240` 行）；
   - 清理生产路径中 `52` 处 `.unwrap()`（优先 `direct_fock.rs` 14、`fxc.rs` 8、`casscf.rs` 7、`vxc.rs` 6）；
   - 审计 13 个库 crate 顶层 `lib.rs` 暴露的 `454` 个 `pub` 符号及 `calchem-cli/src/{main.rs,args.rs}`，引入 `#[non_exhaustive]`、收敛公共导出面并建立 JSON Output Schema 版本契约。

---

---

## 1. 当前真实基线与能力边界（客观盘点）

### 1.1 版本与交付状态
| 状态层级 | 当前真实状态 | 说明 |
|---|---|---|
| **当前版本 (`v0.9.0`, M1–M5)** | **2026-12-26 本地封板准备** | 完成单二进制动态 CUDA 加载（零硬 CUDA DLL/so 依赖）、外部 `.gbs`/BSE、`g`-shell `L=4`、`RI-CCSD(T)` GPU、字符串 `FCI`/`CASSCF`/`SA-CASSCF`/`SC-NEVPT2`、`SFX2C-1e`、`EPR g/A`、`CIF` 晶体嵌入、构象集合检索，以及五大引擎（`CalChem`/`PySCF 2.15.1`/`ORCA 6.1.1`/`G16`/`REST 2026.1.1`）`GMTKN55`/`S66`/`QUESTDB` 国际基准集实测对标（详见 [`docs/INTERNATIONAL_BENCHMARKS_V090.md`](INTERNATIONAL_BENCHMARKS_V090.md)）。 |
| **基线版本 (`v0.8.0`, Git `c07f625`)** | **2026-12-24 已发布** | 完成 `v0.7.0` + `v0.8.0` M1~M5（cuBLAS/cuSOLVER、`RI-ADC(2)`/`SOS-ADC(2)`、`TDDFT-ris`/`TDA-ris`、checkpoint/resume、QCSchema CLI、ASE Calculator 与 GROMACS-to-QM/MM 桥接）；当前进入 `v0.9.0` 收官封板。 |
| **封板基线 (`v0.2.3`, Git `27929de`)** | **2026-11-24 已发布** | 完成 `OPEN-01/02/03` 物理闭环与 `calchem-py` 剥离；冻结二进制 `C00AB91F...` 备份于 `$BENCHMARK_ROOT/pilot/v023_final_C00AB91F/calchem_cli_C00AB91F.exe`；GitHub Release `456555083`（`windows-latest` CI 成功，`ubuntu-latest` CI 失败）与 `@yangdw2024/calchem@0.2.3` 已发布。 |
| **历史发布版 (`v0.3.0`, Phase 3 + Tier-5)** | **2026-11-26 终验通过，已封板** | 完成 **OPEN-04**（Pure CPU SCF + TD-DFT 批量收缩，以及 CUDA `sm_120` GPU F-shell RI-J 3c / Direct-K / TD-DFT 响应 / 解析梯度全链路卸载）与 3 轮 Tier-5 白盒红队对抗加固；`cargo test --workspace` **`230 passed, 0 failed, 1 ignored`**（72 suites）、`cargo clippy` **exit 0**、`scripts/test_verify_calchem_job.py` **2/2 passed**。最终二进制 `build_target/release/calchem_cli.exe`（`22,292,480` B，SHA256 `C9F553BB0F96D183F34BD1E4A79563D0FAF750C33EFC3B6B9426DD908F1FD653`）已完成 `$BENCHMARK_ROOT/phase3_m6/final_benchmarks/` 全量实测。 |

### 1.2 真实长板 vs 真实短板（不夸大、不贬低）
- **✅ 真实长板（源码与 `C9F553BB...` 实测已验证）**：
  1. **Pure CPU 8T 已追平/小幅反超 Caffeine G16 8T**：Direct4c 单点 `31.15 s`（`+0.0079 kcal/mol`，`8.16x` v0.2.3 / `1.01x` G16）、`auto-jfit` 单点 `26.77 s`（`-0.0859 kcal/mol`，`3.54x` v0.2.3 / `1.18x` G16）、5 根 Full-LR TD-DFT `174.53 s`（`max|Δω|=0.000233 eV`，`29.33x` v0.2.3 `5119.84 s` / `1.10x` G16 `192.2 s`）；同时修复 `v0.2.3` `wB97X-D` 能量漏计色散（`IC2F` 从 `+9.18` 降至 `-0.0366 kcal/mol`）。
  2. **CUDA GPU `sm_120` 覆盖 F-shell / Direct-K / TD-DFT / 解析梯度且全程零回退**：74 项 `含 GPU` E2E 与 3 项独立 GPU 运行 `gpu_fallback_invocations == 0`；Direct4c CPU 与 GPU 一致性 `<= 1.89e-11 Eh` / `<= 5.11e-10 Eh/Bohr`。`含 GPU` 实测：Caffeine SP `13.45–14.02 s`、Caffeine LR-TDDFT `96.43 s`（`1.81x` CPU / `53.09x` v0.2.3）、`IC2F` SP `15.61–16.14 s`、`IC2F` LR-TDDFT `105.50 s`（`2.72x` CPU）、`pm6_l8bo_60` B3LYP `292.75 s`（`6.87x` CPU `2011.78 s`）。
  3. **质量与契约防线**：`cargo test` `230/0/1`、`clippy` 0 错、`npm/index.js` 严格 fail-fast `CALCHEM_BIN`、[verify_calchem_job.py](../scripts/verify_calchem_job.py) 支持 `--gpu` 严检与防绕过单测。
- **⚠️ 真实短板（必须继续解决，不隐藏）**：
  1. **E2E 与梯度精度/速度未过门禁项**：CPU (`83/92`) 与 GPU (`65/74`) 均一致存在 **7 项失败 + 2 项已知超标**：
     - 3 项 `PBE/auto-jfit`（`C4H4S` `-0.1307`、`Caffeine` `-0.1820`、`pm6_l8bo_60` `-2.1029 kcal/mol`）；
     - `C2H3F` Full-LR TD-DFT (`nstates=3`) 低激发态根序差异（`max|Δω| = 0.74776 eV`）；
     - `Caffeine` / `IC2F` `B3LYP-D3BJ/6-31G(d,p)` `Fine` 格点解析梯度相对 G16 默认 `UltraFine` 偏差 `1.39e-4–2.22e-4 Eh/Bohr`（Direct4c 与 RI-J 均一致出现），且总耗时仍慢于 G16 8T（Direct4c 梯度 CPU `261.90 s` / GPU `48.52 s` vs G16 `40.2 s`；`IC2F` CPU `403.77 s` / GPU `62.08 s` vs G16 `43.9 s`）。
  2. **其余慢于 G16 8T 项**：`IC2F wB97X-D RI-J`（CPU `251.50 s` / GPU `61.50 s` vs G16 `55.9 s`）、`IC2F LR-TDDFT` 纯 CPU（`287.82 s` vs G16 `176.0 s`）、`IC2F Direct4c SP` 纯 CPU（`57.16 s` vs G16 `43.9 s`）、`C4H4S Direct4c Grad` 纯 CPU（`9.49 s` vs G16 `5.7 s`）。
  3. **优化器仍为笛卡尔 BFGS**：缺少冗余内坐标（DLC）优化器（`OPEN-05`）。
  4. **大体系阶梯尚未完整**：`pm6_l8bo_60`（`B3LYP`）与 `D18`（`STO-3G`）仅验证 SCF 收敛，缺 G16 基准能及 `72/94/199/726` 原子极化基组梯度/频率验证（`OPEN-07/08`）。

---

## 2. 全部已知问题总台账

### 2.1 已修复并实测闭环项（`v0.2.3` + `v0.3.0`）
- **P0-01 ~ P0-05, P1-01 ~ P1-04**：见 `v0.2.3` 归档验收记录（已全部通过）。
- **OPEN-01 / OPEN-02 / OPEN-03**：`v0.2.3` 完成单哈希精度闭环，`v0.3.0` 进一步将 Caffeine LR-TDDFT 5 根从 `5119.84 s` 降至 `174.53 s`（纯 CPU）/ `96.43 s`（含 GPU）。
- **OPEN-04（Phase 3 CPU + GPU 攻坚）**：✅ 已交付 `v0.3.0`（`C9F553BB...`、`230/0/1`、`clippy=0`、CPU `83/92` & GPU `65/74` `fb=0`），并将遗留的梯度网格偏差/耗时、PBE RI-J 偏差与 `C2H3F` TD-DFT 根序拆分至下方 **OPEN-09 / OPEN-10** 跟进。
- **OPEN-06（文档纠偏与 `v0.2.3` / `v0.3.0` 发布对齐）**：✅ 已对齐并随 `v0.3.0` 更新发布。

### 2.2 尚未闭合的待办问题（按 `2026-11-26` 冻结的 Phase 4 / `v0.4.0` 优先级排序）

| 编号 | 优先级 | 问题描述 | 根因 / 现状 | 关单验收标准 |
|---|---|---|---|---|
| **OPEN-09** | **P0（Phase 4 M1 + M2）** | 格点梯度偏差（`1.39e-4–2.22e-4 Eh/Bohr`）、全尺度 Pure CPU 8T 性能慢于 G16、`C2H3F` TD-DFT 根序差异 & `ethanol/DMSO` SMD CDS 符号偏差 | Becke `k=3` 与 G16 `UltraFine` 格点差异；`EriPairData` 堆分配/串行 1e 导数/缺 SIMD 与 RSH 筛选导致 `post_scf`（`231.9 s`/`346.8 s`）与 `wB97X-D`（`249.7 s`）慢于 G16；`C2H3F` G16 `nstates=3` 漏根待交叉核实 | 引入 SSF + 剪枝 SG-3/UltraFine 格点（CPU/GPU 含权重核导数）使梯度 `< 1e-4 Eh/Bohr`；全尺度（20–24 原子经典全集 + 60 原子 `pm6_l8bo_60`）Pure CPU 8T 全面快于 G16 8T（L1 不达标则自动触发 L2 COSX/RI-K），`含 GPU` `fb == 0`；`C2H3F` TD-DFT 与 `ethanol/DMSO` CDS 偏差清零 |
| **OPEN-10** | **P0（Phase 4 M1）** | `PBE/auto-jfit`（`-0.13` 至 `-2.10 kcal/mol`）、`def2-jfit-f`（`-0.12` / `-0.36 kcal/mol`）与 `STO-3G` RI-J（`-4.08 kcal/mol`）误差 | AutoAux 指数/公比及 `compact_large` 规则在 `PBE` 下欠拟合；`def2-jfit-f` 在 `6D/10F` 下归一化/收缩待审计 | 升级 `auto-jfit` 与修正 `def2-jfit-f`，使极化基组 `PBE/B3LYP` 均 `<= 0.1 kcal/mol`（`trunc == 0`）；`STO-3G + --rij` 输出显式精度告警并建议 `--direct` |
| **OPEN-05** | **P1（Phase 4 M3）** | 优化器为笛卡尔 BFGS，缺少冗余内坐标（DLC）与驻点衔接工作流 | Rust `calchem-opt` 当前仅实现笛卡尔 BFGS/P-RFO | 实现完整 DLC（成键 + 氢键 + 分子间非键、Wilson $B$ / SVD、信赖域 RFO 极小值 + TS P-RFO + IRC）与 `Opt -> Freq` 闭环；极小值步数下降且 `n_imag == 0`，经典 TS `n_imag == 1` |
| **OPEN-11** | **P1（Phase 4 M3 新增）** | 解析 PCM/SMD 核梯度未实现，CLI `--solv` 仅支持单点能 | `calchem-solv/src/gradient.rs` `compute_pcm_gradient_analytic` 为 `UnsupportedMethod` 空桩，`cavity.rs` 为硬截断 | 升级 SwiG 光滑空腔、实现解析 `C-PCM/COSMO/IEF-PCM/SMD` 核梯度与 SMD-CDS 核导数（全松弛 SCRF vs 中心 FD `< 1e-6 Eh/Bohr`），打通 CLI `--solv ... --task grad/opt/freq` |
| **OPEN-07** | **P2（拆分为 Phase 4 M4 与 Phase 5）** | `ubuntu-latest` CI `disk_diis` 测试失败、crate 版本未对齐、四引擎对照表未闭环 | `diis.rs:476` 使用 Windows 专用 `"NUL:\..."` 路径；`crates/*/Cargo.toml` 停留在 `0.2.2` | **Phase 4 M4**：修复跨平台 `disk_diis` 测试使 Linux/Windows CI 全绿，并统一 `crates/*/Cargo.toml` 与 `npm/` 至 `0.4.0`；**Phase 5**：补完 G16/ORCA/REST 四引擎同条件全表 |
| **OPEN-08** | **P2（Phase 5 / `v0.5.0` Non-goal）** | `72 / 94 / 199 / 726` 原子超大体系与球谐 `5D/7F` / `def2` / meta-GGA / 激发态梯度 | 超出 `v0.4.0` 聚焦 20–60 原子高精度高速闭环的范围 | **明确延后至 Phase 5 (`v0.5.0`)**：`5D/7F` + `def2-SVP/TZVP` / `6-311G(d,p)`、meta-GGA（`M06-2X/r2SCAN`）、UKS/RI-J/激发态梯度 TD-DFT 及 `72–726` 原子大体系阶梯 |

---

## 3. 分阶段推进路线图（硬门禁驱动，不达标不进下一阶段）

```mermaid
flowchart LR
    P1["Phase 1: 精度与正确性收口\n(OPEN-01 / 02 / 03) ✅"]
    P2["Phase 2: 文档纠偏与 v0.2.3 发布\n(OPEN-06) ✅"]
    P3["Phase 3: CPU/GPU 攻坚与 v0.3.0 发布\n(OPEN-04 + Tier-5) ✅"]
    P4["Phase 4 (v0.4.0): 精度清零 + 全尺度反超G16 + DLC & 解析PCM/SMD Opt + Linux CI\n(Wave A: G16基线/M1/M2 -> Wave B: M3/M4)"]
    P5["Phase 5 (v0.5.0): 5D/7F + def2/meta-GGA + 四引擎全表 + 72–726原子\n(OPEN-07后半 / OPEN-08)"]
    P1 --> P2 --> P3 --> P4 --> P5
```

### 已完成阶段
- **Phase 1（`OPEN-01 / 02 / 03`）**：✅ 冻结二进制 `C00AB91F...` 单哈希验收闭环。
- **Phase 2（`OPEN-06`）**：✅ `v0.2.3` 提交、打 tag、`windows-latest` CI 与 GitHub Release / `npm@0.2.3` 发布完成。
- **Phase 3（`OPEN-04` + Tier-5 加固 + `v0.3.0`）**：✅ 完成纯 CPU（DirectFock 筛选缓存、增量 ΔP、SAD 初猜、TD-DFT 批量收缩）与 CUDA GPU（F-shell `L<=3` RI-J 3c、杂化 `Direct-K`、TD-DFT 响应收缩、解析梯度）全链路开发、3 轮 Tier-5 对抗加固（`230/0/1`、`clippy=0`）、92 CPU / 74 GPU E2E 复测及独立 `VICTORY CONFIRMED` 终验，并推进 `v0.3.0` GitHub/npm 发布。

### Phase 4 / `v0.4.0` 冻结蓝图（历史归档，目标产物统一落盘 `$BENCHMARK_ROOT/phase4/`）
- **Wave A（基线补齐 + M1 精度清零 + M2 全尺度性能攻坚）**：
  - **Phase A0**：补齐 `C2H3F (nstates=10)`、`Aspirin`、`Alanine dipeptide`、`Anthracene`、`Benzene dimer`、`SN2 TS`、`Diels-Alder TS`、`Acetic/Ethanol` SMD(Water/DMSO) 与 `pm6_l8bo_60`（PBE+B3LYP `sp`/`force`）同机 G16 8T 基准。
  - **M1**：SSF + 剪枝 SG-3/UltraFine 格点（CPU/GPU 含权重核导数）收口梯度 `< 1e-4 Eh/Bohr`；升级 `auto-jfit` 与修复 `def2-jfit-f` 使极化基组 `PBE/B3LYP <= 0.1 kcal/mol`（`STO-3G+--rij` 显式告警）；闭环 `C2H3F` TD-DFT 根序与 `ethanol/DMSO` SMD CDS 符号偏差；原 E2E 92 CPU / 74 GPU **0 FAIL**。
  - **M2**：先做 `CALCHEM_PROFILE=1` 阶段耗时拆解，再按 L1（去 `EriPairData` 堆分配 `vrr_cache`、收缩级 HGP/MD + 平移不变性、Zen 5 AVX2/AVX-512 SIMD、并行 1e 导数、格点复用、RSH 筛选、CUDA 权重导数/grad4c 优化）实施；若 L1 后 20–24 原子或 60 原子 `pm6_l8bo_60` 任一 Pure CPU 8T 指标仍慢于 G16 8T，则**自动触发 L2（COSX / RI-K 含解析梯度）**，直至全尺度 Pure CPU 8T 全面快于 G16 8T 且 `含 GPU` `fb == 0`。
- **Wave B（M3 气液相实用闭环 + M4 重度全集终验与封板）**：
  - **M3**：`calchem-opt` 实现完整 DLC（成键 + 氢键 + 分子间非键、Wilson $B$/SVD、信赖域 RFO + TS P-RFO + IRC）与 `Opt -> Freq` 闭环；`calchem-solv` 升级 SwiG 光滑空腔并实现解析 `C-PCM/COSMO/IEF-PCM/SMD` 核梯度（全松弛 SCRF vs FD `< 1e-6 Eh/Bohr`），打通 CLI 液相 Grad/Opt/Freq。
  - **M4**：完成重度化学全集（`Caffeine`, `IC2F`, `Anthracene`, `Aspirin`, `Alanine dipeptide`, `Benzene dimer`, `SN2 TS`, `Diels-Alder TS`, `Acetic/Ethanol/Aspirin` SMD, `pm6_l8bo_60`）终验；修复 Linux CI `disk_diis` 单测；统一 14 个 `Cargo.toml` 与 `npm/` 至 `0.4.0` 并冻结单 SHA256 发布。
- **Non-goals（延后至 Phase 5 / `v0.5.0`）**：球谐 `5D/7F`、`def2-SVP/TZVP` / `6-311G(d,p)` / 弥散 `+`、meta-GGA（`M06-2X/r2SCAN/TPSSh`）、UKS/RI-J/激发态梯度 TD-DFT、G16/ORCA/REST 四引擎全表、`72–726` 原子阶梯实测、解析 Hessian。
