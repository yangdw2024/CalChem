<div align="center">

<img src="./docs/assets/icon-256.png" width="84" height="84" alt="CalChem 3D 量子化学图标" />

# CalChem

**`25.6 MB` 纯 Rust + 动态 CUDA 量子化学引擎 —— 零 Fortran / C++ / Python 运行依赖，22/22 能力覆盖，30 秒装完就能算。**

[![CI](https://github.com/yangdw2024/CalChem/actions/workflows/ci.yml/badge.svg)](https://github.com/yangdw2024/CalChem/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/yangdw2024/CalChem?color=0ea5e9&label=Release)](https://github.com/yangdw2024/CalChem/releases)
[![PyPI](https://img.shields.io/pypi/v/calchem-qc?color=2563eb&label=PyPI)](https://pypi.org/project/calchem-qc/)
[![npm](https://img.shields.io/npm/v/@yangdw2024/calchem?color=dc2626&label=npm)](https://www.npmjs.com/package/@yangdw2024/calchem)
[![Crates.io](https://img.shields.io/crates/v/calchem-cli?color=d97706&label=crates.io)](https://crates.io/crates/calchem-cli)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24931948.svg)](https://doi.org/10.5281/zenodo.24931948)
[![License](https://img.shields.io/badge/License-Apache_2.0-10b981.svg)](./LICENSE)

<p>
  <a href="https://yangdw2024.github.io/CalChem/?lang=zh">产品官网</a> ·
  <a href="https://yangdw2024.github.io/CalChem/manual.html">在线交互手册</a> ·
  <a href="./docs/TUTORIAL.md">新手实战教程</a> ·
  <a href="./docs/INTERNATIONAL_BENCHMARKS_V090.md">五引擎基准</a> ·
  <a href="./docs/NATIVE_METHOD_BOUNDARIES.md">方法适用边界</a> ·
  <a href="./paper/paper.md">JOSS 草稿</a>
</p>

<p><a href="./README.md">English</a> · <strong>简体中文</strong></p>

<picture>
  <source media="(prefers-color-scheme: dark)" srcset="./docs/assets/hero-dark.svg" />
  <source media="(prefers-color-scheme: light)" srcset="./docs/assets/hero-light.svg" />
  <img src="./docs/assets/hero-light.svg" width="900" alt="CalChem 单二进制架构图：纯 Rust + 动态 CUDA 内核至四大入口与科研生态接力" />
</picture>

</div>

> **科学诚实声明（`v0.10.2`）**：`PBC`（`RSGDF` / 能带 / DOS）、`2C-X2C` / `amfX2C` 与 `SA-CASSCF MECI` 在 `v0.10.x` 属 **Experimental / Preview（预览态）**。进程退出码为 `0` 仅代表程序正常结束，不替代基组收敛检验、虚频排查与方法边界核对。完整边界详见 [`docs/NATIVE_METHOD_BOUNDARIES.md`](./docs/NATIVE_METHOD_BOUNDARIES.md) 与 [`docs/INTERNATIONAL_BENCHMARKS_V0100.md`](./docs/INTERNATIONAL_BENCHMARKS_V0100.md)。

---

## 30 秒极速安装

### Python（`pip`）· Node.js（`npx`）· 源码（`cargo`）

```bash
# 推荐科研用户：自动拉取预编译单二进制并做 SHA-256 校验
pip install -U calchem-qc

# 免全局安装，直接运行
npx @yangdw2024/calchem doctor

# 从源码编译（Rust）
cargo install --git https://github.com/yangdw2024/CalChem calchem-cli
```

> **交给 AI Agent 一句话安装**：
> ```text
> 请帮我安装 CalChem（pip install -U calchem-qc），运行 `calchem doctor` 检查 CPU 线程数和可选 NVIDIA CUDA 显存，再运行 `calchem demo` 并汇报总能量、HOMO-LUMO 能隙与耗时。
> ```

### GitHub Release 三端直链下载（`v0.10.2`）

| 平台 | 安装包 | 文件大小 | 架构与 GPU 支持 |
| --- | --- | ---: | --- |
| **Windows x64** | [`calchem_cli-windows-x86_64.zip`](https://github.com/yangdw2024/CalChem/releases/latest/download/calchem_cli-windows-x86_64.zip) | **25.69 MB** | 通用 CPU + 动态 CUDA（`nvcuda.dll`） |
| **Linux x64** | [`calchem_cli-linux-x86_64.tar.gz`](https://github.com/yangdw2024/CalChem/releases/latest/download/calchem_cli-linux-x86_64.tar.gz) | **25.35 MB** | 通用 CPU + 动态 CUDA（`libcuda.so.1`） |
| **macOS arm64** | [`calchem_cli-macos-arm64-cpu.tar.gz`](https://github.com/yangdw2024/CalChem/releases/latest/download/calchem_cli-macos-arm64-cpu.tar.gz) | **6.72 MB** | Apple Silicon CPU（`NEON`） |
| **校验清单** | [`SHA256SUMS.txt`](https://github.com/yangdw2024/CalChem/releases/latest/download/SHA256SUMS.txt) | — | Release 全量 SHA-256 校验文件 |

> **中国大陆下载加速提示**：若首次拉取较慢，运行 `calchem doctor` 前设置环境变量 `CALCHEM_RELEASE_BASE_URL="https://ghfast.top/https://github.com/yangdw2024/CalChem/releases/download"`，或将手动解压后的可执行文件路径赋给 `CALCHEM_BIN`。

### 3 条命令走完首次计算

```bash
calchem doctor                                   # 环境体检：探测 CPU / CUDA 显存并跑 <30 ms 水分子自检
calchem demo                                     # 零输入文件体验内置水分子 DFT 计算
calchem mol.xyz --preset standard --write-fchk mol.fchk   # B3LYP-D3(BJ)/def2-SVP + RIJCOSX + 导出 .fchk
```

---

## 实测五引擎基准（同宿主机严格隔离）

所有数字 100% 源自仓库内已落盘日志（[`docs/INTERNATIONAL_BENCHMARKS_V090.md`](./docs/INTERNATIONAL_BENCHMARKS_V090.md) 与 [`docs/INTERNATIONAL_BENCHMARKS_V0100.md`](./docs/INTERNATIONAL_BENCHMARKS_V0100.md)），在 **AMD Ryzen 7 9700X（限定 8 计算线程，16 GB 内存）+ NVIDIA RTX 5060 Ti 8 GiB（`sm_120`）** 上严格串行跑出。纯 CPU `8T` 与单卡 `8T + GPU` 成绩分栏展示，绝不混比。

<p align="center">
  <img src="./docs/assets/bench_same_cond_cpu_and_gpu.svg" width="900" alt="CalChem 同宿主机纯 CPU 8T 与单卡 8T+GPU 实测耗时对比图" />
</p>

<p align="center">
  <img src="./docs/assets/bench_accuracy_matrix.svg" width="900" alt="CalChem GMTKN55 与 S66/S22 五引擎精度矩阵图" />
</p>

### 关键实测成绩与诚实短板

| 评测维度 | 实测结果（源自落盘日志） | 来源 |
| --- | --- | --- |
| **GMTKN55 反应能一致性** | `B3LYP-D3BJ/def2-TZVP` 闭壳层 MAE **`0.0011`**（vs PySCF）/ **`0.0014 kcal mol⁻¹`**（vs G16）；`RI-MP2/cc-pVTZ` MAE **`0.0015`**（vs ORCA） | [`V090`](docs/INTERNATIONAL_BENCHMARKS_V090.md) |
| **纯 CPU 8T 速度** | `Caffeine`（24 原子）`B3LYP-D3BJ` 梯度 **`15.89 s`**（G16 `30.43 s`，ORCA `45.63 s`）；`1_DNTT` 单点 **`43.21 s`**（REST `128.15 s`）；`CH₃Br SFX2C-1e` **`1.22 s`**（ORCA `19.18 s`） | [`V090`](docs/INTERNATIONAL_BENCHMARKS_V090.md) |
| **单卡加速（`8T + 8 GiB`，`fb=0`）** | `Caffeine` 梯度 **`6.55 s`**（`4.6×` G16 / `7.0×` ORCA）；`1_DNTT` 梯度 **`17.76 s`**（`2.3×` G16）；`Thiophene TD-B3LYP` **`17.15 s`**；`Water (6e,5o) NEVPT2` **`1.30 s`**（`24.6×` ORCA） | [`V090`](docs/INTERNATIONAL_BENCHMARKS_V090.md) |
| **M1 `v0.10.x` 专项提速（CPU 8T）** | `Caffeine GIAO NMR` **`169.1 s → 27.5 s`**（Fine，`0.0005 ppm` vs PySCF）；`C₄H₄S⁺ EPR` **`107.2 s → 5.9 s`**；`TS_H_N2O UCCSD(T)` **`>240 s → 55.97 s`**；`DF-RHF/RI-MP2` 苯二聚体 **`24.17 s`** | [`V0100`](docs/INTERNATIONAL_BENCHMARKS_V0100.md) |
| **诚实短板 / Preview** | `PBC` 纯 CPU 8T 尚慢于 PySCF `1.5×–10.5×`（暂缺周期性梯度/`HSE06`）；`amfX2C` `HI` 耗时 `126.2 s`；`DLPNO TightPNO` π–π 二聚体残差 `~-0.30 kcal/mol`；`MECP` 暂缺 `--root-track` 与同自旋 NACV；`SFX2C-1e` UKS 梯度残差 `~6e-5 Eh/Bohr` | [`V0100`](docs/INTERNATIONAL_BENCHMARKS_V0100.md) |

---

## 核心能力全景与成熟度

| 能力模块 | 状态 | 常用参数 / 说明 |
| --- | :---: | --- |
| **RHF / UHF / RKS / UKS + Meta-GGA + `r2SCAN-3c`** | `Production` | `--preset fast\|standard\|accurate\|multiwfn`、`D3BJ`/`D4`、`RI-J`/`RIJCOSX` |
| **解析梯度、CPKS Hessian 振动频率、IR/Raman** | `Production` | `--task opt\|freq\|ts\|neb-ts\|scan\|aimd\|conformers`、`--raman` |
| **激发态：`TD-DFT`、`RI-ADC(2)`、`SOC`** | `Production` | `--task tddft --nstates N --hole-electron --write-nto-fchk --write-g16-log` |
| **后 HF 电子相关：`RI-MP2`、`SCS-MP2`、`RI-CCSD(T)`** | `Production` | `--preset gold`、支持 `g` 轨道（`L=4`）、动态 CUDA 与防 OOM 磁盘流式 |
| **多参考态：`FCI` / `CASSCF` / `SA-CASSCF` / `SC-NEVPT2`** | `Production` | `--method nevpt2 --cas-electrons N --cas-orbitals M --sa-states K` |
| **连续介质溶剂化：`IEF-PCM`、`C-PCM`、`SMD`、`cLR-PCM`** | `Production` | `--solv smd --solvent chloroform`、`--solv-clr` |
| **磁共振与标量相对论：`GIAO NMR`、`EPR g/A`、`SFX2C-1e`** | `Production` | `--task nmr\|epr`、`--rel sfx2c-1e`（UKS 梯度残差 `~6e-5 Eh/Bohr`） |
| **OPV 工作流：`RESP/CM5`、重组能 $\lambda$、`|V_DA|`、`QCSchema`** | `Production` | `--task charges\|coupling\|opv-params`、`--qcschema` |
| **周期性固体 `PBC`（`RSGDF` / 能带 / DOS）** | `Preview` | 绝缘体 / 分子晶体单点、能带与态密度预览 |
| **二分量相对论 `2C-X2C` / `amfX2C` 旋轨耦合** | `Preview` | `1e`/`snso` 含正定性与条件数护栏；`amf` 2e 筛选偏慢 |
| **圆锥交叉 `SA-CASSCF MECI` / `MECP`** | `Preview` | 异自旋 MECP 已验；暂缺 `--root-track` 与同自旋 NACV |

---

## 5 大一键预设（`--preset` / `-p`）

| 预设 | 自动展开的方法、基组与积分引擎 | 推荐场景 |
| --- | --- | --- |
| `fast` | `r2SCAN-3c`（`def2-mTZVPP` + `RI-J` + `D4` + `gCP`，5D 球谐） | 粗结构预优化、构象搜索、快速初筛 |
| **`standard`** | `B3LYP-D3(BJ) / def2-SVP` + `RIJCOSX` + 5D + `fine` | 日常主力：优化、频率、TD-DFT、NMR、EPR、电荷 |
| `accurate` | `B3LYP-D3(BJ) / def2-TZVP` + `RIJCOSX` + 5D + `ultrafine` | 论文级单点、能垒、UV-Vis、OPV 重组能 |
| **`multiwfn`** | `B3LYP-D3(BJ) / 6-31G(d,p)` + **6D 笛卡尔** + 精确四中心 Direct SCF | 1:1 对齐 Gaussian 16 / WaveCraft / Multiwfn |
| `gold` | `RI-CCSD(T) / cc-pVTZ` + `DF-SCF` + 5D（冻结内层） | 耦合簇“金标准”基准单点能 |

任意显式参数均可覆盖预设（如 `calchem mol.xyz -p standard --xc wb97x-d --gpu`）；传入 `--mult 2` 或 `--mult 3` 自动升级为 `UKS` / `RI-UCCSD(T)`。完整 12 大高频任务复制配方与点选命令生成器，请访问 [**在线交互手册**](https://yangdw2024.github.io/CalChem/manual.html) 或 [**`docs/TUTORIAL.md`**](./docs/TUTORIAL.md)。

---

## OPV 八仓科研生态接力

CalChem 是有机光电（OPV/OSC）开源一体化计算生态中的纯 Rust 量子化学核心：

- **[MolForge](https://github.com/yangdw2024/MolForge)** — 2D/3D 建模与自动化计算准备前端（`.xyz` / `.gjf`）
- **CalChem**（本仓库）— 原生电子结构引擎，导出 `.fchk`、NTO `.fchk`、TD `.log`、`QCSchema` 与 `opv.qc_couplings.v1`
- **[WaveCraft](https://github.com/yangdw2024/WaveCraft)** 与 **Multiwfn** — WebGPU 实时轨道预览、ESP 表面、RDG/IGMH 与吸收光谱
- **[MolNova](https://github.com/yangdw2024/MolNova)** — 原生 GPU 600 DPI 分子与晶体渲染
- **[DynaMol](https://github.com/yangdw2024/DynaMol)** — GPU 分子动力学与有机光电 KMC 载流子输运引擎

**同名消歧**：本项目 GitHub 为 `yangdw2024/CalChem`，PyPI 为 **`calchem-qc`**，npm 为 **`@yangdw2024/calchem`**，crates.io 为 **`calchem-cli`**，与早期化学计量或教学小工具无关。

---

## 学术引用与开源协议

本项目基于 **[Apache-2.0](./LICENSE)** 开源（`crates/calchem-dft/data/d3/` 内置的 Grimme DFT-D3 C6 数据遵循 [`NOTICE.md`](./crates/calchem-dft/data/d3/NOTICE.md) 随附源码条款）。机器可读引用见 [`CITATION.cff`](./CITATION.cff)。

```bibtex
@software{yang2026calchem,
  author    = {Yang, Dewu},
  title     = {CalChem: Native Rust and CUDA Quantum Chemistry Engine},
  version   = {0.10.2},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24931948},
  url       = {https://doi.org/10.5281/zenodo.24931948}
}
```
