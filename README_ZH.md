<div align="center">

# ⚛️ CalChem (`v0.10.0`)

**纯 Rust + 动态 CUDA 单文件量子化学计算引擎 —— 零配置下载即算，无缝衔接 WaveCraft / Multiwfn / MolNova 科研出图**

[![CI](https://github.com/yangdw2024/CalChem/actions/workflows/ci.yml/badge.svg)](https://github.com/yangdw2024/CalChem/actions/workflows/ci.yml)
[![Release](https://img.shields.io/github/v/release/yangdw2024/CalChem?color=0ea5e9&label=Release)](https://github.com/yangdw2024/CalChem/releases)
[![PyPI](https://img.shields.io/pypi/v/calchem-qc?color=2563eb&label=PyPI%20calchem-qc)](https://pypi.org/project/calchem-qc/)
[![npm](https://img.shields.io/npm/v/@yangdw2024/calchem?color=dc2626&label=npm%20%40yangdw2024%2Fcalchem)](https://www.npmjs.com/package/@yangdw2024/calchem)
[![Crates.io](https://img.shields.io/crates/v/calchem-cli?color=d97706&label=crates.io)](https://crates.io/crates/calchem-cli)
[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24931948.svg)](https://doi.org/10.5281/zenodo.24931948)
[![License](https://img.shields.io/badge/License-Apache_2.0-10b981.svg)](./LICENSE)

[**English Manual**](./README.md) · [**简体中文说明书**](./README_ZH.md) · [**在线交互式说明书 & 命令生成器**](https://yangdw2024.github.io/CalChem/manual.html) · [**新手保姆级实战教程**](./docs/TUTORIAL.md) · [**开箱示例集 (`examples/`)**](./examples/README.md) · [**官网门户**](https://yangdw2024.github.io/CalChem/)

</div>

---

## 1. 这是什么？为什么比传统量化软件更好上手？

传统量子化学软件往往需要繁琐的编译安装、几 GB 的运行库配置、严格的输入文件空行格式，算完后还要手动用 `formchk` 转格式才能画轨道图。

**CalChem** 是完全用内存安全 **Rust**（零 Fortran / C++ 历史包袱）与**动态加载 NVIDIA CUDA** 从头编写的原生电子结构引擎：

- **真正零配置开箱即用**：无论通过 `pip`、`npx` 还是下载 Release 压缩包，**单文件二进制**内嵌多架构 GPU 核函数，有 NVIDIA 显卡自动加速（加 `--gpu`），无独显自动走多核 AVX2/AVX-512 CPU，绝不报缺少 `cudart`/`cublas` DLL 错误。
- **不用写复杂的输入卡**：直接喂入任意 `.xyz` 坐标文件（或 Gaussian `.gjf`），用 **`--preset standard`** 一键启用主流科研级别参数（`B3LYP-D3(BJ)/def2-SVP + RIJCOSX`），连输入文件都没有时直接运行 **`calchem demo`** 即可体验。
- **算完直接出期刊级配图**：一条参数 `--write-fchk mol.fchk`（或 `--write-nto-fchk` / `--write-g16-log` / `--write-xyz`）直接导出标准波函数文件，拖进 **[WaveCraft](https://github.com/yangdw2024/WaveCraft)**、**Multiwfn** 或 **[MolNova](https://github.com/yangdw2024/MolNova)** 即可秒出 HOMO/LUMO 轨道、ESP 静电势表面、IGMH 弱相互作用与 UV-Vis 吸收光谱。

---

## 2. 30 秒极速安装与自检（任选一种）

### 方式 A：Python `pip` 一键安装（推荐科研用户，自动下载并做 SHA-256 校验）

```bash
pip install -U calchem-qc

# 1. 环境体检（检测 CPU 线程、NVIDIA CUDA 显存，并跑一个 <30 ms 的水分子实时自检）
calchem doctor

# 2. 零文件体验（无需准备任何 .xyz 文件，直接跑内置水分子 DFT 计算）
calchem demo
```

### 方式 B：Node.js `npx` 免安装即跑

```bash
npx @yangdw2024/calchem doctor
npx @yangdw2024/calchem demo
```

### 方式 C：直接下载 GitHub Releases 绿色压缩包（免 Python / Node / Rust）

1. 前往 [**GitHub Releases**](https://github.com/yangdw2024/CalChem/releases) 下载对应系统压缩包：
   - Windows x64：`calchem_cli-windows-x86_64.zip`（内置 CPU + 动态 CUDA 二合一）
   - Linux x64：`calchem_cli-linux-x86_64.tar.gz`（内置 CPU + 动态 CUDA 二合一）
   - macOS Apple Silicon：`calchem_cli-macos-arm64-cpu.tar.gz`
2. 解压后直接双击运行 `examples\run_quickstart.bat`（Windows）或在终端执行：
   ```powershell
   # Windows PowerShell
   .\calchem_cli.exe doctor
   .\calchem_cli.exe examples\01_water.xyz --preset standard
   ```
   ```bash
   # Linux / macOS
   chmod +x ./calchem_cli
   ./calchem_cli doctor
   ./calchem_cli examples/01_water.xyz --preset standard
   ```

### 🌏 中国大陆网络加速提示

若 `pip` / `npx` 首次自动拉取 GitHub Release 二进制较慢，可在终端先设置镜像前缀再运行 `calchem doctor`：

```powershell
# Windows PowerShell
$env:CALCHEM_RELEASE_BASE_URL = "https://ghfast.top/https://github.com/yangdw2024/CalChem/releases/download"
calchem doctor
```

```bash
# Linux / macOS / WSL
export CALCHEM_RELEASE_BASE_URL="https://ghfast.top/https://github.com/yangdw2024/CalChem/releases/download"
calchem doctor
```

（也可将手动下载好的 `calchem_cli.exe` 路径赋给环境变量 `CALCHEM_BIN`。）

---

## 3. 新手第一课：5 大一键预设（`--preset` / `-p`）

不用死记硬背泛函、基组、球谐/笛卡尔轨道和 RI 辅助基组！先运行 `calchem init-examples ./examples` 生成 5 个示例分子，然后按场景选用 `--preset`：

| 预设名称 | 自动展开的完整理论级别与加速策略 | 最适合什么场景？ | 示例命令 |
| --- | --- | --- | --- |
| `fast` | `r2SCAN-3c`（`def2-mTZVPP` + `def2-mTZVPP/J` RI-J + 内置 D4 色散 + gCP 形变校正，5D 球谐） | 大体系初筛、三维粗结构预优化、构象搜索 | `calchem mol.xyz -p fast --task opt --write-xyz preopt.xyz` |
| **`standard`** ⭐ | `B3LYP-D3(BJ) / def2-SVP` + `RIJCOSX` + 5D 球谐 + `fine` 格点 | **日常首选**：几何优化、振动频率、TD-DFT 激发态、NMR、EPR、原子电荷 | `calchem mol.xyz -p standard --task opt --write-xyz opt.xyz` |
| `accurate` | `B3LYP-D3(BJ) / def2-TZVP` + `RIJCOSX` + 5D 球谐 + `ultrafine` 格点 | 论文发表级单点能、反应能垒、UV-Vis 精确光谱、OPV 重组能 | `calchem opt.xyz -p accurate` |
| **`multiwfn`** 🎨 | `B3LYP-D3(BJ) / 6-31G(d,p)` + **6D 笛卡尔基组** + 精确四中心 Direct SCF | **1:1 对齐 Gaussian 16 / WaveCraft / Multiwfn** 画 HOMO-LUMO、ESP、IGMH | `calchem mol.xyz -p multiwfn --write-fchk mol.fchk` |
| `gold` | `RI-CCSD(T) / cc-pVTZ` + `DF-SCF` + 5D 球谐（冻结内层） | 小中型分子耦合簇“金标准”单点基准能量 | `calchem opt.xyz -p gold` |

> **两大贴心智能规则**：
> 1. **任意显式参数随时覆盖预设**：例如 `calchem mol.xyz --preset standard --xc wb97x-d --gpu` 会保留 `standard` 的 `def2-SVP + RIJCOSX + D3/内置色散`，仅将泛函替换为 `wB97X-D` 并开启 GPU。
> 2. **开壳层自由基/三重态自动识别**：只要传入 `--mult 2`（双重态自由基）或 `--mult 3`（三重态），且未手写 `--method`，CalChem 会自动将限制性 `RKS` / `RI-RCCSD(T)` 升级为非限制性 **`UKS`** / **`RI-UCCSD(T)`**，新手再也不会踩闭壳层报错坑！

> 💡 **想要点选界面自动拼命令？** 直接打开 [**CalChem 在线交互式说明书 & 命令生成器**](https://yangdw2024.github.io/CalChem/manual.html)，勾选任务、预设、溶剂和 GPU 即可一键复制完整命令！

---

## 4. 12 大高频科研任务配方（复制即用）

假设当前目录下已有示例文件（没有可先运行 `calchem init-examples ./examples`）：

### ① 单点能 + HOMO / LUMO 能隙 + 导出 `.fchk` 波函数
```bash
calchem examples/01_water.xyz --preset multiwfn --write-fchk water.fchk
```
终端直接打印总能量（Hartree）、HOMO / LUMO 能级及能隙（同时给出 `Eh` 与 `eV`），并生成 `water.fchk`。

### ② 几何构型优化并保存优化后的 `.xyz` 坐标
```bash
calchem examples/04_thiophene.xyz --task opt --preset standard --write-xyz thiophene_opt.xyz
```
支持中途断点续算：加上 `--checkpoint opt.ckpt.json`，意外中断后用 `--resume opt.ckpt.json` 无损接着跑。

### ③ 解析 Hessian 振动频率、红外/拉曼光谱与 298.15 K 热力学量
```bash
# 常规红外频率 + 零点能 ZPE + 吉布斯自由能 G(298.15 K) + 虚频个数自动判定
calchem thiophene_opt.xyz --task freq --preset standard

# 同时计算静态拉曼活性与退偏振比
calchem examples/01_water.xyz --task freq --preset standard --raman
```

### ④ TD-DFT 紫外-可见吸收光谱（UV-Vis）、NTO 自然跃迁轨道与空穴-电子分析
```bash
calchem examples/02_formaldehyde.xyz --task tddft --preset standard --nstates 5 \
  --hole-electron --write-nto-fchk h2co_s1_nto.fchk --write-g16-log h2co_td.log
```
- 需要含旋轨耦合（ISC 系间窜越）：加 `--spin both --soc`
- 大共轭给受体分子百原子级快速激发态筛查：加 `--td-approx ris`
- 激发态 $S_1$ 几何优化（荧光发射构型）：`--task opt --root 1 --root-track --preset standard --write-xyz s1_opt.xyz`

### ⑤ 溶液环境（IEF-PCM / C-PCM / SMD 连续介质溶剂模型）
```bash
# 基态 SMD 溶剂化自由能（如氯仿、水、DMSO、乙腈、甲苯、THF）
calchem thiophene_opt.xyz --preset standard --solv smd --solvent chloroform

# 溶液中态特定 cLR-PCM 激发态光谱校正
calchem examples/02_formaldehyde.xyz --task tddft --preset standard \
  --solv pcm --solvent water --solv-clr --nstates 5
```

### ⑥ 开壳层自由基与 EPR 顺磁共振谱（$g$ 张量与超精细耦合 $A$ 张量）
```bash
calchem examples/03_ch3_radical.xyz --mult 2 --task epr --preset standard
```

### ⑦ GIAO 核磁共振化学屏蔽（NMR）与静态偶极极化率
```bash
calchem thiophene_opt.xyz --task nmr --preset accurate --solv smd --solvent chloroform
calchem thiophene_opt.xyz --task polar --preset accurate
```

### ⑧ 二阶段 RESP、CM5 与 Hirshfeld 原子电荷（分子动力学力场拟合）
```bash
calchem thiophene_opt.xyz --task charges --preset standard
```

### ⑨ 有机太阳能电池（OPV）/ 有机半导体内重组能 $\lambda_{h/e}$ 与电子耦合 $|V_{DA}|$
```bash
# 二聚体分子间空穴/电子转移耦合积分 |V_h|, |V_e| (meV)，含 Boys-Bernardi CP 校正
calchem examples/05_water_dimer.xyz --task coupling --frag-split 3 --cp --preset standard

# 单体四点法空穴/电子重组能 lambda_h / lambda_e (eV) + RESP/CM5 电荷一键包（对接 DynaMol KMC）
calchem examples/04_thiophene.xyz --task opv-params --preset standard --opv-out thiophene_opv.json
```

### ⑩ 过渡态搜索（P-RFO）、反应路径（CI-NEB / NEB-TS）与柔性势能面扫描
```bash
# 1. 已知过渡态初猜：P-RFO 一阶鞍点优化 + 频率虚频验证
calchem ts_guess.xyz --task ts --preset standard --write-xyz ts_opt.xyz
calchem ts_opt.xyz --task freq --preset standard

# 2. 只有反应物和产物：爬坡弹性带自动找过渡态 (NEB-TS) 并导出整条反应路径
calchem reactant.xyz --product product.xyz --task neb-ts --nimages 7 \
  --preset standard --traj-out neb_path.xyz --write-xyz ts_refined.xyz

# 3. 柔性势能面扫描（键长 bond:i,j:起:止:步数 / 键角 angle:... / 二面角 dihedral:...，0-based 原子索引）
calchem examples/01_water.xyz --task scan --scan-coord bond:0,1:0.90:1.30:5 \
  --preset fast --traj-out oh_scan.xyz
```

### ⑪ 自动化构象搜索与从头算分子动力学（AIMD）
```bash
# 扭转角构象系综搜索 + Boltzmann 权重排序
calchem molecule.xyz --task conformers --preset fast --max-conformers 16 --conformers-xyz ensemble.xyz

# 300 K NVT 从头算分子动力学（CSVVR 恒温器）
calchem examples/01_water.xyz --task aimd --preset fast --md-ensemble nvt \
  --md-temp 300 --md-dt 0.5 --md-steps 100 --traj-out water_aimd.xyz
```

### ⑫ 波函数高阶电子相关、多参考态与标量相对论
```bash
# RI-SCS-MP2 / def2-TZVP
calchem examples/01_water.xyz --method rmp2 --scs-mp2 --basis def2-tzvp --spherical --df-scf

# RI-CCSD(T) 金标准（含 T1 / D1 多参考诊断指标）
calchem examples/01_water.xyz --preset gold

# SA-CASSCF / SC-NEVPT2 强关联多参考计算（例如 4 电子 4 轨道 2 态平均）
calchem examples/02_formaldehyde.xyz --method nevpt2 --cas-electrons 4 --cas-orbitals 4 --sa-states 2 --basis cc-pvdz --spherical --rij

# 重元素全电子标量相对论 SFX2C-1e
calchem examples/04_thiophene.xyz --preset accurate --rel sfx2c-1e
```

---

## 5. 算完怎么画论文图？CalChem → WaveCraft / Multiwfn / MolNova 联动指南

CalChem 与课题组开源科学生态深度打通，**不需要安装 Gaussian 也能走通完整波函数分析与 600 DPI 期刊级出图**：

| 你想画的论文图 | 第 1 步：用 CalChem 产出文件 | 第 2 步：下游可视化打开方式 |
| --- | --- | --- |
| **前线分子轨道（HOMO / LUMO）** | `calchem mol.xyz -p multiwfn --write-fchk mol.fchk` | 在 **[WaveCraft](https://github.com/yangdw2024/WaveCraft)** 中直接打开 `mol.fchk`（支持 WebGPU 零磁盘实时预览轨道等值面），或喂给 `Multiwfn mol.fchk`（主功能 `0` / `200-3`） |
| **分子表面静电势（ESP）与极值点** | `calchem mol.xyz -p multiwfn --write-fchk mol.fchk` | 在 **WaveCraft** 一键执行 ESP 分析并联动 VMD / **[MolNova](https://github.com/yangdw2024/MolNova)** 渲染 BWR 色标表面图（Multiwfn 主功能 `12`） |
| **非共价弱相互作用（RDG / NCI / IGMH）** | `calchem dimer.xyz -p multiwfn --write-fchk dimer.fchk` | 在 **WaveCraft** / **Multiwfn**（主功能 `20`）加载 `dimer.fchk` 生成散点图与彩色三维等值面 |
| **激发态自然跃迁轨道（NTO）** | `calchem mol.xyz --task tddft -p standard --root 1 --write-nto-fchk s1_nto.fchk` | 直接在 **WaveCraft** 或 **Multiwfn** 打开 `s1_nto.fchk` 查看占据/空 NTO 对与权重 $\lambda$ |
| **UV-Vis 吸收光谱展宽曲线** | `calchem mol.xyz --task tddft -p standard --nstates 10 --write-g16-log td.log` | 导出的 `td.log` 100% 兼容 Gaussian 16 TD 输出格式，直接拖入 **WaveCraft** 或 `Multiwfn td.log`（主功能 `11 -> 3`）绘吸收谱 |
| **三维球棍结构 / 反应动画渲染** | `--write-xyz opt.xyz` 或 `--traj-out neb_path.xyz` | 直接拖入 **[MolNova](https://github.com/yangdw2024/MolNova)** 导出 600 DPI 印刷级晶体/球棍图或反应轨迹视频 |

---

## 6. 常见报错与排障速查表（Troubleshooting）

| 报错现象 / 疑问 | 原因说明 | 一键解决办法 |
| --- | --- | --- |
| 不带参数直接运行提示 `Usage: calchem ...` | 未传输入文件或子命令 | 先运行 `calchem doctor` 或 `calchem demo`；生成示例用 `calchem init-examples ./examples` |
| 自由基/奇电子体系报闭壳层电子数错误 | `.xyz` 文件本身不记录电荷与自旋多重度（默认 `charge=0, mult=1`） | 显式加上 `--charge` 与 `--mult`（例如甲基自由基加 `--mult 2`，自由基阳离子加 `--charge 1 --mult 2`），CalChem 会自动切换 `UKS` |
| 报 `XYZ file contains N frames; pass --frame ...` | 传入了多帧轨迹 `.xyz` 文件（如 MD 或扫描输出） | 加上 `--frame last`（取最后一帧最优构型）或 `--frame first` / `--frame 0` |
| SCF 迭代 100 步未收敛（`Calculation did not converge`） | 初始结构键长严重不合理，或窄带隙体系振荡 | ① 先用 `--preset fast --task opt` 粗优化结构；② 增大迭代步数与 DIIS 空间：`--max-iter 200 --diis-max-vecs 12` |
| `--task freq` 出现负数频率（虚频，如 `-125.4 cm^-1`） | 基态优化尚未落入真正的局域极小点（若是 `--task ts` 则**必须有且仅有 1 个虚频**） | 基态分子出现微小虚频时，改用更紧格点与力阈值重跑优化：`--task opt --preset accurate --max-force 1e-4 --write-xyz tight_opt.xyz` |
| 加了 `--gpu` 但 `CUDA GPU Telemetry` 显示 `0 kernel launches` | 当前机器无 NVIDIA 显卡驱动，或设置了 `CALCHEM_DISABLE_GPU=1` | 运行 `calchem doctor` 查看 `NVIDIA CUDA Acceleration` 状态；即使无显卡，CalChem 也会自动无损回退到多核 SIMD CPU 计算 |
| 需要给 Python / 自动化工作流读取计算结果 | 默认终端打印的是人类易读表格 | 加上 `--json`（可配合 `--out result.json`），标准输出即为纯净结构化 JSON，零进度日志污染 |

---

## 7. v0.10.0 交叉基准与诚实适用边界

在 [`docs/INTERNATIONAL_BENCHMARKS_V0100.md`](./docs/INTERNATIONAL_BENCHMARKS_V0100.md)（及前期五引擎基线 [`docs/INTERNATIONAL_BENCHMARKS_V090.md`](./docs/INTERNATIONAL_BENCHMARKS_V090.md)）中：
- **单点能与 M1 核心**：在对齐球谐/笛卡尔基组（`--spherical` vs `--cartesian`）与积分格点后，RHF / B3LYP / PBE0 / r2SCAN / wB97X-D 单点能与主流程序偏差 **$< 0.01\text{–}0.03\ \text{kcal mol}^{-1}$**；M1 已验证 `DF-RHF/RI-MP2`、`UCCSD(T)`、`GIAO NMR`、`EPR`、`L=3` 与 `opv.qc_couplings.v1`。
- **解析导数精度**：解析核梯度（含 DFT-D3(BJ)/D4、RI-MP2、TD-DFT 激发态与 PCM/SMD 溶剂化）与中心有限差分偏差 **$< 2\times 10^{-5}\ E_{\text{h}}\ \text{Bohr}^{-1}$**；CPKS 解析振动频率与数值 Hessian 偏差 **$< 0.2\ \text{cm}^{-1}$**。
- **Experimental / Preview 预览态边界**（详见 [`docs/NATIVE_METHOD_BOUNDARIES.md`](./docs/NATIVE_METHOD_BOUNDARIES.md)）：
  - `PBC`（`RSGDF`/能带/DOS）、`2C-X2C`/`amfX2C` 与 `SA-CASSCF MECI` 在 `v0.10.0` 明确标注为 **Experimental / Preview**；
  - 如实披露当前边界：`PBC` 纯 CPU 8T 尚慢于 PySCF `1.5×–10.5×` 且暂缺周期性梯度/`HSE06`；`amfX2C` `L=3` 偏慢（`HI` ~`126 s`）；`MECP` 暂缺 `--root-track` 与同自旋解析 NACV；`DLPNO TightPNO` π-π 二聚体残差 `~0.30 kcal/mol`；`SFX2C-1e` UKS 梯度存在 `6e-5 Eh/Bohr` 残差。

---

## 8. 开源生态定位与同名项目消歧（Disambiguation）

- **OPV 科学计算联动生态**：
  - **CalChem**（本仓库）：纯 Rust + CUDA 量子化学电子结构求解器。
  - **[WaveCraft](https://github.com/yangdw2024/WaveCraft)**：Multiwfn 桌面图形工作台与 WebGPU 实时轨道预览器（直接读取 CalChem 导出的 `.fchk` / `.log`）。
  - **[MolNova](https://github.com/yangdw2024/MolNova)**：原生 GPU 600 DPI 分子与晶体渲染器（直接读取 CalChem 导出的 `.xyz` / `.cif`）。
  - **[MolForge](https://github.com/yangdw2024/MolForge)**：2D/3D 分子建模与自动化计算准备前端。
  - **[DynaMol](https://github.com/yangdw2024/DynaMol)**：分子动力学与有机光电 KMC 载流子输运引擎（直接读取 `--task opv-params` 导出的 `opv.qc_couplings.v1` JSON）。
- **名称消歧说明**：
  - 本项目（`github.com/yangdw2024/CalChem`，PyPI 包名 **`calchem-qc`**，npm 包名 **`@yangdw2024/calchem`**，Rust crate **`calchem-cli`**）为原生 Rust/CUDA 量子化学求解引擎，与早期化学计量或教学小工具无关。使用 `pip` 安装时请认准 **`pip install calchem-qc`**。

---

## 9. 学术引用与开源协议

本项目基于 **[Apache-2.0 License](./LICENSE)** 开源（其中 `crates/calchem-dft/data/d3/` 内置的 Grimme DFT-D3 C6 参考表遵循 [`NOTICE.md`](./crates/calchem-dft/data/d3/NOTICE.md) 中的 LGPL-3.0 合规源码随附条款）。如在论文或项目中使用了 CalChem，欢迎引用：

```bibtex
@software{yang2026calchem,
  author    = {Yang, Dawei},
  title     = {CalChem: Native Rust and CUDA Quantum Chemistry Engine},
  version   = {0.10.0},
  year      = {2026},
  publisher = {Zenodo},
  doi       = {10.5281/zenodo.24931948},
  url       = {https://doi.org/10.5281/zenodo.24931948}
}
```
