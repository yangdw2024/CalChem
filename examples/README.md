# CalChem 开箱即用示例集 / Turnkey Quickstart Examples

本目录包含 **5 个精选基准分子** 与 **一键体验脚本**（Windows 双击或运行 `run_quickstart.bat`，Linux / macOS 运行 `bash run_quickstart.sh`），无需自己准备任何输入文件即可跑通量子化学全流程。

> 如果你通过 `pip install -U calchem-qc` 或 `npx @yangdw2024/calchem` 安装，也可以在任意空目录运行 `calchem init-examples ./examples` 一键在本地生成这组示例文件。

---

## 示例文件一览 / Sample Molecules

| 文件 | 分子体系 | 电荷 / 自旋多重度 | 推荐体验任务 |
| --- | --- | --- | --- |
| `01_water.xyz` | 水分子 $\mathrm{H_2O}$ | `0 / 1`（闭壳层单重态） | 单点能、几何优化 `--write-xyz`、振动频率 IR/Raman、导出 `.fchk` 接 **WaveCraft / Multiwfn** 画 HOMO-LUMO 与 ESP |
| `02_formaldehyde.xyz` | 甲醛 $\mathrm{H_2CO}$ | `0 / 1`（闭壳层单重态） | TD-DFT 紫外可见吸收光谱、空穴-电子分析 `--hole-electron`、自然跃迁轨道 `--write-nto-fchk`、导出 Gaussian 兼容 `.log` |
| `03_ch3_radical.xyz` | 甲基自由基 $\cdot\mathrm{CH_3}$ | `0 / 2`（开壳层双重态，`--mult 2`） | 开壳层自动切换 `UKS`、EPR $g$ 张量与超精细耦合 $A$ 张量、开壳层 TD-DFT |
| `04_thiophene.xyz` | 噻吩 $\mathrm{C_4H_4S}$（有机光电砌块） | `0 / 1`（闭壳层单重态） | GIAO 核磁屏蔽（`--task nmr`）、二阶段 RESP / CM5 / Hirshfeld 电荷（`--task charges`）、OPV 重组能（`--task opv-params`） |
| `05_water_dimer.xyz` | 水二聚体 $(\mathrm{H_2O})_2$ | `0 / 1`（前 3 原子为片段 A） | 分子间电子转移耦合积分 $|V_{DA}|$（`--task coupling --frag-split 3 --cp`） |

---

## 复制即跑命令 / Copy-Paste Recipes

> 注：若你是直接解压 GitHub Release 压缩包，请将下方的 `calchem` 替换为 `.\calchem_cli.exe`（Windows）或 `./calchem_cli`（Linux / macOS）。

### 1. 环境自检与零文件内置 Demo
```bash
calchem doctor
calchem demo
```

### 2. 单点能 + 导出 `.fchk` 给 WaveCraft / Multiwfn 出图（HOMO/LUMO、ESP、RDG/IGMH）
```bash
calchem 01_water.xyz --preset multiwfn --write-fchk water.fchk
```

### 3. 几何构型优化并直接导出优化后的 `.xyz` 结构
```bash
calchem 01_water.xyz --task opt --preset standard --write-xyz water_opt.xyz
```

### 4. 解析 Hessian 振动频率、红外强度与 298.15 K 吉布斯自由能（检查是否有虚频）
```bash
calchem 01_water.xyz --task freq --preset standard
```

### 5. TD-DFT 激发态 UV-Vis 光谱 + 空穴-电子分析 + NTO 轨道 + Gaussian `.log`
```bash
calchem 02_formaldehyde.xyz --task tddft --preset standard --nstates 5 \
  --hole-electron --write-nto-fchk h2co_s1_nto.fchk --write-g16-log h2co_td.log
```

### 6. 开壳层自由基计算（只需传 `--mult 2`，自动切换非限制性 `UKS`）与 EPR 谱
```bash
calchem 03_ch3_radical.xyz --mult 2 --task epr --preset standard
```

### 7. 有机分子 GIAO NMR 化学屏蔽、RESP/CM5 原子电荷与 SMD 隐式溶剂化
```bash
calchem 04_thiophene.xyz --task nmr --preset standard --solv smd --solvent chloroform
calchem 04_thiophene.xyz --task charges --preset standard
```

### 8. 二聚体电子转移积分 $|V_{DA}|$（含 Boys-Bernardi Counterpoise 基组重叠误差校正）
```bash
calchem 05_water_dimer.xyz --task coupling --frag-split 3 --cp --preset standard
```
