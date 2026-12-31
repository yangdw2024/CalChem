# CalChem 新手保姆级实战教程：10 分钟从零跑通量子化学计算与论文出图

> **写给第一次下载 CalChem 的你**：不需要懂 Rust 编译，不需要背 Gaussian 关键词，也不需要手动配环境变量。跟着本教程按顺序复制 6 条命令，10 分钟内你就能独立完成**结构优化 → 频率验真 → 激发态光谱 → WaveCraft / Multiwfn 轨道与静电势出图**的完整科研闭环。
>
> 💡 **不想手敲参数？** 随时打开 [**CalChem 在线交互式说明书 & 可视化命令生成器**](https://yangdw2024.github.io/CalChem/manual.html)，点选下拉框即可自动生成命令！

---

## 第 0 步：1 分钟安装与环境体检

打开电脑终端（Windows 推荐 **PowerShell**，macOS / Linux 打开 **Terminal**）：

### 如果你电脑上有 Python（最推荐）：
```bash
pip install -U calchem-qc
calchem doctor
```
首次运行 `calchem doctor` 时，程序会自动从 GitHub Releases 下载匹配你操作系统的原生单文件引擎，完成 **SHA-256 完整性校验**并缓存到本地，随后立刻检测你的 CPU 核数、NVIDIA 显卡显存，并在内存中跑一个 `< 30 毫秒` 的水分子 DFT 实时自检。

看到下面这行输出，就说明你的环境已经 100% 就绪：
```text
Live Quantum Self-Test     : PASS (H2O B3LYP/STO-3G converged in 8 iters, E = -75.312..., 14.2 ms)
```

> **中国大陆下载慢怎么办？** 先执行一行镜像加速环境变量，再跑 `calchem doctor`：
> - Windows PowerShell：`$env:CALCHEM_RELEASE_BASE_URL="https://ghfast.top/https://github.com/yangdw2024/CalChem/releases/download"`
> - Linux / macOS：`export CALCHEM_RELEASE_BASE_URL="https://ghfast.top/https://github.com/yangdw2024/CalChem/releases/download"`

### 如果你是直接从 GitHub Releases 下载了 `.zip` / `.tar.gz` 压缩包：
解压后进入文件夹，直接双击 `examples\run_quickstart.bat`（Windows）或在终端中把本教程里的 `calchem` 替换为 `.\calchem_cli.exe`（Windows）或 `./calchem_cli`（Linux/macOS）即可。

---

## 第 1 步：没有输入文件？一键生成示例分子（认识 `.xyz` 格式）

在任意工作文件夹下运行：
```bash
calchem demo
calchem init-examples ./my_first_qc
cd my_first_qc
```
此时 `my_first_qc` 文件夹里已经为你准备好了 5 个典型分子（水、甲醛、甲基自由基、噻吩、水二聚体）。

### 以后怎么准备你自己的分子？
你在 ChemDraw、**[MolForge](https://github.com/yangdw2024/MolForge)**、Avogadro、GaussView 或 Mercury 里画好三维分子后，只需另存为最通用的 **`.xyz` 格式**（纯文本文件）：
```text
3
Water molecule (第 1 行写原子总数，第 2 行写任意注释，第 3 行起为 元素符号 X Y Z 坐标，单位埃 Å)
O    0.00000000    0.00000000    0.11730000
H    0.00000000    0.75720000   -0.46920000
H    0.00000000   -0.75720000   -0.46920000
```
- **中性闭壳层分子**（绝大多数普通有机分子）：默认就是 `电荷 = 0，自旋多重度 = 1`，什么都不用额外加！
- **带电离子或自由基**：因为 `.xyz` 文件里不存电荷和自旋，只需在命令行补上 `--charge` 和 `--mult`：
  - 阳离子自由基（失 1 个电子）：`--charge 1 --mult 2`
  - 阴离子自由基（得 1 个电子）：`--charge -1 --mult 2`
  - 中性双重态自由基（如甲基自由基 $\cdot\mathrm{CH_3}$）：`--mult 2`（**CalChem 会自动把限制性 `RKS` 切换为非限制性 `UKS`，不用你手动改 `--method`！**）
  - 激发三重态 $T_1$ 基态参考：`--mult 3`

*(注：如果你手头已经有现成的 Gaussian `.gjf` / `.com` 文件，CalChem 也能直接读取，自动识别里面的电荷和自旋多重度！)*

---

## 第 2 步：标准科研三部曲（结构优化 → 频率验真 → 高精度能量）

发论文做量化计算最标准的流程是：**先在中等基组下把分子几何构型优化到能量最低点 → 算振动频率确认没有虚频 → 在大基组下算精确单点能或波函数性质**。

我们拿有机光电最常见的砌块 **噻吩（`04_thiophene.xyz`）** 实操一遍：

### 2.1 几何构型优化（`--task opt` + `--write-xyz`）
```bash
calchem 04_thiophene.xyz --task opt --preset standard --write-xyz thiophene_opt.xyz
```
- `--preset standard` 自动为你配置了科研最常用的 **`B3LYP-D3(BJ) / def2-SVP + RIJCOSX`** 加速组合。
- `--write-xyz thiophene_opt.xyz` 会在收敛后自动把优化好的三维坐标导出成新的 `.xyz` 文件（如果是大体系想带 NVIDIA GPU 加速，在末尾加 `--gpu` 即可）。

### 2.2 振动频率与热力学验真（`--task freq`）
拿刚刚优化出的 `thiophene_opt.xyz` 算解析 Hessian 振动频率：
```bash
calchem thiophene_opt.xyz --task freq --preset standard
```
看终端报告里的关键两行：
1. `Stationary Point Check : 0 imaginary frequency mode(s) (true local minimum)` —— **0 个虚频**，证明优化出的构型是真正的能量极小点！
2. `Zero-Point Energy (ZPE)` 与 `Gibbs Free Energy G(298K)` —— 直接给出 298.15 K 下的零点能与吉布斯自由能（单位 Hartree），可用于计算反应自由能变 $\Delta G$。

### 2.3 发表级高精度单点能（`--preset accurate` 或 `--preset gold`）
```bash
# B3LYP-D3(BJ) / def2-TZVP (ultrafine 格点)
calchem thiophene_opt.xyz --preset accurate

# 小分子若需 CCSD(T)/cc-pVTZ 耦合簇金标准单点能（以水分子为例）：
calchem 01_water.xyz --preset gold
```

---

## 第 3 步：导出波函数画 4 张核心论文图（联动 WaveCraft / Multiwfn / MolNova）

很多同学算完量化不知道怎么画图。在 CalChem 里，**只需要加一个导出参数**就能无缝接入 **[WaveCraft](https://github.com/yangdw2024/WaveCraft)** 或卢天老师的 **Multiwfn**：

### 图 1 & 图 2：HOMO / LUMO 前线轨道图 + ESP 分子表面静电势图
```bash
calchem thiophene_opt.xyz --preset multiwfn --write-fchk thiophene.fchk
```
- 为什么要选 `--preset multiwfn`？因为它会自动使用 **`B3LYP-D3(BJ)/6-31G(d,p)` + 6D 笛卡尔基函数 + 精确四中心积分**，与 Gaussian 16 默认设置 1:1 严格对齐！
- 拿到 `thiophene.fchk` 后：
  - **图形界面一键做法**：打开 **WaveCraft**，拖入 `thiophene.fchk` → 点击「轨道预览」即可实时旋转查看 HOMO/LUMO 等值面，点击「ESP 静电势表面」即可一键生成带双单位色标的静电势图！
  - **Multiwfn 命令行做法**：运行 `Multiwfn thiophene.fchk`，输入 `0` 查看轨道，或依次输入 `12 -> 0` 计算分子表面静电势极值与分布。

### 图 3：UV-Vis 紫外-可见吸收光谱 + 空穴-电子分布 + NTO 自然跃迁轨道
以甲醛 `02_formaldehyde.xyz` 为例：
```bash
calchem 02_formaldehyde.xyz --task tddft --preset standard --nstates 5 \
  --hole-electron --root 1 \
  --write-nto-fchk h2co_s1_nto.fchk \
  --write-g16-log h2co_td.log
```
这一条命令一次性给你产出三样宝贝：
1. **终端表格**：前 5 个激发态的激发能（eV）、吸收波长（nm）、振子强度 $f$，以及 $S_1$ 态的空穴-电子质心距 $D$、重叠指数 $S_r$ 与分离度 $t$；
2. **`h2co_td.log`**：100% 兼容 Gaussian 16 的激发态日志，拖进 **WaveCraft** 或 `Multiwfn h2co_td.log`（选 `11 -> 3`）立刻画出平滑展宽的 UV-Vis 吸收光谱曲线；
3. **`h2co_s1_nto.fchk`**：$S_1$ 态的自然跃迁轨道文件，在 **WaveCraft / Multiwfn** 打开即可画出最直观的“空穴 NTO → 粒子 NTO”跃迁图。

### 图 4：分子间弱相互作用（RDG / NCI / IGMH 等值面与散点图）
以水二聚体 `05_water_dimer.xyz` 为例：
```bash
calchem 05_water_dimer.xyz --preset multiwfn --write-fchk water_dimer.fchk
```
将 `water_dimer.fchk` 拖入 **WaveCraft**（弱相互作用面板）或 `Multiwfn water_dimer.fchk`（主功能 `20`），即可一键生成氢键 / $\pi$-$\pi$ 堆积的蓝-绿-红彩色 IGMH 等值面！

---

## 第 4 步：进阶科研配方速查

### 4.1 加溶剂环境（SMD / IEF-PCM）
做实验在氯仿（`chloroform`）、水（`water`）、DMSO（`dmso`）、乙腈（`acetonitrile`）、甲苯（`toluene`）或四氢呋喃（`thf`）中测试？直接在任意命令后追加 `--solv smd --solvent <溶剂名>`：
```bash
calchem thiophene_opt.xyz --preset accurate --solv smd --solvent chloroform
```

### 4.2 算核磁共振化学位移（NMR）
```bash
calchem thiophene_opt.xyz --task nmr --preset accurate --solv smd --solvent chloroform
```
程序通过 GIAO 方法输出每个原子的各向同性磁屏蔽常数 $\sigma_{\text{iso}}$（ppm）。用同一理论级别算一次四甲基硅烷（TMS）得到参考屏蔽值 $\sigma_{\text{TMS}}$，化学位移即为 $\delta = \sigma_{\text{TMS}} - \sigma_{\text{iso}}$。

### 4.3 算化学反应过渡态与能垒（只有反应物和产物也能算！）
如果你只有反应物 `reactant.xyz` 和产物 `product.xyz`（注意两者原子排列顺序必须一一对应）：
```bash
calchem reactant.xyz --product product.xyz --task neb-ts --nimages 7 \
  --preset standard --traj-out reaction_path.xyz --write-xyz ts_final.xyz
```
CalChem 会先用爬坡弹性带（CI-NEB）找到反应最高点，再自动启动 P-RFO 鞍点精修与 Hessian 验频，把整条反应动画存入 `reaction_path.xyz`（可拖进 **[MolNova](https://github.com/yangdw2024/MolNova)** 播放动画），把最终过渡态结构存入 `ts_final.xyz`！

---

## 第 5 步：新手最容易踩的 5 个坑（一秒自救）

1. **自由基忘写 `--mult 2`**：`.xyz` 文件里没有自旋信息，算自由基一定要加 `--mult 2`（三重态加 `--mult 3`）。
2. **把泛函名字写进了 `--method`**：`--method` 只填方法大类（如 `rks`, `uks`, `rhf`, `rmp2`, `ccsd(t)`），具体 DFT 泛函（如 `b3lyp`, `pbe0`, `wb97x-d`, `m06-2x`, `r2scan`）请填在 **`--xc`** 里！
3. **大任务怕断电白跑**：长耗时几何优化、频率或 CCSD 计算一定要加 `--checkpoint my_job.ckpt.json`；万一断电或关闭终端，用完全相同的命令把 `--checkpoint` 换成 `--resume my_job.ckpt.json` 就能从最后一步接着算！
4. **Python 批量脚本解析输出**：写自动化脚本时请加上 `--json --out res.json`，此时 JSON 里包含精确到双精度的所有能量、梯度、轨道、电荷与光谱数组。
5. **拼错参数名不用慌**：CalChem 内置了拼写纠错提示（例如误输 `--taks` 会自动提示 `Did you mean '--task'?`），任何时候忘记写法只需运行 `calchem --help` 或 `calchem presets`。
