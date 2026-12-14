# 自旋-晶格耦合体系声子谱计算指南（理论方法、`V1-SpinAware` 实现与 BCC Fe 基准实测）

对于 `V1-SpinAware` 描述的显式自旋-晶格耦合势能面
$$E = E\big(\{\mathbf{R}_i\},\, \{\hat{\mathbf{s}}_i\},\, \{M_i\}\big)$$
原子振动 $\mathbf{u}_i = \mathbf{R}_i - \mathbf{R}_i^{(0)}$ 同时与 **纵向磁矩幅值 $\{M_i\}$**（`spin_length`，单位 $\mu_\text{B}$，T-e3nn 标量 `0ee`）和 **横向自旋方向 $\{\hat{\mathbf{s}}_i\}$**（单位轴矢量 `1eo`）耦合。计算“考虑自旋态的声子谱”前，**必须先按自旋与晶格的特征时间尺度及磁有序状态选择对应的物理系综**。

---

## 一、计算方案选择决策树（按物理时间尺度与磁态划分）

```mermaid
flowchart TD
    A["目标自旋-晶格状态 (T_vib, T_spin, P)"] --> B{"磁有序类型?"}
    B -->|"低温共线有序态 (FM / AFM / 亚铁磁)"| C{"关注自洽基态还是受限非平衡磁矩?"}
    C -->|"自洽电子基态 (对应 VASP ISPIN=2 无约束声子)"| M1["方式一: 超胞纵向绝热弛豫 (adiabatic_m)<br/>或 方式二: 二阶微分 Schur 补 (schur_m)"]
    C -->|"固定非基态磁矩 M (考察磁矩大小对软模的影响)"| M3["方式三: 冻结自旋有限位移 (clamped)"]
    B -->|"高温顺磁态 (T > T_C, 宏观无序但局域 M > 0)"| M4["方式四: 局域磁矩无序 DLM 控制变量差分力平均 (paramagnetic_dlm)"]
    B -->|"非共线磁序 / 自旋螺旋 / 强 SOC 磁弹耦合"| M5["全自旋绝热弛豫或磁振子-声子动力学杂化矩阵"]
    M1 --> D{"简谐声子是否出现虚频 (如高温相 / 相变临界区)?"}
    M4 --> D
    D -->|"无虚频 (动力学稳定)"| E["直接获得简谐声子色散、DOS 与准简谐自由能 F_vib(T)"]
    D -->|"出现简谐虚频"| M6["方式五: 非谐自旋耦合有效哈密顿量 (SSCHA / TDEP / SLD-MD)"]
```

### 为什么“纵向幅值 $M_i$”与“横向方向 $\hat{\mathbf{s}}_i$”在声子计算中地位截然不同？

1. **纵向幅值 $M_i$ 是快电子自由度，在真实平衡相中必须绝热弛豫**：
   巡游铁磁体（如 Fe）的纵向 Stoner 振幅激发能标为 $\hbar\omega_{\text{Stoner}} \sim 0.5\text{–}2\,\text{eV}$，远高于声子能标 $\hbar\omega_{\text{ph}} \sim 20\text{–}40\,\text{meV}$。原子发生微小热振动 $\mathbf{u}_i$ 时，局域电荷与自旋幅值 $M_i(\{\mathbf{R}\})$ 会**瞬时**弛豫到 $\partial E / \partial M_i = 0$。若在有限位移声子计算中强行把 `spin_length` 锁死在未位移值 $M_0$（即 `clamped`），会人为压制磁体积弛豫，使纵波声子与体弹模量偏硬（BCC Fe 中纵波偏高 $1.28\text{–}1.62\,\text{THz}$，$B_0$ 偏高 $33.3\,\text{GPa}$）。
2. **共线无 SOC 体系中，横向自旋倾角在线性阶与晶格位移严格解耦**：
   `Allegro_nosoc` 满足独立自旋空间旋转不变性 $SO(3)_{\text{spin}}$。对任意沿 $\pm\hat{\mathbf{z}}$ 的共线磁序（FM、AFM、亚铁磁），绕 $\hat{\mathbf{z}}$ 轴将自旋空间旋转 $180^\circ$（$C_{2z}^{\text{spin}}$）：晶格坐标 $\mathbf{R}_i$、纵向幅值 $M_i$ 与背景方向 $\pm\hat{\mathbf{z}}$ 均不变，而横向自旋涨落 $(\delta s_{ix}, \delta s_{iy}) \mapsto (-\delta s_{ix}, -\delta s_{iy})$ 反号。因此交叉海森矩阵恒为零：
   $$\frac{\partial^2 E_{\text{NoSOC}}}{\partial R_{i\alpha}\, \partial s_{k,\perp}} \equiv 0 \quad (\text{任意共线磁态})$$
   这意味着：**对于无 SOC 共线磁态（只要该共线磁序本身不是横向失稳鞍点），原子微小位移在一阶上只会诱导纵向磁矩变化 $\delta M_k$，不会诱导横向倾角 $\delta\hat{\mathbf{s}}_\perp$**。横向自旋倾角耦合仅在 **非共线磁态**（如自旋螺旋、$120^\circ$ 阻挫反铁磁）或 **含 SOC 模型（`Allegro_soc`）** 中才在线性阶非零。

---

## 二、五种具体计算方式的原理与公式

### 方式一：超胞纵向绝热弛豫有限位移法（`spin_mode="adiabatic_m"`，推荐首选）

- **物理对应**：完全等价于 VASP `ISPIN=2`（不加 `I_CONSTRAINED_M`）+ `Phonopy` 有限位移法——每个位移超胞都在电子自洽后取力。
- **计算步骤**：
  1. 在未位移原胞上弛豫磁矩幅值至纵向平衡：$\left.\frac{\partial E}{\partial M_i}\right|_{M_i^{(0)}} = 0$。
  2. 生成中心差分位移超胞 $\mathbf{R}^{(0)} \pm \Delta u\,\mathbf{e}_{d}$（推荐 $\Delta u = 0.01\,\text{Å}$，`is_plusminus=True` 消除三阶非谐污染）。
  3. 对**每一个位移超胞**，固定位移后的原子坐标和自旋方向 $\hat{\mathbf{s}}^{(0)}$，将超胞内所有磁性原子的幅值 $\{M_k\}$ 弛豫至新的瞬时极小点 $\mathbf{M}^*(\mathbf{R}^{(0)}+\mathbf{u})$（满足 $\|\nabla_{\mathbf{M}} E\|_\infty < 10^{-6}\,\text{eV}/\mu_\text{B}$）。
  4. 根据包络定理（Hellmann-Feynman 定理），弛豫收敛后模型的偏导原子力即严格等于绝热总力：
     $$\mathbf{F}_i^{\text{ad-M}}(\mathbf{R}) = -\frac{d}{d\mathbf{R}_i}\min_{\mathbf{M}} E(\mathbf{R}, \hat{\mathbf{s}}^{(0)}, \mathbf{M}) = -\left.\frac{\partial E}{\partial \mathbf{R}_i}\right|_{\mathbf{M}^*(\mathbf{R})} - \sum_k \underbrace{\left.\frac{\partial E}{\partial M_k}\right|_{\mathbf{M}^*}}_{=\,0}\frac{\partial M_k^*}{\partial \mathbf{R}_i} = \mathbf{F}_i\big(\mathbf{R}, \hat{\mathbf{s}}^{(0)}, \mathbf{M}^*(\mathbf{R})\big)$$
  5. 将 $\mathbf{F}^{\text{ad-M}}(\mathbf{R}^{(0)} \pm \mathbf{u})$ 传入 `Phonopy` 重建并对称化力常数矩阵 $\Phi^{\text{ad-M}}$。

> [!CAUTION]
> **`float32` 机器学习势函数的超胞线搜索失效陷阱（实测关键发现）**：
> 在 54 或 128 原子的超胞中，总能量约为 $-450\text{ 至 }-1050\,\text{eV}$，`float32` 单精度在该量级下的最小分辨率（1 ULP）约为 $3\times 10^{-5}\text{–}6\times 10^{-5}\,\text{eV}$。而单个原子位移 $0.01\,\text{Å}$ 诱导的纵向磁矩弛豫（$\delta M \approx 0.0057\,\mu_\text{B}$）带来的总能量下降仅为 $\Delta E_M = \frac{1}{2}\delta\mathbf{M}^{\mathsf{T}} H_{MM}\delta\mathbf{M} \approx 2.5\times 10^{-5}\,\text{eV} < 1\,\text{ULP}$！
> 若直接用依赖总能量差 `E_new - E_old` 的 `L-BFGS-B` / `CG` 线搜索优化器，优化器会在第 0 步因能量无变化而直接退出（$\delta\mathbf{M}=0$），**100% 漏掉纵向声子软化**。
> **正确做法**（已在 [spin_phonon.py](ase_spin_tool/spin_phonon.py) 中内置）：直接针对没有基线偏移的纵向梯度 $\nabla_{\mathbf{M}} E \sim 1.4\times 10^{-3}\,\text{eV}/\mu_\text{B}$（`float32` 分辨率达 $10^{-10}$）执行 **Newton 根求解** $\mathbf{M}^{(t+1)} = \mathbf{M}^{(t)} - H_{MM}^{-1}\nabla_{\mathbf{M}} E(\mathbf{M}^{(t)})$，仅需 2–3 步（约 50 ms）即可将梯度收敛至 $2\times 10^{-7}\,\text{eV}/\mu_\text{B}$。

---

### 方式二：二阶自动微分线性响应 Schur 补解析法（`spin_mode="schur_m"`）

无需在任何位移超胞上做磁矩迭代弛豫。将能量在平衡点 $(\mathbf{R}^{(0)}, \mathbf{M}^{(0)})$ 处对 $(\mathbf{u}, \delta\mathbf{M})$ 展开至二阶：
$$\Delta E(\mathbf{u}, \delta\mathbf{M}) = \frac{1}{2}\mathbf{u}^{\mathsf{T}}\Phi^{\text{clamped}}\mathbf{u} + \mathbf{u}^{\mathsf{T}} K\,\delta\mathbf{M} + \frac{1}{2}\delta\mathbf{M}^{\mathsf{T}} H_{MM}\,\delta\mathbf{M}$$
其中：
- $\Phi^{\text{clamped}}_{i\alpha, j\beta} = \left(\frac{\partial^2 E}{\partial R_{i\alpha}\partial R_{j\beta}}\right)_{\mathbf{M}^{(0)}}$（固定磁矩力常数）；
- $K_{i\alpha, k} = \frac{\partial^2 E}{\partial R_{i\alpha}\partial M_k} = -\frac{\partial F_{i\alpha}}{\partial M_k}$（自旋幅值-晶格力交叉耦合矩阵）；
- $(H_{MM})_{kl} = \frac{\partial^2 E}{\partial M_k\partial M_l}$（纵向自旋刚度 / 逆纵向磁化率矩阵，在局域极小点严格正定 $H_{MM} \succ 0$）。

令 $\frac{\partial \Delta E}{\partial (\delta\mathbf{M})} = K^{\mathsf{T}}\mathbf{u} + H_{MM}\delta\mathbf{M} = \mathbf{0}$，消去诱导磁矩涨落 $\delta\mathbf{M}^*(\mathbf{u}) = -H_{MM}^{-1} K^{\mathsf{T}}\mathbf{u}$，得到精确的 **Schur 补绝热力常数矩阵**：
$$\Phi^{\text{ad-M}} = \Phi^{\text{clamped}} - K\, H_{MM}^{-1}\, K^{\mathsf{T}}$$
- **数学性质**：由于 $H_{MM} \succ 0$，修正项 $\Delta\Phi = K H_{MM}^{-1} K^{\mathsf{T}} \succeq 0$ 半正定。由 Weyl 特征值单调性定理，纵向自旋弛豫**只软化（或保持不变）声子频率**：在立方晶系中，纯横波剪切声子满足 $\nabla\cdot\mathbf{u} = 0$（一阶局域体积不变，$K^{\mathsf{T}}\mathbf{e}_{\mathbf{q}, T} = \mathbf{0}$），因此频率完全不变；而包含局域疏密体变的纵波支（$\nabla\cdot\mathbf{u}\neq 0$）发生显著软化。
- **实测验证**：在 $4\times 4\times 4$（128 原子）BCC Fe 上，`adiabatic_m` 与 `schur_m` 全布里渊区声子频率最大偏差仅为 **`0.00093 THz`（$< 0.01\%$）**。

---

### 方式三：冻结自旋声子法（`spin_mode="clamped"`）

在整个有限位移过程中保持 $(\hat{\mathbf{s}}_i, M_i)$ 恒定不变，计算 $\Phi^{\text{clamped}} = (\partial^2 E / \partial \mathbf{R}\partial \mathbf{R})_{\hat{\mathbf{s}}, M}$。
- **适用场景**：
  1. 与 `adiabatic_m` 对比，定量分离出纯纵向磁弹耦合对各声子支的软化量 $\Delta\omega(\mathbf{q})$；
  2. **非平衡受限磁矩态动力学稳定性扫描**：例如固定晶格体积 $V_0$，人为指定一系列非基态磁矩 $M = 2.24, 1.8, 1.4, 1.0, 0.0\,\mu_\text{B}$，直接观察磁矩减小如何使特定软模（如 BCC $\Gamma\text{–N}$ $T_1$ Burgers 剪切模）失稳出虚频。

---

### 方式四：高温顺磁态 / 有限自旋温度——局域磁矩无序控制变量平均法（`spin_mode="paramagnetic_dlm"`）

在居里温度 $T_C$ 以上（如顺磁 $\gamma$-FCC Fe、高温 $\alpha/\delta$-BCC Fe），宏观净磁矩为零（$\langle \hat{\mathbf{s}}_i\cdot\hat{\mathbf{s}}_j\rangle \to 0$），但每个 Fe 原子仍保有 $\sim 2.0\,\mu_\text{B}$ 的局域磁矩！**绝不能用 $M_i = 0$ 的非磁态（NM）代替顺磁态（PM）**。

- **控制变量差分力平均算法（Körmann *et al.*, PRB 2012/2014）**：
  1. 在超胞上采样 $N_{\text{spin}}$ 组（通常 16–32 组对偶配对样本即可收敛）各向同性随机单位自旋方向 $\{\hat{\mathbf{s}}^{(m)}\}_{m=1}^{N_{\text{spin}}}$（若研究有限自旋温度 $T_{\text{spin}}$ 的短程磁有序效应，可改用经典海森堡/自旋 Monte Carlo 在 $T_{\text{spin}}$ 下抽样得到的平衡自旋快照 $\{\hat{\mathbf{s}}^{(m)}\}$）。
  2. **关键降噪步骤**：单个随机自旋构型破坏了晶格对称性，即使在**未位移**晶格 $\mathbf{R}^{(0)}$ 上也会产生随机交换磁致伸缩力 $\mathbf{F}(\mathbf{R}^{(0)}, \hat{\mathbf{s}}^{(m)}) \neq \mathbf{0}$（实测均方根达 $\sim 0.09\,\text{eV/Å}$，远大于 $0.01\,\text{Å}$ 声子位移回复力！）。因此必须先计算每组自旋快照在未位移超胞上的基线力，对每个位移 $\mathbf{u}^{(d)}$ 取**同快照差分力**再做自旋系综平均：
     $$\overline{\Delta\mathbf{F}}(\mathbf{u}^{(d)}) = \frac{1}{N_{\text{spin}}}\sum_{m=1}^{N_{\text{spin}}} \Big[ \mathbf{F}\big(\mathbf{R}^{(0)} + \mathbf{u}^{(d)},\, \hat{\mathbf{s}}^{(m)},\, \mathbf{M}^{(m)}\big) - \mathbf{F}\big(\mathbf{R}^{(0)},\, \hat{\mathbf{s}}^{(m)},\, \mathbf{M}^{(m)}\big) \Big]$$
     （可选开启 `dlm_relax_m=True`，令每组随机自旋环境下的局域磁矩长度 $\mathbf{M}^{*(m)}$ 也自洽弛豫）。
  3. 系综平均后的顺磁相恢复完整非磁晶体空间群对称性（如 BCC $Im\bar{3}m$，仅需 1 组正负对称位移），将 $\overline{\Delta\mathbf{F}}$ 喂入 `Phonopy` 并执行晶体对称化即可得到顺磁声子谱。

---

### 方式五：简谐虚频相与高温非谐-自旋联合耦合（SSCHA / TDEP / SLD）

当研究相变边界附近或高温相（如高温 BCC/FCC Fe、高压磁矩坍缩临界区）且简谐声子出现虚频（$\omega_{\mathbf{q}\nu}^2 < 0$）时，简谐展开失效，需结合你本地已有的 `python-sscha`（或 `SpinGNN_V1` 中已安装的 `phonopy-mlpsscha` / `symfc`）：
1. **绝热自旋耦合 SSCHA**：在每次 SSCHA 迭代生成的高斯热位移超胞样本 $\{\mathbf{R}^{(n)}\}_{n=1}^{N_{\text{ens}}}$ 上：
   - 若为低温铁磁/反铁磁相：对每个热位移样本调用 `relax_supercell_spin_lengths` 弛豫 $\mathbf{M}^{*(n)}(\mathbf{R}^{(n)})$ 后返回能量与力给 SSCHA；
   - 若为高温顺磁相：对每个热位移样本同时随机抽样一套（或由 Monte Carlo 抽样的 $T_{\text{spin}}$）自旋方向 $\hat{\mathbf{s}}^{(n)}$ 并弛豫 $\mathbf{M}^{*(n)}$，使 SSCHA 自由能泛函同时对热振动非谐性与顺磁自旋涨落求自洽平均，从而稳定高温虚频声子。
2. **含 SOC / 非共线态的磁振子-声子动力学杂化**：仅当模型包含自旋-轨道耦合（`Allegro_soc`）或处于非共线自旋螺旋态，且需要观察磁振子色散与声子色散交叉处的**反交叉能隙（Magnon-Phonon Avoided Crossing）**时，才需要联立求解牛顿运动方程 $M_{\text{at}}\ddot{\mathbf{u}}_i = -\partial E/\partial\mathbf{R}_i$ 与 Landau-Lifshitz 进动方程 $\dot{\mathbf{s}}_i = -\gamma\,\mathbf{s}_i \times \mathbf{B}_i^{\text{eff}}$ 的动力学杂化本征值问题。

---

## 三、磁性声子计算的三大高频避坑点

> [!WARNING]
> 1. **无 SOC 共线磁态切勿向 `PhonopyAtoms` 传入 3D 磁矩向量 `[[0,0,2.2], ...]`**：
>    `spglib` 会将 3D 轴矢量视为含 SOC 磁矩，把立方 BCC 的对称操作从 `2592` 个人为破坏为四方晶系的 `864` 个，导致高对称路径被误标为四方晶系！
>    **正确做法**（已在 [spin_phonon.py](ase_spin_tool/spin_phonon.py) 中自动处理）：无 SOC 共线磁态向 `PhonopyAtoms` 传入 **1D 有符号标量**（如 FM `[2.24, 2.24]`、AFM `[2.0, -2.0]`）启用自旋空间群（Spin-Space Group），既完整保留 48 个立方点群对称操作，又能自动识别 AFM 的 Type-IV 磁平移破缺并扩为 2 原子磁原胞，随后在送入 `V1-SpinAware` 前还原为 3D 方向与 `spin_length`。
> 2. **切勿将高温顺磁态（PM）当作非磁态（NM, $M=0$）计算**（见下方实测图 c）。
> 3. **高压非平衡体积（$P \neq 0$）下的动力学稳定性判据**：当在高压体积（如 $V=9.4\,\text{Å}^3/\text{atom}$，$P \approx 67\,\text{GPa}$）算声子时，还需注意长波声学支斜率与弹性常数在有限静水压 $P$ 下满足 Born 压致稳定性修正（$\tilde{C}_{11} - \tilde{C}_{12} > 2P$）。

---

## 四、基于 Job 807551 权重的 BCC Fe $4\times 4\times 4$ 声子谱实测结果

![BCC Fe 自旋耦合声子谱四联基准对比](results_spin_phonons/bcc_fe_spin_phonons_4panel.png)

### 四联图关键物理结论汇总

| 计算方案 / 磁状态 | 体积 ($\text{Å}^3/\text{atom}$) | 局域磁矩 $M$ ($\mu_\text{B}$) | 频率范围 ($\text{THz}$) | 动力学稳定性与关键物理特征 |
| :--- | :---: | :---: | :---: | :--- |
| **FM `adiabatic_m`**（超胞纵向弛豫） | $11.33$ ($0\,\text{GPa}$) | $2.235$（自洽） | **$[0.00,\, 9.55]$** | **完全稳定**；与实验/PBE DFT 铁磁 $\alpha$-Fe 声子谱顶 ($\sim 9.4\,\text{THz}$) 高度吻合 |
| **FM `schur_m`**（二阶微分 Schur 补） | $11.33$ ($0\,\text{GPa}$) | $2.235$（线性响应） | **$[0.00,\, 9.55]$** | 与 `adiabatic_m` 全带最大差异仅 **$0.0009\,\text{THz}$**（图 a 蓝点线与红线完全重合） |
| **FM `clamped`**（冻结平衡磁矩） | $11.33$ ($0\,\text{GPa}$) | $2.235$（固定） | $[-0.46,\, 9.55]$ | $\Gamma\text{–H}$、$\Gamma\text{–N}$ **纵波支偏硬达 $+1.28\,\text{THz}$**，纯横波剪切支不变（图 a 灰虚线） |
| **FM `clamped` 低磁矩扫描** | $11.33$ | $1.8 \to 1.4 \to 1.0$ | $M=1.0$: $[-1.25,\, 7.95]$ | 压低磁矩使整体声子显著软化，$M \le 1.0\,\mu_\text{B}$ 时 $\text{N–}\Gamma$ 支出现虚频（图 b） |
| **非磁态 NM (`clamped`)** | $11.33$ | $0.000$ | **$[-8.11,\, 5.94]$** | **全布里渊区巨幅虚频失稳**（$-8.11\,\text{THz}$，图 b/c 紫虚线） |
| **顺磁态 `paramagnetic_dlm`（固定 $M$）** | $11.33$ | $2.235$（方向随机） | **$[0.00,\, 8.87]$** | **全带无虚频！** 局域交换劈裂稳定了 BCC 晶格，谱顶较 FM 软化约 $0.68\,\text{THz}$（图 c 蓝线） |
| **顺磁态 `paramagnetic_dlm`（弛豫 $M$）** | $11.33$ | $2.03 \pm 0.06$ | $[-0.90,\, 8.53]$ | 顺磁局域矩自动降至 $\sim 2.03\,\mu_\text{B}$，并在 $\text{N}$ 点附近诱发轻度 Burgers 剪切软模（图 c 青线） |
| **反铁磁 B2-AFM (`adiabatic_m`)** | $11.33$ | $1.630$（自洽） | $[-4.65,\, 7.47]$ | 自动扩为 2 原子 B2 磁原胞（6 条支），在平衡体积下呈剪切虚频失稳（右下 DOS 绿虚线） |
| **高压压缩 FM $\to$ NM 坍缩演化** | $11.33 \to 9.40 \to 9.20$ | $2.24 \to 1.68 \to 0.00$ | $V=9.4$: $[0.00,\, 13.28]$<br/>$V=9.2$: **$[-2.21,\, 10.99]$** | $V \ge 9.40$ 保持铁磁时声子随加压硬化且完全稳定；**一旦越过 $V_c \approx 9.28$ 磁矩坍缩至 $0$，$\Gamma\text{–N}$ $T_1$ Burgers 剪切支立即跌入 $-2.21\,\text{THz}$ 虚频（图 d），直接触发 BCC $\to$ HCP 结构相变！** |

---

## 五、在 `SpinGNN_V1` 环境中的一键调用方式

### 1. Python 接口（[spin_phonon.py](ase_spin_tool/spin_phonon.py)）

```python
from ase_spin_tool import SpinAwarePredictor, compute_spin_phonons

predictor = SpinAwarePredictor()  # 默认加载 models/ 下的预训练模型
bcc = predictor.load_structure("examples/structures/Fe-BCC-mp-13.vasp")

# 1. 铁磁态绝热纵向弛豫声子（推荐默认，或设 spin_mode="schur_m"）
res_fm = compute_spin_phonons(
    predictor, bcc,
    directions="fm", spin_lengths=2.235,
    spin_mode="adiabatic_m",      # 可选: "adiabatic_m" | "schur_m" | "clamped" | "paramagnetic_dlm"
    supercell_matrix=(4, 4, 4),
    displacement=0.01,
)

# 2. 共线反铁磁态（自动启用自旋空间群并识别 2 原子磁原胞）
res_afm = compute_spin_phonons(
    predictor, bcc,
    magmoms=[2.0, -2.0],
    spin_mode="adiabatic_m",
    supercell_matrix=(3, 3, 3),
)

# 3. 高温顺磁态 DLM 声子（控制变量差分力自旋空间平均）
res_pm = compute_spin_phonons(
    predictor, bcc,
    spin_lengths=2.235,
    spin_mode="paramagnetic_dlm",
    supercell_matrix=(3, 3, 3),
    n_spin_samples=20,
    dlm_relax_m=False,            # 设 True 可同时对每个随机自旋环境逐位弛豫局域磁矩长度
)

# 直接获取 Phonopy 实例做热力学自由能 / 导出 FORCE_CONSTANTS
ph = res_fm.phonon
ph.run_thermal_properties(t_min=0, t_max=1200, t_step=20)
```

### 2. 命令行 CLI（`spingnn-ase` / [predict_spin_ase.py](predict_spin_ase.py) `phonon` 子命令）

```bash
# 计算绝热纵向弛豫 FM 声子谱并直接出图
spingnn-ase phonon \
  -s examples/structures/Fe-BCC-mp-13.vasp \
  --spin-mode adiabatic_m \
  --directions fm --spin-lengths 2.235 \
  --supercell 4,4,4 \
  --out-plot bcc_fm_phonon.png --out-json bcc_fm_phonon.json

# 计算高温顺磁态 DLM 声子谱
spingnn-ase phonon \
  -s examples/structures/Fe-BCC-mp-13.vasp \
  --spin-mode paramagnetic_dlm \
  --spin-lengths 2.235 --n-spin-samples 20 \
  --supercell 3,3,3 \
  --out-plot bcc_pm_dlm_phonon.png
```

### 3. 生成文件与复现脚本路径
- 声子计算核心模块：[spin_phonon.py](ase_spin_tool/spin_phonon.py)
- 交叉验证测试脚本：[test_spin_phonon.py](ase_spin_tool/test_spin_phonon.py)
- 四联声子基准绘图脚本：[plot_bcc_spin_phonons.py](results_spin_phonons/plot_bcc_spin_phonons.py)
- 四联高清声子对比图：[bcc_fe_spin_phonons_4panel.png](results_spin_phonons/bcc_fe_spin_phonons_4panel.png)
- 定量汇总 JSON：[bcc_spin_phonons_summary.json](results_spin_phonons/bcc_spin_phonons_summary.json)
