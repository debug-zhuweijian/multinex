# 参考调色偏移下的低光图像增强：基于 Multinex 的有界正交校正

《人工智能开源软件开发与管理》课程研究报告　·　[CVPR 2026 原文](https://openaccess.thecvf.com/content/CVPR2026/papers/Brateanu_Multinex_Lightweight_Low-light_Image_Enhancement_via_Multi-prior_Retinex_CVPR_2026_paper.pdf)　·　[文献综述](related_work.md)　·　[逐图结果](course/tone/)

## 摘要

配对低光增强以正常曝光图为监督信号，但参考图的调色偏好可能随数据划分改变。本文研究这种变化如何影响对校正模块的评价。以冻结的 Multinex 为基准，本文证明，校正前后的均方误差差值对一族加性参考偏移保持不变，当且仅当校正量与该偏移子空间正交。据此构造一个 13,107 参数的单图校正头，通过加权投影与通道限幅同时满足三个矩约束和 RGB 值域限制。对直接作用于参考图的二次调色曲线，另推导误差增益的精确可达区间。

在 LOL-v2 实拍、合成测试集上，三个随机种子的平均 PSNR 较原模型分别提高 **0.032 和 0.141 dB**。相较仅保护通道均值的模型，实拍组归一化调色敏感度由 0.143 降至 0.011，但实拍 SSIM 仍低于原模型。在 MILL 的两种相机上，按输入亮度秩缩放残差优于同场景随机分配相同步长，但均未超过固定半步。结果表明，限制校正方向可以稳定方法间的误差比较，而确定合适的校正幅度仍需独立证据。

**关键词**　低光图像增强；参考图偏移；正交投影；配对评价；跨照度泛化

## 1　问题与动机

### 1.1　配对监督中的调色偏移

在单幅低光增强中，光照强度、曝光时间和表面反射率共同决定观测到的像素值。同一张暗图可以对应多种合理的曝光与色彩渲染。给定一张参考图，均方误差会同时惩罚细节重建偏差和全局调色差异。如果训练集与测试集采用不同的渲染风格，学习训练集的平均提亮幅度就可能损害测试表现。

Srinivasan [1] 对 LOL 系列基准的审计指出，LOL-v2 Real 的训练和测试参考图存在系统性明暗差异。为确定该现象在本次数据中的量级，本文对 [LOL-v2](https://doi.org/10.1109/TIP.2021.3050850) 的 1,789 对 PNG 逐图统计全分辨率 RGB 编码值的算术均值，再对图像等权平均。此处使用 [0,1] 归一化编码值，不换算为物理照度。

| 划分 | 图像对数 | 低光输入均值 | 正常曝光参考均值 | 参考均值变化（测试减训练） |
|---|---:|---:|---:|---:|
| Real · Train | 689 | 0.0628 | 0.4430 | |
| Real · Test | 100 | 0.0557 | 0.3688 | −0.0742 |
| Synthetic · Train | 900 | 0.2390 | 0.4993 | |
| Synthetic · Test | 100 | 0.2117 | 0.4815 | −0.0177 |

![真实和合成两组参考图 RGB 均值的经验累积分布](course/tone/shift.png)

**图 1　参考图均值的经验累积分布。** 横轴为图像均值，纵轴为不超过该值的图像比例。实拍测试曲线明显左移。两组场景内容和拍摄条件也有差别，边际分布只能描述偏移，无法单独识别成因。[逐图统计](course/tone/split_means.csv)

在初期实验中，允许低频与高频独立调整的分频网络使实拍验证 PSNR 提高 2.36 dB，测试 PSNR 却下降 3.67 dB。对每幅图每个通道的 8 位保存结果分解空间误差，新增 MSE 的 91.95% 来自通道平均误差平方的增加。改用局部通量后，测试损失收窄至 0.162 dB，但同一窗口内的亮、暗像素仍能沿相反方向改变对比度。[早期误差分解](course/diagnostics.csv) · [通量对照](course/real_eval.csv)

本文进一步区分两个目标：**校正是否降低原始参考图上的误差，以及该判断是否会因参考图的调色变化而翻转。** 前者对应重建精度，后者对应比较结果的稳定性。

### 1.2　Multinex 的研究问题与原文贡献

Brateanu 等 [2] 指出，亮度与色彩在 RGB 中相互耦合，单一颜色空间的表征会遗漏其他空间中的互补线索。全图重建网络还需分配容量恢复原本可见的结构。Multinex 通过两个独立分支预测加性增强量。记低光输入为 $I$、未经截断的输出为 $Z$，输出关系为：

```math
Z=I+\Delta_L\odot\Delta_R,\qquad B=\operatorname{clip}(Z,0,1).
```

**原文贡献**包括四项。第一，由加权亮度、最大值、明度和 RGB 范数组成亮度栈，由两项色差、两项归一化色度和饱和度组成反射栈。第二，将 Retinex 乘性结构用于增强量，单通道亮度调整与三通道反射调整相乘后加回输入。第三，用分量注意力和轻量融合块聚合多种先验；原文报告相对所比较方法的参数量和浮点运算量中位降幅分别为 92% 和 89%。第四，作者在七个增强基准上使用五项质量指标，另在 ExDark 上检验目标检测性能。

![原论文的多先验分离、轻量双分支与残差估计，以及本文的有界投影校正](course/flow.svg)

**图 2　网络结构及本文扩展位置。** A 为原文式 (1)–(18) 的计算路径，绿色标注原方法创新。B 是本文新增的单次前向校正。每张图只需一次 Multinex 推理，无需输入虚拟曝光序列。式号与源文件行号见附录 A。

## 2　方法

### 2.1　从参考图扰动反推输出约束

设 $B$ 为冻结主干的基准输出， $Y$ 为正常曝光参考图，校正输出为 $B+\delta$。内积表示对应元素乘积对所有像素和通道的平均，平方范数即均方值。定义正值表示改善的**均方误差增益**：

```math
\begin{aligned}
G(Y;\delta)
&=\lVert B-Y\rVert^2-\lVert B+\delta-Y\rVert^2\\
&=2\langle \delta,Y-B\rangle-\lVert\delta\rVert^2.
\end{aligned}
```

**命题 1　参考偏移下的增益不变性。** 对固定输入和预测，若参考图允许叠加任意属于线性子空间 $\mathcal S$ 的改变量 $h$，则增益对这一族改变量保持不变，当且仅当 $\delta$ 与该子空间正交。

**证明。** 两次增益之差为 $G(Y+h;\delta)-G(Y;\delta)=2\langle\delta,h\rangle$。右侧对所有允许的 $h$ 均为零，等价于正交条件。由于冻结的 $B$ 与校正头参数无关，只要网络对任意参数取值都满足这一条件，改变参考图给 MSE 添加的项也与校正头参数无关，故在可微处训练梯度相同。证毕。

考虑每个颜色通道上的三个方向，由弱到强逐项加入：

```math
\mathcal S_c(B)=\operatorname{span}\bigl(1,\ B_c,\ B_c(1-B_c)\bigr).
```

常数项控制亮度偏置；线性项控制相对基准图的增益；二次项在黑白两端为零、在中间调最强。Zero-DCE [3] 用相同形状的曲线调整像素。本文将其作为校正量需避开的全局方向。约束可写成输入依赖线性算子的零空间条件，与逆问题中的零空间网络 [4] 相关。这里的算子由基准图生成，约束对象是相对误差增益。

### 2.2　具有值域保证的加权投影

令 $H$ 表示原图减去其 5×5 邻域均值。卷积头输入为 $[I,B,4H(I),4H(B)]$ 共 12 个通道。三层 3×3 卷积的隐藏宽度为 24，膨胀率依次为 1、2、1，每层后接 SiLU，最后用 1×1 卷积预测三通道场 $z$，共 13,107 个可训练参数。末层初始化为零，训练从基准输出开始。

以下逐通道展开，省略通道下标。将 $B$ 向量化为 $b$，记 $w=b(1-b)$， $W=\operatorname{diag}(w)$， $U=[\mathbf 1,b,w]$。先在加权内积下消去 $z$ 的调色分量，再用通道内共享的尺度控制幅度：

```math
q=z-U(U^\top WU)^\dagger U^\top Wz,\qquad
\delta=\frac{Wq}{\max(1,\lVert q\rVert_\infty)}.
```

同一颜色通道的所有位置共用分母。由加权最小二乘的正规方程得 $U^\top Wq=0$，所以最终修正满足 $U^\top\delta=0$。另一方面，逐像素均有

```math
|\delta_p|\le b_p(1-b_p)\le\min(b_p,1-b_p).
```

因此 $0\le b_p+\delta_p\le1$，无需在相加后逐像素截断。普通投影后再裁剪可能重新引入已消去的矩。代价是基准图中恰好为 0 或 1 的通道无法恢复。实现使用加权 Gram–Schmidt 正交化，每幅图仅处理三个基向量，不构造像素数平方规模的矩阵。退化通道的加权平方范数分母下限为 $10^{-8}$。

### 2.3　参考图自身发生非线性调色时的精确区间

命题 1 中的基向量由 $B$ 定义。若调色软件直接作用于参考图 $Y$，方向则为 $Y_c(1-Y_c)$。两者通常不同。为检验这项差别，对每个通道独立改变中间调：

```math
Y'_c=Y_c+\beta_cY_c(1-Y_c),\qquad |\beta_c|\le0.4 .
```

这组曲线单调、保持黑白端点，中间调最大变化为 0.1。它是一项有界的敏感性实验，不是相机成像模型。由命题 1 的差值恒等式，令 $\langle\cdot,\cdot\rangle_p$ 表示只对像素取平均，则增益的可达区间**恰为** $[G-R,G+R]$，其中

```math
R=\frac{0.8}{3}\sum_{c=1}^{3}
\bigl|\langle\delta_c,Y_c(1-Y_c)\rangle_p\bigr|.
```

每个系数分别取与对应内积相同或相反的符号即可达到两个端点。对 Quad，利用与 $B(1-B)$ 的正交性，可以从内积中减去该项。由 $Y(1-Y)-B(1-B)=(Y-B)(1-Y-B)$ 和柯西–施瓦茨不等式得到

```math
R\le 0.8\,\lVert\delta\rVert\,\lVert Y-B\rVert .
```

因此，基准图越接近参考图，在相同修正范数下得到的上界越小。这个上界仅用来解释机制，实测区间按前式求得。若 $G>R$，在整组允许的调色中，校正图总比基准图的 MSE 低。若 $G<-R$，则在这组变化下始终更差。PSNR 的优劣方向也随之确定，但 dB 差值不满足同一不变式。

仅减小残差幅度就能压低 $R$。为排除这一影响，进一步报告**归一化敏感度**：

```math
A=\frac{R}{0.8\,\lVert\delta\rVert\,\lVert Y(1-Y)\rVert}.
```

非零修正乘以正标量不改变 $A$。因此后文分别考察校正方向的稳定性与步长的选择，避免将趋于零的修正解释为方法优势。

### 2.4　由训练输入的亮度秩确定校正强度

在 MILLs-DSLR 的探索性分析中，种子 2026 对应的权重在最暗的三档得到正的平均 PSNR 差，较亮各档则为负。考虑到模型主要学习低光修正，本文引入一个不依赖目标相机参考图的步长。设 $m(I)$ 是低光输入的全图 RGB 编码均值， $m_1,\ldots,m_n$ 仅来自对应修正头的训练输入。定义

```math
a(I)=\frac{1+\sum_{j=1}^n\mathbf 1[m_j\ge m(I)]}{n+1},
\qquad \widehat Y=B+a(I)\delta .
```

输入越暗，得到完整修正的比例越高；落在训练分布亮端的输入更接近原模型。这个经验秩不需设定照度分界点，也不估计真实曝光时间。由于每张图使用同一个非负系数且 $a\le1$，值域和正交性同时保留。

**区分亮度选择与统一收缩。** 对任意系数 $a$，记 $D=\lVert\delta\rVert^2$，则 $G_a=aG+a(1-a)D$。因此可从逐图浮点评分精确计算任意步长下的 MSE，进而计算 PSNR。对同一场景的 $k$ 档曝光，将其 $k$ 个步长逐一用于每张图，再取全部 $k^2$ 种配对的均值。这等于对所有随机置换求期望，保留步长的边际分布，只消除步长与输入的对应关系。若按亮度分配并未优于该对照，就没有理由把改善归因于选择了正确的照片。

## 3　实验设计

### 3.1　数据划分与检验顺序

| 数据集 | 校正头训练 | 验证 | 测试 | 评估单位 |
|---|---:|---:|---:|---|
| LOL-v2 Real | 625 | 64 | 100 | 100 对实拍图 |
| LOL-v2 Synthetic | 800 | 100 | 100 | 100 对合成图 |
| MILLs-DSLR | 0 | 0 | 79 | 8 个场景，最多 10 档照明 |
| MILLs-smartphone | 0 | 0 | 80 | 同一批 8 个场景，另一种传感器 |

**表 1　数据用途。** LOL-v2 分别加载原作者的实拍、合成权重。各自将官方 Train 排序，按 NumPy 种子 2026 置换，前 64 或 100 项仅用于新增校正头的选模。原作者的主干可能见过这些验证图。上一轮已查阅两个 LOL-v2 测试集，故两项结果作为基准再分析。

MILL [5] 在固定相机设置下改变场景光强，同一场景的多个输入共享一张正常光参考图。本文使用官方小尺寸测试划分，DSLR 按发布者说明缺少 `Test13-9.png`。两种相机均使用 LOL-v2 Real 的主干和校正头，无目标域训练。先固定[投影模型](https://github.com/debug-zhuweijian/multinex/commit/2c9a2f4)，再以 DSLR 观察校正效果随光强的变化。依据这一观察提出亮度秩，固定[步长和统计代码](https://github.com/debug-zhuweijian/multinex/commit/e227ae7)后，才评测手机图像。这里检验的是同场景跨相机迁移，场景没有独立重采样。

### 3.2　对照方法与训练配置

| 记号 | 校正方式 | 所检验的因素 |
|---|---|---|
| Frozen | 直接使用原作者权重 | 本机基线 |
| D4 | 8 种翻转或转置，逆变换后平均，再截断 | 以额外推理成本换取几何自集成收益 |
| Flux | 前期的三档增益探针与局部守恒通量 | 局部零和约束的历史参照 |
| Plain | 仅施加相同的值域和幅度限制 | 无正交约束 |
| DC | 消去常数方向 | 仅保护均值 |
| Affine | 消去常数和一次项 | 再保护线性增益 |
| Post | 用 Plain 训练所得的场，只在推理时作二次投影 | 训练中引入投影的必要性 |
| Quad | 三个方向同时投影，训练与推理一致 | 所提校正方向 |
| Rank | 在 Quad 的基础上乘以输入亮度秩 | 校正幅度与图像是否匹配 |

Plain、DC、Affine 与 Quad 共享架构和每批裁块，权重独立训练。每组 32 轮，每轮对每幅训练图随机裁取一个 160×160 区域并随机水平翻转，批量 16，保留尾批。使用 AdamW，初始学习率 $6\times10^{-4}$，余弦退火目标 $2\times10^{-5}$，权重衰减 $10^{-4}$，梯度范数上限 1。卷积用 BF16 混合精度，投影和损失在 FP32 下计算。训练时约束作用于裁块，验证与测试时作用于完整图像。

固定数据划分，分别用 2026、2027、2028 三个种子控制初始化与裁块。每头按验证集整图平均 **MSE 最小**选择权重，实拍每头更新 1,280 次，合成每头 1,600 次。四种投影配置合计训练 24 个校正头。D4、Flux 和 Frozen 使用固定参数，不将其复制成三次独立训练。Flux 的结构与训练损失均不同，机制消融以四个等参数头为准。

### 3.3　评价与统计

所有预测在原分辨率下完成，不使用参考图校正预测亮度。RGB PSNR 的峰值为 1，SSIM 使用标准差 1.5 的 11×11 高斯窗，只计完整窗口，再按通道平均。先对同一图像的三个种子分别评分并取均值，再汇总图像。MILL 先在场景内平均，再对八个场景等权平均。区间使用同一组索引配对重采样 10,000 次，取 2.5% 和 97.5% 分位数。LOL-v2 按图像、MILL 按场景重采样，区间不含重新训练的不确定性。MILL 只有八个重采样单位，因此另报告逐场景方向。

论文表 1 的完整版在 Real 和 Synthetic 分别为 23.04 / 0.860 和 25.04 / 0.930。本地复现分别为 22.957 / 0.8503 和 25.041 / 0.9297。实拍结果与原文相差约 −0.083 dB 和 −0.0097 SSIM；下文只与同一评测程序下的 Frozen 比较。

## 4　结果

### 4.1　校正方向影响实拍误差，PSNR 与 SSIM 的变化并不一致

**表 2　原始参考图上的 PSNR（dB）/ SSIM。** 本文训练的四个头及 Post 报告三次训练结果的平均分，不对三个模型的预测图做集成。下表均为完整步长。

| 方法 | LOL-v2 Real | LOL-v2 Synthetic | MILLs-DSLR | MILLs-smartphone |
|---|---:|---:|---:|---:|
| Frozen | 22.957 / 0.8503 | 25.041 / 0.9297 | 19.614 / 0.7484 | 19.931 / 0.4947 |
| D4 | 23.036 / 0.8555 | 25.150 / 0.9318 | 19.644 / 0.7524 | 19.962 / 0.4985 |
| Flux | 22.794 / 0.8458 | 25.132 / 0.9310 | 19.448 / 0.7369 | 19.740 / 0.4934 |
| Plain | 19.705 / 0.8232 | 25.248 / 0.9304 | 18.769 / 0.7367 | 19.371 / 0.4896 |
| DC | 22.356 / 0.8390 | 25.277 / 0.9315 | 19.201 / 0.7344 | 19.690 / 0.4880 |
| Affine | 22.891 / 0.8461 | 25.182 / 0.9291 | 19.152 / 0.7359 | 19.664 / 0.4994 |
| Post | 22.915 / 0.8468 | 24.987 / 0.9288 | 19.535 / 0.7434 | 19.913 / 0.4970 |
| **Quad** | 22.989 / 0.8489 | 25.181 / 0.9296 | 19.541 / 0.7469 | 19.973 / 0.5046 |

**表 3　Quad 相对于 Frozen 的配对 PSNR 差（dB）。** 区间基于先跨种子平均、再重采样图像或场景的差值。

| 数据集 | 种子 2026 | 种子 2027 | 种子 2028 | 均值 [95% 区间] |
|---|---:|---:|---:|---:|
| Real | +0.0254 | +0.0328 | +0.0381 | +0.0321 [+0.0082, +0.0588] |
| Synthetic | +0.1465 | +0.1355 | +0.1400 | +0.1406 [+0.1061, +0.1762] |
| DSLR | −0.0716 | −0.0615 | −0.0846 | −0.0726 [−0.0966, −0.0485] |
| 手机 | +0.0580 | −0.0005 | +0.0664 | +0.0413 [+0.0032, +0.0838] |

实拍组的主要差别出现在正交约束的有无。Plain 相对原模型下降 3.252 dB，仅去均值仍下降 0.601 dB。在相同参数量与训练目标下，Quad 相对 Affine 提高 0.098 dB，配对区间为 [0.072, 0.126]。相对只在推理时投影的 Post，Quad 提高 0.074 dB，区间为 [0.049, 0.101]。这支持在训练阶段就约束校正方向。

**对照结论依赖于任务。** 合成组的 DC 比 Quad 高 0.095 dB。实拍组以八次主干推理为代价的 D4 同时取得更高的 PSNR 和 SSIM，Quad 只需一次主干推理，但 SSIM 从 0.8503 降至 0.8489。手机组的平均增益为正，种子 2027 却接近零。将这些结果合并为一个平均分会掩盖训练波动和传感器差异。

### 4.2　降低调色敏感度与提高胜出率是两个不同目标

![四种等参数训练方法在两套 LOL-v2 与两种 MILL 相机上的归一化敏感度和全扰动胜出率](course/tone/sensitivity.png)

**图 3　校正方向与误差比较的稳定性。** 左图为归一化敏感度，右图为在所有允许调色下仍优于 Frozen 的比例，即逐图计算 $G-R>0$ 的指示值再平均。三个种子分别判断后汇总，不先平均增益再判断。

在全部四个测试条件中，Quad 的归一化敏感度均低于 Affine。实拍组的配对差为 −0.0555，区间为 [−0.0625, −0.0492]。所有测试样本和种子中，Quad 的三个通道矩按空间平均后，绝对值最大约为 $2.89\times10^{-8}$。该数值检验的是基于 $B$ 的代数约束；图 3 检验的则是实际参考图 $Y$ 上的扰动。

单看敏感度会得出不完整的判断。实拍组 Post 的 $A$ 为 0.0108，略低于 Quad 的 0.0114；两者在整个扰动范围内的胜出率却分别为 21.7% 和 48.0%。Post 的校正方向同样不易受调色影响，但其原始参考图上的平均 MSE 增益为负。对两种方法的判断取决于原始增益及其变化半径，而非敏感度一项。

![篮球场和雕像的原始输入、冻结增强器、直接校正、二次投影与正常曝光参考，并列相对误差的扰动区间](course/tone/cases.png)

**图 4　同一组权重在两个实拍场景中的取舍。** 固定前期用于误差诊断的 00746 与 00717，展示种子 2026 的结果。每幅校正结果下方的方括号是均方误差增益区间，按 $10^{-4}$ 为单位显示，并非统计置信区间。球场的 Plain 输出过亮；雕像的 Plain 输出则比 Quad 更接近原始参考图。两幅图上 Plain 的区间均跨越零。Quad 放弃了大幅提亮雕像的机会，换来这两幅样例中较稳定的小幅改善。

### 4.3　照度秩能分配步长，但不是最优的缩放规则

![两种相机的十档照明下，完整步长、固定半步、按亮度秩和置换期望的 PSNR 增益](course/tone/light.png)

**图 5　同一场景随照明改变的 PSNR 差。** 横轴为官方照明档位，1 最暗，10 最亮。各档分别对可用场景取平均；DSLR 第 9 档只有七个场景。表 4 的整体分数按场景等权计算。

**表 4　对同一个 Quad 输出改变步长。** 单位为相对 Frozen 的 dB。末列为按秩分配减去置换期望。MILL 在场景内置换；LOL-v2 每张图只有一档，故在整个测试划分内置换，仅作补充分析。差值均用未舍入值计算。

| 数据集 | 完整步长 | 固定半步 | 亮度秩 | 置换期望 | 分配效应 [95% 区间] |
|---|---:|---:|---:|---:|---:|
| Real | +0.0321 | +0.0479 | +0.0473 | +0.0404 | +0.0070 [+0.0009, +0.0137] |
| Synthetic | +0.1406 | +0.0996 | +0.1016 | +0.0975 | +0.0040 [−0.0058, +0.0138] |
| DSLR | −0.0726 | +0.0287 | +0.0176 | +0.0056 | +0.0120 [+0.0096, +0.0149] |
| 手机 | +0.0413 | +0.0712 | +0.0169 | +0.0115 | +0.0055 [+0.0018, +0.0095] |

在 DSLR 的八个场景和手机的七个场景中，按亮度分配均优于打乱相同步长后的期望。手机第 2 档尤其能说明这一规则的局限：完整校正平均提高 0.225 dB，亮度秩将平均步长降至 0.107，只保留约 0.033 dB 的增益。训练输入中较少出现的亮度，未必意味着该场景不再需要校正。

固定半步在两种相机上分别提高 0.029 和 0.071 dB，均高于亮度秩。式 $G_a=aG+a(1-a)D$ 给出了直接解释：当校正方向部分正确、幅度偏大时，减小步长减少的二次代价可能超过损失的线性收益。当前证据支持**适当缩小修正量**，对跨相机应用优先保留简单的半步对照。

## 5　讨论与结论

本研究把参考图调色的不确定性转化为对校正方向的约束。二次投影在四个测试条件中都降低了相对仿射投影的归一化敏感度，但重建收益随数据集改变。实拍组相较原模型的 PSNR 增益只有 0.032 dB，主要证据是受控调色下的误差排序更稳定，而非肉眼可见的大幅提亮。

该方法有三个适用条件。第一，基准图必须已经提供合理的整体曝光；若整幅图需要更亮，常数方向约束反而会阻止有效修正。第二，扰动区间只覆盖逐通道、空间一致的二次曲线，不包含局部阴影编辑、非线性跨通道混合或空间错位。第三，手机与单反共享八个场景；跨相机结果说明同一场景更换传感器后的表现，新场景上的迁移仍待检验。

后续更有价值的方向，是在采集时对同一原始图像保留多种可接受的参考渲染，用真实的多参考偏好替代手工规定的曲线范围。可控增强 [7] 则给出另一条路径：当用户明确要求整体增亮时，将目标亮度作为条件输入，而不是要求一个固定的细节校正头猜测曝光偏好。

## 参考文献

1. Srinivasan A T. [What Does LOL Measure? Hidden Label Shifts in Low-Light Enhancement Benchmarks](https://arxiv.org/abs/2610.38121). arXiv:2610.38121, 2026. 预印本。
2. Brateanu A, Mu T, Ancuti C O, Ancuti C. [Multinex: Lightweight Low-light Image Enhancement via Multi-prior Retinex](https://openaccess.thecvf.com/content/CVPR2026/papers/Brateanu_Multinex_Lightweight_Low-light_Image_Enhancement_via_Multi-prior_Retinex_CVPR_2026_paper.pdf). CVPR, 2026: 29887–29896.
3. Guo C, Li C, Guo J, et al. [Zero-Reference Deep Curve Estimation for Low-Light Image Enhancement](https://openaccess.thecvf.com/content_CVPR_2020/papers/Guo_Zero-Reference_Deep_Curve_Estimation_for_Low-Light_Image_Enhancement_CVPR_2020_paper.pdf). CVPR, 2020.
4. Schwab J, Antholzer S, Haltmeier M. [Deep Null Space Learning for Inverse Problems: Convergence Analysis and Rates](https://doi.org/10.1088/1361-6420/aaf14a). Inverse Problems, 2019, 35(2): 025008.
5. Pilligua M, Serrano-Lozano D, Peng P, et al. [Evaluating Low-Light Image Enhancement Across Multiple Intensity Levels](https://openaccess.thecvf.com/content/CVPR2026F/papers/Pilligua_Evaluating_Low-Light_Image_Enhancement_Across_Multiple_Intensity_Levels_CVPRF_2026_paper.pdf). CVPR Findings, 2026.
6. Yang W, Wang S, Fang Y, Wang Y, Liu J. [Sparse Gradient Regularized Deep Retinex Network for Robust Low-Light Image Enhancement](https://doi.org/10.1109/TIP.2021.3050850). IEEE Transactions on Image Processing, 2021, 30: 2072–2086.
7. Han H, Guo T, Zhang L, et al. [Towards Controllable Low-Light Image Enhancement: A Continuous Multi-illumination Dataset and Efficient State Space Framework](https://arxiv.org/abs/2603.25296). arXiv:2603.25296, 2026. 预印本。

## 附录 A　原文公式与源码对照

CVPR 属于[中国计算机学会人工智能 A 类会议](https://www.ccf.org.cn/Academic_Evaluation/AI/)。作者于 [2026-03-15 提交网络源码](https://github.com/albrateanu/multinex/commit/b906502cd0e8e7592bcb1f850d96a328faf96d4a)，在[项目主页](https://github.com/albrateanu/multinex#news)记录的公开发布日期是 **2026-04-14**。本实验以 [e15790a](https://github.com/albrateanu/multinex/tree/e15790a963935569fff1ba6a8b0d33a791765749) 为上游版本。

公式编号沿用 CVPR 会议版。主文件是 [Multinex_arch.py](basicsr/models/archs/Multinex_arch.py)，[6ae6a95](https://github.com/debug-zhuweijian/multinex/commit/6ae6a95) 在计算位置补充公式注释。表中行号对应本项目实际执行的完整版，不是 Nano。

| 公式 | 变量及计算 | 文件与行号 |
|---|---|---|
| (1)–(2) | $Z=I+\Delta_L\odot\Delta_R$，单通道亮度修正沿 RGB 广播 | [Multinex_arch.py L558–572](basicsr/models/archs/Multinex_arch.py#L558-L572) |
| (3) | 输入分别构造亮度、反射引导栈，再由独立分支预测两种调整 | [L529–536](basicsr/models/archs/Multinex_arch.py#L529-L536)、[L537–560](basicsr/models/archs/Multinex_arch.py#L537-L560) |
| (4)–(5) | 亮度栈第一项是 $0.2126R+0.7152G+0.0722B$ | [Rec.709 系数 L165](basicsr/models/archs/Multinex_arch.py#L165)、[拼接 L180–196](basicsr/models/archs/Multinex_arch.py#L180-L196) |
| (6)–(8) | 通道最大值、最大与最小值的均值、带稳定项的 RGB 二范数 | [IlluminationExtractor L184–194](basicsr/models/archs/Multinex_arch.py#L184-L194) |
| (9)–(11) | 反射栈前两项为有符号的 Cb、Cr，分别以固定系数对 RGB 求和 | [系数 L279–280](basicsr/models/archs/Multinex_arch.py#L279-L280)、[计算 L310–313](basicsr/models/archs/Multinex_arch.py#L310-L313) |
| (12)–(14) | 红、绿通道除以 RGB 之和得到 r、g；通道极差除以最大值得饱和度 S | [ChrominanceExtractor L320–333](basicsr/models/archs/Multinex_arch.py#L320-L333) |
| (15) | 融合块依次执行 MSEF、深度可分离卷积、BN、ReLU、MSEF | [卷积 L129–137](basicsr/models/archs/Multinex_arch.py#L129-L137)、[MSEF L238–252](basicsr/models/archs/Multinex_arch.py#L238-L252)、[组装 L443–450](basicsr/models/archs/Multinex_arch.py#L443-L450) |
| (16) | CWA 对原始栈做 7×7 逐通道卷积，再以 1×1 投影和 Sigmoid 生成掩码 | [定义 L415–427](basicsr/models/archs/Multinex_arch.py#L415-L427)、[计算 L544–556](basicsr/models/archs/Multinex_arch.py#L544-L556) |
| (17) | 1×1 投影到 39 个通道，连续通过 3 个融合块 | [投影 L410–412](basicsr/models/archs/Multinex_arch.py#L410-L412)、[前置融合 L537–542](basicsr/models/archs/Multinex_arch.py#L537-L542) |
| (18) | 掩码逐元素门控特征，再经 3 个融合块和 1×1 输出头得到 1 通道与 3 通道修正 | [后置融合与输出 L544–564](basicsr/models/archs/Multinex_arch.py#L544-L564) |
| §3.4.1 原文训练损失 | 像素 MSE、感知损失、多尺度结构损失的系数为 1、0.01、0.2 | [losses.py L41–81](basicsr/models/losses/losses.py#L41-L81)、[Real 配置 L143–145](Options/Multinex_LOL-v2-real.yaml#L143-L145) |

复现保留了发布代码的两处细节：式 (12)–(14) 在分母加 ε，代码用 `clamp_min` 设置分母下界；式 (16) 后文字说明投影不带偏置，实际投影使用 `bias=True`。[配置](Options/Multinex_LOL-v2-real.yaml#L53-L103)还会根据 45,000 参数预算缩小宽度。[加载器](enhance.py#L15-L31)直接读取权重中投影层的输出维度 39，跳过训练时的宽度搜索，以 `strict=True` 载入全部参数。

**本文新增方法的实现位置**

| 方法环节 | 源代码 |
|---|---|
| 加权正交化、构造常数项和两阶调色方向 | [tone.py L15–37](tone.py#L15-L37) |
| 统一限幅与值域保护、卷积场预测、亮度秩 | [tone.py L40–76](tone.py#L40-L76) |
| 读取低光输入和中心响应、整图验证 | [train_gpu.py L17–62](train_gpu.py#L17-L62) |
| 损失、参数更新与最优权重保存 | [train_gpu.py L109–138](train_gpu.py#L109-L138) |
| MSE 增益、调色半径、归一化敏感度 | [tone_eval.py L50–65](tone_eval.py#L50-L65) |
| 跨种子和场景汇总、置换对照 | [tone_summary.py](tone_summary.py) |
| 增益与梯度不变、八个极值角点、退化通道 | [test_tone.py](test_tone.py) |

## 附录 B　安装、数据和复现

### B.1　Conda 与 GPU

实测环境为 Windows 11、Conda 环境 `yolov11`、Python 3.9.21、PyTorch 2.6.0+cu126、NVIDIA GeForce RTX 3080（10 GB）。以下命令在 Anaconda PowerShell Prompt 中创建独立复现环境。已有对应环境可直接激活使用。GPU 训练使用 BF16，需支持该精度的 NVIDIA 显卡及兼容 CUDA 12.6 的驱动。

```powershell
git clone https://github.com/debug-zhuweijian/multinex.git
cd multinex
conda create -n multinex python=3.9 -y
conda activate multinex
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cu126
python -m pip install numpy==1.26.4 scipy==1.13.1 scikit-image==0.24.0 Pillow==11.1.0 einops==0.8.1 PyYAML==6.0.2 requests==2.32.3
python -c "import torch; print(torch.__version__, torch.cuda.get_device_name(0), torch.cuda.is_bf16_supported())"
```

网络架构由文件直接导入。作者的 [Real](pretrained_weights/Multinex_LOL-v2-real.pth) 与 [Synthetic](pretrained_weights/Multinex_LOL-v2-synthetic.pth) 权重随仓库提供。新增修正头从头训练，保存到各自的 `results/` 子目录。复算已发布结果不需要权重或图像：

```powershell
python tone_summary.py
python -m unittest test_tone -v
python agent/run.py --replay
```

### B.2　数据与文件结构

从[作者给出的 LOL-v2 链接](https://drive.google.com/file/d/1OMfP6Ks2QKJcru1wS2eP629PgvKqF2Tw/view?usp=sharing)或[本次使用的镜像](https://huggingface.co/datasets/CHXD-Liquidity/lol-v2/blob/main/LOL-v2.zip)下载 LOL-v2 [6]。从 [MILL 官方数据源](https://huggingface.co/datasets/davidserra9/MILL/tree/main)下载 `MILLs-DSLR.zip` 与 `MILLs-smartphone.zip`，只需解压其中的 test。MILL 的输入文件以场景和档位命名，同一场景按场景号匹配参考图。官方说明见 [MILL 数据仓库](https://github.com/CVC-Color/MILL)。

```text
data/
├── LOLv2/
│   ├── Real_captured/{Train,Test}/{Low,Normal}/
│   └── Synthetic/{Train,Test}/{Low,Normal}/
├── MILLs-DSLR/test/{input,gt}/
└── MILLs-smartphone/test/{input,gt}/
```

Real 的 `low00001.png` 对应 `normal00001.png`，测试编号 00690–00789；Synthetic 按同名 PNG 配对。Real 和两组 MILL 为 600×400，Synthetic 为 384×384。缓存沿用前期三档响应文件，两个数据集共约 8.0 GB。新头在加载时只取第 1–3 通道的低光图和第 7–9 通道的中心响应；缓存中另两档仅供复现 Flux。参考图单独存放。

### B.3　训练与测试

以下从仓库根目录执行。`exposures.py` 为训练图生成缓存；`transport` 训练历史通量对照，种子 2026 的完整评测会读取 `flux.pt`。每个种子独立初始化。默认种子的权重与训练记录在 `results/real/`、`results/synthetic/`，其余种子在各自 `seed2027/`、`seed2028/` 子目录。

```powershell
foreach ($d in 'real','synthetic') {
    python exposures.py --dataset $d
    python train_gpu.py transport --dataset $d
    foreach ($s in 2026,2027,2028) {
        python train_gpu.py tone --dataset $d --seed $s
    }
}
foreach ($d in 'real','synthetic','mill','phone') {
    foreach ($s in 2026,2027,2028) {
        python tone_eval.py --dataset $d --seed $s
    }
}
python tone_summary.py --audit
python tone_summary.py --local
```

`tone_eval.py` 生成 `results/<数据集>/tone_test_<种子>.csv`。D4 和 Flux 仅随种子 2026 的任务评测一次。`--audit` 从图像重算划分统计、训练输入秩表和评测输入均值，写到 `results/`。已发布分析使用 [course/tone](course/tone/) 的同名统计和 `<数据集>_<种子>.csv`。`--local` 改为读取新训练后的评分，仍采用相同数据版本与仓库中的亮度表。

### B.4　单图增强

训练种子 2026 的校正头后，执行以下命令，或将输入替换为自己的照片。该入口只读取一张低光图、模型权重和[训练输入亮度表](course/tone/calibration.csv)，不读取配对参考图。结果在 `results/` 下，后缀 `_frozen`、`_quadratic`、`_half`、`_rank` 分别表示原模型、完整校正、固定半步和亮度秩缩放。

```powershell
python enhance.py data/LOLv2/Real_captured/Test/Low/low00746.png --tone real --rank
```

## 附录 C　GPU 运行记录

下列截图取自 Conda 终端。训练截图中的 loss 是 Quad 的训练 MSE。评分截图列出种子 2026 的结果，表中 `align` 为归一化敏感度，`robust wins` 按原图张数计数。正文的学习方法则先按三个种子平均，MILL 再按场景等权统计。

**C.1　LOL-v2 Real 训练与测试。** [训练曲线数据](course/tone/train_real_2026.csv) · [逐图评分](course/tone/real_2026.csv)

![RTX 3080 实拍组训练 32 轮、四头独立更新](course/tone/tone_real.png)

![实拍组 100 对图的八种方法比较](course/tone/eval_real.png)

**C.2　LOL-v2 Synthetic。** [训练终端](course/tone/tone_synthetic.png) · [训练曲线数据](course/tone/train_synthetic_2026.csv) · [逐图评分](course/tone/synthetic_2026.csv)

![合成组 100 对图的八种方法比较](course/tone/eval_synthetic.png)

**C.3　MILL 跨相机测试。** [DSLR 终端](course/tone/eval_mill.png) · [DSLR 逐图评分](course/tone/mill_2026.csv) · [手机逐图评分](course/tone/phone_2026.csv)

![手机相机 80 幅图、8 个场景的外部测试](course/tone/eval_phone.png)
