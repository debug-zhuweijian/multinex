# Multinex 低光图像增强：从曝光响应到局部通量校正

**人工智能开源软件开发与管理 · 课程报告**

[会议论文](https://openaccess.thecvf.com/content/CVPR2026/papers/Brateanu_Multinex_Lightweight_Low-light_Image_Enhancement_via_Multi-prior_Retinex_CVPR_2026_paper.pdf) · [作者代码](https://github.com/albrateanu/multinex) · [文献 Agent 与相关进展](related_work.md) · [实拍结果](course/real_eval.csv) · [合成结果](course/syn_eval.csv)

同一个增强器给出的结果，有的已经够亮，有的还需要提亮。篮球场的地板已经接近正常曝光，再提亮会丢失层次；雕像的脸仍在阴影中，提亮反而有帮助。**学习一个能够随意加减亮度的修正量，可能在验证集得高分，却在另一批照片上系统性偏亮。**

![篮球场和雕像两张实拍照片，五列依次为低光输入、原始 Multinex、自由残差、局部通量、正常曝光参考](course/real_scene.png)

图 1　LOL-v2 Real。按自由残差相对原模型的 PSNR 增量排序，取第 50 张（00746，−5.15 dB）与改善最大的一张（00717，+9.79 dB）。局部通量保留了球场的整体曝光，也失去了大幅提亮雕像的机会。分数来自原分辨率整图。

本实验冻结完整版 Multinex 的 **44,620** 个参数，用同一张图的三档增益探测网络响应，再训练 **14,628** 个参数的卷积头，在相邻位置间转移 RGB 数值。两套 LOL-v2 共 **1,789 对图像**，其中 200 对为官方测试图。在 RTX 3080 上，局部通量相对全局去均值减少了区域色调漂移，但相对原模型的平均 PSNR 在实拍组下降 **0.162 dB**，在合成组提高 **0.091 dB**。对普通实拍照片，保留原版 Multinex 是当前更稳妥的选择。

## 1　论文总结

**论文**：Alexandru Brateanu, Tingting Mu, Codruta O. Ancuti, Cosmin Ancuti. *Multinex: Lightweight Low-light Image Enhancement via Multi-prior Retinex*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2026, pp. 29887–29896.

CVPR 属于[中国计算机学会人工智能 A 类会议](https://www.ccf.org.cn/Academic_Evaluation/AI/)。作者于 [2026-03-15 提交网络源码](https://github.com/albrateanu/multinex/commit/b906502cd0e8e7592bcb1f850d96a328faf96d4a)，在[项目主页](https://github.com/albrateanu/multinex#news)记录的公开发布日期是 **2026-04-14**。本实验以 [e15790a](https://github.com/albrateanu/multinex/tree/e15790a963935569fff1ba6a8b0d33a791765749) 为上游版本。

### 1.1　研究困难与解决方法

在 RGB 空间里，调亮像素往往也改变颜色。换用单一颜色空间，又容易遗漏其他空间里有用的亮度或色彩信息。若要求一个很小的网络同时估计光照、反射并重建整幅图片，有限的计算量还要花在恢复原图中本来就清晰的结构上。

Multinex 让输入图像经一条直连路径到达输出，网络专门学习需要增减的部分。流程图上半部标出三个方法创新，下半部是本项目新增的校正步骤。

![Multinex 的亮度与反射双分支、残差相加，以及三档响应驱动的局部通量校正](course/flow.svg)

图 2　依据论文图 2、式 (1)–(18) 和完整版实现重绘。⊙ 表示逐元素相乘。两个分支结构相似、权重独立；三档输入共用同一个增强器。

### 1.2　原文的四项贡献

1. **分离亮度和颜色线索。** 亮度栈使用加权亮度、通道最大值、明度和 RGB 范数。反射栈使用两个色差、两个归一化色度和饱和度。九张图都由输入直接计算。
2. **用 Retinex 结构描述增量。** 亮度分支预测一个通道的修正量，反射分支预测三个通道的修正量。两者相乘再加回输入，模型可以对不同像素做不同方向的修正。
3. **用轻量双分支融合先验。** 每个分支通过逐通道卷积提取局部特征，通过注意力选择先验，再结合全局通道信息。论文报告，其比较中的参数量和浮点运算量中位降幅分别为 92% 和 89%。
4. **检验增强效果和下游任务。** 作者在七个基准上用五项图像质量指标评价增强结果，另在 ExDark 上评估目标检测。本实验复现其中的 LOL-v2 Real 和 Synthetic 两项配对图像增强任务。

## 2　论文公式与源码对照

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

## 3　课程扩展：让像素间的修正相互抵消

### 3.1　用三档输入测量增强器对增益的响应

固定增强器 $F$，对同一张低光输入 $I$ 分别乘 0.5、1、2，超过 1 的输入截为 1。三个增益在以 2 为底的对数坐标上相隔一步。令 $Y_-$、$Y_0$、$Y_+$ 为三个**未截断的网络输出**。它们是数字探针，未引入新拍摄的信息。

```math
J=\frac{Y_+-Y_-}{2},\qquad
K=\frac{Y_++Y_-}{2}-Y_0,\qquad
Q(u)=Y_0+uJ+u^2K .
```

$Q$ 在 −1、0、1 三处分别返回对应响应。$J$ 描述一阶变化，$K$ 是二阶中心差分的一半。用 5×5 均值滤波拆出低频与高频后，第一轮尝试让两个频带分别选择 $u$。其中 `split` 还允许低频基底作有界的对数几率偏移，并另加颜色残差。实拍验证集的平均 PSNR 从 19.496 升到 21.852 dB，测试集却从 22.957 降到 19.282 dB。

对保存的 8 位图，逐图逐通道令 $e$ 为预测减参考，$\bar e$ 为空间均值。按 $\mathrm{MSE}=\bar e^2+\mathrm{mean}((e-\bar e)^2)$ 拆分，再对图像和通道取平均：

| 实拍测试组 | 通道均值误差平方 | 去均值后误差 | 总 MSE |
|---|---:|---:|---:|
| 原始 Multinex | 0.006235 | 0.001910 | 0.008145 |
| 分频响应 `split` | 0.016475 | 0.002806 | 0.019281 |
| 局部通量 `flux` | 0.006235 | 0.002064 | 0.008299 |

`split` 相对原模型新增 MSE 中，**91.95% 来自通道均值误差平方的增加**。平均有符号误差也由 +0.00870 增至 +0.09847。这个结果使后续实验转向限制大面积偏移，而不再让修正头自由选择全图曝光。[逐图误差分解](course/diagnostics.csv)使用归一化到 [0,1] 的 PNG，主测试指标则在保存前用浮点图像计算。

### 3.2　解析对照：求可行步长，再让邻域决定是否回缩

作者的[测试入口](Enhancement/test.py#L277-L281)将网络输出 $Z$ 逐通道截断到 [0,1]。为考察亮部发白的影响，令 $D=\max(Z,0)-I$，使三个颜色通道共用一个步长。对像素 $p$ 的每个通道 $c$，若修正量为正，就计算沿修正方向走到白端所需的步长。其余通道不限制提亮，按试探步长的上限 2 处理：

```math
r_{pc}=\begin{cases}
\dfrac{1-I_{pc}}{D_{pc}}, & D_{pc}>0,\\[4pt]
2, & D_{pc}\le 0.
\end{cases}
```

三个通道共用最短的可行步长，将其上限设为 2。若三个通道都无需提亮，则 $t_p=2$。原模型请求的步长为 1，对应的硬截断步长为 $h_p$：

```math
t_p=\min(2,r_{pR},r_{pG},r_{pB}),\qquad h_p=\min(1,t_p).
```

直接用 $h_p$ 会让越界像素恰好落在白端。为了保留过渡，考察一个均值为 1 的试探步长 $U\sim\mathcal U(0,2)$。把每次试探限制在可行范围内，取平均可得：

```math
s_p=\mathbb{E}[\min(U,t_p)]
=\frac{1}{2}\int_0^{t_p} u\,\mathrm{d}u
+\frac{1}{2}\int_{t_p}^2 t_p\,\mathrm{d}u
=t_p-\frac{t_p^2}{4}.
```

实现直接代入闭式解。令 $G$ 表示标准差为 16 像素、采用反射边界的归一化高斯滤波。将附近像素必须放弃的步长 $1-h$ 累积为越界强度，再决定软回缩的权重：

```math
\begin{aligned}
m &= 2\pi\sigma^2 G(1-h), & g &= 1-e^{-m},\\
\alpha &= (1-g)h+g\cdot s\cdot G(s), & I_{\mathrm{out}} &= I+\alpha D.
\end{aligned}
```

没有高光越界的邻域满足 $g=0$，此时沿用原步长。越界越集中，步长越接近 $sG(s)$。由于 $0\le sG(s)\le s\le h$，最终 $\alpha$ 也在 $[0,h]$ 内。因此，正方向不会超过白端，负方向不会越过已处理的黑端。整个过程只需一次网络前向计算，不增加训练参数。

[共同步长的实现](enhance.py#L38-L53)记为 `guard`，作为免训练对照。它在早期的[侧光咖啡杯](course/coffee.png)、[渐变照明](course/cat.png)和[暮色照片](course/dusk.png)上能减少亮部发白。完整测试显示，抑制触顶也会压暗应当明亮的区域。

### 3.3　从逐像素相加改为边上的转移

记 $\mathcal H$ 为输入减去 5×5 邻域均值。将中心响应、两项差分和对应的高频分量拼为 18 个通道。卷积头用三层 3×3 卷积和 SiLU 提取特征，隐藏宽度 24，第三层膨胀率为 2，最后经 1×1 卷积输出 12 张图。每个位置各自预测向右、向下距离 1 和 4 的四条边，每条边包含 RGB 三个有符号的数值。

```math
X=[Y_0,J,K,4\mathcal H(Y_0),4\mathcal H(J),4\mathcal H(K)],
\qquad T=0.1\tanh f_\theta(X).
```

令 $B=\mathrm{clip}(Y_0,0,1)$。只保留两端都在图内的边。边 $p\to q$ 的转移量从 $p$ 减掉，再加到 $q$；负值对应反向转移。图像边界不做循环连接。

```math
\delta_p=\sum_{q\to p}T_{qp}-\sum_{p\to q}T_{pq},
\qquad Z'_p=B_p+\delta_p,\qquad
\hat I_p=\mathrm{clip}(Z'_p,0,1).
```

![一条边两端的更新互相抵消，窗口中只剩跨界通量](course/edges.svg)

图 3　单通道示意。左图的两个数值相加保持 0.80。右图中，窗口内的 a 和 b 各出现一正一负，只有穿过虚线的 c 改变了窗口内的总量。

对全图求和，每条边的两个端点抵消，**最终截断前各 RGB 通道和保持不变**。对边长 $s\ge4$ 的方形窗口，横向距离 1 和 4 的跨界边至多有 $2s(1+4)$ 条，纵向同样。因此每个通道的均值改变量满足：

```math
\left|\frac{1}{s^2}\sum_{p\in\Omega}\delta_{pc}\right|
\le \frac{0.1\cdot 4s(1+4)}{s^2}=\frac{2}{s}.
```

这是由边长与通量上限给出的最坏情况界。仅减去全图均值不提供这种与边界长度成比例的约束。最后把越界值截回 [0,1] 会破坏严格零和，故测试分别记录截断前、后的偏移。这里守恒的是 RGB 数值和。

| 扩展环节 | 对应代码 |
|---|---|
| 三档探测与响应差分 | [exposures.py L65–69](exposures.py#L65-L69)、[response.py L23–37](response.py#L23-L37) |
| 分频插值与低频增益 | [response.py L87–111](response.py#L87-L111) |
| 边值预测、端点加减及各对照 | [flux.py L24–51](flux.py#L24-L51)、[flux.py L9–18](flux.py#L9-L18) |
| 训练目标及验证集选模 | [train_gpu.py L38–55](train_gpu.py#L38-L55)、[L94–119](train_gpu.py#L94-L119) |
| 浮点评分、配对区间、窗口漂移 | [benchmark_gpu.py L17–31](benchmark_gpu.py#L17-L31)、[L53–57](benchmark_gpu.py#L53-L57)、[locality.py L14–19](locality.py#L14-L19) |

## 4　安装、数据与运行

### 4.1　Conda 与 GPU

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

网络架构由文件直接导入。作者的 [Real](pretrained_weights/Multinex_LOL-v2-real.pth) 与 [Synthetic](pretrained_weights/Multinex_LOL-v2-synthetic.pth) 权重随仓库提供。新增修正头从头训练，保存到各自的 `results/` 子目录。仅查看已发布的比较与综述初稿时，可跳过数据准备和训练，直接运行：

```powershell
python diagnose.py --published
python agent/run.py --replay
```

### 4.2　LOL-v2 配对数据

使用 Yang 等提出的 LOL-v2（[论文](https://doi.org/10.1109/TIP.2021.3050850)）。从[作者仓库提供的下载链接](https://drive.google.com/file/d/1OMfP6Ks2QKJcru1wS2eP629PgvKqF2Tw/view?usp=sharing)或[本次使用的公开压缩包](https://huggingface.co/datasets/CHXD-Liquidity/lol-v2/blob/main/LOL-v2.zip)获取。将包含 `Real_captured` 和 `Synthetic` 的解压目录命名为 `LOLv2`，移入 `data/`，避免多嵌套一层 `LOL-v2`。目标目录如下：

```text
data/LOLv2/
├── Real_captured/
│   ├── Train/   Low/ 和 Normal/ 各 689 张
│   └── Test/    Low/ 和 Normal/ 各 100 张
└── Synthetic/
    ├── Train/   Low/ 和 Normal/ 各 900 张
    └── Test/    Low/ 和 Normal/ 各 100 张
```

| 数据 | 原分辨率（宽×高） | 训练 | 验证 | 测试 | 配对规则 |
|---|---:|---:|---:|---:|---|
| Real | 600×400 | 625 | 64 | 100 | `low00001.png` 对 `normal00001.png`，测试编号 00690–00789 |
| Synthetic | 384×384 | 800 | 100 | 100 | Low 与 Normal 文件同名 |

[配对与划分](exposures.py#L26-L45)先按编号或文件名排序，对各自的 Train 用 NumPy 随机种子 2026 置换，取前 64 或 100 项验证，余下训练。划分只针对新增修正头；作者预训练的主干可能见过这些验证图。实拍第一轮测试暴露了偏亮问题，因而实拍第二轮属于探索性分析。随后在 Synthetic 上固定结构和训练配置，使用对应主干和本组训练图重新训练，独立检查结果是否重现。

### 4.3　训练与整组测试

在仓库根目录依次执行。先缓存训练集三档响应和输入，FP16 特征与 8 位参考图分文件保存，两组缓存约 8.0 GB（十进制）。测试集从原图重新计算。`setup` 检测不到 CUDA 时直接报错。

```powershell
python exposures.py --dataset real
python train_gpu.py transport --dataset real
python benchmark_gpu.py --dataset real

python exposures.py --dataset synthetic
python train_gpu.py transport --dataset synthetic
python benchmark_gpu.py --dataset synthetic

python locality.py
```

每个 `transport` 组同时训练四个参数独立的头，初始化一致、读取相同裁块。各头每轮看遍训练图，每图随机裁取一个 160×160 区域并随机水平翻转。批量 16，保留尾批，训练 32 轮；实拍每头更新 1,280 次，合成每头更新 1,600 次。AdamW 初始学习率 0.0006、余弦退火目标 0.00002、权重衰减 0.0001，每头梯度范数裁至 1。主干固定，不反向更新。

新增头用未作最后截断的预测与参考图之差 $e$ 训练。损失为像素 Charbonnier 项与相邻差分误差的加权和，差分分别沿水平、垂直方向求平均：

```math
\mathcal L=\mathrm{mean}\sqrt{e^2+10^{-6}}
+0.075\left(\mathrm{mean}|\nabla_xe|+\mathrm{mean}|\nabla_ye|\right).
```

每轮按验证集整图平均 PSNR 保存各头的最优 `.pt`。`benchmark_gpu.py` 读回这些权重，写出 `results/real/transport_test.csv` 与 `results/synthetic/transport_test.csv`，示例图保存在各自的 `images/` 下。`locality.py` 只读取低光图和已训练权重。

<details>
<summary>复现第一轮九种响应头、误差分解和 Nano 预实验</summary>

在上述两组测试后执行。第一轮的两组头只在 Real 上训练。运行 `diagnose.py` 前要同时具备第一轮的 `split` 图与第二轮两组图像。

```powershell
python train_gpu.py initial --dataset real
python train_gpu.py refined --dataset real
python benchmark_gpu.py --probe-study --dataset real
python diagnose.py
python evaluate.py
python enhance.py results/side_coffee_input.png --out results/single
```

`initial` 比较直接残差、三图加权、共用频带位置和独立频带位置；`refined` 比较单探针、场景描述、去场景描述、共用与独立频带位置。两组每头分别为 61,766 和 65,446 个参数。两组均为 32 轮，训练数据及优化设置与实拍主实验一致。

`evaluate.py` 用 scikit-image 自带的 Chelsea、Coffee、Astronaut 各生成四种照明，再用 Rocket 观察真实暮色。它只用于 CPU 上的 Nano 预实验。[生成方式](evaluate.py) · [逐图记录](course/metrics.csv) · [原始终端](course/terminal.png)。示例图片来自 [scikit-image](https://scikit-image.org/docs/0.24.x/api/skimage.data.html)，分别由 Stefan van der Walt、Rachel Michetti、NASA 和 SpaceX 提供。

</details>

## 5　实验结果与解释

### 5.1　同一个评测程序下的六种方法

对每张原分辨率图像，将输出截断至 [0,1] 后计算浮点 RGB PSNR 和 SSIM，再做逐图等权平均。PSNR 用三通道全部像素的均方误差，峰值取 1。SSIM 用 11×11 高斯窗、标准差 1.5，仅计完整窗口，最后对通道取平均。所有方法都关闭翻转集成，不用参考图的平均亮度校正输出。

| 方法 | 控制变量 | Real PSNR (dB) | Real SSIM | Synthetic PSNR (dB) | Synthetic SSIM |
|---|---|---:|---:|---:|---:|
| `frozen` | 作者原始权重，直接截断 | **22.957** | **0.8503** | 25.041 | 0.9297 |
| `guard` | 共同步长保护亮部，免训练 | 22.727 | 0.8492 | 24.677 | 0.9283 |
| `free` | 四组 RGB 向量取均值，直接相加 | 19.423 | 0.8226 | **25.251** | 0.9288 |
| `demean` | 对直接修正逐通道减去空间均值 | 22.487 | 0.8449 | 25.175 | 0.9309 |
| `mono` | 边通量，移除响应差分及其高频分量 | 22.873 | 0.8480 | 25.113 | 0.9306 |
| `flux` | 边通量，使用全部探针信息 | 22.794 | 0.8458 | 25.132 | **0.9310** |

论文表 1 的完整版在 Real 为 23.04 / 0.860，Synthetic 为 25.04 / 0.930。本机合成组按原文精度取整后一致；实拍组比原文低约 0.083 dB 和 0.0097 SSIM。以下差值全部相对本机同一程序的结果计算。

末四行使用相同的卷积架构和参数量。`demean` 在训练时对裁块去均值，测试时对整图去均值。`mono` 把差分通道置零，评测程序仍共享同一批三档主干响应。因此它隔离了额外输入的信息价值，运行时间不能用来估计独立的单次推理速度。

![按单图 PSNR 差从小到大排序，实拍 8 张提高，合成 68 张提高](course/rank.png)

图 4　局部通量相对原始 Multinex 的逐图变化。两组分别排序，左右同一横坐标不对应同一个场景。

### 5.2　哪一种约束起了作用

以同一张图的两种结果配对，计算 **`flux` 减去对照**的平均 PSNR 差。在每组内对 100 个图像索引有放回抽样 10,000 次，种子 2026，取均值分布的 2.5% 和 97.5% 分位数。区间反映固定权重下的图像抽样波动；相近场景可能重复出现，且训练只用了一个随机种子。

| 对照 | 实拍差值与 95% 区间（dB） | 合成差值与 95% 区间（dB） |
|---|---:|---:|
| 原始 Multinex | −0.162 [−0.192, −0.134] | +0.091 [+0.050, +0.137] |
| 自由残差 | +3.371 [+2.394, +4.270] | −0.119 [−0.363, +0.119] |
| 全局去均值 | +0.308 [+0.245, +0.371] | −0.043 [−0.106, +0.014] |
| 单探针通量 | −0.079 [−0.094, −0.064] | +0.019 [+0.011, +0.029] |

**实拍组的主要收益来自限制修正幅度和位置。** 相对自由残差，局部通量追回 3.371 dB；相对原模型仍低 0.162 dB。看第 3.1 节的误差分解，均值误差已接近原模型，剩下的损失主要是空间变化与参考图不匹配。三档输入在实拍组还不如只保留中心响应。

**合成组的提升小而集中。** 68 张图的 PSNR 提高，66 张图的 SSIM 提高。采用三档输入比单探针多得 0.019 dB。自由残差的平均 PSNR 最高，但它相对原模型的配对区间跨过 0；局部通量相对全局去均值的区间也跨过 0。不能凭最高 SSIM 的末位差异给两种约束排序。

![合成测试中局部通量比原模型改善最多与下降最多的两个场景](course/syn_scene.png)

图 5　按 `flux` 与 `frozen` 的逐图差选取合成组的两个极端。教堂立面提高 1.234 dB，雕像与天空下降 0.366 dB。完整分布见图 4，不用个例替代均值。

### 5.3　全图零和为何仍有区别

在最终截断前，对修正量 $\delta$ 按 32×32 窗口、步长 8 求每通道均值，再计算所有窗口和通道的均方根（窗口 RMS）。用它除以同图逐像素修正 RMS，检查较小的窗口漂移是否只是因为修正头的输出幅度很小。先逐图求比值再平均，数值越小，表示同等尺度的修正中，大范围同向变化越少。

| 方法 | 实拍窗口 RMS | 实拍平均比值 | 合成窗口 RMS | 合成平均比值 |
|---|---:|---:|---:|---:|
| 自由残差 | 0.086191 | 0.988 | 0.013875 | 0.885 |
| 全局去均值 | 0.008674 | 0.820 | 0.005219 | 0.674 |
| 单探针通量 | 0.000431 | 0.112 | 0.000500 | 0.084 |
| 三探针通量 | 0.000829 | 0.123 | 0.000557 | 0.083 |

从全局去均值改为三探针通量，实拍窗口 RMS 减少约 **90.4%**，合成减少约 **89.3%**。单探针也有相似变化，说明限制漂移的关键是边上的加减结构。对 200 张测试图，`flux` 相对中心图的全图通道均值绝对偏移最大值，截断前低于 $1.4\times10^{-10}$，截断后约为 0.000904。[逐窗口统计汇总](course/locality.csv) · [计算程序](locality.py)

### 5.4　GPU 实际运行截图

实拍和合成各训练 32 轮。终端显示 GPU 型号、PyTorch 与 CUDA 版本、分组、更新次数、验证得分和最优轮次。训练截图中的 `loss` 是该组最后一个头的损失。

**实拍训练。** `flux` 在第 18 轮达到自身最高验证 PSNR，训练结束后载入该轮权重。[32 轮训练数据](course/transport.csv) · [689 对训练图的响应提取](course/exposures.png)

![实拍训练终端：四个独立头，32 轮，1280 次更新](course/transport.png)

**实拍测试。** 100 张原尺寸图像，六种方法共 600 行。[逐图结果](course/real_eval.csv)

![实拍测试终端：100 对，600 条评分，含置信区间与显存](course/real_eval.png)

**合成训练。** `flux` 在第 25 轮达到自身最高验证 PSNR。[32 轮训练数据](course/confirm.csv) · [900 对训练图的响应提取](course/synthetic.png)

![合成训练终端：四个独立头，32 轮，1600 次更新](course/confirm.png)

**合成测试。** 100 张原尺寸图像，六种方法共 600 行。[逐图结果](course/syn_eval.csv) · [两组窗口漂移实测终端](course/locality.png)

![合成测试终端：100 对，600 条评分，含置信区间与显存](course/syn_eval.png)

<details>
<summary>第一轮实拍响应实验：九种头的验证与测试结果</summary>

| 方法 | 最佳验证 PSNR | 测试 PSNR | 测试 SSIM |
|---|---:|---:|---:|
| direct | 21.708 | 19.633 | 0.8289 |
| blend | 21.269 | 19.275 | 0.8272 |
| tied | 21.284 | 19.160 | 0.8265 |
| dual | 21.315 | 19.090 | 0.8245 |
| single | 21.673 | 19.642 | 0.8280 |
| scene | 21.783 | 19.489 | 0.8282 |
| local | 21.815 | 19.754 | 0.8269 |
| shared | 21.826 | 19.226 | 0.8233 |
| split | 21.852 | 19.282 | 0.8235 |

[四头训练](course/initial.png) · [对应 CSV](course/initial.csv) · [五头训练](course/refined.png) · [对应 CSV](course/refined.csv) · [十一种方法的测试终端](course/benchmark.png) · [逐图结果](course/test.csv)

截图保留当时执行的命令。合并两轮代码后，第一轮的入口分别显式指定 `initial`、`refined` 和 `--probe-study`，见第 4.3 节。

</details>

## 6　Agent 辅助检索与结论

[文献 Agent](agent/run.py)接收的候选方案包含“响应差分、边转移、截断前零和”三个可比较的环节。DeepSeek Flash 阅读 OpenAlex 返回的摘要，先后补查离散通量与差分探针、冻结网络上的局部修正，最后生成[综述初稿](agent/response.json)。[检索轨迹](agent/trace.json)保留了六个追加查询、证据来源与三次模型调用的用量。运行 `python agent/run.py` 可以使用自己的 API 额度重新检索；[操作说明](agent/SKILL.md)列出输出位置。

[复核后的相关进展综述](related_work.md)补充了 Consensus 检索、反应扩散原文、守恒型图网络与公开专利对照。单图多曝光、亮度保持和通量守恒都有先例；本项目研究的是**冻结网络的增益响应，能否引导有限距离的 RGB 转移，在原有曝光下改善细节**。

结论分两层。限制转移距离确实压低了窗口漂移；这项性质在实拍与合成中都出现。重建质量则取决于原图还需不需要大范围调光。图 1 的雕像正是反例：一个只允许在附近重新分配亮度的模块，很难纠正整片阴影。对于要求轻量化的实拍应用，三档主干计算的代价也没有换来画质增益。
