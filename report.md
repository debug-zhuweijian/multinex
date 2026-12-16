# Multinex 低光图像增强：复现与局部高光保护

**人工智能开源软件开发与管理 · 课程报告**

[CVPR 2026 论文](https://openaccess.thecvf.com/content/CVPR2026/papers/Brateanu_Multinex_Lightweight_Low-light_Image_Enhancement_via_Multi-prior_Retinex_CVPR_2026_paper.pdf) · [作者仓库](https://github.com/albrateanu/multinex) · [Agent 相关进展综述](related_work.md) · [逐图结果](course/metrics.csv)

同一张照片里，杯碟右侧藏在阴影里，左侧的白瓷杯沿已经很亮。原始 Multinex-Nano 提亮了阴影，却把杯沿和部分木纹推到了白色上限。**本项目保留作者训练好的网络，在输出写入图像前，根据附近像素是否越界，决定每个像素保留多少修正量。**

![侧光场景四列依次为输入、原始 Nano、局部高光保护、参考原图，第二排放大了同一段杯沿](course/coffee.png)

图 1　由同一张照片模拟侧光。下排放大青框内的杯沿。图中 PSNR / SSIM 按整图计算：原始模型为 13.61 dB / 0.6859，加入保护后为 16.73 dB / 0.7649。杯沿的明暗过渡重新可见，背光一侧的杯柄仍比参考图暗。

## 1　论文总结

**论文**：Alexandru Brateanu, Tingting Mu, Codruta O. Ancuti, Cosmin Ancuti. *Multinex: Lightweight Low-light Image Enhancement via Multi-prior Retinex*. Proceedings of the IEEE/CVF Conference on Computer Vision and Pattern Recognition, 2026, pp. 29887–29896.

CVPR 属于[中国计算机学会人工智能 A 类会议](https://www.ccf.org.cn/Academic_Evaluation/AI/)。作者于 [2026-03-15 提交网络源码](https://github.com/albrateanu/multinex/commit/b906502cd0e8e7592bcb1f850d96a328faf96d4a)，在[项目主页](https://github.com/albrateanu/multinex#news)记录的公开发布日期是 **2026-04-14**。本实验以 [e15790a](https://github.com/albrateanu/multinex/tree/e15790a963935569fff1ba6a8b0d33a791765749) 为上游版本。

### 1.1　研究困难与解决方法

在 RGB 空间里，调亮像素往往也改变颜色。换用单一颜色空间，又容易遗漏其他空间里有用的亮度或色彩信息。若要求一个很小的网络同时估计光照、反射并重建整幅图片，有限的计算量还要花在恢复原图中本来就清晰的结构上。

Multinex 让输入图像经一条直连路径到达输出，网络专门学习需要增减的部分。下图的三个绿色标记对应论文的方法创新，底部是本项目增加的推理步骤。

![Multinex-Nano 的亮度、反射双分支和高光保护位置](course/flow.svg)

图 2　依据论文图 2、式 (1)–(18) 和 Nano 实现重绘。⊙ 表示逐元素相乘。两个分支的权重独立。

### 1.2　原文的四项贡献

1. **分离亮度和颜色线索。** 亮度栈使用加权亮度、通道最大值、明度和 RGB 范数。反射栈使用两个色差、两个归一化色度和饱和度。九张图都由输入直接计算。
2. **用 Retinex 结构描述增量。** 亮度分支预测一个通道的修正量，反射分支预测三个通道的修正量。两者相乘再加回输入，模型可以对不同像素做不同方向的修正。
3. **用轻量双分支融合先验。** 每个分支通过逐通道卷积提取局部特征，通过注意力选择先验，再结合全局通道信息。论文报告，其比较中的参数量和浮点运算量中位降幅分别为 92% 和 89%。
4. **检验增强效果和下游任务。** 作者在七个基准上用五项图像质量指标评价增强结果，另在 ExDark 上评估目标检测。论文表 1 的 Nano 在 LOL-v1 上为 19.42 dB / 0.742（PSNR / SSIM）。下文用本地照片单独测量混合照明下的表现。

## 2　论文公式与源码对照

下表沿用会议版公式编号。除注明的配置与损失外，文件均为 [basicsr/models/archs/MultinexNano_arch.py](basicsr/models/archs/MultinexNano_arch.py)。行号链接固定到本次加入注释的 [f4d0525](https://github.com/debug-zhuweijian/multinex/commit/f4d0525)，对应可直接加载的 Nano 权重。

| 公式 | 计算含义 | 源码位置 |
|---|---|---|
| (1)–(2) | $Z=I+\Delta_L\odot\Delta_R$。单通道亮度修正沿 RGB 广播 | [两个输出头与残差相加 L601–616](https://github.com/debug-zhuweijian/multinex/blob/f4d0525/basicsr/models/archs/MultinexNano_arch.py#L601-L616) |
| (3) | 两个分支分别以亮度栈和反射栈为输入，最后汇合 | [forward L569–616](https://github.com/debug-zhuweijian/multinex/blob/f4d0525/basicsr/models/archs/MultinexNano_arch.py#L569-L616) |
| (4)–(5) | 拼接亮度栈。第一项为 $0.2126R+0.7152G+0.0722B$ | [系数 L274](basicsr/models/archs/MultinexNano_arch.py#L274)、[计算及拼接 L289–304](basicsr/models/archs/MultinexNano_arch.py#L289-L304) |
| (6)–(8) | 最大值、最大与最小值的均值、$\sqrt{R^2+G^2+B^2+\varepsilon}$ | [IlluminationExtractor L293–302](basicsr/models/archs/MultinexNano_arch.py#L293-L302) |
| (9)–(11) | 反射栈的前两项为带符号的 Cb、Cr，用固定权重对 RGB 求和 | [系数 L330–331](basicsr/models/archs/MultinexNano_arch.py#L330-L331)、[计算 L361–364](basicsr/models/archs/MultinexNano_arch.py#L361-L364) |
| (12)–(14) | $r=R/(R+G+B)$、$g=G/(R+G+B)$ 和 $S=(\max-\min)/\max$ | [ChrominanceExtractor L371–384](basicsr/models/archs/MultinexNano_arch.py#L371-L384) |
| (15) | Nano 的融合块依次执行深度可分离卷积、归一化、ReLU 和后置 MSEF | [卷积 L131–139](basicsr/models/archs/MultinexNano_arch.py#L131-L139)、[SE 与 MSEF L152–182](basicsr/models/archs/MultinexNano_arch.py#L152-L182)、[组装 L488–495](basicsr/models/archs/MultinexNano_arch.py#L488-L495) |
| (16) | 分量注意力 CWA：7×7 逐通道卷积、1×1 投影、Sigmoid | [初始化 L461–473](basicsr/models/archs/MultinexNano_arch.py#L461-L473)、[应用 L587–599](basicsr/models/archs/MultinexNano_arch.py#L587-L599) |
| (17)–(18) | 将两个栈投影到三个特征通道，分别加权，经后置融合块和 1×1 输出头得到修正量 | [投影 L457–458](basicsr/models/archs/MultinexNano_arch.py#L457-L458)、[双分支 L583–607](basicsr/models/archs/MultinexNano_arch.py#L583-L607) |
| §3.4.1 训练损失 | 像素 MSE、感知损失及多尺度结构损失加权求和，权重依次为 1、0.01、0.2 | [losses.py L41–81](basicsr/models/losses/losses.py#L41-L81)、[Nano 配置 L144–148](Options/Multinex-Nano_LOL-v1.yaml#L144-L148) |

**沿着代码读论文时，有三处差别直接影响复现。** 第一，式 (12)–(14) 写作分母加 ε，源码用 `clamp_min` 设置分母下界。第二，式 (15)、(17)、(18) 描述完整网络，论文第 29892 页说明 Nano 只保留后置融合块和其中后一个 MSEF。第三，式 (16) 后的文字描述 1×1 投影不带偏置，而发布的 Nano 实现使用 `bias=True`。实验保留作者实现，并严格加载所有参数。

## 3　课程扩展：按局部越界程度调整增强步长

### 3.1　从亮部发白定位到输出边界

作者的[测试代码](Enhancement/test.py#L275-L281)会将网络输出限制在 [0,1]。如果红通道先到 1，绿、蓝通道继续增加，逐通道截断会改变网络给出的修正方向。将整个输出与输入各混合一半也能缓解过亮，却会同时削弱阴影区的增强。

本项目让三个通道共用一个步长。先在负值一端做下限处理，记输入为 $I$，未截断的网络输出为 $Z$，令 $D=\max(Z,0)-I$。这样某个原本为零的通道即使得到负修正，也不会阻止其他通道提亮。

### 3.2　求可行步长，再让邻域决定是否回缩

对每个像素 $p$，沿 $D$ 前进，通道 $c$ 到达上限 1 的距离为 $(1-I_c)/D_c$。只需考虑正增量。将最短距离封顶为 2，若没有正增量就取 2：

$$
t_p=\min\left(\{2\}\cup\left\{\frac{1-I_{pc}}{D_{pc}}:D_{pc}>0\right\}\right),\qquad h_p=\min(1,t_p).
$$

直接用 $h_p$ 会让越界像素恰好落在白端。为了保留过渡，考察一个均值为 1 的试探步长 $U\sim\mathcal U(0,2)$。把每次试探限制在可行范围内，取平均可得：

$$
s_p=\mathbb E[\min(U,t_p)]=\frac12\int_0^{t_p}u\,du+\frac12\int_{t_p}^2t_p\,du=t_p-\frac{t_p^2}{4}.
$$

实现直接代入闭式解。令 $G$ 表示标准差为 16 像素、采用反射边界的归一化高斯滤波。将附近像素必须放弃的步长 $1-h$ 累积为越界强度，再决定软回缩的权重：

$$
m=2\pi\sigma^2G(1-h),\qquad g=1-e^{-m},\qquad
\alpha=(1-g)h+g\,s\,G(s),\qquad I_{\rm out}=I+\alpha D .
$$

没有高光越界的邻域满足 $g=0$，此时沿用原步长。越界越集中，步长越接近 $sG(s)$。由于 $0\le sG(s)\le s\le h$，最终 $\alpha$ 也在 $[0,h]$ 内。因此，正方向不会超过白端，负方向不会越过已处理的黑端。整个过程只需一次网络前向计算，不增加训练参数。

实现见 [enhance.py 的步长计算](enhance.py#L34-L50)和[截断前的输出读取](enhance.py#L53-L60)。检索发现，保护高光和限制色域均已有研究。这里具体比较的是**用共同步长的缺口触发邻域保护**这一组合，详见[相关进展综述](related_work.md)。

## 4　安装、数据与运行

### 4.1 Conda 环境

在 Anaconda PowerShell Prompt 中执行。仓库已包含 [LOL-v1 权重](pretrained_weights/Multinex-Nano_LOL-v1.pth)及[模型配置](Options/Multinex-Nano_LOL-v1.yaml#L53-L106)。下列命令安装 CPU 版 PyTorch，运行增强和文献检索所需的依赖如下：

```powershell
git clone https://github.com/debug-zhuweijian/multinex.git
cd multinex
conda create -n multinex python=3.9 -y
conda activate multinex
python -m pip install torch==2.6.0 --index-url https://download.pytorch.org/whl/cpu
python -m pip install numpy==1.26.4 scipy==1.13.1 scikit-image==0.24.0 Pillow==11.1.0 einops==0.8.1 PyYAML==6.0.2 requests==2.32.3
```

本机实测使用 Windows 11、Conda 已有环境 `yolov11`、Python 3.9.21、PyTorch 2.6.0+cu126。模型和张量均在 CPU 上运行，使用 4 个计算线程。推理入口直接导入作者的网络文件，省去训练框架。配置中通道宽度下限已为 3，因此跳过训练用的宽度搜索，按严格模式载入权重，实际参数量为 **696**。

### 4.2 测试与单图处理

```powershell
python evaluate.py
python enhance.py results/side_coffee_input.png --out results/single
```

第一条命令使用 scikit-image 自带照片，输出 `results/metrics.csv` 和输入、原模型、改进后三组 PNG。第二条可将示例文件替换为自己的图片，输出 `_nano.png` 与 `_guard.png`。输入按 RGB 转为 [0,1]，原尺寸整图推理，关闭梯度和训练态。没有用参考图校正亮度，也没有做多次翻转集成。

**数据准备。** 取 `chelsea`（451×300）、`coffee`（600×400）与 `astronaut`（512×512）为参考图。对每张照片构造四种照明，得到 12 组配对图。横、纵坐标 $x,y$ 从左上角的 0 线性增至 1，每个 RGB 值乘下表系数后四舍五入至 8 位。另用一张未经合成处理的 `rocket` 暮色照片观察灯光与天空。

| 名称 | 照明系数 | 核查对象 |
|---|---|---|
| ramp | $0.08+0.85x$ | 从暗到亮的连续过渡 |
| spot | $0.10+0.90\exp(-((x-0.55)^2+(y-0.45)^2)/0.12)$ | 局部亮斑 |
| side | $0.12+0.76/(1+\exp(12(x+0.4y-0.6)))$ | 明暗分界穿过物体 |
| dark | 固定 0.14 | 整幅很暗时是否误伤阴影 |

原始照片来自 [scikit-image 示例图](https://scikit-image.org/docs/0.24.x/api/skimage.data.html)：Chelsea 由 Stefan van der Walt 提供，Coffee 由 Rachel Michetti 提供，均为 CC0；宇航员照片来自 NASA，暮色照片来自 SpaceX。本地实验是小样本推理对照，论文使用的完整 LOL 测试集与训练流程见[作者说明](README.md#2-prepare-dataset)。

## 5　运行结果与解释

### 5.1　非均匀照明下，亮部保护改善了九组配对结果

PSNR 和 SSIM 均按整张 8 位 RGB 图计算，越大越好。SSIM 按通道计算后取平均。“触顶像素”指至少一个通道达到 255 的像素，占比以该图全部像素为分母。各组先逐图打分，再做等权平均。

| 测试组 | 图对 | PSNR：原始 → 改进 (dB) | SSIM：原始 → 改进 | 触顶像素：原始 → 改进 |
|---|---:|---:|---:|---:|
| 非均匀光（ramp、spot、side） | 9 | 14.05 → **16.60** | 0.7465 → **0.7812** | 17.269% → **0.000%** |
| 均匀暗光（dark） | 3 | 19.44 → 19.44 | 0.7822 → 0.7822 | 0.000% → 0.000% |
| 全部 | 12 | 15.40 → **17.31** | 0.7554 → **0.7814** | 12.952% → **0.000%** |

![同一张猫的照片，模拟光照由左向右增强。比较眼睛、胡须和右侧背景](course/cat.png)

图 3　渐变照明下，左眼周围的毛发仍得到提亮，右侧背景保留了更多层次。三种非均匀照明下的九组图对都提高了 PSNR 和 SSIM。它们来自三幅原图，重复使用同一内容的目的是分离光照变化的影响。

### 5.2　消融实验：最强的高光抑制也会压暗阴影

| 处理方式 | 非均匀光 PSNR | 非均匀光 SSIM | 均匀暗光 PSNR | 均匀暗光 SSIM |
|---|---:|---:|---:|---:|
| 原始 Nano，逐通道截断 | 14.05 | 0.7465 | 19.44 | 0.7822 |
| 输入与截断结果各占一半 | 14.23 | 0.7555 | 13.10 | 0.6841 |
| 仅共同硬步长 $h$ | 14.43 | 0.7449 | 19.44 | 0.7822 |
| 仅软步长 $s$ | 15.59 | 0.7580 | 18.94 | 0.7474 |
| 全图始终使用 $sG(s)$ | **16.72** | 0.7785 | 18.59 | 0.7432 |
| 由越界触发的局部保护 | 16.60 | **0.7812** | **19.44** | **0.7822** |

全图始终回缩在非均匀光下多得到约 0.12 dB，却使均匀暗光的 PSNR 损失约 0.85 dB。加入越界触发后，三张均匀暗光图的 8 位输出与原始 Nano 逐像素一致。这个对照说明，判断何时回缩比单纯减小增益更重要。

### 5.3　真实暮色照片

![暮色场景中的天际线、塔架和地面灯光，左为输入，中为原模型，右为局部保护](course/dusk.png)

图 4　输入、原始 Nano 和局部保护的触顶像素占比分别为 **0.148%、2.240%、0.215%**。保护后灯光周边的亮斑缩小，塔架仍可见。这张照片没有匹配的正常曝光参考图，只报告触顶占比和可见变化。光源本身可能就很亮，因此不把触顶占比单独当作画质评分。

### 5.4　终端运行截图

![Conda 环境内实际执行 python -u evaluate.py 的完整输出，包括 12 组配对结果、真实暮色样例和退出码](course/terminal.png)

[完整逐图数据](course/metrics.csv)包含 12 组输入各 7 种处理的 84 行结果。可用 `python agent/search.py --assess course/metrics.csv` 重算[方案筛选表](related_work.md)。

## 6　结论

对于同一画面里同时存在暗部和高光的情况，单一增益难以兼顾两端。利用网络尚未截断的输出，可以判断哪些邻域确实需要减小修正量。本实验在三幅参考照片上验证了这一点。固定 16 像素的空间尺度仍会随图像分辨率改变实际覆盖范围，后续可用同一场景的多分辨率曝光对检验这一影响。
