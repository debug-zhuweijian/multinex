# 低光图像增强中的高光保护：从亮度控制到残差步长

**检索日期：2026 年 12 月 16 日**　·　[论文与实验报告](report.md)　·　[Agent 任务定义](agent/SKILL.md)　·　[检索与评价工具](agent/search.py)

在侧光咖啡杯图上，原始 Multinex-Nano 把 28.94% 的像素推到了至少一个颜色通道为 255 的位置。直接将整张图的增强幅度减半，可以消除该图的触顶像素，却把三张均匀暗光样例的平均 PSNR 从 19.44 dB 降到了 13.10 dB。检索因此围绕两个问题展开：现有方法**用什么信息判断过曝**，以及**如何只减少有风险的修正量**。

## 1　相关工作与最接近的技术路线

### 1.1　从重建图像到预测修正量

[Retinexformer（ICCV 2023）](https://doi.org/10.1109/iccv51070.2023.01149)估计照明信息并借助照明引导的 Transformer 恢复受损内容。[LYT-Net（2025）](https://doi.org/10.1109/lsp.2025.3563125)在 YUV 空间分开处理亮度和色度，以较少参数完成增强。两项工作表明，分开处理亮度与颜色已有充分先例。

[Multinex（CVPR 2026）](https://openaccess.thecvf.com/content/CVPR2026/papers/Brateanu_Multinex_Lightweight_Low-light_Image_Enhancement_via_Multi-prior_Retinex_CVPR_2026_paper.pdf)用四张亮度图和五张颜色图引导两个分支。它只预测应加回输入的修正量。这个结构给推理阶段留下了一个可控变量：**从输入像素沿着模型给出的修正方向前进多远**。最接近的实现位置是两个输出头相乘、加回输入之后，逐通道截断之前。

### 1.2　过曝抑制已经有直接先例

[MLLEN-IC](https://doi.org/10.1109/tcsvt.2022.3186880)从低光输入构造光照约束，针对局部过曝、颜色不饱和与曝光不均。[Auto-Knee（2024）](https://doi.org/10.1145/3664653)利用光照感知网络和带全局参数预测的三次曲线压缩高光，并加入白平衡校正。因而，“用曲线压缩高光”本身不适合作为新增贡献。更有区分度的比较在于，压缩曲线的自变量究竟是亮度，还是模型的修正量相对于可用色域的大小。

### 1.3　色域边界与邻域映射也已有方法

| 既有方法 | 已经覆盖的做法 | 本项目据此增加的对照 |
|---|---|---|
| [Naik 与 Murthy，2003](https://doi.org/10.1109/tip.2003.819231) | 在颜色增强中约束色域，并研究色调保持 | 共同硬步长 `hard`，检验单独限制范围是否足够 |
| [Adding Local Contrast to Global Gamut Mapping Algorithms，2006](https://doi.org/10.2352/cgiv.2006.3.1.art00051) | 使用原图和映射结果的差异，结合保边平滑恢复局部对比 | 分开评价局部保护与无条件全图回缩 |
| [Iterative Ratios Diffusion，2017](https://doi.org/10.2352/issn.2470-1173.2017.18.color-028) | 在 RGB 中利用空间邻域关系进行色域映射，注意光晕和空间比值 | 检查亮暗交界处，保留同位置放大图 |
| [CAGE，2026](https://doi.org/10.1145/3767308.3835237) | 在自适应颜色空间中校正色偏和饱和度，并补偿越界亮度 | 检查能否只读取冻结网络的输入和原始输出完成控制 |

对上述论文的比较以检索摘要为主，Multinex 另核对了会议正文、参数配置和网络源码。**沿模型修正方向缩放**与**保持输入色调不变**是两个不同目标：若网络本身改变了色调，缩短这个向量仍可能改变输入色调。

### 1.4　对照公开专利

以“低照度 图像增强 过曝 掩膜”“亮度增益 自适应 调控”“RGB 色域映射 高光压缩”为检索词，比对以下两份公开文本：

- [CN122334409A：低照度图像增强的联合训练方法及系统](https://patents.google.com/patent/CN122334409A/zh)通过分解、训练和自适应过曝掩膜处理亮区。它与本项目都区分亮区和暗区，但本项目依据的是增强向量超出颜色边界的程度。
- [CN121582126A：一种低照度下亮度增益自适应调控的图像增强方法](https://patents.google.com/patent/CN121582126A/zh)依据光照分量与全局统计量进行亮度偏离分析，再实施差别化调节。这里改为比较每个通道的剩余空间与网络请求的正向增量，局部汇聚发生在步长缺口上。

## 2　筛选出的技术方案

把输入记为 $I$，网络尚未截断的输出记为 $Z$。先将 $Z$ 的负值置零，再减去 $I$ 得到 $D$。三个通道沿相同的 $D$ 方向缩放，以最先触到上界的通道决定共同可行步长。方法分三步：

1. **测量模型的请求量。** 只在 $D_c>0$ 时计算 $(1-I_c)/D_c$。同样亮的像素，如果网络请求的增量不同，得到的保护程度也不同。
2. **保留白端过渡。** 将最短距离限制在 2 以内，记为 $t$。不直接把像素推到边界，而用 $s=t-t^2/4$ 作为试探步长截断后的期望。
3. **用真实越界触发回缩。** 以 $1-\min(1,t)$ 表示原始一步中必须放弃的比例。对这个比例作高斯邻域累积，以饱和函数调节硬步长和软步长之间的权重。没有越界的邻域保持原输出。

在本次查阅的材料中，最接近的先例分别覆盖了曲线压缩、色域约束和局部对比控制。尚未见到**对冻结的加性增强网络，利用三通道最短可行步长的局部缺口，门控截断步长期望**这一完整组合。判断范围限于下述检索结果和两份专利文本。若其他工作在不同颜色坐标下实现了等价映射，就应进一步缩小创新主张。

## 3　Agent 用反例筛选分支

参考[李宏毅机器学习 2026 春 HW2，第 28–31 页](https://speech.ee.ntu.edu.tw/~hylee/ml/ml2026-course-data/hw2.pdf)的候选生成、执行、反馈与改进过程，把研究任务改为文献检索和方案对照。语言模型负责读图、拆分主张、选择追问与撰写综述；Python 工具负责调用 OpenAlex、保存观察结果、核对 DOI 和按配对数据筛选分支。

**首次方案。** `half` 将输入与原始输出混合；`hard` 只把越界修正拉回边界。前者削弱暗区，后者仍使像素集中在边界。

**修订方案。** `soft` 引入期望步长，`always` 加入邻域回缩。两者都能改善非均匀照明，但在均匀暗光中也会减弱提亮。因此，`guard` 只在附近实际发生上界越界时启动软回缩。

评价工具以原始 Nano 为基线。先淘汰任一均匀暗光图 SSIM 下降的分支，再要求非均匀光下平均 PSNR、SSIM 同时提高；保留分支按 PSNR 增益排序。该规则用于比较这些开发样例，不将其当作独立测试集上的泛化估计。

| 分支 | 非均匀光 ΔPSNR (dB) | 非均匀光 ΔSSIM | 均匀暗光最差 ΔSSIM | 判断 |
|---|---:|---:|---:|---|
| half | +0.175 | +0.0090 | -0.1450 | 暗光回退 |
| hard | +0.378 | -0.0016 | +0.0000 | 两项未同时提高 |
| soft | +1.534 | +0.0115 | -0.0372 | 暗光回退 |
| always | +2.666 | +0.0320 | -0.0437 | 暗光回退 |
| guard | +2.548 | +0.0347 | +0.0000 | 保留 |

按非均匀光平均 PSNR 增益排序，优先检查 **guard**。

`always` 在非均匀光上的平均 PSNR 增益高于 `guard`，但在均匀暗光中最差一张图的 SSIM 下降了 0.0437。选择 `guard` 的依据是两类光照之间的取舍，详见[逐图数据](course/metrics.csv)与[终端输出](course/terminal.png)。

## 4　检索记录与复跑

2026-12-16，OpenAlex 共执行 12 个检索词、17 次请求。题名匹配缺少可读摘要时改用全文检索。每次最多取 6 条，共返回 49 条，按 DOI 或 OpenAlex ID 去重后为 **48 条**，其中 **42 条有摘要**。这些是候选记录，包含显示设备和视频压缩等相邻领域结果。另用 Consensus 交叉检索 Multinex、Retinexformer、LYT-Net、Auto-Knee 和 CAGE。

| 阶段 | 观察结果与后续动作 |
|---|---|
| 从论文出发 | 检索 Multinex、Retinexformer、low light image enhancement overexposure、gamut image enhancement。过曝题名检索为空，扩大到默认搜索后取得光照约束论文。 |
| 摘要触发 | 检出 overexposure、saturation、illumination 等线索，分别补查 auto-knee curve、saturation rectification low light、lightweight YUV low light。 |
| 相邻领域反查 | 以残差压缩、RGB 裁剪及高光抑制检索，发现 2017 年已有利用空间比值的 RGB 色域映射。再向前追查局部对比与全局色域映射的结合。 |

在仓库根目录使用[报告中的 Conda 环境](report.md)运行。第一条重新检索，随后两条追加追问。检索排序会随数据库更新；`--check` 逐个比对综述中的 DOI 链接和本次检索实际返回的记录。

```powershell
python agent/search.py
python agent/search.py "residual gamut compression highlight enhancement" "RGB gamut mapping clipping" "low light enhancement highlight suppression"
python agent/search.py "image enhancement retaining local contrast gamut mapping" "iterative ratios diffusion"
python agent/search.py --check related_work.md
python agent/search.py --assess course/metrics.csv
```

在支持本地工具的语言模型中读取 [agent/SKILL.md](agent/SKILL.md)，给出新的候选改动即可按相同流程追查。检索脚本把标题、摘要、来源及每次触发原因写到 `results/search.json`，方案评价可直接用随仓库发布的 CSV 离线运行。
