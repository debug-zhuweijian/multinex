---
name: lowlight-prior-art
description: 使用 DeepSeek Flash 和 OpenAlex 检索低光增强相关工作、追查相似方法、生成可复查的中文综述。
---

# 使用文献 Agent

在仓库根目录运行。联网检索会把研究问题和公开论文元数据发往 DeepSeek，使用调用者自己的 API 额度。

## 复看已完成的检索

运行 `python agent/run.py --replay`，从 [trace.json](trace.json) 和 [response.json](response.json) 重建 `results/agent/replay.md`。这个过程无需联网。对照[复核版综述](../related_work.md)，检查外领域引用和方法适用条件。

## 发起一次新检索

1. 阅读 [run.py](run.py) 中的 `TOPIC` 和 `SEEDS`，让问题对应待比较的源码及所需反例。
2. 在本机为当前进程设置 `DEEPSEEK_API_KEY`，或启动后在隐藏提示处输入密钥。运行 `python agent/run.py`。
3. 程序通过 [search.py](search.py) 查询 OpenAlex。每轮把摘要和已查主题交给 DeepSeek Flash，模型返回证据缺口和追加检索词。最多补查两轮，再由模型撰写中文综述。引用编号必须来自实际返回的论文记录。
4. 查看 `results/agent/related_work.md`、`trace.json`、`response.json` 和 `evidence.json`。核实最接近的工作是否使用相同输入、特征、约束和任务。遇到仅凭摘要推断实现细节的句子，查原文后改为有依据的表述。
5. 将技术判断与 [GPU 实验](../report.md) 分开核对。逐像素入流与出流相抵给出的是裁剪前的全图通道和约束；它对画质的作用要通过无约束、全局去均值和单探针对照判断。

## 单独使用检索工具

`python agent/search.py "low light enhancement"` 只检索文献；它不调用语言模型。`python agent/search.py --assess course/metrics.csv` 可复算早期 Nano 预实验的筛选表。
