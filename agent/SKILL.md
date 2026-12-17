---
name: lowlight-prior-art
description: 用 DeepSeek Flash 与 OpenAlex 核查单图低光增强中的调色偏移、亮度保持和投影约束。
---

# 文献检索与复放

从仓库根目录执行 `python agent/run.py --replay`。程序读取[检索记录](trace.json)和[模型的结构化回答](response.json)，将机器初稿写为 `results/agent/replay.md`，不调用网络。初稿保留模型使用的 P 编号，文末列出其对应的题名、年份和 DOI。[复核版综述](../related_work.md)另列原文核查和实验依据。

## 重新检索

1. 在 [run.py](run.py) 中定义 `TOPIC` 与首轮 `SEEDS`，写清输入、约束施加位置和对照。重点查找能否用更简单的方法得到同一结果。
2. 运行 `python agent/run.py`。程序使用进程的 `DEEPSEEK_API_KEY`，也可以在交互式终端按隐藏提示输入。联网运行会把研究问题和公开文献资料交给 DeepSeek，使用调用者的 API 额度。
3. [search.py](search.py) 先查 OpenAlex 题名，缺少可读摘要时扩大检索。Flash 阅读候选摘要，指出证据缺口并返回英文查询词。程序过滤重复词，执行至多两轮补查，再要求模型按证据编号撰写初稿。
4. 在 `results/agent/` 检查 `evidence.json` 的摘要、`trace.json` 的检索词与来源和 `response.json` 的原始回答。检查 `related_work.md` 的引用是否支持相邻主张，再查正式论文和源码。

## 复核要点

- 比较实际测量算子的零空间与模型输出张成的调色子空间；区分输入曲线、输出校正和参考图扰动。
- 对同一工作的预印本、会议版、期刊扩展和配套代码分别标记，避免把相同结果当作多份独立证据。
- 检验均方误差差值是否保持时，明确扰动基于预测图还是参考图。画质变化需另看原始配对测试，不能由不变性直接推出。

单独运行 `python agent/search.py "low light enhancement"` 可只做题名和摘要检索，不调用语言模型。
