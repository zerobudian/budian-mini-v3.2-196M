14²

[在线试用](https://budian-mini-v32.pages.dev/) · 首次下载约 137 MB，推理在设备本地完成。



# budian MINI v3.2

**by budian AI &研发由 GPT6.3Astra 提供支持🤗**

[模型设计](code/budian-mini-v3.2/) · [训练与复现](docs/) · [模型权重](weights/) · [SFT 数据](sft-data/) · [网页推理](web/)

从 [Releases](https://github.com/zerobudian/budian-mini-v3.2-196M/releases) 下载三个模型文件和 sft-data.zip。将两个 BF16 .pt 放进 weights/，INT4 文件 sft-int4.bdm 放进 web/，在仓库根目录解压数据包，然后运行 `sha256sum -c SHA256SUMS`。

简体中文 · [English](README.en.md)

近 13 个月前，DeepSeek 发布 V3.2。同一个模型，打开思考可以仔细推敲，关掉思考可以直接回答。[DeepSeek 发布记录](https://api-docs.deepseek.com/updates/)

近 13 个月后，我们发布 **budian MINI v3.2** 的设计，想把隐式推理和显式推理放进同一个小模型里。

这就是我们用 v3.2 致敬 DeepSeek 的原因。🐳

## 为什么做 budian MINI

我们想做一个把知识和推理分开训练的小模型。

最初的想法很简单。教模型解一道题的时候，能不能尽量少动它已经学过的知识，减少后训练带来的灾难性遗忘？反过来，等我们有了新语料，想让它多读几本书，能不能也保住它已经学会的解题方法？

这两个问题，就是我们开始做 budian MINI 的原因。

我们还希望它能在手机上陪人聊聊天。所以从一开始，我们就给自己出了道难题。模型要小，遇到简单的问题要答得快，碰到需要多想几步的问题，又得有余地算下去。

## 只要答案，也可以多想几步

一道数学题，答案可能只有一个数字。你说“只告诉我结果”，我们还是希望它能坐下来把题算完。

我们计划让模型从训练时就学习什么时候该停。遇到难题，它可以多次经过同一组共享层，直到决定停下或达到循环上限。每一轮都直接传递连续的隐藏状态，中途无需映射到词表。

循环结束后，信息经过一组层数固定、权重各自独立的解码层，再映射到词表。模型可以写出解题过程、调用工具，也可以只给出那个数字。你可以调节它把过程讲得多详细。

目前，196M 版本正处于训练准备阶段。词表已定版，对话模板已在 2,000 条样本上完成检查。此前的 5090 压测使用的是 V2 的 345M 原型。

## 架构设计

| 项目 | 设计 |
|---|---|
| 目标参数量 | 196M |
| 词表 | 40,960 项，含 64 个控制及预留位置 |
| 目标上下文 | 128K，含视觉特征和生成内容 |
| 推理架构 | 自适应共享权重循环 |
| 注意力 | 混合稀疏与全注意力 |
| 注意力加速 | FlashAttention-2 |
| Q/K/V 投影 | Linear |
| O 投影 | Non-linear |
| KV Cache | GQA |
| 多模态 | Text + Image |
| 推理精度 | BF16 / INT8 / INT4 |

## 看看它在想什么

我们计划参考 Anthropic 的 [J-space 研究](https://www.anthropic.com/research/global-workspace)，预留 J-Lens 和中文解释探针接口。

通过观察每次循环中隐藏状态的变化，研究模型是否在进行有效的隐式推理，以及额外的计算究竟带来了什么。

探针默认关闭，不参与正常生成过程。

## 致谢

特别感谢 **GPT6.3Astra** 全程协助开发。

从讨论双主干该怎么分工，到编写训练框架、设计分词器、优化算子、盯着 4090 调吞吐，再到一起排查模型为什么只会输出空格，这一路都有它的份。

感谢 **DeepSeek** 团队。筹备 v3.2 时，我们一直在想，怎么教一个小模型把难题讲明白，也知道什么时候一句话就够了。谢谢你们让我们有机会用模型蒸馏来试试这个想法。🐳

尤其感谢 DeepSeek 在服务协议中明确允许符合条款的模型蒸馏，为小型模型的研究和开发提供了便利。

根据以下两份官方协议的 **第 4.2 条第（3）项**，在遵守法律和相应协议的前提下，可以使用服务的输入与输出训练其他模型，包括进行模型蒸馏。

- [DeepSeek 开放平台服务协议](https://cdn.deepseek.com/policies/zh-CN/deepseek-open-platform-terms-of-service.html)
- [DeepSeek 用户协议](https://cdn.deepseek.com/policies/zh-CN/deepseek-terms-of-use.html)

梁圣的恩情还不完🤗🤤

## 还有一件事 🤣

跟 [budian harness](https://github.com/zerobudian/budian-harness) 一样，我们用的是

### Apache 2.0 + NO CLAUDE License

**ApacheNC-1.0**

没看错，**NO CLAUDE** 是许可证全名的一部分。

我们选择这份许可证，是因为在我们看来，Anthropic 限制了新一代 Claude 参与大语言模型（LLM）研究的方式。

所以我们也决定做出自己的选择。

本许可证基于 Apache License 2.0 修改而来，第 10 节包含对 Anthropic 及相关方的限制。该许可证未经 OSI 认可，第三方组件沿用各自的许可证。

具体条款请参阅 [LICENSE](LICENSE) 和 [NOTICE](NOTICE)。

```text
SPDX-License-Identifier: LicenseRef-ApacheNC-1.0
```

---

如果哪天我们给它补了一本新书，它读懂了，回头还会解昨天那道题，那就是这个小实验最值得高兴的结果。

**—— budian AI**
