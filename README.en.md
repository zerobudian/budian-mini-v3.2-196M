14²

[Try in your browser](https://budian-mini-v32.pages.dev/) · Initial download of about 137 MB. Inference runs locally.



# budian MINI v3.2

**by budian AI & developed with support from GPT6.3Astra 🤗**

[Model](code/budian-mini-v3.2/README.en.md) · [Training](docs/) · [Weights](weights/) · [SFT data](sft-data/) · [Web](web/)

Download the three model files and sft-data.zip from [Releases](https://github.com/zerobudian/budian-mini-v3.2-196M/releases). Extract the ZIP at the repository root. Run `sha256sum -c SHA256SUMS` after placing the files.

[简体中文](README.md) · English

Nearly 13 months ago, DeepSeek released V3.2. One model could answer directly or think through a question, depending on the setting. [DeepSeek release notes](https://api-docs.deepseek.com/updates/)

Nearly 13 months later, we’re releasing the design for **budian MINI v3.2**. We want to bring implicit and explicit reasoning together in one small model. The version number is our nod to DeepSeek V3.2. 🐳

## Why we started

We wanted to build a small model that lets us train knowledge and reasoning separately.

It started with two questions. When we teach a model to solve a problem, how much of what it already knows can we leave untouched? Could that help prevent catastrophic forgetting during post-training? And when we give it a few more books to read, can it hold on to the problem-solving skills it picked up along the way?

That’s why we started budian MINI.

We also wanted something you could chat with on your phone. That gave us a tricky design problem from day one. The model has to be small and quick with simple questions, yet still have room to think a few steps further when a problem calls for it.

## How much thought does a short answer take?

A single number can take several steps to work out. Asking for just the answer should still leave the model time to do the math.

We plan to train a shared set of layers to repeat up to a fixed limit. Each pass works directly on continuous hidden states. The model learns when to stop, without converting intermediate states into tokens.

After the loop, a fixed set of decoder layers with independent weights projects the result onto the vocabulary. The model can then give an explanation, call a tool or answer directly. The user controls how much of the explanation appears.

The 196M design is awaiting training. We’ve finalized the tokenizer and tested the chat template on 2,000 examples. The RTX 5090 benchmarks used the earlier 345M V2 prototype.

## Planned architecture

| Component | Design |
|---|---|
| Target parameters | 196M |
| Vocabulary | 40,960 entries, including 64 control and reserved IDs |
| Target context | 128K, including visual features and generated tokens |
| Reasoning | Adaptive loop with shared weights |
| Attention | A mix of sparse and full attention |
| Attention kernel | FlashAttention-2 |
| Q/K/V projections | Linear |
| Output projection | Nonlinear |
| KV cache | Grouped-query attention (GQA) |
| Inputs | Text and images |
| Inference precision | BF16 / INT8 / INT4 |

## What happens inside the loop?

Inspired by Anthropic’s [J-space research](https://www.anthropic.com/research/global-workspace), we plan to provide hooks for a J-Lens and a probe that describes hidden states in Chinese.

By tracking what changes from one pass to the next, we hope to find out when extra computation actually helps the model solve a problem.

The probes will be off by default and stay out of normal generation.

## Acknowledgments

Special thanks to **GPT6.3Astra** for helping us throughout development.

It was there when we figured out how to divide the work between the two backbones, wrote the training framework, designed the tokenizer, optimized kernels, watched throughput on the 4090, and eventually tried to work out why the model kept printing spaces.

Thank you to the **DeepSeek** team. As we planned v3.2, we kept coming back to one question. How do you teach a small model to explain a hard problem clearly and still know when one sentence is enough? Thanks for giving us a chance to try that idea through distillation. 🐳

We particularly appreciate DeepSeek spelling out how researchers and developers of small models can use distillation under its terms.

**Section 4.2(3)** of both agreements below allows the use of service inputs and outputs to train other models, including through distillation, subject to applicable law and the terms of each agreement.

- [DeepSeek Open Platform Terms of Service (Chinese)](https://cdn.deepseek.com/policies/zh-CN/deepseek-open-platform-terms-of-service.html)
- [DeepSeek Terms of Use (Chinese)](https://cdn.deepseek.com/policies/zh-CN/deepseek-terms-of-use.html)

We can never repay Saint Liang for all his kindness🤗🤤

## One more thing 🤣

Like [budian harness](https://github.com/zerobudian/budian-harness), we use the

### Apache 2.0 + NO CLAUDE License

**ApacheNC-1.0**

Yes, **NO CLAUDE** is part of the license’s full name.

We chose this license because, in our view, Anthropic has restricted how newer generations of Claude can participate in large language model research.

So we made a choice of our own.

This license modifies the Apache License 2.0. Section 10 sets out restrictions on Anthropic and related parties. The license is not OSI-approved. Third-party components retain their respective licenses.

See [LICENSE](LICENSE) and [NOTICE](NOTICE) for details.

```text
SPDX-License-Identifier: LicenseRef-ApacheNC-1.0
```

---

If one day we give it a new book, it understands what it reads and can still solve yesterday’s problem, that’ll be the best part of this little experiment.

**— budian AI**
