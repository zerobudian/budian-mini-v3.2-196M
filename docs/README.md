> **原始训练归档说明**　下文文件名、大小、校验值及 INT8 导出说明对应原始 ZIP。当前发行版提供两个 BF16 检查点及一个 INT4 网页模型，详见[权重说明](../weights/)。校验请在仓库根目录运行 `sha256sum -c SHA256SUMS`。

# budian MINI v3.2 开源发布包（2027-01-01）

**by budian AI**

本发布包汇总 budian MINI v3.2（196,821,953 参数，文本 + 图像）的预训练检查点、最终 SFT 检查点、浏览器推理页、训练代码、SFT 公开数据包与预训练数据披露说明，供直接开源发布。

## 包内内容

| 路径 | 内容 |
|---|---|
| `weights/pretrain.pt` | 预训练检查点（BF16 autocast 运行的 FP32 master 权重，state_dict，787,379,395 字节） |
| `weights/sft-best.pt` | 最终 SFT 检查点（50,000 条新 SFT 数据 2 轮后的最佳权重，787,380,979 字节；与训练末端 final 权重张量逐位一致） |
| `web/` | 浏览器图文推理页（`index.html` 等）与 `mini.bdm`（由 `sft-best.pt` + 8.89M 探针导出） |
| `code/budian-mini-v3.2/` | 训练代码（模型、数据、优化内核、SFT 入口 `sft_fast.py`、分词器、架构/性能文档） |
| `sft-data/` | 公开 SFT 数据包：50,000 条主包 + 1,717 条微对话补丁包（`micro.jsonl`，独立提供）+ 来源/许可文档 + 生产脚本 |
| `docs/345M多模态模型预训练数据披露说明.md` | 预训练数据不随包完整发布的说明：收录规模、主题、来源与使用边界 |
| `tools/export_bdm.py` | 由权重与探针导出 `mini.bdm` 的脚本 |
| `SHA256SUMS` | 下载文件的 SHA-256 校验和 |

## 模型与训练摘要

- **架构**：词表 40,960；宽度 768；18 层知识主干 + 4 层共享权重推理模块（每轮注入步数向量，循环 1–12 轮）+ 3 层独立解码；视觉为 8 层 ViT（宽度 320）。详见 `code/budian-mini-v3.2/ARCHITECTURE.md`。
- **预训练**：在 RTX 5090 32 GB 上完成 1 遍文本+代码训练流 **7,614,998,898 tokens**（462,459 次更新），并有 69,821 张带图注/OCR 的图片参与视觉更新（冻结语料共 72,821 张图片）。训练采用 BF16 autocast、FP32 master 权重，检查点 `pretrain.pt` 为该运行的 master 权重。
- **旧 SFT 起点**：上一版 `sft-best.pt` 在 2,000 条 sft400 数据上训练 2 轮（2,112 pieces，旧验证集 loss 3.9718 → 3.1474 → 3.0994）。
- **最终 SFT**：从上一版 `sft-best.pt` 继续，在 2027-01-01 的 50,000 条 SFT 主包上固定训练 **2 轮**（47,313 train / 2,687 val；47,553 train pieces / 2,697 val pieces；训练流 33,393,162 tokens）。超参：dropout 0.05、lr 1e-5、2% warmup + cosine 至 2 轮结束。
  - 同一验证集 loss：初始 **3.387583** → 第 1 轮 **2.876794** → 第 2 轮 **2.820343**（best = final，与 `sft50k-final.pt` 张量逐位一致）
  - 硬件：RTX 4090 24 GB；2 轮总耗时 **1,436 s**（含验证与数据加载；第 1 轮 680 s、第 2 轮 670 s）
  - 吞吐优化：按长度打包的微批（每批 **24,576 padded tokens**、最多 64 条样本，替代逐条训练）；`fastblock` Triton 内核、`optfused` 融合 AdamW、`tied` 融合 embedding；开启 activation recompute。训练中实测约 **4.8–5.1 万 tokens/s**（bench 峰值 54.1k real / 59.5k padded tokens/s），GPU 利用率约 100%，显存峰值约 14.6 GiB。
- **推理网页**：`web/mini.bdm` = 新 `sft-best.pt` 的 2D 线性权重逐行 INT8（scale 为 FP32，未做 QAT）+ 8.89M 探针（FP32，沿用 probe39，未重新训练）；1D 权重、pos、steps、route、patch 保持 FP32。`web/README.txt` 为浏览器端使用说明。

## SFT 公开数据包

`sft-data/sft.jsonl`：**50,000** 条（train 47,313 / val 2,687），每行 messages 首条为统一 603 字符 system，assistant 带英文 `reasoning_content` + `content`。构成：

| 文件 | 条数 | 来源摘要 |
|---|---:|---|
| `text_gen.jsonl` | 1,390 | budianai 自产（教师模型合成）；ApacheNC-1.0 |
| `xlang.jsonl` | 39,990 | budianai 自产（英文 CoT + 同语种短回答）；ApacheNC-1.0 |
| `open_sft.jsonl` | 4,822 | alpaca_gpt4_zh 3,124 + smoltalk 1,698；Apache-2.0 |
| `vision_sft.jsonl` | 3,798 | vlm-sft-data 3,748（上传者标 Apache-2.0，上游授权未核实） + COCO VQA 50（COCO Terms of Use） |
| `images/` | 3,800 | 视觉样本图片 |
| `micro.jsonl` | 1,717 | 标准微对话补丁包（自产，ApacheNC-1.0）；**未并入 `sft.jsonl`，也未用于本次 SFT 训练** |

数据经 0.7 字符二元组 Jaccard 近重复去重（51,866 → 50,581）后按上限裁去 581 条开源样本至 50,000。完整来源、许可与生产脚本见 `sft-data/SOURCE.txt`、`NOTICE.txt`、`README.md` 与 `sft-data/tools/`。

## 预训练数据说明

高质量预训练语料规模庞大（冻结版文本+代码 7,262,855,867 tokens、72,821 张图片，合计约 20.64 GB），存储、传输和版本维护成本高，且原始内容再分发受各上游许可约束，因此**不随本包提供完整预训练数据下载**。主题、规模、来源与使用边界见 `docs/345M多模态模型预训练数据披露说明.md`（文件名沿用数据工程名；v3.2 预训练即基于该冻结语料）。SFT 数据为单独可公开的部分，见 `sft-data/`。

## 复现说明

环境：Python 3.12、PyTorch 2.8.0+cu128、Triton 3.4.0、tokenizers 0.21.4、Pillow、NumPy；GPU 为 24 GB 及以上（4090/5090 均验证过训练内核）。代码中的 Triton 内核依赖 CUDA GPU。

原始训练使用上一版 2,000 条数据微调后的检查点。该起点未随包提供，请将 OLD_SFT_CHECKPOINT 设为它的绝对路径。使用本包最终权重会继续微调，无法复现原始曲线。

SFT 复现示例（在 `code/budian-mini-v3.2/` 下）：

```bash
mkdir -p budian-sft-data
ln -s ../../../sft-data budian-sft-data/sft50k   # 或复制 sft-data 为 budian-sft-data/sft50k
python sft_fast.py --base "$OLD_SFT_CHECKPOINT" \
  --budget 24576 --bmax 64 --epochs 2 --lr 1e-5
```

`data.py` 默认读取 `budian-sft-data/sft50k/sft.jsonl` 与其中的 `images/`；分词器已随代码放入 `mm-pretrain-345m/budian-mini-v2/tokenizer/`。完整预训练流程（`train.py` / `united.py` / `prepare.py`）需要未随包发布的预训练数据分片与 `manifests/`，见 `RUN.md`；`probe.json` 含图片私有元数据，未随包发布。网页权重可用 `tools/export_bdm.py` 由权重与探针重新导出（探针权重不在本包内单独提供，`mini.bdm` 已包含它）。

## 校验

```bash
sha256sum -c SHA256SUMS
```

主要文件 SHA-256：

| 文件 | SHA-256 |
|---|---|
| `weights/pretrain.pt` | `4dce1681909eb0672de2d8eab84c2a54b56bb55b4005b498a83159d2f5bbd59b` |
| `weights/sft-best.pt` | `39059347e18c39937d2dea1050db318eb5b5659d9053d1c3e03d09610cc9912b` |
| `web/mini.bdm` | `3f5dc577fac78a93c91ad09f042875ece0ea31c872c5deb3f8120cff7b736ab5` |

## 许可

- 代码与自产数据：**Apache 2.0 + NO CLAUDE License（ApacheNC-1.0，SPDX: LicenseRef-ApacheNC-1.0）**，见 `LICENSE` 与 `NOTICE`。该许可证基于 Apache 2.0 修改，第 10 节包含对 Anthropic 及相关方的限制；非 OSI 认可许可证。
- 第三方 SFT 数据：alpaca_gpt4_zh / smoltalk 为 Apache-2.0；vlm-sft-data 标注 Apache-2.0 但上游授权未核实；COCO 图片适用 COCO Terms of Use。详见 `sft-data/SOURCE.txt` 与 `NOTICE.txt`。
- 网页图标：Lucide Icons，ISC License（见 `web/LICENSE`）。
- 预训练语料：不随包发布；其来源与适用条款见 `docs/345M多模态模型预训练数据披露说明.md`。

## 已知限制与说明

- 最终 SFT 验证 loss 只反映本发布包的 2,687 条验证集，未做独立通用能力评测；构建 SFT 数据时未清除全部基准污染，也未做 SFT 后的事实性/安全性系统评测。
- 网页推理的旧版（由上一版 sft-best 导出）曾做权重一致性核对，但**本次新 `mini.bdm` 未重新做浏览器端到端生成验证**；已校验其 315 个张量数据与 `sft-best.pt` + 探针一致、格式与体积正确。
- 吞吐数字来自本机实测日志（原始日志与指标见 `docs/training/`）；未证明理论极限。
- 视觉 SFT 部分来源的上游授权仍需再分发前自行确认（见 `sft-data/SOURCE.txt` 第 4 条）。
- 本次 SFT 使用 50k 主包；`micro.jsonl` 为后续补充，未参与训练。
