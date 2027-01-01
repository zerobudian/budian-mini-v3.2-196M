# budian-sft-data — 2027-01-01 最终版（50,000 条） + 微对话补丁包（1,717 条）

跨语言短样本生产已结束，本目录为按目标 50,000 条组装、去重后的最终 SFT 数据，并附 1,717 条标准微对话补充包。**本次发布的 SFT 检查点在主包 50,000 条上训练 2 轮，未使用 `micro.jsonl`。**

## 内容

| 文件 | 条数 | 说明 |
|---|---:|---|
| `sft.jsonl` | 50000 | 全量合并（文本自产 + xlang + 开源 + 视觉），已 0.7 近重复去重 |
| `text_gen.jsonl` | 1390 | 自产长文本（旧 1,450 条中未重复者） |
| `xlang.jsonl` | 39990 | 跨语言短样本（英文 CoT + 同语种回答） |
| `open_sft.jsonl` | 4822 | 开源通用 SFT（中/英） |
| `vision_sft.jsonl` | 3798 | 视觉 SFT（3,750 条） + 旧 COCO VQA（50 条） |
| `images/` | — | 视觉样本图片，路径在每行 `images` 字段（如 `images/xxx.jpg`） |
| `stats.json` | — | 主包组装统计（去重前后、类别、split 等） |
| `micro.jsonl` | 1717 | 标准微对话补丁包（单轮；独立提供，未并入 `sft.jsonl`；split train 1632 / val 85） |
| `stats_micro.json` | — | 微对话补丁包统计 |
| `tools/` | — | SFT 数据生产与校验脚本（见下） |

每条样本含 `messages`（首条为 system，内容统一为 603 字符的 `system_prompt.md` 原文，含末尾换行；视觉行原本没有 system，组装时已补）。
xlang 的 assistant 轮带 `reasoning_content`（英文）与 `content`；每轮 `len(reasoning_content)+len(content) <= 1000`。

## 统计

- 总计 **50000** 条；split：train 47313 / val 2687（约 5% val）
- 去重：0.7 字符二元组 Jaccard，去重前 51866 → 去重后 50581，丢弃 1285 条（先到先留，顺序 text → open → vision → vqa → xlang）；再按 50,000 上限从 open_sft 等比裁剪 581 条（alpaca_gpt4_zh 376 + smoltalk 205）→ 最终 **50000** 条

| 类别 | 条数 |
|---|---:|
| xlang_misc | 6391 |
| xlang_knowledge | 5442 |
| xlang_life | 5042 |
| general_open | 4822 |
| xlang_greeting | 4735 |
| xlang_study | 4679 |
| vision_sft | 3748 |
| xlang_advice | 3620 |
| xlang_writing | 3570 |
| xlang_tech | 3271 |
| xlang_safety | 2142 |
| xlang_identity | 1098 |
| ordinary | 706 |
| agent_linux | 400 |
| agent_search | 104 |
| sensitive | 69 |
| identity | 66 |
| vqa | 50 |
| refusal | 45 |

语言（全量，按 `lang` 字段）：zh 30278、en 17558、mixed 2120、ja 10、es 4、fr 4、ru 4、ko 3、de 3、vi 2、id 2、tr 2、it 2、hi 2、th 2、ar 1、pt 1、sw 1、pl 1。

xlang：raw 40616 行 → 校验通过并去重后保留 39990 条；语言 zh 22236、mixed 2051、en 15703；轮数 1 轮 35329、2 轮 3125、3 轮 1169、4 轮 367。
开源：alpaca_gpt4_zh 3124 条、smoltalk 1698 条。
视觉：vlm-sft-data 3748 条、COCO VQA 50 条。

## 校验（本快照已执行）

- `sft.jsonl` 内 id 唯一；
- 每个 `images` 路径在 `images/` 中存在；
- 所有行首条 message 均为 system 且内容逐字等于 603 字符原文；
- xlang 每条助手轮 `len(reasoning_content)+len(content) <= 1000`，reasoning 为英文，按 `turns` 对齐并以 assistant 结尾；
- split 仅含 `train` / `val`；
- 0.7 近重复去重（`dedup_075.py`）。

## 复现

```bash
# 在工作目录 /root/workspace/budian-sft-data 下
python3 build_sft_snapshot.py --out sft_snapshot15 --xlang /tmp/xl_snapshot_1452.jsonl
```

`build_sft_snapshot.py` 读取 `out.final.jsonl`、`sft10k/open_sft.jsonl`、`sft10k/vision_sft.jsonl`、`sft400/sft.jsonl`（取其中的 vqa 行）以及 `--xlang` 指定的 xlang 文件，做校验、0.7 去重、补/统一 system、5% val 划分、图片复制（同文件系统用硬链接），写出上述文件。

## 来源与许可

详见 `SOURCE.txt` 与 `NOTICE.txt`。


## 微对话补丁包（`micro.jsonl`，1,717 条）

现有数据里日常口语变体较多，但最基础的标准短句较稀。本补丁包覆盖 96 个标准短句（「你好」「你好呀」「您好」「早上好」「晚安」「谢谢」「好的」「你是谁」等），每句 12 条不同风格回应，共 1,717 条单轮样本。

- 首条为同一份 603 字符 system；assistant 带英文 `reasoning_content` 和同语种 `content`；每轮 `len(reasoning_content)+len(content) <= 1000`
- id 以 `m` 开头；split train 1632 / val 85
- 包内 0.7 字符二元组 Jaccard 去重丢 0 条；与主包全文精确重复 0；同用户短语分组内最高相似度 0.593（<0.7）；跨短语的近似对未做全量 0.7 扫描
- 未并入 `sft.jsonl`，也未用于本次 2 轮 SFT；如需使用可自行并入（主包 50,000 + 1,717 = 51,717 条）

## 生产与校验脚本（`tools/`）

| 文件 | 说明 |
|---|---|
| `build_sft_snapshot.py` | 主包组装：校验、0.7 去重、统一 system、5% val 划分、图片复制 |
| `dedup_075.py`、`verify_snapshot.py` | 0.7 近重复去重与最终校验 |
| `gen_xlang_direct.py`、`gen_xlang.py`、`make_xlang_seeds.py`、`gen_micro.py` | xlang / 微对话合成数据生产 |
| `runner.py`、`sandbox.py` | 教师模型调用与学生消息生成 runner；密钥只从环境变量读取（`OPENCODE_API_KEY` 等），未写入脚本 |
| `convert_open.py` | 开源数据格式转换 |
| `make_zip.py`、`gen_docs.py`、`validate.py` | 打包、文档生成与抽样校验 |

部分脚本引用本地工作目录（如 `out.final.jsonl`、`sft10k/`）与历史中间文件，这些中间文件未随包发布；脚本用于说明数据生产流程与口径，独立重跑需按注释准备上游中间文件与教师 API 凭据。`tools/README.md` 为数据工程原始说明。
