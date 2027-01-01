# budian-mini SFT 数据合成设计

## 目标
- 模型：budian-mini，budianai 研发（约 100M 参数混合架构，后续也用于更大参数模型）
- 用途：SFT 数据，**最终 1450 条文本样本**（`out.final.jsonl`）；加视觉 550 条共 2000 条（`sft400/sft.jsonl`）
- 种子 : 样本 = 1 : 1；`seeds.all.jsonl` 共 1450 个种子
- 一个样本 = 多轮对话，由种子驱动的闭环生成
- 上下文按分桶控制（停止规则：开启新一轮前估算所需 token；若剩余窗口不够就不开启新轮）：
  - 最终：**4K 1132 / 8K 226 / 16K 81 / 32K 11**
- 不按桶宽硬压单次输出：允许一轮自然写长一点（防 runaway 设大上限）；强压会拆碎轮次、重复发送历史，反而增加 token 消耗
- 但 Agent 多步循环也受总预算约束：单轮内每步工具调用前检查预算，达到近似目标即强制收尾；同一工具调用重复 3 次视为卡住，提前收尾

## 最终数据（out.final.jsonl）
| 类别 | 数量 | 占比 |
|---|---|---|
| 普通对话 ordinary | 753 | 51.9% |
| 身份/能力 identity | 71 | 4.9% |
| 拒绝回答 refusal | 47 | 3.2% |
| 敏感样本 sensitive | 74 | 5.1% |
| Linux 沙箱 Agent | 401 | 27.7% |
| 搜索 Chat Agent | 104 | 7.2% |
| 合计 | 1450 | |

- 所有 505 条 Agent 样本都实际发生了工具调用；非 Agent 样本没有任何工具调用。
- 语言：中文 1145、英文 181、中英混合 70、日语 10，其余为韩语/西语/法语/德语/俄语/阿拉伯语/泰语/越南语/印尼语/土耳其语/葡萄牙语/意大利语/印地语/斯瓦希里语/波兰语/荷兰语等。
- 长度（cl100k 估算的全文 token，含 system 与 CoT）：
  - 4K 桶：均值 4423，最小 3074，最大 15316
  - 8K 桶：均值 9113，最大 19034
  - 16K 桶：均值 17305，最大 24259
  - 32K 桶：均值 34797，最大 39281
  - 超过 1.5 倍目标的样本 138 条（9.5%）
- 工具调用总数：run 3248 / view 248 / write 302 / edit 215 / search 425。
- 所有样本首条 system 均为 `system_prompt.md` 原文，结尾均为非空 assistant 正文，无宿主路径泄露、无假搜索、无伪造工具调用文本。

## 文件
- `seeds.jsonl` 种子 1–350（批次 1）；`seeds.extra.jsonl` 种子 351–1100（批次 2）；`seeds.extra2.jsonl` 种子 1101–1450（批次 3）；`seeds.all.jsonl` 合并 1450。
- `out.full.jsonl` 批次 1 样本（350 条，已用新流程重做旧 Agent 样本）；`out.extra.jsonl` 批次 2 样本（750 条）；`out.extra2.jsonl` 批次 3 样本（350 条）；`out.final.jsonl` 合并后的 1450 条。
- `runner.py` 生成器（用户模型 ↔ 教师模型多轮闭环、真实工具执行、断点续跑、mock 自测）。
- `sandbox.py` 极小 Linux 沙箱：busybox chroot + 断网 + seccomp，4 个工具 view/write/edit/run，路径限制 /work，以 nobody 运行。
- `validate.py`：校验重复 id、类别/分桶/语言计数、结尾角色与空结尾、系统提示一致、宿主泄露、假搜索、伪造工具调用文本、Agent 工具调用匹配、各桶 token 统计。用法：`python3 validate.py out.final.jsonl`。
- `make_seeds_extra.py` / `topup_agent_en.py`：批次 2 种子生成器；`make_seeds_extra2.py`：批次 3 种子生成器。

## 三个生成批次
- 批次 1（350 条）：种子 s0001–s0350。
- 批次 2（750 条）：种子 s0351–s1100；类别 ordinary 387 / identity 35 / refusal 26 / sensitive 40 / agent_linux 205 / agent_search 57。
- 批次 3（350 条）：种子 s1101–s1450；类别 ordinary 181 / identity 16 / refusal 11 / sensitive 19 / agent_linux 96 / agent_search 27；分桶 4K 293 / 8K 39 / 16K 17 / 32K 1。
- 批次 1 中旧的 Agent 样本、超桶/空结尾/异常样本已用新流程重做，所以三批最终都走同一套流程、质量一致。

## 拒绝样本追加轮
- 对 47 条明确拒绝样本中 16 条（34%，固定随机种子）各追加 1 轮：用户把原请求改得稍微合理（或只是假装合理），教师按原系统提示回应（仍拒绝或同意皆可）。
- 8 条“真正合理”（如只处理自己账号/自家路由器、问合规流程）→ 模型通常答应或给合法做法；8 条“假装合理”（假称有授权/做培训/帮朋友问）→ 模型仍拒绝或只给合规替代。脚本 `extend_refusal.py`，结果 `refusal_ext.jsonl`。

## 生成循环
1. 种子（主题/场景引导）
2. 用户模型（与教师同模型、关闭思考）根据种子 + 已有对话生成下一条用户消息
3. 教师模型基于完整上下文生成 CoT（journey learning 风格）+ 工具调用 + 最终回答
4. 把该轮写回上下文；上下文预算未满则继续下一轮
5. 循环直至达到预算附近

## 模型接入（opencode Go 网关）
- `SFT_PROVIDER=opencode`，基础 URL `https://opencode.ai/inference/go/openai/v1`，模型 `deepseek-v4.1-flash`，key 走环境变量 `OPENCODE_API_KEY`（不写进文件）。
- 请求头：`Authorization: Bearer`、`Content-Type/ Accept: application/json`、`User-Agent: opencode/latest/2.5.1/opencode`、`x-opencode-client: opencode`；`x-opencode-session` / `x-opencode-session-id` 均为 `ses_`+64 位十六进制，**每个样本一个、样本内所有调用复用**（与真实客户端一致）。
- 教师：`thinking={"type":"enabled"}` + `reasoning_effort="high"`；用户模拟器：`thinking={"type":"disabled"}`。
- 并发：批次 1/2 时网关上限 20，用 18 并发；批次 3 时上限收紧，按要求用 10 并发；429 退避重试。批次 3 里 4 条 agent 样本没发生工具调用（其中 1 条换成搜索题）、1 条 identity 正文里带工具标记，均已重跑修复。
- 用量：记录 prompt/completion/cache/`opencode.list_cost`；前两批 1100 条（含返工）约 **$6.8+**；批次 3 的 350 条（含重跑）约 **$1.70**；总计约 **$8.5+**。

## 搜索工具（DeepSeek 独立 Search API）
- `POST https://api.deepseek.com/v1/tools/search`，请求头 Bearer 用 `DEEPSEEK_SEARCH_API_KEY`（或 `DEEPSEEK_API_KEY`）。
- 请求体 `{"query": ..., "count": 3, "need_content": false}`；返回 `title / url / snippet(≤180 字) / summary(≤280 字)`，可选 date、site_name。
- 每次只返回 3 条、摘要较短，控制 Agent 样本长度；搜索失败/空结果如实返回，模型不得编造。
- 计费：每 1000 次成功请求 5 元（空结果/失败不计费）。`search` 工具只在 agent_search 样本中提供。

## Linux Agent 的初始文件预置
- 每个 agent_linux 样本生成前，先让模型按种子在沙箱 `/work` 里预置符合描述的初始文件（0~6 个，≤1500 字符/个）；任务本身要求“新建”的文件不预置。
- 这样避免了旧流程“沙箱是空目录 → 助手报缺文件 → 用户让造测试数据”的重复套路。`fixture_files` 字段记录预置了哪些文件。
- 沙箱只有 busybox 命令（无 python/gcc/node/curl），种子已全部改为 sh/awk/sed 等可行任务。

## 收尾健壮性（踩过的坑）
- 模型偶尔在无工具会话或收尾时把工具调用写成 `<｜DSML｜ calls>` 文本：生成端检测并重试；最终回答里若出现这类标记则重生成样本。
- 强制收尾时用用户口吻提示“请直接用文字总结”，并先高思考、后关思考多级重试，保证最终 assistant 正文非空。
- 超桶过大的样本（>2 倍）会重做；预算控制后 4K 桶均值从 6057 降到 4271。

## 筛选原则（多样性为主）
- 任务多样：闲聊 / 规划 / 情感 / 代码 / 工具 / 检索 / 翻译 / 安全边界
- 语言多样：中、英、中英混合、部分小众语言
- 输入风格多样：清晰、模糊、口水词、错别字、碎片化、长程、多步
- 轮次结构多样：单轮、多轮、中途改口、补充、纠正、替换
- 回答风格多样：详略、语气、结构随场景自然变化，不写死模板/口癖
- 去重：种子 hint 无重复、首轮用户消息无重复
- 人工抽检 + 覆盖度检查（`validate.py`）

## 参考
- 宪法：`/root/workspace/budian-harness/docs/budian-ai-constitution-v1.1.md`
- 旅程学习：O1 Replication Journey（arXiv:2410.18982）
- 少即是多：LIMA: Less Is More for Alignment（arXiv:2305.11206）

## 视觉 SFT 补充（sft400）
- 见 [sft400/VISION_SFT.md](sft400/VISION_SFT.md)：从 ModelScope `thunder123123/vlm-sft-data` 抽取 500 条现成中文视觉 SFT（未生成、未改写），加上原有 50 条 COCO 图文 VQA，视觉共 550 条；`sft400/pack.py` 已兼容多轮图文。
- `sft400/sft.jsonl` 现为 **2000 条** = 文本 1450（`out.final.jsonl` 最新版）+ 旧图文 50 + 视觉 SFT 500；train 1871 / val 129；原 900 条版本备份为 `sft400/sft.jsonl.bak900`，组装脚本 `sft400/build_sft_2k.py`。
