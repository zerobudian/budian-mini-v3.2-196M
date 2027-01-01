#!/usr/bin/env python3
"""budian-mini SFT 自动数据生成 runner。

流程（每个 seed 一条样本，1:1）：
  user 模型根据 seed 生成下一条用户消息
  -> teacher 模型（可带工具）生成 CoT + 回答，工具在极小 Linux 沙箱里真实执行
  -> 写回上下文，若预算还够开启新一轮则继续，否则结束该样本

用法:
  export DEEPSEEK_API_KEY=sk-...
  python3 runner.py --seeds seeds.jsonl --out out.jsonl
  python3 runner.py --seeds seeds.jsonl --out out.jsonl --mock   # 离线自测
"""
from __future__ import annotations

import argparse
import json
import os
import re
import sys
import threading
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import sandbox as sb  # noqa: E402

try:
    import tiktoken
    _ENC = tiktoken.get_encoding("cl100k_base")
    def count_tokens(text: str) -> int:
        return len(_ENC.encode(text))
except Exception:
    def count_tokens(text: str) -> int:
        return max(1, len(text) // 2)

BUCKET_TOKENS = {"4K": 4096, "8K": 8192, "16K": 16384, "32K": 32768}
NEED_NEW_TURN = 1024          # 开新一轮预计需要的 token（不够就不开）
MAX_TOOL_STEPS = 20           # 单轮最多工具调用步数
PER_TURN_MAX = 8192           # 仅作 runaway 安全上限，不按桶宽硬压（压短会增加轮次和输入成本）
MAX_TURNS = 60

PROVIDER = os.getenv("SFT_PROVIDER", "deepseek").lower()
if PROVIDER == "opencode":
    API_BASE = os.getenv("OPENCODE_BASE_URL", "https://opencode.ai/inference/go/openai/v1")
    API_KEY = os.getenv("OPENCODE_API_KEY") or os.getenv("DEEPSEEK_API_KEY", "")
    USER_MODEL = os.getenv("USER_MODEL", "deepseek-v4.1-flash")
    TEACHER_MODEL = os.getenv("TEACHER_MODEL", "deepseek-v4.1-flash")
else:
    API_BASE = os.getenv("DEEPSEEK_BASE_URL", "https://api.deepseek.com")
    API_KEY = os.getenv("DEEPSEEK_API_KEY", "")
    USER_MODEL = os.getenv("USER_MODEL", "deepseek-flash")
    TEACHER_MODEL = os.getenv("TEACHER_MODEL", "deepseek-flash")
TEACHER_EFFORT = os.getenv("TEACHER_EFFORT", "max")  # low/high/max

# OpenCode Go 客户端风格请求头：官方 UA 形如 opencode/<channel>/<version>/<name>
OPENCODE_UA = os.getenv("OPENCODE_UA", "opencode/latest/2.5.1/opencode")

USAGE = {"calls": 0, "prompt_tokens": 0, "completion_tokens": 0,
         "cache_hit_tokens": 0, "cache_miss_tokens": 0, "list_cost_usd": 0.0}
USAGE_LOCK = threading.Lock()


def new_session_id():
    import secrets
    return "ses_" + secrets.token_hex(32)


def _is_peak_now():
    from datetime import datetime, timezone, timedelta
    now = datetime.now(timezone(timedelta(hours=8)))
    if now.weekday() >= 5:
        return False
    hm = now.hour * 60 + now.minute
    return (9 * 60 <= hm < 12 * 60) or (14 * 60 <= hm < 18 * 60)


def report_usage(out_path):
    with USAGE_LOCK:
        u = dict(USAGE)
    u["provider"] = PROVIDER
    hit, miss = u["cache_hit_tokens"], u["cache_miss_tokens"]
    if hit + miss == 0:
        miss = u["prompt_tokens"]
    if PROVIDER == "opencode":
        # Go 订阅：usage.cost 恒为 0，用 opencode.list_cost 计价
        u["list_cost_usd"] = round(u.pop("list_cost_usd", 0.0), 4)
    else:
        u.pop("list_cost_usd", None)
        peak = _is_peak_now()
        ph, pm, po = (0.04, 2.0, 8.0) if peak else (0.02, 1.0, 4.0)
        cost = hit / 1e6 * ph + miss / 1e6 * pm + u["completion_tokens"] / 1e6 * po
        u["peak"] = peak
        u["cost_yuan"] = round(cost, 4)
    print("USAGE", json.dumps(u, ensure_ascii=False))
    Path(str(out_path) + ".usage.json").write_text(json.dumps(u, ensure_ascii=False, indent=2))

# ---------------------------------------------------------------- prompts
SYSTEM_PROMPT = (HERE / "system_prompt.md").read_text()

USER_SIM_SYSTEM = """你是一个模拟真实用户的模型。你要扮演一个真实的人在跟 AI 助手对话。
根据下面的「种子设定」和已有对话记录，生成「下一条用户消息」。

要求：
- 只输出用户消息本身，不要输出解释、引号或角色前缀。
- 符合种子里的语言、风格（口语/模糊/错别字/中英混合等）和情境。
- 可以延续、追问、纠正、改口、补充或转换话题；保持自然、多样。
- 如果已有对话已经自然结束，可以输出结束语或新的相关请求。
- 若助手说环境里缺少你提到的文件或数据，你可以直接补充内容、给出数据，或让助手先用示例数据。
- 不要代替 AI 回答，不要提及“种子”或自己是模拟器。

种子设定：
{seed}
"""


def _seed_desc(seed: dict) -> str:
    keys = ["topic_zh", "topic_en", "category", "is_agent", "lang", "style",
            "context_length", "tools", "hint"]
    return "\n".join(f"- {k}: {seed.get(k, '')}" for k in keys if seed.get(k) is not None)


# ---------------------------------------------------------------- LLM client
class ChatClient:
    def __init__(self, base: str = API_BASE, key: str = API_KEY,
                 provider: str = PROVIDER, ua: str = OPENCODE_UA):
        self.base = base.rstrip("/")
        self.key = key
        self.provider = provider
        self.ua = ua

    def _headers(self, session_id=None):
        h = {"Content-Type": "application/json",
             "Authorization": f"Bearer {self.key}"}
        if self.provider == "opencode":
            sid = session_id or new_session_id()
            h.update({
                "User-Agent": self.ua,
                "Accept": "application/json",
                "x-opencode-session": sid,
                "x-opencode-session-id": sid,
                "x-opencode-client": "opencode",
            })
        return h

    def chat(self, model, messages, tools=None, temperature=0.9, max_retries=7,
             max_tokens=None, tool_choice=None, thinking=None, reasoning_effort=None,
             session_id=None):
        if not self.key:
            raise RuntimeError("未设置 API key")
        url = f"{self.base}/chat/completions"
        payload = {"model": model, "messages": messages, "temperature": temperature}
        if tools:
            payload["tools"] = tools
        if max_tokens is not None:
            payload["max_tokens"] = max_tokens
        if tool_choice is not None:
            payload["tool_choice"] = tool_choice
        if thinking is not None:
            payload["thinking"] = thinking
        if reasoning_effort is not None:
            payload["reasoning_effort"] = reasoning_effort
        last = None
        for attempt in range(max_retries):
            try:
                r = requests.post(
                    url, json=payload, timeout=300,
                    headers=self._headers(session_id),
                )
                if r.status_code >= 500 or r.status_code == 429:
                    last = RuntimeError(f"HTTP {r.status_code}: {r.text[:200]}")
                    wait = 2 ** attempt
                    if r.status_code == 429:
                        wait = max(wait * 2, 5)
                        try:
                            wait = max(wait, float(r.headers.get("Retry-After", 0)))
                        except ValueError:
                            pass
                    time.sleep(min(wait, 45) + (0.3 * attempt))
                    continue
                r.raise_for_status()
                data = r.json()
                u = data.get("usage") or {}
                prompt_tokens = u.get("prompt_tokens", 0) or 0
                hit = u.get("prompt_cache_hit_tokens")
                if hit is None:
                    hit = (u.get("prompt_tokens_details") or {}).get("cached_tokens", 0) or 0
                miss = u.get("prompt_cache_miss_tokens")
                if miss is None:
                    miss = max(0, prompt_tokens - hit)
                list_cost = (u.get("opencode") or {}).get("list_cost") or 0.0
                with USAGE_LOCK:
                    USAGE["calls"] += 1
                    USAGE["prompt_tokens"] += prompt_tokens
                    USAGE["completion_tokens"] += u.get("completion_tokens", 0) or 0
                    USAGE["cache_hit_tokens"] += hit
                    USAGE["cache_miss_tokens"] += miss
                    USAGE["list_cost_usd"] += list_cost
                return data["choices"][0]["message"]
            except Exception as e:  # noqa: BLE001
                last = e
                time.sleep(2 ** attempt)
        raise RuntimeError(f"API 调用失败：{last}")


class MockClient:
    """离线自测：不调 API，按固定模式产出一条用户消息和一段带工具的回答。"""

    def __init__(self):
        self._n = 0

    def chat(self, model, messages, tools=None, temperature=0.9, max_retries=3,
             max_tokens=None, tool_choice=None, thinking=None, reasoning_effort=None):
        self._n += 1
        last = messages[-1] if messages else {}
        # 教师第一轮：如果给了工具且还没有工具结果，发一个 run 调用
        if tools and last.get("role") == "user" and self._n % 3 != 0:
            return {
                "role": "assistant",
                "content": "",
                "reasoning_content": "用户的问题可以先用 shell 看一下环境再做。",
                "tool_calls": [{
                    "id": f"call_{self._n}",
                    "type": "function",
                    "function": {"name": "run", "arguments": json.dumps({"command": "echo mock-ok"})},
                }],
            }
        if last.get("role") == "tool":
            return {"role": "assistant", "content": "命令执行成功，输出是 mock-ok。",
                    "reasoning_content": f"工具返回：{last.get('content','')[:50]}"}
        if "模拟真实用户" in (messages[0].get("content", "") if messages else ""):
            return {"role": "assistant", "content": "你好，能帮我看看这个环境里有什么文件吗？"}
        return {"role": "assistant", "content": "这是模拟回答。", "reasoning_content": "简单回应。"}


# ---------------------------------------------------------------- search tool
SEARCH_BASE = os.getenv("DEEPSEEK_SEARCH_BASE", "https://api.deepseek.com").rstrip("/")
SEARCH_KEY = os.getenv("DEEPSEEK_SEARCH_API_KEY") or os.getenv("DEEPSEEK_API_KEY", "")


def _deepseek_search(query: str, count: int = 5):
    """DeepSeek 独立 Search API: POST /v1/tools/search。返回 results 列表。"""
    payload = {"query": query, "count": count, "need_content": False}
    last = None
    for attempt in range(3):
        try:
            r = requests.post(
                f"{SEARCH_BASE}/v1/tools/search",
                json=payload,
                headers={"Authorization": f"Bearer {SEARCH_KEY}",
                         "Content-Type": "application/json",
                         "User-Agent": "budian-sft/1.0"},
                timeout=60,
            )
        except requests.RequestException as e:
            last = f"网络错误：{e}"
            time.sleep(1 + attempt)
            continue
        if r.status_code == 200:
            try:
                return r.json().get("results") or []
            except ValueError:
                last = "响应不是合法 JSON"
                continue
        # 408 / 429 / 5xx 可重试；其余 4xx 不重试
        if r.status_code in (408, 429) or r.status_code >= 500:
            last = f"HTTP {r.status_code}: {r.text[:160]}"
            time.sleep(2 ** attempt)
            continue
        raise RuntimeError(f"HTTP {r.status_code}: {r.text[:300]}")
    raise RuntimeError(last or "搜索失败")


def make_search_tool():
    """返回 (schema, handler)。DeepSeek 独立 Search API，空结果如实返回。"""
    schema = {
        "type": "function",
        "function": {
            "name": "search",
            "description": "搜索网页，返回若干条标题、链接和摘要。一次只传一个最关键的查询；结果不够再发起下一次搜索。",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    }

    def handler(query: str) -> str:
        q = (query or "").strip()
        if not q:
            return json.dumps({"query": q, "results": [], "note": "查询为空"}, ensure_ascii=False)
        if not SEARCH_KEY:
            return json.dumps({"query": q, "results": [],
                               "error": "搜索服务未配置 API key"}, ensure_ascii=False)
        try:
            results = _deepseek_search(q[:10000], 3)
        except Exception as e:  # noqa: BLE001
            return json.dumps({"query": q, "results": [],
                               "error": f"搜索请求失败：{e}；请如实告知用户搜索没有成功"},
                              ensure_ascii=False)
        if not results:
            return json.dumps({"query": q, "results": [],
                               "note": "搜索没有返回结果；请如实告知用户未找到，不要编造。"},
                              ensure_ascii=False)
        out = []
        for x in results[:3]:
            item = {
                "title": x.get("title") or "",
                "url": x.get("url") or "",
                "snippet": (x.get("snippet") or "")[:180],
                "summary": (x.get("summary") or "")[:280],
            }
            if x.get("date"):
                item["date"] = x.get("date")
            if x.get("site_name"):
                item["site_name"] = x.get("site_name")
            out.append(item)
        return json.dumps({"query": q, "results": out}, ensure_ascii=False)

    return schema, handler


# ---------------------------------------------------------------- helpers
def msg_text(m: dict) -> str:
    parts = [m.get("content") or "", m.get("reasoning_content") or ""]
    if m.get("tool_calls"):
        parts.append(json.dumps(m["tool_calls"], ensure_ascii=False))
    return "\n".join(p for p in parts if p)


def transcript_tokens(messages: list[dict]) -> int:
    return sum(count_tokens(msg_text(m)) for m in messages)


def flatten_transcript(messages: list[dict]) -> str:
    lines = []
    for m in messages:
        role = m.get("role")
        if role == "user":
            lines.append(f"用户：{m.get('content','')}")
        elif role == "assistant":
            c = m.get("content") or ""
            lines.append(f"助手：{c}")
            for tc in m.get("tool_calls") or []:
                fn = tc.get("function", {})
                lines.append(f"[工具调用] {fn.get('name')}({fn.get('arguments')})")
        elif role == "tool":
            lines.append(f"[工具结果] {m.get('content','')[:800]}")
    return "\n".join(lines)


def gen_user(client, seed, transcript, model=USER_MODEL, session_id=None):
    sys_prompt = USER_SIM_SYSTEM.format(seed=_seed_desc(seed))
    hist = flatten_transcript(transcript) or "（还没有对话，这是第一句话）"
    msgs = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": f"已有对话：\n{hist}\n\n请生成下一条用户消息，只输出消息本身。"},
    ]
    resp = client.chat(model, msgs, temperature=1.0, max_tokens=256,
                       thinking={"type": "disabled"}, session_id=session_id)
    return (resp.get("content") or "").strip()


def execute_tool(name, args, sandbox, search_handler):
    try:
        if name == "view":
            return sandbox.view(args["path"])
        if name == "write":
            return sandbox.write(args["path"], args["content"])
        if name == "edit":
            return sandbox.edit(args["path"], args["old"], args["new"], args.get("all", False))
        if name == "run":
            r = sandbox.run(args["command"], int(args.get("timeout", sb.DEFAULT_TIMEOUT)))
            s = f"exit_code={r['exit_code']}\nstdout:\n{r['stdout']}"
            if r["stderr"]:
                s += f"\nstderr:\n{r['stderr']}"
            return s
        if name == "search":
            return search_handler(args["query"])
        return f"未知工具：{name}"
    except Exception as e:  # noqa: BLE001
        return f"工具执行出错：{e}"


NUDGE_NO_TOOLS = {"role": "user",
                   "content": "请直接用文字总结你目前的进展和结果，给出最终答复，不要再调用任何工具。"}

_FAKE_TOOL_MARKERS = ("<｜DSML｜ calls>", "<tool_call", "<|tool_call|>", "```xml\n<")


def _final_answer(client, messages, session_id=None, max_tokens=4096):
    """生成不带工具的最终回答；content 为空或被截断时降低思考强度重试，保证有正文。"""
    msgs = list(messages) + [NUDGE_NO_TOOLS]
    attempts = [
        ({"type": "enabled"}, "high", max_tokens),
        ({"type": "disabled"}, None, 2048),
        ({"type": "disabled"}, None, 2048),
        ({"type": "disabled"}, None, 2048),
        ({"type": "disabled"}, None, 2048),
    ]
    fallback = {"role": "assistant", "content": ""}
    for thinking, effort, mt in attempts:
        resp = client.chat(TEACHER_MODEL, msgs, tools=None, temperature=0.7,
                           max_tokens=mt, thinking=thinking, reasoning_effort=effort,
                           tool_choice="none", session_id=session_id)
        c = (resp.get("content") or "").strip()
        if c and not any(mark in c for mark in _FAKE_TOOL_MARKERS):
            am = {"role": "assistant", "content": c}
            if resp.get("reasoning_content"):
                am["reasoning_content"] = resp["reasoning_content"]
            return am
        fallback = {"role": "assistant", "content": c}
    return fallback


def teacher_turn(client, seed, transcript, sandbox, search_handler, model=TEACHER_MODEL,
                 session_id=None, target=None):
    """执行一个完整教师轮次：可能有多次工具调用，直到最终回答。返回新增的 messages。"""
    messages = list(transcript)
    tools = None
    cat = seed.get("category")
    if cat == "agent_linux":
        tools = sb.tool_schemas()
    elif cat == "agent_search":
        tools = [search_handler[0]]
    added = []
    seen = {}
    budget_cap = int(target) if target else None
    non_agent_tool_calls = 0
    for _ in range(MAX_TOOL_STEPS):
        if budget_cap and transcript_tokens(messages) >= budget_cap:
            break
        resp = client.chat(model, messages, tools=tools, temperature=0.7,
                           max_tokens=PER_TURN_MAX,
                           thinking={"type": "enabled"},
                           reasoning_effort=TEACHER_EFFORT,
                           tool_choice="none" if tools is None else None,
                           session_id=session_id)
        if resp.get("tool_calls") and tools is None:
            # 没有提供工具的会话里模型却发了 tool_calls：丢弃并重试一次
            non_agent_tool_calls += 1
            if non_agent_tool_calls <= 2:
                continue
            am = _final_answer(client, messages, session_id=session_id)
            added.append(am)
            break
        am = {"role": "assistant", "content": resp.get("content") or ""}
        if resp.get("reasoning_content"):
            am["reasoning_content"] = resp["reasoning_content"]
        if resp.get("tool_calls"):
            # 同一调用重复 3 次以上视为困住，收尾
            stuck = False
            for tc in resp["tool_calls"]:
                fn = tc.get("function", {})
                key = (fn.get("name"), fn.get("arguments"))
                seen[key] = seen.get(key, 0) + 1
                if seen[key] > 2:
                    stuck = True
            if stuck:
                break
            am["tool_calls"] = resp["tool_calls"]
            added.append(am)
            messages.append(am)
            for tc in resp["tool_calls"]:
                fn = tc.get("function", {})
                raw = fn.get("arguments") or "{}"
                try:
                    args = json.loads(raw)
                    obs = execute_tool(fn.get("name"), args, sandbox, search_handler[1])
                except json.JSONDecodeError as e:
                    obs = f"工具参数不是合法 JSON：{e}；原始参数：{raw[:200]}"
                tm = {"role": "tool", "tool_call_id": tc.get("id"), "content": obs}
                added.append(tm)
                messages.append(tm)
            continue
        added.append(am)
        break
    # 收尾：保证样本以非空正文的 assistant 结束
    if not added or added[-1].get("role") != "assistant" or added[-1].get("tool_calls"):
        added.append(_final_answer(client, messages, session_id=session_id))
    elif not (added[-1].get("content") or "").strip():
        added[-1] = _final_answer(client, messages, session_id=session_id)
    return added


# ---------------------------------------------------------------- fixture
FIXTURE_PROMPT = """你在为一个 Linux 沙箱任务准备初始文件。根据下面的任务种子，生成 /work 下应有的初始文件。

只输出一个 JSON 对象，不要解释，不要 markdown 代码块：
{{"files": {{"相对路径": "文件内容", ...}}}}

规则：
- 路径相对 /work，例如 "docs/a.txt" 或 "data.csv"；不要以 / 开头，不要用 ..
- 只要任务提到 /work 里已有的文件、目录或数据（要查找、统计、处理、修复、备份、比较等），就必须创建符合描述的初始文件（具体文件名 + 合理内容）；这种情况返回空会被判错
- 如果任务本身就是让助手“新建/创建”某个文件或目录，不要提前创建那个文件（不要抢任务）
- 只有任务完全不依赖已有数据（例如“帮我写一个脚本并运行”）时，才返回 {{"files": {{}}}}
- 文件 1~6 个，内容真实、简短（每个不超过 1500 字符）
- 文件名、数量和内容要与任务描述一致（例如任务说“文件名带空格”，就创建带空格的文件）
- 不要创建目录条目，目录会自动创建

任务种子：
{seed_text}
"""


def provision_fixture(client, seed, sandbox):
    """在沙箱 /work 里准备初始文件；返回 {path: size}。失败则返回 {}。"""
    if sandbox is None:
        return {}
    try:
        prompt = FIXTURE_PROMPT.format(seed_text=_seed_desc(seed))
        resp = client.chat(TEACHER_MODEL, [{"role": "user", "content": prompt}],
                           temperature=0.7, max_tokens=2048,
                           thinking={"type": "disabled"}, session_id=new_session_id())
        txt = (resp.get("content") or "").strip()
        txt = re.sub(r"^```(?:json)?\s*|\s*```$", "", txt, flags=re.M).strip()
        m = re.search(r"\{.*\}", txt, re.S)
        if not m:
            return {}
        try:
            data = json.loads(m.group(0))
        except json.JSONDecodeError:
            data = json.loads(m.group(0), strict=False)
        files = data.get("files") or {}
        if not isinstance(files, dict):
            return {}
        out = {}
        for rel, content in files.items():
            if not isinstance(rel, str) or not isinstance(content, str):
                continue
            rel = rel.strip().lstrip("/")
            if rel.startswith("work/"):
                rel = rel[5:]
            if not rel or ".." in rel.split("/"):
                continue
            content = content[:1500]
            sandbox.write(rel, content)
            out[rel] = len(content)
        return out
    except Exception:
        return {}


# ---------------------------------------------------------------- sample loop
def generate_sample(seed, client, search_tool):
    bucket = seed.get("context_length") or seed.get("bucket", "4K")
    target = BUCKET_TOKENS.get(bucket, 4096)
    sandbox = None
    fixture = {}
    if seed.get("category") == "agent_linux":
        sandbox = sb.Sandbox()
        fixture = provision_fixture(client, seed, sandbox)
    transcript: list[dict] = [{"role": "system", "content": SYSTEM_PROMPT}]
    session_id = new_session_id()
    turns = 0
    try:
        while turns < MAX_TURNS:
            if transcript:
                used = transcript_tokens(transcript)
                if target - used < NEED_NEW_TURN:
                    break
            user_msg = gen_user(client, seed, transcript, session_id=session_id)
            if not user_msg:
                break
            transcript.append({"role": "user", "content": user_msg})
            turns += 1
            added = teacher_turn(client, seed, transcript, sandbox, search_tool,
                                 session_id=session_id, target=target)
            transcript.extend(added)
            if not added:
                break
        if seed.get("category", "").startswith("agent") and \
                not any(m.get("tool_calls") for m in transcript):
            raise RuntimeError("agent sample 没有发生任何工具调用")
        final_tokens = transcript_tokens(transcript)
        return {
            "id": seed["id"],
            "category": seed.get("category"),
            "lang": seed.get("lang"),
            "style": seed.get("style"),
            "context_length": bucket,
            "target_tokens": target,
            "final_tokens": final_tokens,
            "turns": turns,
            "messages": transcript,
            "fixture_files": fixture,
            "seed": seed,
        }
    finally:
        if sandbox is not None:
            sandbox.close()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--seeds", default=str(HERE / "seeds.jsonl"))
    ap.add_argument("--out", default=str(HERE / "out.jsonl"))
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--mock", action="store_true")
    ap.add_argument("--workers", type=int, default=1)
    args = ap.parse_args()

    seeds = [json.loads(line) for line in Path(args.seeds).read_text().splitlines() if line.strip()]
    # 断点续跑：跳过已有 id
    done = set()
    outp = Path(args.out)
    if outp.exists():
        for line in outp.read_text().splitlines():
            try:
                done.add(json.loads(line)["id"])
            except Exception:
                pass
    todo = [s for s in seeds if s["id"] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f"seeds={len(seeds)} done={len(done)} todo={len(todo)} mock={args.mock} provider={PROVIDER} model={TEACHER_MODEL}")

    if not sb.TEMPLATE.exists():
        sb.build_template()
    client = MockClient() if args.mock else ChatClient()
    search_tool = make_search_tool()
    lock = threading.Lock()

    def work(seed):
        try:
            sample = generate_sample(seed, client, search_tool)
            with lock:
                with outp.open("a") as f:
                    f.write(json.dumps(sample, ensure_ascii=False) + "\n")
            print(f"OK {seed['id']} tokens={sample['final_tokens']} turns={sample['turns']}")
        except Exception as e:  # noqa: BLE001
            print(f"FAIL {seed['id']}: {e}", file=sys.stderr)

    if args.workers <= 1:
        for s in todo:
            work(s)
    else:
        import concurrent.futures as cf
        with cf.ThreadPoolExecutor(max_workers=args.workers) as ex:
            list(ex.map(work, todo))
    report_usage(args.out)


if __name__ == "__main__":
    main()
