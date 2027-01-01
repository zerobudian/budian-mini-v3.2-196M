#!/usr/bin/env python3
"""校验 SFT 样本文件。用法: python3 validate.py out.full.jsonl [out.batch2.jsonl ...]"""
import json
import re
import sys
from collections import Counter, defaultdict

sysp = open("system_prompt.md").read()
ROOT = ""
LEAK_PAT = re.compile(r"/data/app/|libproot|io\.github\.ccch|DSH_GO_RUNTIME|/opt/dsh|/root/workspace")


def check(path):
    rows = [json.loads(l) for l in open(path) if l.strip()]
    print(f"==== {path}: {len(rows)} samples")
    ids = [r["id"] for r in rows]
    print("dup ids:", len(ids) - len(set(ids)))
    print("categories:", dict(Counter(r["category"] for r in rows)))
    print("buckets:", dict(Counter(r["context_length"] for r in rows)))
    print("lang:", dict(Counter(r["lang"] for r in rows)))
    bad_end = [r["id"] for r in rows if r["messages"][-1]["role"] != "assistant"]
    empty_end = [r["id"] for r in rows if r["messages"][-1]["role"] == "assistant"
                 and not (r["messages"][-1].get("content") or "").strip()]
    bad_start = [r["id"] for r in rows if r["messages"][0]["role"] != "system"
                 or r["messages"][0]["content"] != sysp]
    leak = [r["id"] for r in rows if LEAK_PAT.search(json.dumps(r, ensure_ascii=False))]
    fake_search = [r["id"] for r in rows if "fake search backend" in json.dumps(r, ensure_ascii=False)]
    print("bad_end:", len(bad_end), bad_end[:5])
    print("empty_end:", len(empty_end), empty_end[:5])
    print("bad_start/sys:", len(bad_start), bad_start[:5])
    print("host_leak:", len(leak), leak[:5])
    print("fake_search:", len(fake_search), fake_search[:5])

    def _ftt(c):
        return any(x in (c or "") for x in ("<｜DSML｜ calls>", "<tool_call", "<|tool_call|>", "<invoke "))

    fake_tool_text = [r["id"] for r in rows
                      if _ftt(r["messages"][-1].get("content") or "")
                      or any(_ftt(m.get("content") or "") for m in r["messages"][:-1]
                             if m.get("role") == "assistant")]
    print("fake_tool_text:", len(fake_tool_text), fake_tool_text[:5])
    tools = Counter()
    tool_samples = 0
    for r in rows:
        ts = 0
        for m in r["messages"]:
            for tc in m.get("tool_calls") or []:
                tools[tc["function"]["name"]] += 1
                ts += 1
        if ts:
            tool_samples += 1
        if r["category"].startswith("agent") and ts == 0:
            print("  NO TOOL CALLS:", r["id"])
        if not r["category"].startswith("agent") and ts:
            print("  UNEXPECTED TOOL CALLS:", r["id"])
    print("tools:", dict(tools), "samples_with_tools:", tool_samples)
    d = defaultdict(list)
    for r in rows:
        d[r["context_length"]].append(r["final_tokens"])
    for k in ["4K", "8K", "16K", "32K"]:
        if d[k]:
            v = d[k]
            print(f"  {k}: n={len(v)} min={min(v)} avg={round(sum(v)/len(v))} max={max(v)}")
    print("avg turns:", round(sum(r["turns"] for r in rows) / len(rows), 2))
    over = sum(1 for r in rows if r["final_tokens"] > 1.5 * r["target_tokens"])
    print("over 1.5x target:", over)
    return rows


def main():
    allrows = []
    for p in sys.argv[1:]:
        allrows += check(p)
    if len(sys.argv) > 2:
        print(f"==== COMBINED: {len(allrows)}")
        print("categories:", dict(Counter(r["category"] for r in allrows)))
        print("buckets:", dict(Counter(r["context_length"] for r in allrows)))
        print("dup ids:", len(allrows) - len({r["id"] for r in allrows}))


if __name__ == "__main__":
    main()
