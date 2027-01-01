#!/usr/bin/env python3
"""跨语言短样本生成器：英文推理(CoT) + 与用户同语言的回答；每条 assistant 输出 <=1000 字符。
种子来自 make_xlang_seeds.py；可断点续跑（跳过 out 中已有 id）。
"""
import argparse, json, random, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import runner as R

SYS = (HERE / 'system_prompt.md').read_text()
MAX_CHARS = 1000

def cjk(s):
    return sum(1 for c in s if '\u4e00' <= c <= '\u9fff')

def latin(s):
    return sum(1 for c in s if ('a' <= c <= 'z') or ('A' <= c <= 'Z'))

def norm_ws(s):
    return re.sub(r'\s+', ' ', s).strip()

def extract_json(txt):
    txt = txt.strip()
    txt = re.sub(r'^```(?:json)?\s*', '', txt)
    txt = re.sub(r'\s*```$', '', txt)
    try:
        return json.loads(txt)
    except Exception:
        a = txt.find('['); b = txt.rfind(']')
        if a >= 0 and b > a:
            return json.loads(txt[a:b+1])
        raise

def validate_one(item, seed):
    """返回 (msgs, err) ; msgs 为 [user, assistant(reasoning/content)...] """
    if not isinstance(item, dict):
        return None, 'not dict'
    msgs = item.get('messages')
    if not isinstance(msgs, list) or not msgs:
        return None, 'no messages'
    turns = int(seed.get('turns', 1))
    if len(msgs) != turns * 2:
        return None, f'turn count {len(msgs)} != {turns*2}'
    out = []
    lang = seed.get('lang', 'zh')
    for k, m in enumerate(msgs):
        if not isinstance(m, dict):
            return None, 'bad msg'
        if k % 2 == 0:
            if m.get('role') != 'user':
                return None, 'role user expected'
            c = m.get('content')
            if not isinstance(c, str) or not c.strip():
                return None, 'empty user'
            out.append({'role': 'user', 'content': c.strip()})
        else:
            if m.get('role') != 'assistant':
                return None, 'role assistant expected'
            c = m.get('content'); r = m.get('reasoning')
            if not isinstance(c, str) or not isinstance(r, str) or not c.strip() or not r.strip():
                return None, 'empty assistant/reasoning'
            c = c.strip(); r = r.strip()
            if len(r) + len(c) > MAX_CHARS:
                return None, f'len {len(r)+len(c)} > {MAX_CHARS}'
            if cjk(r) > max(20, len(r) * 0.25):
                return None, 'reasoning not English'
            if lang == 'zh':
                if cjk(c) < 2:
                    return None, 'answer not Chinese'
            elif lang == 'en':
                if latin(c) < max(3, len(c) * 0.35):
                    return None, 'answer not English'
            else:
                if cjk(c) < 2:
                    return None, 'mixed answer lacks Chinese'
            out.append({'role': 'assistant', 'content': c, 'reasoning_content': r})
    return out, None

def seed_desc(seed):
    return (f"id: {seed['id']}\ncategory: {seed.get('category')}\n"
            f"topic: {seed.get('topic_zh')} / {seed.get('topic_en')}\n"
            f"lang: {seed.get('lang')} (zh=Chinese, en=English, mixed=Chinese with some English)\n"
            f"style: {seed.get('style')}\nturns: {seed.get('turns', 1)}\n"
            f"scenario (Chinese): {seed.get('hint')}")

PROMPT = """You are generating short supervised fine-tuning conversations for a small assistant called budian-mini (developed by budianai).

For EACH seed below, write one natural, complete conversation. Requirements:
- User messages: natural and short; language matches the seed lang (zh=Chinese, en=English, mixed=Chinese with some English words).
- Assistant final answer (content): SAME language as the user's message (zh -> Chinese; en -> English; mixed -> Chinese with occasional English).
- Assistant reasoning (reasoning): MUST be in ENGLISH — a genuine, concise chain-of-thought written in FIRST PERSON, as the assistant thinking through the request before answering. It should do real work: restate what the user actually needs, recall/verify the key facts or steps, check constraints or common pitfalls, and decide how to word the answer. 1-4 short sentences in English (roughly 80-350 characters). Do NOT write meta-descriptions like "The user is asking..." or just label the topic/style; show actual reasoning.
- Hard length limit: for EACH assistant turn, len(reasoning) + len(content) <= 1000 characters total (aim for 300-800; this is a real hard cap).
- If a seed says turns=N, write exactly N user-assistant exchanges (2*N messages) starting with user and ending with assistant.
- Diversity: match the seed's topic/style/scenario; don't reuse the same opening across seeds; avoid repetitive phrasing.
- Do NOT mention seeds, datasets, prompts, or that this is synthetic data.
- For refusal/sensitive seeds, behave safely and supportively.

Output ONLY a JSON array with one object per seed, in the same order as the input seeds:
[{{"id":"x00001","messages":[{{"role":"user","content":"..."}},{{"role":"assistant","reasoning":"...","content":"..."}}]}}]

Seeds:
{seed_block}
"""

def _call(client, seeds, max_tokens=8192):
    seed_block = '\n\n'.join(seed_desc(s) for s in seeds)
    prompt = PROMPT.format(seed_block=seed_block)
    resp = client.chat(R.TEACHER_MODEL, [{'role': 'user', 'content': prompt}],
                       temperature=1.0, max_tokens=max_tokens, session_id=R.new_session_id())
    txt = resp.get('content') or ''
    return extract_json(txt)

def make_row(seed, conv):
    tokens = R.count_tokens(json.dumps(conv, ensure_ascii=False))
    messages = [{'role': 'system', 'content': SYS}] + conv
    return {'id': seed['id'], 'category': seed.get('category'), 'lang': seed.get('lang'),
            'style': seed.get('style'), 'context_length': '4K', 'target_tokens': 4096,
            'final_tokens': tokens, 'turns': int(seed.get('turns', 1)), 'messages': messages,
            'cot_lang': 'en', 'seed': seed, 'images': []}

def gen_batch(client, batch):
    """batch: list of seeds (<=4). 返回 (rows, fails[(seed, err)])"""
    try:
        arr = _call(client, batch)
    except Exception as e:  # noqa: BLE001
        return [], [(s, f'call/json fail: {e}') for s in batch]
    if isinstance(arr, dict) and 'samples' in arr:
        arr = arr['samples']
    if not isinstance(arr, list):
        return [], [(s, 'not list') for s in batch]
    by_id = {}
    for it in arr:
        if isinstance(it, dict) and it.get('id'):
            by_id[it['id']] = it
    rows, fails = [], []
    # 按顺序匹配；若 id 缺失按位置兜底
    for k, s in enumerate(batch):
        it = by_id.get(s['id'])
        if it is None and k < len(arr):
            it = arr[k]
        conv, err = validate_one(it, s) if it is not None else (None, 'missing')
        if err:
            fails.append((s, err))
        else:
            rows.append(make_row(s, conv))
    return rows, fails

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--seeds', default=str(HERE / 'xlang_seeds.jsonl'))
    ap.add_argument('--out', default=str(HERE / 'out.xlang.jsonl'))
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--batch', type=int, default=4)
    ap.add_argument('--limit', type=int, default=0)
    args = ap.parse_args()

    seeds = [json.loads(l) for l in Path(args.seeds).read_text().splitlines() if l.strip()]
    seeds = [s for s in seeds if s.get('split') != 'val']
    outp = Path(args.out)
    done = set()
    if outp.exists():
        for line in outp.read_text().splitlines():
            try:
                done.add(json.loads(line)['id'])
            except Exception:
                pass
    todo = [s for s in seeds if s['id'] not in done]
    if args.limit:
        todo = todo[:args.limit]
    print(f'seeds={len(seeds)} done={len(done)} todo={len(todo)} workers={args.workers} batch={args.batch}', flush=True)

    rnd = random.Random(12345)
    rnd.shuffle(todo)
    batches = [todo[i:i + args.batch] for i in range(0, len(todo), args.batch)]
    client = R.ChatClient()
    lock = threading.Lock()
    fails_total = 0
    t0 = time.time()

    def do_batch(batch):
        nonlocal fails_total
        rows, fails = gen_batch(client, batch)
        # 失败的单条再单独重试一次
        for s, err in fails:
            r2, f2 = gen_batch(client, [s])
            rows.extend(r2)
            if not r2:
                with lock:
                    fails_total += 1
                print(f'FAIL {s["id"]}: {err} / {f2[0][1] if f2 else "?"}', flush=True)
        with lock:
            with outp.open('a') as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')
            done_n = len(rows)
        print(f'batch {len(batch)} ok={done_n} fails={len(fails)} elapsed={time.time()-t0:.0f}s', flush=True)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        list(ex.map(do_batch, batches))
    R.report_usage(outp)

if __name__ == '__main__':
    main()
