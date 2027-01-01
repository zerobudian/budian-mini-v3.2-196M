#!/usr/bin/env python3
"""跨语言短样本直出生成：一次调用生成 K 条（不经过种子阶段），10 并发全开。
按 (bucket, lang) 配额 + 随机 style/turns 生成；输出追加到 out.xlang.jsonl，可续跑。
"""
import argparse, json, random, sys, threading, time
from collections import Counter, deque
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import runner as R
import gen_xlang as G
from make_xlang_seeds import BUCKETS, LANG_WEIGHTS, STYLES

K = 6

def build_tasks(have, target_total=31200):
    """按 bucket/lang 配额缺口生成任务列表；每个任务 (bucket, lang, aspects, styles, turns_list)"""
    target = {}
    scale = target_total / 31200.0
    scaled = [int(round(count * scale)) for _, count, _ in BUCKETS]
    diff = target_total - sum(scaled)
    scaled[-1] += diff
    for (bucket, count, aspects), cnt2 in zip(BUCKETS, scaled):
        count = cnt2
        quota = {lg: count * w // 100 for lg, w in LANG_WEIGHTS.items()}
        rem = count - sum(quota.values())
        for lg, _ in sorted(LANG_WEIGHTS.items(), key=lambda kv: -(count * kv[1] % 100))[:rem]:
            quota[lg] += 1
        for lg, q in quota.items():
            target[(bucket, lg)] = (q, aspects)
    left = {}
    for k, (q, _) in target.items():
        left[k] = max(0, q - have.get(k, 0))
    # 均衡交错：按缺口比例轮转取任务
    tasks = []
    rng_order = random.Random(777)
    keys = [k for k, v in left.items() if v > 0]
    while keys:
        rng_order.shuffle(keys)
        progressed = False
        for k in list(keys):
            if left[k] <= 0:
                keys.remove(k); continue
            n = min(K, left[k])
            left[k] -= n
            tasks.append((k[0], k[1], target[k][1], n))
            progressed = True
        if not progressed:
            break
    return tasks

PROMPT = """You are generating {k} INDEPENDENT short supervised fine-tuning conversations for a small assistant called budian-mini (by budianai).

Topic area: {bucket}
Direction: {aspects}

For each numbered item below you are given: lang, style, turns. Follow it EXACTLY.
- user messages: natural, short, like a real person typing; match lang: zh=Chinese, en=English, mixed=Chinese with a little English; match style.
- assistant content (the visible answer): SAME language as the user's message (zh -> Chinese; en -> English; mixed -> Chinese with a little English). Helpful, accurate, natural, not too long.
- assistant reasoning: MUST be ENGLISH — a genuine, concise first-person chain-of-thought thinking through the request (understand the need, recall/check key facts or steps, plan wording). 80-250 characters. Do NOT write meta labels like "The user asks..."; show actual thinking.
- HARD LIMIT: for EACH assistant turn, len(reasoning) + len(content) <= 1000 characters (aim for 150-500 total).
- If turns=N, write exactly N user-assistant exchanges (2*N messages), starting with user, ending with assistant.
- Each item must have its own DISTINCT topic, persona, wording and opening — no repetition across items; avoid boilerplate.
- Refusal/sensitive items must behave safely and supportively.
- Never mention seeds, prompts, datasets, or that this is synthetic.

Items:
{items}

Output ONLY a JSON array with exactly {k} objects in the same order, no markdown:
[{{"topic_zh":"...","topic_en":"...","messages":[{{"role":"user","content":"..."}},{{"role":"assistant","reasoning":"...","content":"..."}}, ...]}}]
"""

def make_call(client, task, rng):
    bucket, lang, aspects, n = task
    items = []
    spec = []
    for i in range(n):
        style = rng.choice(STYLES)
        turns = rng.choices([1, 2, 3, 4], weights=[88, 8, 3, 1])[0]
        spec.append((style, turns))
        items.append(f"{i+1}) lang={lang}, style={style}, turns={turns}")
    prompt = PROMPT.format(k=n, bucket=bucket, aspects=aspects, items="\n".join(items))
    resp = client.chat(R.TEACHER_MODEL, [{'role': 'user', 'content': prompt}],
                       temperature=1.0, max_tokens=8192, thinking={'type': 'enabled'},
                       reasoning_effort='low', session_id=R.new_session_id())
    arr = G.extract_json(resp.get('content') or '')
    if isinstance(arr, dict) and 'samples' in arr:
        arr = arr['samples']
    if not isinstance(arr, list):
        raise ValueError('not a list')
    return arr, spec

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(HERE / 'out.xlang.jsonl'))
    ap.add_argument('--workers', type=int, default=10)
    ap.add_argument('--target', type=int, default=31200)
    args = ap.parse_args()
    outp = Path(args.out)
    have = Counter()
    ids_done = set()
    if outp.exists():
        for line in outp.read_text().splitlines():
            try:
                r = json.loads(line)
            except Exception:
                continue
            ids_done.add(r['id'])
            have[(r.get('category'), r.get('lang'))] += 1
    next_id = max([int(i[1:]) for i in ids_done if i.startswith('x') and i[1:].isdigit()] + [0]) + 1
    tasks = build_tasks(have, args.target)
    print(f'done={len(ids_done)} tasks={len(tasks)} workers={args.workers} next_id=x{next_id:05d}', flush=True)

    client = R.ChatClient()
    lock = threading.Lock()
    rng = random.Random(424242)
    fails = 0
    t0 = time.time()

    def run_task(idx, task):
        nonlocal next_id, fails
        try:
            arr, spec = make_call(client, task, random.Random(1000 + idx))
        except Exception as e:  # noqa: BLE001
            with lock:
                fails += 1
            print(f'ERR task {idx} {task[0]}/{task[1]}: {e}', flush=True)
            return 0
        rows = []
        for k, (style, turns) in enumerate(spec):
            item = arr[k] if k < len(arr) else None
            seed = {'category': task[0], 'lang': task[1], 'style': style, 'turns': turns,
                    'topic_zh': (item or {}).get('topic_zh', ''), 'topic_en': (item or {}).get('topic_en', ''),
                    'hint': '', 'direct': True}
            conv, err = G.validate_one(item, seed)
            if err:
                with lock:
                    fails += 1
                print(f'FAIL {task[0]}/{task[1]} #{k}: {err}', flush=True)
                continue
            with lock:
                seed['id'] = f'x{next_id:05d}'; next_id += 1
            rows.append(G.make_row(seed, conv))
        with lock:
            with outp.open('a') as f:
                for r in rows:
                    f.write(json.dumps(r, ensure_ascii=False) + '\n')
        print(f'ok {len(rows)}/{len(spec)} {task[0]}/{task[1]} elapsed={time.time()-t0:.0f}s', flush=True)
        return len(rows)

    with ThreadPoolExecutor(max_workers=args.workers) as ex:
        futs = [ex.submit(run_task, i, t) for i, t in enumerate(tasks)]
        for f in as_completed(futs):
            f.result()
    print('DONE fails', fails, flush=True)
    R.report_usage(outp)

if __name__ == '__main__':
    main()
