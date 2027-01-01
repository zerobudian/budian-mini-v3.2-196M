#!/usr/bin/env python3
"""把两份开源通用 SFT（Apache-2.0）转成我们的消息格式，输出 sft10k/open_sft.jsonl。
- llamafactory/alpaca_gpt4_zh: 中文指令 3500 条
- HuggingFaceTB/smoltalk (all/train): 英文 2500 条
统一 system 提示（system_prompt.md）；过滤超长、身份冲突、明显拒绝、重复；各 5% 进 val。
"""
import json, random, re, sys
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT / '..' / 'mm-pretrain-345m' / 'budian-mini-v2' / 'tokenizer'))
import importlib.util
spec = importlib.util.spec_from_file_location('codec', ROOT / '..' / 'mm-pretrain-345m' / 'budian-mini-v2' / 'tokenizer' / 'codec.py')
codec_mod = importlib.util.module_from_spec(spec); spec.loader.exec_module(codec_mod)
Codec = codec_mod.Codec
codec = Codec()

SYSTEM = (ROOT / 'system_prompt.md').read_text().strip()
BAD = ['as an AI', 'as a language model', 'As an AI', 'As a language model', 'I am an AI', "I'm an AI",
       'I am a language model', "I'm a language model", 'ChatGPT', 'OpenAI', 'Claude', 'Anthropic',
       'Gemini', '我是AI', '作为AI', '作为一个AI', '作为一个人工智能', '我是人工智能', '通义千问',
       '文心一言', 'Kimi', 'DeepSeek', '豆包']
BAD_RE = re.compile('|'.join(re.escape(x) for x in BAD))
REFUSE_RE = re.compile(r'^(抱歉|对不起|很抱歉|I\'m sorry|I am sorry|Sorry|I cannot|I can\'t|I won\'t|I will not)', re.I)

def norm(s):
    return re.sub(r'\s+', ' ', s).strip().lower()

def bad_assistant(a):
    if REFUSE_RE.search(a) and len(a) < 400:
        return True
    return bool(BAD_RE.search(a))

def tok_len(msgs):
    ids, _ = codec.chat(msgs)
    return len(ids)

def finish(cands, zh, n, n_val, out, tag):
    """cands: list of (messages, meta). Deterministic shuffle, tokenize, take n."""
    rnd = random.Random(20270101 if zh else 20270102)
    rnd.shuffle(cands)
    taken = []
    seen = set()
    tried = 0
    short = 0
    for msgs, meta in cands:
        tried += 1
        key = norm(msgs[1]['content'])
        if not key or key in seen:
            continue
        chars = sum(len(m['content']) for m in msgs)
        if chars > 14000:
            continue
        try:
            ntok = tok_len(msgs)
        except Exception:
            continue
        if ntok > 3800 or ntok < 40:
            short += 1
            continue
        seen.add(key)
        taken.append((msgs, meta, ntok))
        if len(taken) >= n:
            break
    print(tag, 'tried', tried, 'took', len(taken), 'short', short, 'eligible_seen', len(seen), flush=True)
    if len(taken) < n:
        raise SystemExit(f'{tag} not enough: {len(taken)} < {n}')
    rnd2 = random.Random(20270101 if zh else 20270102)
    val_idx = set(rnd2.sample(range(len(taken)), n_val))
    rows = []
    base = len(out)
    for i, (msgs, meta, ntok) in enumerate(taken):
        rid = f'o{base + i + 1:04d}'
        rows.append({
            'id': rid, 'category': 'general_open', 'lang': 'zh' if zh else 'en', 'style': 'open',
            'context_length': '4K', 'target_tokens': 4096, 'final_tokens': ntok,
            'turns': sum(1 for m in msgs if m['role'] == 'assistant'),
            'messages': msgs, 'seed': meta, 'images': [],
            'split': 'val' if i in val_idx else 'train',
            'source': meta['source'], 'license': 'Apache-2.0',
        })
    out.extend(rows)
    return out

def main():
    out = []
    # ---- Alpaca zh ----
    raw = json.loads((ROOT / 'open_src' / 'alpaca_gpt4_data_zh.json').read_text())
    print('alpaca raw', len(raw))
    cands = []
    for i, r in enumerate(raw):
        ins = (r.get('instruction') or '').strip()
        inp = (r.get('input') or '').strip()
        ans = (r.get('output') or '').strip()
        if not ins or not ans:
            continue
        if len(ins) > 2500 or len(ans) > 6000:
            continue
        user = ins if not inp else ins + '\n\n' + inp
        if bad_assistant(ans):
            continue
        msgs = [{'role': 'system', 'content': SYSTEM}, {'role': 'user', 'content': user},
                {'role': 'assistant', 'content': ans}]
        cands.append((msgs, {'source': 'llamafactory/alpaca_gpt4_zh', 'original_index': i}))
    print('alpaca candidates', len(cands))
    out = finish(cands, True, 3500, 175, out, 'alpaca_zh')

    # ---- SmolTalk en ----
    cands = []
    raw = [json.loads(l) for l in (ROOT / 'open_src' / 'smoltalk_raw.jsonl').open()]
    for i, r in enumerate(raw):
        m0 = r.get('messages') or []
        if not m0:
            continue
        if any(m.get('role') not in ('user', 'assistant') for m in m0 if m.get('role') != 'system'):
            continue
        msgs = []
        ok = True
        for m in m0:
            if m['role'] == 'system':
                continue
            c = m.get('content')
            if not isinstance(c, str) or not c.strip():
                ok = False; break
            msgs.append({'role': m['role'], 'content': c.strip()})
        if not ok or not msgs:
            continue
        if msgs[0]['role'] != 'user' or msgs[-1]['role'] != 'assistant':
            continue
        if any(msgs[k]['role'] != ('user' if k % 2 == 0 else 'assistant') for k in range(len(msgs))):
            continue
        if any(bad_assistant(m['content']) for m in msgs if m['role'] == 'assistant'):
            continue
        if any(len(m['content']) > 6000 for m in msgs):
            continue
        full = [{'role': 'system', 'content': SYSTEM}] + msgs
        cands.append((full, {'source': 'HuggingFaceTB/smoltalk' + ':' + r.get('source', ''),
                             'original_index': i}))
    print('smoltalk candidates', len(cands))
    out = finish(cands, False, 2500, 125, out, 'smoltalk_en')

    with open(ROOT / 'sft10k' / 'open_sft.jsonl', 'w') as f:
        for r in out:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    print('wrote', len(out))
    print('split', Counter(r['split'] for r in out))
    print('source', Counter(r['source'].split(':')[0] for r in out).most_common())
    print('tokens max/avg', max(r['final_tokens'] for r in out),
          round(sum(r['final_tokens'] for r in out) / len(out)))

if __name__ == '__main__':
    main()
