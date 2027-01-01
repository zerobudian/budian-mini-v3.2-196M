#!/usr/bin/env python3
"""0.7 近重复去重：字符二元组 Jaccard 相似度 >= thresh 视为重复，保留先出现者。
相似文本 = 各轮 user.content + assistant.content + assistant.reasoning_content 去标点空白后的小写串。
"""
import re
from collections import defaultdict

_NON = re.compile(r'[^0-9a-z\u4e00-\u9fff]+')

def norm_text(s):
    return _NON.sub('', s.lower())

def bigrams(s):
    if len(s) < 2:
        return {s} if s else set()
    return {s[i:i+2] for i in range(len(s) - 1)}

def row_text(r):
    parts = []
    for m in r.get('messages', []):
        if m.get('role') == 'system':
            continue
        parts.append(m.get('content') or '')
        if m.get('reasoning_content'):
            parts.append(m['reasoning_content'])
    return ' '.join(parts)

def jaccard(a, b):
    if not a or not b:
        return 0.0
    return len(a & b) / len(a | b)

def _prefix_len(s):
    # 长度比>=0.69 时 Jaccard>=0.7 必满足 overlap>=0.7/1.7*(1+0.69)*max=0.696*max
    if s <= 0:
        return 0
    return max(1, s - int(0.69 * s) + 1)

def dedupe_rows(rows, thresh=0.7, label=''):
    """快速 0.7 近重复去重（前缀过滤生成候选 + 精确 Jaccard），与慢版结果等价。"""
    from collections import Counter as _C
    norm = [norm_text(row_text(r)) for r in rows]
    sets = [bigrams(t) for t in norm]
    freqs = _C()
    for b in sets:
        freqs.update(b)
    prefix_index = {}
    kept_sets = []
    kept_ids = []
    kept_idx = []
    seen_exact = {}
    dropped = {}
    stats = defaultdict(lambda: {'kept': 0, 'dropped': 0})
    for i, r in enumerate(rows):
        b = sets[i]; t = norm[i]
        cat = r.get('category', '?'); rid = r.get('id', '?')
        dup_of = None
        if t and t in seen_exact:
            dup_of = (seen_exact[t], 1.0, 'exact')
        elif b:
            toks = sorted(b, key=lambda g: (freqs[g], g))
            pl = _prefix_len(len(toks))
            cand = set()
            for g in toks[:pl]:
                lst = prefix_index.get(g)
                if lst:
                    cand.update(lst)
            for j in cand:
                bj = kept_sets[j]
                sim = jaccard(bj, b)
                if sim >= thresh:
                    dup_of = (kept_ids[j], sim, 'near')
                    break
        if dup_of:
            dropped[rid] = dup_of
            stats[cat]['dropped'] += 1
            continue
        j = len(kept_sets)
        kept_sets.append(b); kept_ids.append(rid); kept_idx.append(i)
        if t:
            seen_exact[t] = rid
        if b:
            toks = sorted(b, key=lambda g: (freqs[g], g))
            pl = _prefix_len(len(toks))
            for g in toks[:pl]:
                prefix_index.setdefault(g, []).append(j)
        stats[cat]['kept'] += 1
    kept = [rows[i] for i in kept_idx]
    return kept, dropped, dict(stats)

def rows_kept(rows, dropped):
    return [r for r in rows if r.get('id') not in dropped]

if __name__ == '__main__':
    import json, sys
    from pathlib import Path
    p = Path(sys.argv[1] if len(sys.argv) > 1 else 'out.xlang.jsonl')
    rows = [json.loads(l) for l in p.read_text().splitlines() if l.strip()]
    kept, dropped, stats = dedupe_rows(rows, 0.7)
    print('rows', len(rows), 'kept', len(kept), 'dropped', len(dropped))
    print('by category', stats)
    for k, v in list(dropped.items())[:10]:
        print('DROP', k, '~', v)
