#!/usr/bin/env python3
"""把文本 4000（自产 1450+2550）+ 开源通用 6000 + 新视觉 3750 + 旧 VQA 50 组装成 sft10k/sft.jsonl（13800 条）。"""
import json, random, shutil
from collections import Counter
from pathlib import Path

ROOT = Path('/root/workspace/budian-sft-data')
OLD = ROOT / 'sft400'
NEW = ROOT / 'sft10k'

def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]

# ---- 文本 4000 ----
text = load(ROOT / 'out.final.jsonl') + load(ROOT / 'out.extra3.jsonl')
assert len(text) == 4000, len(text)
old_splits = {r['id']: r['split'] for r in load(OLD / 'sft.jsonl') if not r.get('images')}
new_ids = [r['id'] for r in text if r['id'] not in old_splits]
assert len(new_ids) == 2550, len(new_ids)
rnd = random.Random(20270103)
val_new = set(rnd.sample(new_ids, 128))
text_rows = []
for r in text:
    row = dict(r)
    row['images'] = []
    row['split'] = old_splits.get(r['id']) or ('val' if r['id'] in val_new else 'train')
    text_rows.append(row)

# ---- 旧 VQA 50 + 复制图片 ----
old_vqa = [r for r in load(OLD / 'sft.jsonl') if r.get('category') == 'vqa']
assert len(old_vqa) == 50
for r in old_vqa:
    for p in r['images']:
        src = OLD / p
        dst = NEW / p
        if not dst.exists() or dst.stat().st_size != src.stat().st_size:
            shutil.copy2(src, dst)

# ---- 新视觉 3750 ----
vision = load(NEW / 'vision_sft.jsonl')
assert len(vision) == 3750, len(vision)

rows = text_rows + load(NEW / 'open_sft.jsonl') + vision + old_vqa
assert len(rows) == 13800, len(rows)
ids = [r['id'] for r in rows]
assert len(set(ids)) == len(ids)

with open(NEW / 'text_gen.jsonl', 'w') as f:
    for r in text_rows:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')
with open(NEW / 'sft.jsonl', 'w') as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')

imgs = sorted(p for p in (NEW / 'images').glob('*'))
print('rows', len(rows))
print('category', dict(Counter(r['category'] for r in rows)))
print('split', dict(Counter(r['split'] for r in rows)))
print('lang', dict(Counter(r.get('lang', '?') for r in rows)))
print('text', len(text_rows), 'open', 6000, 'vision', len(vision), 'vqa', len(old_vqa))
print('images', len(imgs), 'missing', sum(1 for r in rows for p in r.get('images', []) if not (NEW / p).exists()))
