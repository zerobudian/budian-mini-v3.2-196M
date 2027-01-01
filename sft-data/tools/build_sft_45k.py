#!/usr/bin/env python3
"""组装最终 45,000 条：文本自产长 4000 + 跨语言短 31200 + 开源通用 6000 + 视觉 3800。
输出 sft45k/：sft.jsonl、text_gen.jsonl、xlang.jsonl、open_sft.jsonl、vision_sft.jsonl、images/。
"""
import json, random, shutil
from collections import Counter
from pathlib import Path

ROOT = Path('/root/workspace/budian-sft-data')
OLD = ROOT / 'sft400'
MID = ROOT / 'sft10k'
NEW = ROOT / 'sft45k'

def load(p):
    return [json.loads(l) for l in open(p) if l.strip()]

NEW.mkdir(exist_ok=True)
(NEW / 'images').mkdir(exist_ok=True)

# ---------- 1) 自产长文本 4000 ----------
text = load(ROOT / 'out.final.jsonl') + load(ROOT / 'out.extra3.jsonl')
assert len(text) == 4000, len(text)
old_splits = {r['id']: r['split'] for r in load(OLD / 'sft.jsonl') if not r.get('images')}
new_ids = [r['id'] for r in text if r['id'] not in old_splits]
assert len(new_ids) == 2550, len(new_ids)
rnd = random.Random(20270103)
val_new = set(rnd.sample(new_ids, 128))
text_rows = []
for r in text:
    row = dict(r); row['images'] = []
    row['split'] = old_splits.get(r['id']) or ('val' if r['id'] in val_new else 'train')
    text_rows.append(row)

# ---------- 2) 跨语言短样本 31200 ----------
xl = load(ROOT / 'out.xlang.jsonl')
assert len(xl) == 31200, len(xl)
assert [r['id'] for r in xl][0].startswith('x')
rnd = random.Random(20270105)
val_xl = set(rnd.sample([r['id'] for r in xl], 1560))
xl_rows = []
for r in xl:
    row = dict(r); row['images'] = []
    row['split'] = 'val' if r['id'] in val_xl else 'train'
    xl_rows.append(row)

# ---------- 3) 开源通用 6000 ----------
open_rows = load(MID / 'open_sft.jsonl')
assert len(open_rows) == 6000, len(open_rows)

# ---------- 4) 视觉 3800 ----------
vision = load(MID / 'vision_sft.jsonl')
assert len(vision) == 3750, len(vision)
vqa = [r for r in load(OLD / 'sft.jsonl') if r.get('category') == 'vqa']
assert len(vqa) == 50, len(vqa)
for src_dir, rows in ((MID, vision), (OLD, vqa)):
    for r in rows:
        for p in r['images']:
            src, dst = src_dir / p, NEW / p
            if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                shutil.copy2(src, dst)

rows = text_rows + xl_rows + open_rows + vision + vqa
assert len(rows) == 45000, len(rows)
assert len({r['id'] for r in rows}) == 45000

for name, rs in (('text_gen.jsonl', text_rows), ('xlang.jsonl', xl_rows),
                 ('open_sft.jsonl', open_rows), ('vision_sft.jsonl', vision)):
    with open(NEW / name, 'w') as f:
        for r in rs:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
with open(NEW / 'sft.jsonl', 'w') as f:
    for r in rows:
        f.write(json.dumps(r, ensure_ascii=False) + '\n')

imgs = list((NEW / 'images').glob('*'))
missing = [(r['id'], p) for r in rows for p in r.get('images', []) if not (NEW / p).exists()]
print('rows', len(rows), 'images', len(imgs), 'missing', len(missing))
print('category', dict(Counter(r['category'] for r in rows)))
print('split', dict(Counter(r['split'] for r in rows)))
print('lang', dict(Counter(r.get('lang', '?') for r in rows)))
print('text', len(text_rows), 'open', len(open_rows), 'vision', len(vision)+len(vqa), 'xlang', len(xl_rows))
