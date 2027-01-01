#!/usr/bin/env python3
"""独立校验 sft_snapshot15 产物。"""
import json, sys
from collections import Counter
from pathlib import Path
sys.path.insert(0, '/root/workspace/budian-sft-data')
import build_sft_snapshot as B

D = Path(sys.argv[1] if len(sys.argv) > 1 else '/root/workspace/budian-sft-data/sft_snapshot15')
SYS = (Path('/root/workspace/budian-sft-data') / 'system_prompt.md').read_text()
rows = [json.loads(l) for l in (D / 'sft.jsonl').open() if l.strip()]
stats = json.loads((D / 'stats.json').read_text())
errs = []
ids = [r['id'] for r in rows]
if len(ids) != len(set(ids)): errs.append('duplicate ids')
for r in rows:
    m = r.get('messages') or []
    if not m or m[0].get('role') != 'system' or m[0].get('content') != SYS:
        errs.append(f"{r['id']}: bad system")
    if r.get('split') not in ('train', 'val'):
        errs.append(f"{r['id']}: bad split {r.get('split')}")
    for p in r.get('images', []):
        if not (D / p).is_file(): errs.append(f"{r['id']}: missing image {p}")
    if str(r['id']).startswith('x'):
        e = B.validate_xlang(r)
        if e: errs.append(f"{r['id']}: {e}")
# pieces
piece_counts = {}
for name in ('text_gen.jsonl', 'xlang.jsonl', 'open_sft.jsonl', 'vision_sft.jsonl'):
    n = sum(1 for l in (D / name).open() if l.strip()); piece_counts[name] = n
    if n != stats['pieces'][name]: errs.append(f'{name}: {n} != stats {stats["pieces"][name]}')
if sum(piece_counts.values()) != len(rows): errs.append('pieces do not sum to sft.jsonl')
imgs_in_dir = sum(1 for _ in (D / 'images').iterdir())
print('rows', len(rows), 'splits', dict(Counter(r['split'] for r in rows)))
print('pieces', piece_counts, 'images_in_dir', imgs_in_dir)
print('sys_len', len(SYS), 'categories', dict(Counter(r['category'] for r in rows)))
if errs:
    print('ERRORS', len(errs), errs[:10]); sys.exit(1)
print('VERIFY OK')
