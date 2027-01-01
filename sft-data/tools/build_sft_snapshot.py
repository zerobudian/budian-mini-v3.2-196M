#!/usr/bin/env python3
"""组装截至当前的 SFT 快照（可部分）：text(self) + xlang(partial) + open 6000 + vision 3800。
- 0.7 近重复去重（dedup_075）
- xlang 硬校验：<=1000 字符/助手轮、英文 CoT、system 一致
- 5% 验证集（已有 split 的沿用）
"""
import argparse, json, os, random, shutil, sys
from collections import Counter
from pathlib import Path

HERE = Path('/root/workspace/budian-sft-data')
OLD = HERE / 'sft400'
MID = HERE / 'sft10k'
sys.path.insert(0, str(HERE))
import dedup_075 as D

SYS = (HERE / 'system_prompt.md').read_text()  # 603 chars incl trailing \n

def load(p, safe=False):
    out = []
    for l in open(p):
        if not l.strip():
            continue
        try:
            out.append(json.loads(l))
        except Exception:
            if not safe:
                raise
    return out

def cjk(s):
    return sum(1 for c in s if '\u4e00' <= c <= '\u9fff')

def validate_xlang(r):
    if not str(r.get('id', '')).startswith('x'):
        return 'bad id'
    msgs = r.get('messages') or []
    if len(msgs) < 3 or msgs[0].get('role') != 'system' or msgs[0].get('content') != SYS:
        return 'bad system'
    if msgs[1].get('role') != 'user':
        return 'no user'
    nass = 0
    for m in msgs[1:]:
        if m.get('role') == 'user':
            if not (m.get('content') or '').strip():
                return 'empty user'
        elif m.get('role') == 'assistant':
            nass += 1
            rc = m.get('reasoning_content') or ''
            c = m.get('content') or ''
            if not rc.strip() or not c.strip():
                return 'empty assistant'
            if len(rc) + len(c) > 1000:
                return f'len {len(rc)+len(c)}'
            if cjk(rc) > max(20, len(rc) * 0.25):
                return 'reasoning not English'
        else:
            return 'bad role'
    if nass != int(r.get('turns', 0)):
        return 'turns mismatch'
    if msgs[-1].get('role') != 'assistant':
        return 'not ending with assistant'
    return None

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default=str(HERE / 'sft15'))
    ap.add_argument('--xlang', default=str(HERE / 'out.xlang.jsonl'))
    ap.add_argument('--thresh', type=float, default=0.7)
    ap.add_argument('--no-dedupe', action='store_true')
    ap.add_argument('--max-total', type=int, default=0,
                    help='>0 时若去重后超过该总数，优先从 open_sft 按 source×split 等比裁剪')
    ap.add_argument('--trim-seed', default='20270101')
    args = ap.parse_args()
    NEW = Path(args.out); NEW.mkdir(parents=True, exist_ok=True)
    (NEW / 'images').mkdir(exist_ok=True)

    # ---------- text (self) ----------
    old_splits = {r['id']: r['split'] for r in load(OLD / 'sft.jsonl') if not r.get('images')}
    text_src = load(HERE / 'out.final.jsonl')
    if (HERE / 'out.extra3.jsonl').exists():
        text_src += load(HERE / 'out.extra3.jsonl')
    rnd = random.Random(20270103)
    new_text_ids = [r['id'] for r in text_src if r['id'] not in old_splits]
    val_new = set(rnd.sample(new_text_ids, max(1, round(len(new_text_ids) * 0.05)))) if new_text_ids else set()
    text_rows = []
    for r in text_src:
        row = dict(r); row['images'] = []
        row['split'] = old_splits.get(r['id']) or ('val' if r['id'] in val_new else 'train')
        text_rows.append(row)

    # ---------- open 6000 ----------
    open_rows = load(MID / 'open_sft.jsonl')
    # ---------- vision 3800 ----------
    vision = load(MID / 'vision_sft.jsonl')
    vqa = [r for r in load(OLD / 'sft.jsonl') if r.get('category') == 'vqa']

    # ---------- xlang ----------
    xl_raw = load(args.xlang, safe=True) if Path(args.xlang).exists() else []
    xl, bad = [], Counter()
    seen = set()
    for r in xl_raw:
        msgs = r.get('messages') or []
        if msgs and msgs[0].get('role') == 'system':
            if (msgs[0].get('content') or '').rstrip('\n') == SYS.rstrip('\n'):
                msgs[0]['content'] = SYS
        err = validate_xlang(r)
        if err:
            bad[err] += 1; continue
        if r['id'] in seen:
            bad['dup id'] += 1; continue
        seen.add(r['id'])
        row = dict(r); row['images'] = []
        xl.append(row)
    print('xlang raw', len(xl_raw), 'valid', len(xl), 'bad', dict(bad))

    pre = len(text_rows) + len(open_rows) + len(vision) + len(vqa) + len(xl)
    rows = text_rows + open_rows + vision + vqa + xl
    if args.no_dedupe:
        kept, dropped, stats = rows, {}, {}
    else:
        kept, dropped, stats = D.dedupe_rows(rows, args.thresh)
    print('before dedupe', pre, 'kept', len(kept), 'dropped', len(dropped))
    print('dedupe stats', stats)
    by_cat_drop = Counter()
    rid2row = {r['id']: r for r in rows}
    for rid, (kid, sim, why) in dropped.items():
        by_cat_drop[rid2row[rid].get('category', '?')] += 1
    print('dropped by category', dict(by_cat_drop))

    # ---------- optional trim to target total (open_sft only) ----------
    trim_info = None
    if args.max_total and len(kept) > args.max_total:
        pre_trim = len(kept)
        excess = pre_trim - args.max_total
        open_kept = [r for r in kept if r.get('category') == 'general_open']
        trim_n = min(excess, len(open_kept))
        remove = set()
        by_source_trim, by_split_trim = Counter(), Counter()
        if trim_n > 0:
            strata = {}
            for r in open_kept:
                key = (str(r.get('source', '')).split(':')[0], r.get('split', '?'))
                strata.setdefault(key, []).append(r)
            quotas, rema = {}, []
            for key, rs in sorted(strata.items()):
                exact = trim_n * len(rs) / len(open_kept)
                quotas[key] = int(exact)
                rema.append((exact - int(exact), key))
            left = trim_n - sum(quotas.values())
            rema.sort(key=lambda x: (-x[0], x[1]))
            for _, key in rema[:left]:
                quotas[key] += 1
            for key, rs in sorted(strata.items()):
                q = min(quotas[key], len(rs))
                if q <= 0:
                    continue
                rng = random.Random(f'{args.trim_seed}:{key[0]}:{key[1]}')
                for r in rng.sample(rs, q):
                    remove.add(r['id'])
                    by_source_trim[key[0]] += 1
                    by_split_trim[key[1]] += 1
            kept = [r for r in kept if r['id'] not in remove]
        trim_info = {
            'target_total': args.max_total, 'pre_trim_total': pre_trim,
            'excess_before_trim': excess, 'trimmed_open': len(remove),
            'trimmed_by_source': dict(by_source_trim), 'trimmed_by_split': dict(by_split_trim),
            'final_total': len(kept),
            'remaining_over_target': max(0, len(kept) - args.max_total),
            'policy': 'trim open_sft (general_open) proportionally by source x split; keep text_gen/xlang/vision intact',
            'seed': args.trim_seed,
        }
        print('trim', trim_info)

    # split for xlang & any rows missing split
    val_ids = set()
    xl_ids = [r['id'] for r in kept if str(r['id']).startswith('x') and r.get('split') not in ('train', 'val')]
    rnd2 = random.Random(20270105)
    if xl_ids:
        val_ids = set(rnd2.sample(xl_ids, max(1, round(len(xl_ids) * 0.05))))
    for r in kept:
        if r.get('split') not in ('train', 'val'):
            r['split'] = 'val' if r['id'] in val_ids else 'train'

    # 超出上限时按比例裁剪 open_sft（保持 text/xlang/vision 完整）
    if args.max_total and len(kept) > args.max_total:
        excess = len(kept) - args.max_total
        open_rows_k = [r for r in kept if r.get('category') == 'general_open']
        non_open = [r for r in kept if r.get('category') != 'general_open']
        keep_open = max(0, len(open_rows_k) - excess)
        rnd3 = random.Random(20270101)
        if keep_open < len(open_rows_k):
            keep_ids = set(rnd3.sample([r['id'] for r in open_rows_k], keep_open))
            open_rows_k = [r for r in open_rows_k if r['id'] in keep_ids]
        kept = non_open + open_rows_k
        print('trimmed open_sft to', len(open_rows_k), 'total', len(kept), 'excess', excess)

    # order: text, xlang, open, vision
    def grp(r):
        c = r.get('category')
        if str(r.get('id', '')).startswith('x'):
            return 1
        if c in ('general_open',):
            return 2
        if c in ('vision_sft', 'vqa'):
            return 3
        return 0
    kept.sort(key=grp)

    # images
    for src_dir, rows_src in ((MID, vision), (OLD, vqa)):
        for r in rows_src:
            for p in r['images']:
                src, dst = src_dir / p, NEW / p
                if not dst.exists() or dst.stat().st_size != src.stat().st_size:
                    try:
                        os.link(src, dst)
                    except OSError:
                        shutil.copy2(src, dst)

    for r in kept:
        if r['messages'][0].get('role') != 'system':
            r['messages'].insert(0, {'role': 'system', 'content': SYS})
        else:
            r['messages'][0]['content'] = SYS

    missing = [(r['id'], p) for r in kept for p in r.get('images', []) if not (NEW / p).exists()]
    ids = [r['id'] for r in kept]
    assert len(ids) == len(set(ids)), 'duplicate ids'
    assert not missing, f'missing images {missing[:3]}'


    with open(NEW / 'sft.jsonl', 'w') as f:
        for r in kept:
            f.write(json.dumps(r, ensure_ascii=False) + '\n')
    pieces = {'text_gen.jsonl': [r for r in kept if grp(r) == 0],
              'xlang.jsonl': [r for r in kept if grp(r) == 1],
              'open_sft.jsonl': [r for r in kept if grp(r) == 2],
              'vision_sft.jsonl': [r for r in kept if grp(r) == 3]}
    for name, rs in pieces.items():
        with open(NEW / name, 'w') as f:
            for r in rs:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')

    summary = {
        'total': len(kept), 'before_dedupe': pre, 'dedupe_threshold': args.thresh,
        'dropped': len(dropped), 'dropped_by_category': dict(by_cat_drop),
        'pieces': {k: len(v) for k, v in pieces.items()},
        'categories': dict(Counter(r['category'] for r in kept)),
        'splits': dict(Counter(r['split'] for r in kept)),
        'langs': dict(Counter(r.get('lang', '?') for r in kept)),
        'xlang_turns': dict(Counter(r['turns'] for r in pieces['xlang.jsonl'])),
        'xlang_langs': dict(Counter(r.get('lang') for r in pieces['xlang.jsonl'])),
        'xlang_bad': dict(bad), 'xlang_raw': len(xl_raw),
        'trimmed': trim_info,
    }
    (NEW / 'stats.json').write_text(json.dumps(summary, ensure_ascii=False, indent=2))
    print(json.dumps({k: v for k, v in summary.items() if k not in ('categories', 'dropped_by_category')}, ensure_ascii=False))
    print('categories', summary['categories'])

if __name__ == '__main__':
    main()
