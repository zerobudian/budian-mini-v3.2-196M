#!/usr/bin/env python3
"""SFT 2-epoch on new 50k data, continuing from old SFT-best weights.
High-throughput: length-packed micro-batches (padded-token budget), fused/Triton kernels
(fastblock + optfused + tied embedding), checkpointing/resume, val + best/final export.
"""
import argparse, json, math, os, random, shutil, sys, time
from pathlib import Path
import torch
import sprint
sprint.activate()
from model import Net
from data import chat, batch
from optfused import custom
from snapshot_pin import snapshot, check as check_snapshot

torch.set_num_threads(3)
torch.manual_seed(196)

ap = argparse.ArgumentParser()
ap.add_argument('--base', default='sft-best.pt')
ap.add_argument('--budget', type=int, default=8192, help='padded-token budget per micro-batch')
ap.add_argument('--bmax', type=int, default=64)
ap.add_argument('--epochs', type=int, default=2)
ap.add_argument('--bench', action='store_true')
ap.add_argument('--bench-steps', type=int, default=8)
ap.add_argument('--bench-budgets', default='4096,8192,12288,16384')
ap.add_argument('--ckpt', default='last50.pt')
ap.add_argument('--best-out', default='sft50k-best.pt')
ap.add_argument('--final-out', default='sft50k-final.pt')
ap.add_argument('--lr', type=float, default=1e-5)
ap.add_argument('--metrics', default='sft50k-metrics.json')
args = ap.parse_args()

m = Net().cuda()
assert sum(p.numel() for p in m.parameters()) == 196821953
sd = torch.load(args.base, map_location='cpu', weights_only=True)
if isinstance(sd, dict) and 'model' in sd: sd = sd['model']
m.load_state_dict(sd)
del sd
Net.fused_embedding = True
m.sft = True
for block in m.blocks:
    block.drop.p = 0.05
opt = torch.optim.AdamW(m.parameters(), lr=.0003, betas=(.9, .95), weight_decay=.1, fused=True)
ck = Path(args.ckpt)
saved = time.monotonic()

def save(state):
    global saved
    if shutil.disk_usage('.').free < 2600000000: raise RuntimeError('low disk')
    snapshot(state, ck)
    saved = time.monotonic()

def step(data, loops, lr, recompute=False):
    check_snapshot()
    for g in opt.param_groups: g['lr'] = lr
    opt.zero_grad(set_to_none=True)
    with torch.autocast('cuda', torch.bfloat16):
        loss = m(*data, loops=loops, recompute=recompute)
    loss.backward()
    gn = custom(opt, list(m.parameters()))
    return loss.item(), gn.item()

@torch.no_grad()
def score_batches(batches, items):
    m.eval()
    total = count = 0
    for bi in batches:
        data = batch([items[i] for i in bi])
        n = (data[1] != -100).sum().item()
        if not n: continue
        with torch.autocast('cuda', torch.bfloat16):
            total += m(*data, loops=2).item() * n
        count += n
    m.train()
    assert math.isfinite(total)
    return total / count

def schedule(i, n, lr):
    warm = max(1, int(n * .02))
    return lr * min(1, (i + 1) / warm) * (.55 + .45 * math.cos(math.pi * i / n))

def pieces(row):
    ids, y, pics = row
    for stop in range(0, len(ids) - 1, 8192):
        start = max(0, stop - 512)
        end = stop + 8193
        a = ids[start:end]
        b = [-100] * (stop - start) + y[stop:end]
        if any(v != -100 for v in b[1:]):
            yield a, b, pics if 9 in a else []

def pack(items, seed, budget, bmax):
    order = list(range(len(items)))
    random.Random(seed).shuffle(order)
    order.sort(key=lambda i: len(items[i][0]))
    batches = []
    cur = []
    curmax = 0
    for i in order:
        L = len(items[i][0])
        pad = ((max(curmax, L) - 2) // 128 + 1) * 128
        if cur and ((len(cur) + 1) * pad > budget or len(cur) + 1 > bmax):
            batches.append(cur); cur = []; curmax = 0
        cur.append(i); curmax = max(curmax, L)
    if cur: batches.append(cur)
    random.Random(seed + 999).shuffle(batches)
    return batches

def main():
    global saved
    t0 = time.time()
    rows = chat()
    train = [x for row in rows['train'] for x in pieces(row)]
    valid = [x for row in rows['val'] for x in pieces(row)]
    n = len(train)
    Nval = len(valid)
    toks = sum(len(x[0]) for x in train)
    vmap = pack(valid, 77, 8192, 16)
    print(f'DATA train_pieces={n} valid_pieces={Nval} train_tokens={toks} val_tokens={sum(len(x[0]) for x in valid)} load_s={time.time()-t0:.0f}', flush=True)

    if args.bench:
        m.train()
        for b in [int(x) for x in args.bench_budgets.split(',')]:
            for dst in ([False, True] if b <= 16384 else [True]):
                try:
                    torch.cuda.empty_cache(); torch.cuda.reset_peak_memory_stats()
                    bs = pack(train, 5, b, args.bmax)
                    idx = 0; real = pad = 0; st = time.time(); k = 0; last_loss = 0
                    for bi in bs:
                        data = batch([train[i] for i in bi])
                        real += sum(len(train[i][0]) for i in bi)
                        pad += data[0].numel()
                        last_loss, _ = step(data, 2, 1e-5, recompute=dst)
                        k += 1
                        if k >= args.bench_steps: break
                    dt = time.time() - st
                    print(f'BENCH budget={b} recompute={dst} steps={k} real_tok={real} pad_tok={pad} '
                          f'tok/s(real)={real/dt:.0f} tok/s(pad)={pad/dt:.0f} '
                          f'max_alloc={torch.cuda.max_memory_allocated()/2**30:.1f}GiB max_res={torch.cuda.max_memory_reserved()/2**30:.1f}GiB loss={last_loss:.3f}', flush=True)
                except RuntimeError as e:
                    print(f'BENCH budget={b} recompute={dst} FAIL {str(e)[:120]}', flush=True)
                    torch.cuda.empty_cache()
        return

    state = {'stage': 'sftfast', 'i': 0, 'epoch': 0, 'done': 0, 'best': float('inf'), 'lr': args.lr, 'budget': args.budget}
    if ck.exists():
        r = torch.load(ck, map_location='cpu', weights_only=True)
        sd = r.pop('model'); m.load_state_dict(sd)
        if 'opt' in r and r.get('stage') == 'sftfast':
            try: opt.load_state_dict(r.pop('opt'))
            except Exception: r.pop('opt', None)
        if 'rng' in r:
            try: torch.cuda.set_rng_state(r.pop('rng'))
            except Exception: pass
        state = r
        print('RESUME', {k: v for k, v in state.items() if k != 'model'}, flush=True)
    best = state.get('best', float('inf'))
    start_epoch = state.get('epoch', 0); done_in_epoch = state.get('done', 0)
    metrics = {'rows_train': len(rows['train']), 'rows_val': len(rows['val']), 'pieces_train': n,
               'pieces_val': Nval, 'tokens_train': toks, 'tokens_val': sum(len(x[0]) for x in valid),
               'budget': args.budget, 'bmax': args.bmax, 'lr': args.lr, 'epochs': []}
    if not math.isfinite(best):
        best = score_batches(vmap, valid)
        print(f'initial sft val {best:.6f}', flush=True)
        metrics['initial_val'] = best
    seen = 0
    for epoch in range(start_epoch, args.epochs):
        bs = pack(train, epoch + 32, args.budget, args.bmax)
        st = time.time()
        j = 0
        pos = 0
        real_tok = 0
        for bi in bs:
            if pos + len(bi) <= done_in_epoch:
                pos += len(bi); continue
            data = batch([train[i] for i in bi])
            L = data[0].numel()
            lr = schedule(epoch * n + pos, n * args.epochs, args.lr)
            loss, gn = step(data, 2, lr, recompute=True)
            real_tok += sum(len(train[i][0]) for i in bi)
            pos += len(bi); j += 1; seen += len(bi)
            if j == 1 or j % 50 == 0:
                print(f'SFT e{epoch+1} j={j}/{len(bs)} samples={pos}/{n} tokens={L} loss={loss:.4f} gn={gn:.2f} lr={lr:.2e} '
                      f'elapsed={time.time()-st:.0f}s tok/s={real_tok/max(1e-9,time.time()-st):.0f}', flush=True)
            if time.monotonic() - saved >= 300:
                save({'stage': 'sftfast', 'i': epoch * n + pos, 'epoch': epoch, 'done': pos, 'best': best, 'model': m.state_dict(),
                      'opt': opt.state_dict(), 'rng': torch.cuda.get_rng_state()})
                print(f'checkpoint epoch={epoch} done={pos} best={best:.6f}', flush=True)
        done_in_epoch = 0
        v = score_batches(vmap, valid)
        ep_used = time.time() - st
        print(f'sft val epoch {epoch+1} {v:.6f} ({ep_used:.0f}s) best={best:.6f}', flush=True)
        metrics['epochs'].append({'epoch': epoch + 1, 'val': v, 'seconds': ep_used})
        improved = v < best
        if improved:
            best = v
            torch.save(m.state_dict(), args.best_out + '.tmp'); os.replace(args.best_out + '.tmp', args.best_out)
            print(f'wrote {args.best_out} val={best:.6f}', flush=True)
        metrics['best_val'] = best
        Path(args.metrics).write_text(json.dumps(metrics, indent=2))
        save({'stage': 'sftfast', 'i': (epoch + 1) * n, 'epoch': epoch + 1, 'done': 0, 'best': best, 'model': m.state_dict(),
              'opt': opt.state_dict(), 'rng': torch.cuda.get_rng_state()})
    torch.save(m.state_dict(), args.final_out + '.tmp'); os.replace(args.final_out + '.tmp', args.final_out)
    save({'stage': 'done', 'i': args.epochs * n, 'epoch': args.epochs, 'done': 0, 'best': best, 'model': m.state_dict(),
          'opt': opt.state_dict(), 'rng': torch.cuda.get_rng_state()})
    print(f'DONE epochs={args.epochs} best_val={best:.6f} total_s={time.time()-t0:.0f}', flush=True)

if __name__ == '__main__':
    main()
