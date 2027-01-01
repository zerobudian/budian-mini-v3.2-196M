#!/usr/bin/env python3
"""Export a v3.2 mini.bdm from the SFT/PT state dict and the 8.89M probe weights.

Format (little endian):
  magic uint32 = 0x424d3332 ('BM32'), json_len uint32, json = [file_size, dict]
  dict[key] = [offset, shape, quantized]  (offsets relative to file start)
  quantized tensors: float32 per-row scales (shape[0]) followed by int8 row-major data
  other tensors: float32 row-major data
  header padded with zeros to 65536 bytes.

Usage:
  python export_bdm.py --weights sft-best.pt --probe probe.pt --out mini.bdm
"""
import argparse, json, struct
import numpy as np
import torch

MAGIC = 0x424d3332
HEADER = 65536
KEEP_F32 = {'pos', 'steps.weight'}


def quantize_rows(a):
    a = a.astype(np.float32, copy=False)
    peak = np.max(np.abs(a), axis=1)
    scale = (peak / 127.0).astype(np.float32)
    denom = scale[:, None]
    with np.errstate(divide='ignore', invalid='ignore'):
        q = np.where(denom > 0, np.round(a / denom), 0.0)
    q = np.clip(q, -127, 127).astype(np.int8)
    return scale.astype('<f4'), q


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--weights', required=True)
    ap.add_argument('--probe', required=True)
    ap.add_argument('--out', required=True)
    ap.add_argument('--probe-prefix', default='P.')
    args = ap.parse_args()

    sd = torch.load(args.weights, map_location='cpu', weights_only=True)
    if isinstance(sd, dict) and 'model' in sd and 'emb.weight' not in sd:
        sd = sd['model']
    probe = torch.load(args.probe, map_location='cpu', weights_only=False)
    if isinstance(probe, dict) and 'model' in probe:
        probe = probe['model']

    tensors = []
    for k, v in sd.items():
        a = v.detach().float().contiguous().numpy()
        q = (a.ndim == 2 and k not in KEEP_F32 and not k.startswith('route.'))
        tensors.append((k, a, q))
    for k, v in probe.items():
        a = v.detach().float().contiguous().numpy()
        tensors.append((args.probe_prefix + k, a, False))

    header_len = 8 + 65536  # placeholder to compute offsets; real json fits below
    # First pass: compute sizes in order (fixed header 65536 bytes, data starts there).
    off = HEADER
    entries = {}
    for k, a, q in tensors:
        shape = list(a.shape)
        entries[k] = [off, shape, q]
        if q:
            size = shape[0] * 4 + a.size
        else:
            size = a.size * 4
        off += size
    total = off

    js = json.dumps([total, entries], separators=(',', ':')).encode('utf-8')
    assert 8 + len(js) <= HEADER, (8 + len(js))
    with open(args.out + '.tmp', 'wb') as f:
        f.write(struct.pack('<II', MAGIC, len(js)))
        f.write(js)
        f.write(b'\x00' * (HEADER - 8 - len(js)))
        for k, a, q in tensors:
            if q:
                scale, data = quantize_rows(a)
                f.write(scale.tobytes()); f.write(data.tobytes())
            else:
                f.write(a.astype('<f4').tobytes())
    import os
    os.replace(args.out + '.tmp', args.out)
    print('wrote', args.out, total, 'bytes', len(entries), 'tensors')


if __name__ == '__main__':
    main()
