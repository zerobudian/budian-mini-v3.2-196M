#!/usr/bin/env python3
"""打包 SFT 目录为 zip：python3 make_zip.py [src_dir] [dst_zip] [top_name]"""
import os, sys, zipfile
from pathlib import Path

SRC = Path(sys.argv[1] if len(sys.argv) > 1 else '/root/workspace/budian-sft-data/sft_snapshot15')
DST = Path(sys.argv[2] if len(sys.argv) > 2 else '/sdcard/Download/DSH-Go/budian-sft-data-20270101-15h.zip')
TOP = sys.argv[3] if len(sys.argv) > 3 else 'budian-sft-data-20270101-15h'
DST.parent.mkdir(parents=True, exist_ok=True)
tmp = DST.with_suffix('.zip.tmp')
if tmp.exists(): tmp.unlink()
with zipfile.ZipFile(tmp, 'w', allowZip64=True) as z:
    for p in sorted(SRC.rglob('*')):
        if not p.is_file(): continue
        rel = p.relative_to(SRC).as_posix()
        arc = f'{TOP}/{rel}'
        comp = zipfile.ZIP_STORED if p.suffix.lower() in ('.jpg', '.jpeg', '.png', '.webp', '.gif') else zipfile.ZIP_DEFLATED
        z.write(p, arc, compress_type=comp)
os.replace(tmp, DST)
print('wrote', DST, DST.stat().st_size, 'bytes')
with zipfile.ZipFile(DST) as z:
    names = z.namelist()
    print('entries', len(names))
    from collections import Counter
    top = Counter(n.split('/')[1] if n.count('/') >= 1 else '' for n in names)
    print('top entries', dict(top))
    print('bad', z.testzip())
