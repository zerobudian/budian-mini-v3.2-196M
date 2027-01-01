#!/bin/bash
set -euo pipefail
ulimit -Sn 8192
cd /root/autodl-tmp/v32
exec 9>pipeline.lock
flock -n 9 || exit 1
export PATH=/root/miniconda3/bin:$PATH
sha256sum --quiet -c sft.sha
for f in tested paired-ok long-ok;do test -e "$f";done
echo "$(date) waiting for verified corpus"
while [[ ! -e verified ]]; do
 if ! pgrep -f '^/root/miniconda3/bin/python prepare.py$' >/dev/null && [[ ! -e verified ]]; then
    tail packing.log
    exit 1
 fi
 sleep 20
done
python - <<'PY'
from pathlib import Path
import json,shutil
files=list(Path('packed').glob('*.bin'))
assert len(files)==1462,len(files)
assert shutil.disk_usage('.').free>6_500_000_000
images={p:h for k,p,n,h in map(json.loads,next(Path('mm-pretrain-345m/manifests').glob('freeze*.jsonl')).open()) if k=='images'}
assert images=={r['path']:r['sha256'] for r in map(json.loads,open('manifests/image_index.jsonl'))}
print('checks passed')
PY
exec python -u tunedlt.py
