set -eu
cd /root/autodl-tmp/v32
ulimit -Sn 8192
test "$(ps -p 14714 -o args=)" = "python -u train.py"
python -m py_compile optimized.py fastblock.py
while [ $(($(date +%s)-$(stat -c%Y last.pt))) -gt 35 ];do kill -0 14714; sleep 1; done
ln last.pt before-fast.pt
kill -TERM 14714
sleep 2
exec 9>pipeline.lock
flock -w 30 9
echo "$(date) switching to fused"
python -u optimized.py || { echo "$(date) fallback"; exec python -u train.py; }
