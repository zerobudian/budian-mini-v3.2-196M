set -eu
cd /root/autodl-tmp/v32
ulimit -Sn 8192
test "$(tail -1 compare.log)" = PASS
python -m py_compile sprint.py
test "$(ps -p 15279 -o args=)" = 'bash switch.sh'
test "$(ps -p 15288 -o args=)" = 'python -u optimized.py'
initial=$(stat -c%i last.pt)
while [ "$(stat -c%i last.pt)" = "$initial" ];do kill -0 15288; sleep .1; done
ln last.pt before-sprint.pt
kill -TERM 15279
sleep .15
kill -TERM 15288
exec 9>pipeline.lock
flock -w 30 9
echo "$(date) sprint"
python -u sprint.py || { echo "$(date) fallback"; exec python -u optimized.py; }
