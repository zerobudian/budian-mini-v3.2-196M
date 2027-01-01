set -eu
cd /root/autodl-tmp/v32
ulimit -Sn 8192
test "$(tail -1 verifylt.log)" = PASS
python -m py_compile tunedlt.py
test "$(ps -p 16746 -o args=)" = 'bash upgrade.sh'
test "$(ps -p 21763 -o args=)" = 'python -u sprint.py'
initial=$(stat -c%i last.pt)
while [ "$(stat -c%i last.pt)" = "$initial" ];do kill -0 21763; sleep .1; done
ln last.pt before-tuned.pt
kill -TERM 16746
sleep .15
kill -TERM 21763
exec 9>pipeline.lock
flock -w 30 9
echo "$(date) tunedlt"
python -u tunedlt.py || { echo "$(date) fallback"; exec python -u sprint.py; }
