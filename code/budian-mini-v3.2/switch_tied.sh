set -eu
cd /root/autodl-tmp/v32
ulimit -Sn 8192
test "$(tail -1 tie_test.log)" = PASS
python -m py_compile candidate/*.py testmax.py
test "$(ps -p 28145 -o args=)" = 'bash switch_update.sh'
test "$(ps -p 30278 -o args=)" = 'python -u quick.py'
initial=$(stat -c%i last.pt)
while [ "$(stat -c%i last.pt)" = "$initial" ];do kill -0 30278; sleep .1; done
kill -TERM 28145
sleep .15
kill -TERM 30278
exec 9>pipeline.lock
flock -w 30 9
cp candidate/{model,tied,train_tied,united}.py .
if ! python -u testmax.py >testmax.log 2>&1;then echo "test failed";exec python -u quick.py;fi
echo "$(date) united"
python -u united.py || { echo "$(date) fallback"; exec python -u quick.py; }
