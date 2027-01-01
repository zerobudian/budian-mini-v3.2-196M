set -eu
cd /root/autodl-tmp/v32
ulimit -Sn 8192
test "$(tail -1 isolate2.log)" = PASS
python -m py_compile paired.py train_paired.py varvision.py
test "$(ps -p 31007 -o args=)" = 'bash switch_tied.sh'
test "$(ps -p 32624 -o args=)" = 'python -u united.py'
initial=$(stat -c%i last.pt)
while [ "$(stat -c%i last.pt)" = "$initial" ];do kill -0 32624; sleep .1; done
kill -TERM 31007
sleep .15
kill -TERM 32624
exec 9>pipeline.lock
flock -w 30 9
echo "$(date) paired"
python -u paired.py || { echo "$(date) fallback"; exec python -u united.py; }
