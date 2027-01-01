set -eu
cd /root/autodl-tmp/v32
ulimit -Sn 8192
test "$(tail -1 checkupdate.log)" = PASS
python -m py_compile quick.py train_update.py optfused.py
test "$(ps -p 24986 -o args=)" = 'bash switch_length.sh'
test "$(ps -p 26864 -o args=)" = 'python -u length.py'
initial=$(stat -c%i last.pt)
while [ "$(stat -c%i last.pt)" = "$initial" ];do kill -0 26864; sleep .1; done
kill -TERM 24986
sleep .15
kill -TERM 26864
exec 9>pipeline.lock
flock -w 30 9
echo "$(date) quick"
python -u quick.py || { echo "$(date) fallback"; exec python -u length.py; }
