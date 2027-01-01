set -eu
cd /root/autodl-tmp/v32
ulimit -Sn 8192
test "$(tail -1 verifylt.log)" = PASS
python -m py_compile verify_long.py length.py
test "$(ps -p 22576 -o args=)" = 'bash deploylt.sh'
test "$(ps -p 24384 -o args=)" = 'python -u tunedlt.py'
initial=$(stat -c%i last.pt)
while [ "$(stat -c%i last.pt)" = "$initial" ];do kill -0 24384; sleep .1; done
kill -TERM 22576
sleep .15
kill -TERM 24384
exec 9>pipeline.lock
flock -w 30 9
echo "$(date) long test"
if ! python -u verify_long.py >verify_long.log 2>&1;then echo "long test failed"; exec python -u tunedlt.py; fi
echo "$(date) length"
python -u length.py || { echo "$(date) fallback"; exec python -u tunedlt.py; }
