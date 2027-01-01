#!/bin/bash
cd /root/autodl-tmp/v32 || exit
exec 8>watch-v32.lock
flock -w 70 8 || exit
while true;do
 now=$(date +%s)
 line=$(tail -1 train.log)
 age=$((now-$(stat -c %Y last.pt)))
 idle=$((now-$(stat -c %Y train.log)))
 free=$(df -Bm .|awk 'NR==2{print int($4)}')
 status=OK
 if ((idle>180 || age>450 || free<3000));then status=CHECK; fi
 if ! pgrep -f '^python -u (optimized|sprint|tunedlt|length|quick|united|paired|train)\.py$' >/dev/null;then status=STOPPED;fi
 echo "$(date -Is) $status checkpoint_age=$age log_age=$idle disk_MB=$free $(nvidia-smi --query-gpu=utilization.gpu,power.draw,temperature.gpu,memory.used --format=csv,noheader) $line"
 [[ $line == done* ]] && break
 sleep 60
done
