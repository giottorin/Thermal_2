#!/bin/bash
# Watchdog: rerun the idempotent v2 queue until it completes (max 6 passes).
# Safe: mega_v2b skips artifacts that already exist; failures land in runs/failed_v2.txt.
cd /Users/arina_1/PycharmProject/thermal2
rm -f runs/failed_v2.txt
for i in 1 2 3 4 5 6; do
  echo "=== WATCHDOG pass $i $(date '+%H:%M') ===" >> runs/mega_v2.log
  ./mega_v2b.sh
  if grep -q "MEGA_V2 DONE" runs/mega_v2.log && [ ! -s runs/failed_v2.txt ]; then
    echo "=== WATCHDOG: all clean ===" >> runs/mega_v2.log; break
  fi
  sleep 300
done
echo "=== WATCHDOG exited $(date '+%H:%M') ===" >> runs/mega_v2.log
