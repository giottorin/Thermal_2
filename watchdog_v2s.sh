#!/bin/bash
# Watchdog: rerun the idempotent v2 queue until it completes (max 6 passes).
# Safe: mega_v2sb skips artifacts that already exist; failures land in runs/failed_v2s.txt.
cd /Users/arina_1/PycharmProject/thermal2
rm -f runs/failed_v2s.txt
for i in 1 2 3 4 5 6; do
  echo "=== WATCHDOG pass $i $(date '+%H:%M') ===" >> runs/mega_v2s.log
  if [ ! -x ./mega_v2s.sh ]; then
    echo "WATCHDOG ERROR: mega_v2s.sh missing/not executable" >> runs/mega_v2s.log; break
  fi
  ./mega_v2s.sh
  if grep -q "MEGA_V2S DONE" runs/mega_v2s.log && [ ! -s runs/failed_v2s.txt ]; then
    echo "=== WATCHDOG: all clean ===" >> runs/mega_v2s.log; break
  fi
  sleep 300
done
echo "=== WATCHDOG exited $(date '+%H:%M') ===" >> runs/mega_v2s.log
