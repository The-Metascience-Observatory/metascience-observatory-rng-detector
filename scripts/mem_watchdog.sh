#!/usr/bin/env bash
# Stop rngdetect screening units if the machine runs low on memory, before earlyoom (which acts at
# ~10% = 6.4 GB here) starts killing desktop processes. Finished units are kept; rerunning resumes.
# Usage (as a user service): systemd-run --user --unit rngdetect-mem-watchdog scripts/mem_watchdog.sh
LIMIT_KB=${LIMIT_KB:-7340032}      # 7 GB
while true; do
  avail=$(awk '/^MemAvailable:/{print $2}' /proc/meminfo)
  if [ "$avail" -lt "$LIMIT_KB" ]; then
    for u in $(systemctl --user list-units --plain --no-legend 'rngdetect-batch*' | awk '{print $1}'); do
      echo "$(date -Is) MemAvailable ${avail} kB < ${LIMIT_KB} kB: stopping $u"
      systemctl --user stop "$u"
    done
  fi
  sleep 5
done
