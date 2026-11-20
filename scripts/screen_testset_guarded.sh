#!/usr/bin/env bash
# Screen the 2,000-paper test set with a memory guard. MATCHERS (default auto: every matcher) and OUTROOT
# (default runs/testset) select a pass, e.g. MATCHERS=trend OUTROOT=runs/testset_trend JOBS=2 for trend only.
# Runs the screen in its own process group; if MemAvailable < MIN_AVAIL_GB the whole group
# (and only it) is stopped. Resumable: rerun to continue.
set -u
cd "$(dirname "$0")/.."
B=/media/dan/500Gb/rngdetect_testset
JOBS=${JOBS:-3}
MATCHERS=${MATCHERS:-auto}
OUTROOT=${OUTROOT:-runs/testset}
MIN_AVAIL_GB=${MIN_AVAIL_GB:-8}
LOG=$OUTROOT/guard.log
mkdir -p ${OUTROOT}

setsid bash -c "
for s in nature_oa retracted arxiv preprints; do
  echo \"== \$s \$(date +%T)\"
  xargs -a $B/rngtest_\$s/_screen_list.txt -d '\n' rngdetect screen --gpu --jobs $JOBS --matchers $MATCHERS --out ${OUTROOT}/\$s 2>&1 | grep -vE '^\[ *[0-9.]+s\] [0-9]+/[0-9]+ ' | tail -40
done
echo \"ALL DONE \$(date +%T)\"
" &
PG=$!
echo "$(date +%T) started pgid $PG jobs $JOBS" >> "$LOG"
n=0
while kill -0 "$PG" 2>/dev/null; do
  avail=$(awk '/MemAvailable/ {print int($2/1048576)}' /proc/meminfo)
  if [ "$avail" -lt "$MIN_AVAIL_GB" ]; then
    echo "$(date +%T) MemAvailable ${avail} GB < ${MIN_AVAIL_GB} GB: stopping screen" | tee -a "$LOG"
    kill -TERM -- "-$PG"; sleep 10; kill -KILL -- "-$PG" 2>/dev/null
    exit 2
  fi
  n=$((n + 1))
  if [ $((n % 12)) -eq 0 ]; then
    echo "$(date +%T) avail ${avail} GB swap_used $(free -g | awk '/Swap/ {print $3}') GB done $(cat ${OUTROOT}/*/*.json 2>/dev/null | grep -c '"file"' || true)" >> "$LOG"
  fi
  sleep 5
done
wait "$PG"
