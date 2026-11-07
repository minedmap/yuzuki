#!/bin/bash
# 사용: kaggle/watch.sh <slug> [max_min]  — 상태 폴링, 끝나면 output 다운로드
KG=~/kaggle-mcp/.venv/bin/kaggle; SLUG=$1; MAX=${2:-720}
OUT=~/yuzuki/runs/kaggle/$SLUG; mkdir -p "$OUT"
for i in $(seq 1 $MAX); do
  s=$($KG kernels status minedmap/$SLUG 2>&1 | grep -v outdated)
  echo "$(date +%H:%M) $s" >> "$OUT/status.log"
  echo "$s" | grep -qiE "COMPLETE|ERROR|CANCEL" && break
  sleep 60
done
sleep 30
$KG kernels logs minedmap/$SLUG > "$OUT/kernel_log.json" 2>&1
$KG kernels output minedmap/$SLUG -p "$OUT" --file-pattern '(final|log_history|config).*' >> "$OUT/status.log" 2>&1
echo "$(date +%H:%M) DOWNLOADED" >> "$OUT/status.log"
