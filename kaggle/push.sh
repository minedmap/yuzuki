#!/usr/bin/env bash
# 사용: kaggle/push.sh <kernel-slug> <config> [override...]
# 코드+processed 데이터를 dataset(yuzuki-bundle)으로 올리고 학습 커널 push.
set -euo pipefail
cd "$(dirname "$0")/.."
KG=~/kaggle-mcp/.venv/bin/kaggle
USER=$($KG config view 2>/dev/null | awk -F': ' '/username/{print $2}')
SLUG=$1; CFG=$2; shift 2; OVR="${*:-}"
STAGE=$(mktemp -d -p "${TMPDIR:-/tmp}")
DS=$STAGE/ds; K=$STAGE/kernel; mkdir -p "$DS" "$K"

# 번들 (data는 processed만 + 이전 stage 체크포인트 디렉터리가 있으면 포함)
EXTRAS=(); for p in data/processed ${YZ_EXTRA:-}; do [[ -e "$p" ]] && EXTRAS+=("$p"); done
# 주의: 빈 인자로 `ls -d` 하면 '.' 이 나와 .venv까지 묶임 → 명시적 배열 사용
tar czf "$DS/yuzuki_bundle.tgz" --exclude=.venv --exclude=.git --exclude=__pycache__ --exclude=gemini_keys.txt --exclude="*key*" \
  --transform 's,^,yuzuki/,' src configs PLAN.md "${EXTRAS[@]}"
tar tzf "$DS/yuzuki_bundle.tgz" | grep -qE '\.venv/|key' && { echo "bundle contains .venv"; exit 1; }
cat > "$DS/dataset-metadata.json" <<EOF
{"title": "yuzuki-bundle-$SLUG", "id": "$USER/yuzuki-bundle-$SLUG", "licenses": [{"name": "other"}]}
EOF
if $KG datasets status "$USER/yuzuki-bundle-$SLUG" >/dev/null 2>&1; then
  $KG datasets version -p "$DS" -m "update $(date +%s)" -q
else
  $KG datasets create -p "$DS" -q
fi
# 데이터셋 처리 대기
for i in $(seq 1 60); do
  s=$($KG datasets status "$USER/yuzuki-bundle-$SLUG" 2>&1 || true)
  echo "dataset: $s"; [[ "$s" == *ready* ]] && break; sleep 10
done

sed -e "s|^STAGE_CFG = .*|STAGE_CFG = \"$CFG\"|" -e "s|^EXTRA = .*|EXTRA = \"$OVR\"|" kaggle/run_train.py > "$K/run.py"
cat > "$K/kernel-metadata.json" <<EOF
{"id": "$USER/$SLUG", "title": "$SLUG", "code_file": "run.py", "language": "python",
 "kernel_type": "script", "is_private": true, "enable_gpu": true, "enable_internet": true,
 "dataset_sources": ["$USER/yuzuki-bundle-$SLUG"]}
EOF
$KG kernels push -p "$K" --accelerator NvidiaTeslaT4
echo "pushed $USER/$SLUG"
