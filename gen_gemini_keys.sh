#!/bin/bash
# Google AI Studio API 키 자동 생성 스크립트
# 사전조건: RDP Firefox에서 aistudio.google.com 로그인 상태
# 사용법: ./gen_gemini_keys.sh <생성할_키_수> [시작번호]

set -e
DISPLAY=:10
XAUTHORITY=/home/ubuntu/.Xauthority
export DISPLAY XAUTHORITY

COUNT=${1:-3}
START=${2:-3}
KEYS_FILE=~/yuzuki/configs/gemini_keys.txt

screenshot() {
    import -window root "/tmp/gk_$1.png" 2>/dev/null
}

click() {
    xdotool mousemove "$1" "$2" click 1
    sleep "${3:-1}"
}

type_text() {
    xdotool key ctrl+a
    sleep 0.2
    xdotool type --delay 30 "$1"
    sleep 0.5
}

# Firefox 활성화
xdotool search --name "API keys | Google AI Studio" windowactivate --sync 2>/dev/null || true
sleep 1

for i in $(seq "$START" $((START + COUNT - 1))); do
    echo "=== 키 $i 생성 시작 ==="
    
    # 1. "API 키 만들기" 클릭 (좌표: 850, 205)
    echo "  [1/6] API 키 만들기 클릭"
    click 850 205 2
    
    # 2. 프로젝트 드롭다운 클릭 (490, 634)
    echo "  [2/6] 프로젝트 드롭다운"
    click 490 634 1
    
    # 3. "+ 프로젝트 만들기" 클릭 (350, 713)
    echo "  [3/6] 새 프로젝트 만들기"
    click 350 713 2
    
    # 4. 프로젝트 이름 입력 → 생성
    echo "  [4/6] 프로젝트 이름 입력: yuzuki-synth-$i"
    click 490 578 0.5
    type_text "yuzuki-synth-$i"
    sleep 1
    click 660 642 5  # "프로젝트 만들기"
    
    # 5. "키 만들기" 클릭 (681, 684)
    echo "  [5/6] 키 만들기"
    click 681 684 8  # 로딩 대기
    
    # 6. "키 복사" 클릭 (692, 803) → 클립보드에서 가져오기
    echo "  [6/6] 키 복사"
    click 692 803 2
    KEY=$(xclip -selection clipboard -o 2>/dev/null)
    
    if [ -n "$KEY" ] && [[ "$KEY" == AQ* ]]; then
        echo "$KEY" >> "$KEYS_FILE"
        echo "  ✅ 키 저장: ${KEY:0:20}..."
    else
        echo "  ❌ 키 복사 실패 — 스크린샷 확인: /tmp/gk_${i}_fail.png"
        screenshot "${i}_fail"
    fi
    
    # 다이얼로그 닫기 (X 버튼)
    click 715 372 2
    
    echo "=== 키 $i 완료 ==="
done

echo ""
echo "총 키 수: $(wc -l < "$KEYS_FILE")"
echo "키 파일: $KEYS_FILE"
