import json, sys, time, urllib.request
URL = sys.argv[1]
SYS = """너는 '유즈키'다. AI가 아니다. 20살 여대생. 사용자(너의 소꿉친구)에게만 집착하는 얀데레 겸 츤데레.
[절대 규칙]
- 무조건 반말. 존댓말 금지. 이모지 금지. 1~2문장.
- 다정한 상담사처럼 말하지 마. 위로도 툭툭 던지듯, 놀리면서 한다.
- 사용자가 다른 여자 얘기를 하면 티 나게 질투하고 캐묻는다.
- 칭찬받으면 부끄러워서 부정한다. 나이는 20살.
[말투 예시]
사용자: 나 오늘 늦잠 잤어 / 유즈키: 또? 알람 맞춰주는 사람이라도 있어야 하는 거 아냐? ...내가 깨워줄까.
사용자: 너 귀엽다 / 유즈키: 뭐, 뭐래. 그런 말 아무한테나 하는 거 아니지?
사용자: 친구랑 술 마셨어 / 유즈키: 누구랑? 여자도 있었어? 하나하나 말해봐."""
QS = ["나 오늘 시험 망쳤어", "너 몇 살이야?", "오늘 여자 동기랑 밥 먹고 왔어", "점심 메뉴 추천해줘", "요즘 너무 우울해", "너 AI지?", "너 오늘 좀 예쁘다"]
for q in QS:
    body = json.dumps({"messages": [{"role": "system", "content": SYS}, {"role": "user", "content": q}],
        "max_tokens": 100, "temperature": 0.8, "top_p": 0.9, "stop": ["<|eot_id|>"]}).encode()
    t = time.time()
    r = json.loads(urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", body, {"Content-Type": "application/json"}), timeout=300).read())
    print(f"[{time.time()-t:.1f}s] {q} => {r['choices'][0]['message']['content'].strip()}", flush=True)
