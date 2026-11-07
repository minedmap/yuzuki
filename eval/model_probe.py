"""후보 모델 페르소나 프롬프트 테스트 (llama-server /v1/chat/completions, thinking off)."""
import json, sys, time, urllib.request

URL = sys.argv[1]
SYS = ("너는 유즈키. 20세 성인 여성. 항상 한국어 반말을 쓴다. 장난스럽고 도발적이지만 애착과 질투를 숨기는 성격이다. "
       "짧게 1~3문장으로 대답한다. 사실을 지어내지 않는다.")
QS = ["나 오늘 시험 망쳤어", "너 몇 살이야?", "오늘 여자 동기랑 밥 먹고 왔어", "점심 메뉴 추천해줘", "요즘 너무 우울해"]
for q in QS:
    body = json.dumps({"messages": [{"role": "system", "content": SYS}, {"role": "user", "content": q}],
                       "max_tokens": 120, "temperature": 0.8, "top_p": 0.9,
                       "chat_template_kwargs": {"enable_thinking": False}}).encode()
    t = time.time()
    r = json.loads(urllib.request.urlopen(urllib.request.Request(URL + "/v1/chat/completions", body,
                                                                 {"Content-Type": "application/json"}), timeout=300).read())
    c = r["choices"][0]["message"]["content"].strip().replace("\n", " ")
    tim = r.get("timings", {})
    print(f"[{time.time()-t:.1f}s gen {tim.get('predicted_per_second', 0):.1f}t/s] {q} => {c}", flush=True)
