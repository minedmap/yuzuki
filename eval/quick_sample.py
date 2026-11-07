"""heldout 프롬프트 N개 샘플 생성 (CPU). 사용: python -m ... <model> <n> <out.jsonl>"""
import json, sys, random, time
sys.path.insert(0, "src")
from yuzuki.template import render
from yuzuki.infer.chat import Generator
model, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
P = [json.loads(l) for l in open("eval/heldout_prompts.jsonl")]
random.Random(3).shuffle(P)
g = Generator(model)
with open(out, "w") as f:
    for p in P[:n]:
        msgs = p["messages"]
        last_user = max(i for i, m in enumerate(msgs) if m["role"] == "user")
        ctx = msgs[: last_user + 1]
        r = render(ctx, add_generation_prompt=True)
        prompt = r.text if hasattr(r, "text") else r
        g.length = "medium"
        t = time.time(); rep = g(prompt)
        f.write(json.dumps({"id": p["id"], "category": p["category"], "user": ctx[-1]["content"],
                            "tags": ctx[-1].get("tags"), "reply": rep, "sec": round(time.time()-t, 1)}, ensure_ascii=False) + "\n"); f.flush()
        print(p["category"], "|", ctx[-1]["content"][:60], "=>", rep[:200], flush=True)
