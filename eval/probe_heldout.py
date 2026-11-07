"""held-out 프롬프트로 llama-server(/completion) 생성 샘플링. 사용: probe_heldout.py URL N OUT [format]"""
import json
import random
import sys
import time
import urllib.request

from yuzuki.template import render, set_format

url, n, out = sys.argv[1], int(sys.argv[2]), sys.argv[3]
set_format(sys.argv[4] if len(sys.argv) > 4 else "llama3")
rows = [json.loads(l) for l in open("eval/heldout_prompts.jsonl")]
random.seed(3)
by = {}
for r in rows:
    by.setdefault(r["category"], []).append(r)
pick = []
while len(pick) < n:
    for v in by.values():
        if v and len(pick) < n:
            pick.append(v.pop(random.randrange(len(v))))
with open(out, "w") as f:
    for r in pick:
        prompt = render(r["messages"], add_generation_prompt=True).text
        t = time.time()
        req = urllib.request.Request(url + "/completion", data=json.dumps({
            "prompt": prompt, "n_predict": 160, "temperature": 0.7, "top_p": 0.9,
            "stop": ["<|eot_id|>", "<|end_of_text|>", "<|start_header_id|>"]}).encode(),
            headers={"Content-Type": "application/json"})
        res = json.loads(urllib.request.urlopen(req, timeout=300).read())
        line = {"id": r["id"], "cat": r["category"], "user": r["messages"][-1]["content"],
                "out": res["content"].strip(), "ref": r["reference"], "sec": round(time.time() - t, 1),
                "stop": res.get("stop_type")}
        f.write(json.dumps(line, ensure_ascii=False) + "\n")
        f.flush()
        print(json.dumps(line, ensure_ascii=False), flush=True)
