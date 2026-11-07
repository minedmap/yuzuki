#!/bin/bash
# 사용: eval/probe_all.sh model1 model2 ...  (~/models/<name>.gguf), 결과 runs/probe_<name>.txt
cd ~/yuzuki
for m in "$@"; do
  systemd-run --user --unit=yz-probe-srv --collect ~/llama.cpp/build/bin/llama-server -m ~/models/$m.gguf \
    --host 127.0.0.1 --port 8772 -t 2 -c 2048 --parallel 1 >/dev/null 2>&1
  for i in $(seq 90); do curl -s localhost:8772/health | grep -q ok && break; sleep 2; done
  timeout 500 .venv/bin/python eval/model_probe.py http://127.0.0.1:8772 > runs/probe_$m.txt 2>&1
  systemctl --user stop yz-probe-srv; sleep 2
done
