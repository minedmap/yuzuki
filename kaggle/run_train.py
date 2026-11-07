"""Kaggle 커널 엔트리: 코드+데이터 dataset을 받아 학습 실행. (kaggle/push.sh가 이 파일을 커널로 push)"""
import os
import shutil
import subprocess
import sys
import tarfile

STAGE_CFG = os.environ.get("YZ_CONFIG", "configs/stage0_sft.yaml")
EXTRA = os.environ.get("YZ_OVERRIDE", "")
SRC = "/kaggle/input"
WORK = "/kaggle/working/yuzuki"


def sh(cmd, **kw):
    print("+", cmd, flush=True)
    r = subprocess.run(cmd, shell=True, **kw)
    if r.returncode:
        raise SystemExit(f"FAILED rc={r.returncode}: {cmd}")


tgz = None
for root, _, files in os.walk(SRC):
    for f in files:
        if f == "yuzuki_bundle.tgz":
            tgz = os.path.join(root, f)
assert tgz, "bundle not found"
os.makedirs("/kaggle/tmp_x", exist_ok=True)
tarfile.open(tgz).extractall("/kaggle/tmp_x")
if os.path.exists(WORK):
    shutil.rmtree(WORK)
shutil.copytree("/kaggle/tmp_x/yuzuki", WORK)

sh("pip -q install 'transformers==5.21.0' peft datasketch pyyaml bitsandbytes 2>&1 | tail -2")
sh("pip -q uninstall -y torchao 2>&1 | tail -1")  # Kaggle torchao 0.10 ↔ peft 비호환
sh("nvidia-smi --query-gpu=name,memory.total --format=csv")
ov = f"--override {EXTRA}" if EXTRA else ""
sh(f"cd {WORK} && PYTHONPATH=src RUN_TS=kaggle PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True torchrun --nproc_per_node "
   f"$(nvidia-smi -L | wc -l) -m yuzuki.train.sft --config {STAGE_CFG} {ov}")
print("DONE_OK", flush=True)
