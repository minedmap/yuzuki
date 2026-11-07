#!/bin/bash
cd ~/yuzuki
export PYTHONPATH=src
.venv/bin/python -m yuzuki.data.persona_synth --config configs/synth_v2.yaml --split train --n-conv 5000 >> data/interim/synth_v2_train.log 2>&1
