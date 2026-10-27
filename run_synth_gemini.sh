#!/bin/bash
cd ~/yuzuki
export PYTHONPATH=src
.venv/bin/python -m yuzuki.data.persona_synth --split heldout >> data/interim/synth_heldout.log 2>&1
.venv/bin/python -m yuzuki.data.persona_synth --split train >> data/interim/synth_train.log 2>&1
