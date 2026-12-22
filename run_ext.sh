#!/bin/sh
# 100 extra mixes: wait for the songs and for the GPU to be free, then score and pool.
cd "$(dirname "$0")"; PY=.venv/bin/python; export WORKERS=3
until grep -q "ok=300 failed=0" logs/dl_musdb_train.log && grep -q "night DONE" logs/run_night.log; do sleep 10; done
$PY src/score.py mixes_ext && $PY src/extension.py
