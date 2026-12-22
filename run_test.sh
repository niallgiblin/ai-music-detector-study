#!/bin/sh
# Final stage: once every condition is finished, score clips, medleys and mixes, then analyse and plot.
cd "$(dirname "$0")"; PY=.venv/bin/python; export WORKERS=3
for c in di conv_clean conv_crunch conv_high rig_clean rig_crunch rig_high nam_clean nam_crunch nam_high codec_encodec; do
  until [ "$(ls data/final/$c 2>/dev/null | wc -l)" -ge 240 ]; do sleep 3; done; done
sleep 5; for w in clips medleys mixes; do $PY src/score.py $w; done
