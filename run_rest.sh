#!/bin/sh
# Remaining stages. Each waits for its inputs, so this can start while training and scoring still run.
cd "$(dirname "$0")"; PY=.venv/bin/python; export WORKERS=3
full() { [ "$(ls data/amp_raw/$1 2>/dev/null | wc -l)" -ge 240 ]; }
fin()  { [ "$(ls data/final/$1 2>/dev/null | wc -l)" -ge 240 ]; }
( until grep -q "rig_high: 240" logs/rig_a.log && grep -q "rig_crunch: 240" logs/rig_b.log; do sleep 3; done
  $PY src/build.py final rig_clean rig_crunch rig_high ) > logs/final_rig.log 2>&1 &
( for t in high clean crunch; do
    until [ -f data/nam_models/matched_$t.json ]; do sleep 3; done
    $PY src/render_nam.py nam_$t data/nam_models/matched_$t.nam && $PY src/build.py final nam_$t
  done ) > logs/matched.log 2>&1 &
( until grep -q "train DONE" logs/score_controls.log && grep -q "codec_songs DONE" logs/codec.log; do sleep 3; done
  $PY src/score.py controls30 && $PY src/fit_fourier.py ) > logs/fit.log 2>&1 &
wait
