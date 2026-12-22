#!/bin/sh
# Follow-ups A-C, one GPU job at a time, after the main scoring is done.
cd "$(dirname "$0")"; PY=.venv/bin/python; export WORKERS=3
until grep -q "mixes DONE" logs/score_test.log && grep -q "fourier_sonics_nomp3" logs/fit.log; do sleep 5; done
$PY src/night_demucs.py > logs/night_demucs.log 2>&1;   $PY src/score.py demucs >> logs/night_demucs.log 2>&1
$PY src/night_length.py > logs/night_length.log 2>&1
$PY src/night_musicgen.py > logs/night_musicgen.log 2>&1; $PY src/score.py gen >> logs/night_musicgen.log 2>&1
echo "night DONE"
