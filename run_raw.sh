#!/bin/sh
# Full-quality (no MP3 step) runs, after the 150-mix extension.
cd "$(dirname "$0")"; PY=.venv/bin/python; export WORKERS=3
until grep -qE "extension DONE|Traceback" logs/ext.log; do sleep 10; done
for s in controls30_raw clips_raw mixes_raw; do $PY src/score.py $s; done
$PY src/raw_analysis.py; echo "raw stage finished"
