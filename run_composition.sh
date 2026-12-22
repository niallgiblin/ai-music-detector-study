#!/bin/sh
# Composition pre-check, corrected run (see the correction in COMPOSITION_PROTOCOL.md). Needs the corpus step first:
#   .venv/bin/python src/night_composition.py corpus
cd "$(dirname "$0")"; PY=.venv/bin/python
$PY src/night_composition.py generate && $PY src/night_composition.py score && $PY src/check_composition.py
$PY src/composition_confirm.py generate && $PY src/composition_confirm.py score
$PY src/figures_composition.py
