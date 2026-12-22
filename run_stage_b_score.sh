#!/bin/zsh
# Stage B, last part: score the sets that needed the GPU queue, then the 60 s transformer, then tables and figures.
cd "$(dirname "$0")"; py=.venv/bin/python
WORKERS=4 $py src/stage_b_score.py cpu sep voice > logs/cpu_sep_voice.log 2>&1 || echo "FAILED cpu"
THREADS=3 $py src/stage_b_score.py spec sep voice > logs/spec_sep_voice.log 2>&1 &
$py src/stage_b_score.py ast sep voice gset > logs/ast_small.log 2>&1 || echo "FAILED ast sep voice gset"
AST_EVERY=2 $py src/stage_b_score.py ast dsp lstm_mix > logs/ast_mix.log 2>&1 || echo "FAILED ast dsp lstm_mix"
AST_EVERY=4 $py src/stage_b_score.py ast lstm > logs/ast_lstm.log 2>&1 || echo "FAILED ast lstm"
wait
$py src/analyse_stage_b.py > logs/analyse_b.log 2>&1 && $py src/figures_stage_b.py 2>&1 | grep -v -i warn
echo "scoring finished"
