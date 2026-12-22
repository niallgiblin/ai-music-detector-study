#!/bin/zsh
# Stage B, everything that needs the GPU, one job at a time. Finished files are skipped, so it can be restarted.
cd "$(dirname "$0")"
[ -f data/stage_b/lstm/crunch.pt ] || .venv/bin/python src/train_lstm.py crunch mps 9 4 > logs/lstm_crunch.log 2>&1 || echo "FAILED crunch"
[ -f data/stage_b/lstm/clean.pt ] || .venv/bin/python src/train_lstm.py clean mps 4 4 --from=crunch > logs/lstm_clean.log 2>&1 || echo "FAILED clean"
[ -f data/stage_b/lstm/high.pt ] || .venv/bin/python src/train_lstm.py high mps 9 4 --from=crunch > logs/lstm_high.log 2>&1 || echo "FAILED high"
.venv-b/bin/python src/render_voice.py seedvc 1 > logs/voice_seedvc_test.log 2>&1 || echo "FAILED seedvc test"
.venv-b/bin/python src/render_voice.py bigvgan > logs/voice_bigvgan.log 2>&1 || echo "FAILED bigvgan"
.venv-b/bin/python src/render_voice.py seedvc > logs/voice_seedvc.log 2>&1 || echo "FAILED seedvc"
.venv-b/bin/python src/render_separators.py > logs/roformer.log 2>&1 || echo "FAILED roformer"
echo "GPU queue finished"
