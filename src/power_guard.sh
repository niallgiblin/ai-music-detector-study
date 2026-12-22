#!/bin/sh
# Overnight safety: if the Mac is on battery below 20%, pause this study's jobs; resume once it is charging again.
# Only touches processes started from this project.
cd "$(dirname "$0")/.."; paused=0
while :; do
  b=$(pmset -g batt); pct=$(echo "$b" | grep -oE '[0-9]+%' | head -1 | tr -d %)
  if echo "$b" | grep -q "Battery Power" && [ "$pct" -lt 20 ] && [ $paused = 0 ]; then
    pkill -STOP -f "src/(score|build|render_nam|train_nam|night_[a-z]+)\.py"; paused=1; echo "$(date +%T) paused at $pct%"
  elif echo "$b" | grep -q "AC Power" && [ $paused = 1 ]; then
    pkill -CONT -f "src/(score|build|render_nam|train_nam|night_[a-z]+)\.py"; paused=0; echo "$(date +%T) resumed at $pct%"
  fi
  sleep 60
done
