#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
python_cmd=${PYTHON:-.venv/bin/python}
"$python_cmd" -m training.phase2.data --download
"$python_cmd" -m training.phase2.run --resume research/phase2/configs/p2-assistant.json
"$python_cmd" -m training.phase2.run --resume research/phase2/configs/p2-clip-off.json
"$python_cmd" -m training.phase2.run --resume research/phase2/configs/p2-control.json
"$python_cmd" -m training.phase2.run --resume research/phase2/configs/p2-dropout.json
"$python_cmd" -m training.phase2.run --resume research/phase2/configs/p2-embedding16.json
"$python_cmd" -m training.phase2.run --resume research/phase2/configs/p2-embedding64-n7901-s42.json
"$python_cmd" -m training.phase2.run --resume research/phase2/configs/p2-gru128-n7901-s123.json
"$python_cmd" -m training.phase2.run --resume research/phase2/configs/p2-gru128-n7901-s42.json
"$python_cmd" -m training.phase2.run --resume research/phase2/configs/p2-gru256-n7901-s123.json
"$python_cmd" -m training.phase2.run --resume research/phase2/configs/p2-gru256-n7901-s42.json
"$python_cmd" -m training.phase2.run --resume research/phase2/configs/p2-gru64-n1000-s42.json
"$python_cmd" -m training.phase2.run --resume research/phase2/configs/p2-gru64-n5000-s42.json
"$python_cmd" -m training.phase2.run --resume research/phase2/configs/p2-gru64-n7901-s123.json
"$python_cmd" -m training.phase2.run --resume research/phase2/configs/p2-gru64-n7901-s42.json
"$python_cmd" -m training.phase2.run --resume research/phase2/configs/p2-history-matched.json
"$python_cmd" -m training.phase2.run --resume research/phase2/configs/p2-lr.json
"$python_cmd" -m training.phase2.run --resume research/phase2/configs/p2-lstm128-n7901-s42.json
"$python_cmd" -m training.phase2.run --resume research/phase2/configs/p2-patience2.json
"$python_cmd" -m training.phase2.run --resume research/phase2/configs/p2-patience8.json
"$python_cmd" -m training.phase2.run --resume research/phase2/configs/p2-scheduler-long.json
"$python_cmd" -m training.phase2.run --resume research/phase2/configs/p2-scheduler.json
"$python_cmd" -m training.phase2.run --resume research/phase2/configs/p2-seq128.json
"$python_cmd" -m training.phase2.run --resume research/phase2/configs/p2-short-gru128-n5000-s42.json
"$python_cmd" -m training.phase2.run --resume research/phase2/configs/p2-single.json
"$python_cmd" -m training.phase2.summarize
