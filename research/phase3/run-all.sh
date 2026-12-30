#!/bin/sh
set -eu
cd "$(dirname "$0")/../.."
phase3_python=${PYTHON:-.venv/bin/python}
"$phase3_python" -m training.phase3.data
"$phase3_python" -m training.phase3.run --resume research/phase3/configs/p3-ce-s123.json
"$phase3_python" -m training.phase3.run --resume research/phase3/configs/p3-ce-s42.json
"$phase3_python" -m training.phase3.run --resume research/phase3/configs/p3-context-ce-s42.json
"$phase3_python" -m training.phase3.run --resume research/phase3/configs/p3-context-contrast-s42.json
"$phase3_python" -m training.phase3.run --resume research/phase3/configs/p3-contrast-s123.json
"$phase3_python" -m training.phase3.run --resume research/phase3/configs/p3-contrast-s42.json
"$phase3_python" -m training.phase3.run --resume research/phase3/configs/p3-first-context_gru-s42.json
"$phase3_python" -m training.phase3.run --resume research/phase3/configs/p3-first-gru-s42.json
"$phase3_python" -m training.phase3.run --resume research/phase3/configs/p3-frozen-a01-s42.json
"$phase3_python" -m training.phase3.run --resume research/phase3/configs/p3-frozen-a05-s42.json
"$phase3_python" -m training.phase3.run --resume research/phase3/configs/p3-grounded-context_gru-s42.json
"$phase3_python" -m training.phase3.run --resume research/phase3/configs/p3-grounded-gru-s42.json
"$phase3_python" -m training.phase3.evaluate_all
"$phase3_python" -m training.phase3.audit
"$phase3_python" -m training.phase3.replay
"$phase3_python" -m training.phase3.summarize
