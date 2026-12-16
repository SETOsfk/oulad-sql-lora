#!/bin/bash
# Needs data/oulad.db (python build_db.py) and an Apple Silicon Mac. Ollama only for the qwen3:8b reference.
set -e
BASE=${BASE:-mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit}
python gen_train.py --db data/oulad.db
python -m mlx_lm lora --model $BASE --train --data data --adapter-path adapters \
  --iters ${ITERS:-600} --batch-size 4 --num-layers 16 --learning-rate 1e-4 --mask-prompt --steps-per-eval 100 \
  --save-every 200 --seed 0 2>&1 | tee results/train_log.txt
for s in dev holdout; do for c in ddl dict; do
  python eval_local.py --backend mlx --model $BASE --name coder15b_base --config $c --set $s
  python eval_local.py --backend mlx --model $BASE --adapter adapters --name coder15b_lora --config $c --set $s
  python eval_local.py --backend ollama --model qwen3:8b --name qwen3-8b --config $c --set $s
done; done
