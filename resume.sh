#!/bin/bash
# Resume run_all.sh: train only if no adapter, skip eval runs whose .md exists.
cd "$(dirname "$0")"; export PATH="$PWD/.venv/bin:$PATH"
BASE=${BASE:-mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit}
if [ ! -f adapters/adapters.safetensors ]; then
  python -m mlx_lm lora --model $BASE --train --data data --adapter-path adapters \
    --iters ${ITERS:-600} --batch-size 4 --num-layers 16 --learning-rate 1e-4 --mask-prompt --steps-per-eval 100 \
    --save-every 200 --seed 0 2>&1 | tee results/train_log.txt
fi
for s in dev holdout; do for c in ddl dict; do
  pre=$([ $s = dev ] && echo "" || echo "${s}_")
  [ -f results/${pre}${c}__coder15b_base.md ] || python eval_local.py --backend mlx --model $BASE --name coder15b_base --config $c --set $s
  [ -f results/${pre}${c}__coder15b_lora.md ] || python eval_local.py --backend mlx --model $BASE --adapter adapters --name coder15b_lora --config $c --set $s
  [ -f results/${pre}${c}__qwen3-8b.md ] || python eval_local.py --backend ollama --model qwen3:8b --name qwen3-8b --config $c --set $s
done; done
echo ALL_DONE
