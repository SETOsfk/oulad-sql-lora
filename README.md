# oulad-sql-lora

Can a 1.5B model, fine-tuned with LoRA on a laptop, write SQL for one database well enough to be useful? I fine-tuned **Qwen2.5-Coder-1.5B-Instruct (4-bit)** with [MLX](https://github.com/ml-explore/mlx-lm) on a MacBook and tested it on the frozen questions of my earlier project, [oulad-text-to-sql](https://github.com/SETOsfk/oulad-text-to-sql) (Gemini). Everything runs locally.

**Who it is for:** teams whose data cannot leave the building. The question is how far a small model, trained in two hours on a laptop, gets on one database.

## Results

![Hold-out accuracy with table definitions only](docs/holdout.png)

Strict execution accuracy: the query's result must equal the result of a hand-written gold query. `ddl` = the model sees only the table definitions; `dict` = plus my data dictionary.

| Model | Dev ddl (60) | Dev dict (60) | Hold-out ddl (20) | Hold-out dict (20) | s/question |
|---|---|---|---|---|---|
| Coder-1.5B, base | 23.3% | 28.3% | 10.0% | 20.0% | 1.4–4.0 |
| Coder-1.5B + LoRA | 21.7% | 25.0% | **50.0%** | 35.0% | 1.4–4.2 |
| qwen3:8b (Ollama, no training) | 31.7% | 38.3% | 25.0% | 25.0% | 6.0–7.8 |
| Gemini flash-lite (earlier project) | 93.3% | 93.3% | 80.0% | 95.0% | API |

Exact McNemar tests, LoRA vs base:

| Set | Only LoRA right | Only base right | p |
|---|---|---|---|
| Dev ddl | 9 | 10 | 1.00 |
| Dev dict | 6 | 8 | 0.79 |
| Hold-out ddl | 10 | 2 | **0.039** |
| Hold-out dict | 6 | 3 | 0.51 |

LoRA vs qwen3:8b on hold-out ddl: 9 vs 4, p = 0.27.

## What it shows

- **LoRA helped on the hold-out set only.** 2/20 → 10/20 with table definitions only (p = 0.039). On the 60 dev questions it did not help (p = 1.00).
- **Most of the gain is learned value spellings, not better SQL.** Of the 10 hold-out questions LoRA fixed, most need an exact stored value the model is never shown in `ddl` mode: `'55<='`, `'No Formal quals'`, `'Lower Than A Level'`, `'90-100%'`, `disability='Y'`. The training pairs contain these spellings; the hold-out set happens to have more value questions than dev. This is the same effect the data dictionary had for Gemini, now baked into 20 MB of weights.
- **It is not template memorisation.** Only 2 of the 80 eval queries have the same SQL shape (literals masked) as any training query; LoRA's 9 extra hold-out wins all come from shapes it never saw.
- **A small local model is still far from Gemini** (50% vs 80–95%). With the dictionary in the prompt, LoRA gains nothing significant: the two carry the same knowledge.
- The fine-tuned 1.5B model answers in ~1.5 s per question on a laptop, about 4× faster than qwen3:8b, and beat it on hold-out ddl, but not significantly.

## How

1. `gen_train.py` fills ~40 question/SQL templates (English + Turkish) with random values from the schema and the dictionary. Each pair is kept only if its SQL runs and returns something other than zero/NULL; pairs whose SQL equals an eval gold query (2) or whose question is too close to an eval question (13) are dropped. Result: 1,023 train / 113 valid pairs.
2. LoRA: rank 8 on 16 layers (5.3 M trainable parameters, 0.34%), batch 4, 600 steps, lr 1e-4, prompt masked. 112 min on an Apple Silicon MacBook (16 GB). Adapter: 20 MB.
3. `eval_local.py` runs the original `evaluate.py` unchanged with a local model in place of Gemini (same prompts, same 60 dev + 20 frozen hold-out questions). `overlap.py` measures how close each eval question is to the training data.

Validation loss fell to ~0.004, which says nothing about generalisation: train and validation pairs come from the same templates. The eval questions are the real test.

## Run

```bash
pip install mlx-lm
python build_db.py               # OULAD CSVs (CC BY 4.0) -> data/oulad.db
./run_all.sh                     # generate data, train, evaluate (Ollama needed only for qwen3:8b)
python overlap.py
```

## Limits

- 20 hold-out questions is small; one significant result out of four comparisons, and dev disagrees.
- One base model, one training run, one seed.
- The training templates were written by someone (me) who had seen the eval questions; exact-SQL and near-duplicate questions were removed, and `overlap.py` reports what remains.
- Training data is synthetic and covers one database. This is a single-database specialist, not a general text-to-SQL model.

Data: Kuzilek, Hlosta, Zdrahal, *Open University Learning Analytics Dataset*, Scientific Data, 2017 (CC BY 4.0). `agent.py`, `evaluate.py`, `build_db.py`, `dictionary.json` and the question files are copied from oulad-text-to-sql.
