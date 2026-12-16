"""Run the original evaluate.py with a local model instead of Gemini.

python eval_local.py --backend mlx --model mlx-community/Qwen2.5-Coder-1.5B-Instruct-4bit [--adapter adapters] --name coder15b_lora --config ddl --set holdout
python eval_local.py --backend ollama --model qwen3:8b --name qwen3-8b --config dict --set dev
Results land in results/<set>_<config>__<name>.jsonl/.md, same format as the Gemini runs.
"""
import argparse, json, sys, time, urllib.request
import agent, evaluate


def mlx_llm(model, adapter):
    from mlx_lm import load, generate
    m, tok = load(model, adapter_path=adapter)

    def llm(system, prompt):
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": prompt}]
        text = tok.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
        return generate(m, tok, prompt=text, max_tokens=400)  # greedy by default
    return llm


def ollama_llm(model):
    def llm(system, prompt):
        body = json.dumps({"model": model, "stream": False, "think": False, "options": {"temperature": 0, "num_ctx": 8192},
                           "messages": [{"role": "system", "content": system}, {"role": "user", "content": prompt}]}).encode()
        req = urllib.request.Request("http://localhost:11434/api/chat", body, {"Content-Type": "application/json"})
        return json.loads(urllib.request.urlopen(req, timeout=600).read())["message"]["content"]
    return llm


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--backend", choices=["mlx", "ollama"], required=True)
    ap.add_argument("--model", required=True); ap.add_argument("--adapter"); ap.add_argument("--name", required=True)
    a, rest = ap.parse_known_args()
    base = mlx_llm(a.model, a.adapter) if a.backend == "mlx" else ollama_llm(a.model)
    stats = {"calls": 0, "sec": 0.0}

    def timed(system, prompt):
        t0 = time.time(); out = base(system, prompt)
        stats["calls"] += 1; stats["sec"] += time.time() - t0
        return out
    agent.make_llm = lambda *_, **__: timed  # evaluate.main builds the llm through this
    sys.argv = [sys.argv[0], *rest, "--model", a.name]
    evaluate.main()
    print(f"local calls: {stats['calls']}, mean {stats['sec'] / max(1, stats['calls']):.2f} s/call")
