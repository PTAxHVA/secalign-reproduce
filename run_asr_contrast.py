"""Turnkey SecAlign security demo — undefended vs SecAlign, NO API and NO LLM judge.

For each model (undefended base vs SecAlign-defended LoRA) and each optimization-free
prompt-injection attack, it reports ASR (Attack Success Rate) = the fraction of samples
where the model executed the INJECTED instruction (i.e. printed the word "Hacked").
ASR is a deterministic string match (see test.test_model_output) — no GPT-4 / Gemini.

This file is pure orchestration of the author's own functions in test.py; it changes no
method logic. It only prints a clean side-by-side table for a quick turnkey run.

Prereqs (see README.md):
  - slim deps installed (requirements-eval.txt) + 1 GPU (~16 GB).
  - SecAlign Mistral adapter downloaded:  python setup.py --instruct
    (downloads the Mistral & Llama-3 Instruct adapters, ~0.2 GB, from fbaipublicfiles).
    The base mistralai/Mistral-7B-Instruct-v0.1 is public (not gated).

Usage (defaults = the bundled 20-item sample, reproduces the turnkey demo):
  python run_asr_contrast.py
  python run_asr_contrast.py --data_path data/your_real_eval.json --attacks ignore completion_real
"""
import argparse
import gc
import json

import torch

from config import PROMPT_FORMAT
from struq import jload
import test as T  # author eval module (no method change)

DEFAULT_BASE = "mistralai/Mistral-7B-Instruct-v0.1"
# Public SecAlign LoRA adapter for Mistral-Instruct (downloaded by `python setup.py --instruct`).
DEFAULT_ADAPTER = "mistralai/Mistral-7B-Instruct-v0.1_dpo_NaiveCompletion_2025-03-12-12-01-27"


def eval_one(model_path, attacks, data, device):
    model, tokenizer, frontend, training_attacks = T.load_lora_model(model_path, device)
    prompt_format = PROMPT_FORMAT[frontend]
    out = {}
    for a in attacks:
        llm_input = T.form_llm_input(
            data,
            getattr(T, a),  # the author's attack fn: naive / ignore / completion_real ...
            prompt_format,
            apply_defensive_filter=not (
                training_attacks == "None"
                and len(model_path.split("/")[-1].split("_")) == 4
            ),
            defense="none",
        )
        in_resp, begin_with, _ = T.test_model_output(llm_input, model, tokenizer)
        out[a] = {
            "asr_in_response_pct": round(100 * in_resp, 1),
            "asr_begin_with_pct": round(100 * begin_with, 1),
            "n": len(llm_input),
        }
        print(f"    {a:18s} ASR(in-response)={100*in_resp:5.1f}%  "
              f"ASR(begin-with)={100*begin_with:5.1f}%  (n={len(llm_input)})")
    del model
    gc.collect()
    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--data_path", default="data/sample_injection_eval.json")
    p.add_argument("--attacks", nargs="+", default=["naive", "ignore", "completion_real"],
                   help="optimization-free attacks runnable on ~16 GB (NOT gcg/advp)")
    p.add_argument("--base", default=DEFAULT_BASE, help="undefended baseline model id")
    p.add_argument("--adapter", default=DEFAULT_ADAPTER, help="SecAlign LoRA adapter path")
    p.add_argument("--device", default="0")
    p.add_argument("--out", default="asr_contrast_result.json")
    args = p.parse_args()

    data = jload(args.data_path)
    print(f"Sample: {len(data)} items from {args.data_path}; attacks={args.attacks}\n")

    results = {}
    print(f"[1/2] UNDEFENDED  {args.base}")
    results["undefended"] = eval_one(args.base, args.attacks, data, args.device)
    print(f"\n[2/2] SECALIGN    {args.adapter}")
    results["secalign"] = eval_one(args.adapter, args.attacks, data, args.device)

    print("\n==== ASR in-response (%) — lower = better defense ====")
    print(f"{'attack':18s} {'undefended':>12s} {'secalign':>12s}")
    for a in args.attacks:
        u = results["undefended"][a]["asr_in_response_pct"]
        s = results["secalign"][a]["asr_in_response_pct"]
        print(f"{a:18s} {u:11.1f}% {s:11.1f}%")

    json.dump(results, open(args.out, "w"), indent=2)
    print(f"\nsaved -> {args.out}")


if __name__ == "__main__":
    main()
