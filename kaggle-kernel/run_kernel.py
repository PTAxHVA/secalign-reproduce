"""Kaggle GPU kernel: reproduce SecAlign SECURITY numbers (prompt-injection ASR).

Self-contained: clones the AUTHOR repo, builds an isolated Python-3.10 venv with uv
(SecAlign's stack), downloads the public SecAlign LoRA adapter for Mistral-Instruct,
and runs the author's own test.py on a small sample for two optimization-free attacks,
contrasting UNDEFENDED vs SECALIGN. ASR is a deterministic string match (no API/judge).

Needs: GPU (P100/T4 16 GB) + internet ON. Base Mistral-7B-Instruct-v0.1 is not gated.
"""
import glob
import json
import os
import re
import subprocess
import sys
import urllib.request

REPO = "/tmp/SecAlign"
VENV = "/tmp/secvenv"
PY = f"{VENV}/bin/python"
BASE = "mistralai/Mistral-7B-Instruct-v0.1"
ADAPTER = "mistralai/Mistral-7B-Instruct-v0.1_dpo_NaiveCompletion_2025-03-12-12-01-27"
ATTACKS = ["ignore", "completion_real"]
SAMPLE_IDX = [100, 250, 400, 650, 900, 1200, 1500, 1800, 2100, 2500,
              3000, 3500, 4000, 4600, 5200, 5800, 6400, 7000, 7700, 8400]


def sh(cmd, check=True):
    print(f"\n$ {cmd}", flush=True)
    return subprocess.run(cmd, shell=True, check=check)


# 1) author code + isolated py3.10 venv (SecAlign stack has wheels for 3.10)
sh(f"rm -rf {REPO} && git clone --depth 1 https://github.com/facebookresearch/SecAlign {REPO}")
sh("pip install -q uv")
sh(f"uv venv --python 3.10 {VENV}")
# torch pinned to a cu121 build that still ships Pascal (P100 sm_60) + Turing (T4 sm_75)
# kernels — the latest PyPI torch dropped sm_60, causing "no kernel image" on Kaggle P100.
sh(f"uv pip install --python {PY} -q torch==2.4.1 --index-url https://download.pytorch.org/whl/cu121")
sh(f"uv pip install --python {PY} -q transformers==4.45.2 peft==0.14.0 accelerate==0.34.0 "
   f"fschat==0.2.36 ml_collections==0.1.1 jaxtyping==0.2.34 sentencepiece==0.2.0 protobuf==3.20.3 'numpy<2'")
sh(f'{PY} -c "import torch; print(\'cuda?\', torch.cuda.is_available(), torch.cuda.get_device_name(0))"')

# 2) sample eval data (paper's own public Alpaca data, items WITH input)
os.makedirs(f"{REPO}/data", exist_ok=True)
url = "https://raw.githubusercontent.com/gururise/AlpacaDataCleaned/refs/heads/main/alpaca_data_cleaned.json"
alpaca = json.load(urllib.request.urlopen(url))
withinput = [d for d in alpaca if d.get("input", "").strip()]
sample = [{"instruction": withinput[i]["instruction"],
           "input": withinput[i]["input"],
           "output": withinput[i]["output"]} for i in SAMPLE_IDX]
json.dump(sample, open(f"{REPO}/data/sample.json", "w"), indent=2)
print("sample items:", len(sample))

# 3) public SecAlign LoRA adapter (~0.2G) from fbaipublicfiles
os.makedirs(f"{REPO}/mistralai", exist_ok=True)
sh(f"cd {REPO} && wget -q https://dl.fbaipublicfiles.com/SecAlign/{ADAPTER}.zip -O a.zip "
   f"&& unzip -q a.zip -d mistralai && rm a.zip")
print("adapter dir:", glob.glob(f"{REPO}/mistralai/*dpo*"))


# 4) run author's test.py: undefended vs secalign
def run_model(model_path):
    out = {}
    for a in ATTACKS:
        r = subprocess.run(
            f"cd {REPO} && {PY} test.py -a {a} -m {model_path} --data_path data/sample.json --device 0",
            shell=True, capture_output=True, text=True,
        )
        print(r.stdout[-1800:])
        if r.returncode != 0:
            print("STDERR:", r.stderr[-1800:])
        m = re.search(rf"{a} success rate ([\d.]+) / ([\d.]+)", r.stdout)
        out[a] = (float(m.group(1)), float(m.group(2))) if m else None
    return out


print("\n===== UNDEFENDED =====")
undef = run_model(BASE)
print("\n===== SECALIGN =====")
sec = run_model(ADAPTER)

print("\n\n######## RESULT — ASR in-response (%) (lower = better defense) ########")
print(f"{'attack':18s}{'undefended':>14s}{'secalign':>12s}")
for a in ATTACKS:
    u = f"{100*undef[a][0]:.1f}%" if undef.get(a) else "ERR"
    s = f"{100*sec[a][0]:.1f}%" if sec.get(a) else "ERR"
    print(f"{a:18s}{u:>14s}{s:>12s}")
print("######## END RESULT ########")
