"""Kaggle script kernel (GPU T4 x2): first check of the TFree-HAT models with the replacement attention
(bytebench.hat), before any preregistration of the generality test.

For each model in JOBS (both are split over the two T4s in bfloat16, the released dtype, and loaded one shard at a
time), scripts/run_eval.py first writes the check file: the model-card example ("When was Rome founded?" with the
Llama template) and the first 10 smoke prompts, each through HAT's cached and uncached generation. Then it runs the
150 smoke items of the string probe (tp-00000..tp-00149; not the main items). No Hugging Face token is needed: both
models are public. The kernel builds the data and stops if the SHA-256 is not the preregistered one, and it stops if
the GPUs are not two T4s.

Output: /kaggle/working/results/hat_smoke/checks/<model>.jsonl, /kaggle/working/results/hat_smoke/tp_strings/<model>.jsonl
and /kaggle/working/logs/*.log
"""
import glob
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import time

JOBS = []  # set by prepare.py: dicts with name and args (the arguments of scripts/run_eval.py)
HOURS = 11.0

START = time.time()
WORK = "/kaggle/working/bytebench"
OUT = "/kaggle/working"
CONFIG = "configs/strings_main.yaml"
DATA = {"data/processed/tp_strings.jsonl": "7462fca1dc35d813e2f3482fd223fdebc7496b36b167f28e1ac89349af19fa19"}
PACKAGES = ["transformers==4.57.3", "hat-splitter==0.1.10", "einops==0.8.2"]


def sh(*cmd, env=None, check=True):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, env=env, check=check).returncode


def torch_version():
    r = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"], capture_output=True, text=True)
    return r.stdout.strip()


print("jobs:", [j["name"] for j in JOBS], flush=True)
gpus = subprocess.run(["nvidia-smi", "--query-gpu=name", "--format=csv,noheader"], capture_output=True, text=True).stdout.split("\n")
gpus = [g.strip() for g in gpus if g.strip()]
print("gpus:", gpus, flush=True)
if len(gpus) != 2 or not all("T4" in g for g in gpus):
    sys.exit(f"expected two T4 GPUs, got {gpus}")

print("code build:", sorted(os.path.basename(m) for m in glob.glob("/kaggle/input/**/build-*.txt", recursive=True)), flush=True)
shutil.rmtree(WORK, ignore_errors=True)
trees = sorted(glob.glob("/kaggle/input/**/src/bytebench/__init__.py", recursive=True))
tars = sorted(glob.glob("/kaggle/input/**/bytebench.tar.gz", recursive=True))
if trees:
    shutil.copytree(os.path.dirname(os.path.dirname(os.path.dirname(trees[0]))), WORK)
elif tars:
    os.makedirs(WORK)
    with tarfile.open(tars[0]) as tar:
        tar.extractall(WORK)
else:
    sys.exit("attach the code dataset (<user>/bytebench-code)")

before = torch_version()
sh(sys.executable, "-m", "pip", "install", "-q", *PACKAGES)
sh(sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", WORK)
after = torch_version()
print(f"torch before={before} after={after}", flush=True)
if before != after:
    print("WARNING: pip changed the torch build; results may not be valid", flush=True)
sh(sys.executable, "-c", "import importlib.metadata as m; print({p: m.version(p) for p in "
   "('torch', 'transformers', 'accelerate', 'hat-splitter', 'einops', 'safetensors', 'huggingface-hub')}); "
   "import importlib.util as u; print('flash_attn installed:', u.find_spec('flash_attn') is not None)", check=False)
sh("df", "-h", check=False)

HF_HOME, SHARDS = f"{OUT}/hf_home", f"{OUT}/shards"  # small files, and one checkpoint shard at a time
env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1", TRANSFORMERS_VERBOSITY="error",
           HF_HOME=HF_HOME, HF_HUB_DISABLE_XET="1")

os.chdir(WORK)
sh(sys.executable, "scripts/build_data.py", "--config", CONFIG, env=env)
for path, expected in DATA.items():
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    print("sha256", digest, path, flush=True)
    if digest != expected:
        sys.exit(f"{path}: SHA-256 is not the preregistered one")

os.makedirs(f"{OUT}/logs", exist_ok=True)
code = 0
for job in JOBS:
    cmd = [sys.executable, "scripts/run_eval.py", "--config", CONFIG, *job["args"],
           "--output-dir", f"{OUT}/results/hat_smoke", "--deadline", str(START + HOURS * 3600), "--shard-dir", SHARDS]
    print("+", " ".join(cmd), flush=True)
    t0 = time.time()
    with open(f"{OUT}/logs/{job['name']}.log", "w") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        code = proc.wait()
    print(f"{job['name']} exit code: {code} after {(time.time() - t0) / 3600:.2f} h", flush=True)
    if code:
        break
sh("df", "-h", check=False)
sh("bash", "-c", f"wc -l {OUT}/results/hat_smoke/*/*.jsonl", check=False)
shutil.rmtree(HF_HOME, ignore_errors=True)  # not part of the output
shutil.rmtree(SHARDS, ignore_errors=True)
if code:
    sys.exit(1)
