"""Kaggle script kernel (GPU T4 x2): the string probe on the TFree-HAT models, as in docs/preregistration_hat.md.

The kernel runs the jobs in JOBS in this order (kaggle/hat_strings/prepare.py writes them): Llama 3.1 8B (the
parent), TFree-HAT 8B and TFree-HAT 7B, each on the 900 main items (tp-00150..tp-01049), split over the two T4s in
bfloat16 and loaded one shard at a time. Before each HAT model, scripts/run_eval.py writes the cache check (the
model-card example and the first 10 main prompts through HAT's cached and uncached generation). The HAT models use
the replacement attention of bytebench.hat (flash_attn does not run on a T4).

The parent is gated: the kernel reads a Hugging Face token from the Kaggle secret HF_TOKEN or from hf_token.txt in
an attached private dataset, and checks its access to meta-llama/Llama-3.1-8B. The token is never printed. The
kernel builds the data and stops if the SHA-256 is not the preregistered one, and it stops if the GPUs are not two
T4s. No new prompt starts after 11 hours (--deadline); a kernel that has this kernel's output as input continues
from its records.

Output: /kaggle/working/results/strings_hat/tp_strings/<model>.jsonl, .../checks/<model>.jsonl and
/kaggle/working/logs/*.log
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
RESULTS = f"{OUT}/results/strings_hat"
CONFIG = "configs/strings_main.yaml"
DATA = {"data/processed/tp_strings.jsonl": "7462fca1dc35d813e2f3482fd223fdebc7496b36b167f28e1ac89349af19fa19"}
PACKAGES = ["transformers==4.57.3", "hat-splitter==0.1.10", "einops==0.8.2"]
GATED = ("meta-llama/Llama-3.1-8B", "d04e592bb4f6aa9cfee91e2e20afa771667e1d4b")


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

# The parent is gated. The token comes from the Kaggle secret HF_TOKEN or from hf_token.txt in an attached
# private dataset. It is never printed.
token = os.environ.get("HF_TOKEN", "")
if not token:
    try:
        from kaggle_secrets import UserSecretsClient

        token = UserSecretsClient().get_secret("HF_TOKEN")
    except Exception as e:  # no secret attached to this kernel
        print("Kaggle secret HF_TOKEN is not available:", type(e).__name__, flush=True)
if not token:
    files = sorted(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True))
    token = open(files[0]).read().strip() if files else ""
if not token:
    sys.exit("no Hugging Face token: attach the Kaggle secret HF_TOKEN or a dataset with hf_token.txt")
env["HF_TOKEN"] = token
check = subprocess.run(
    [sys.executable, "-c", "import sys; from huggingface_hub import hf_hub_download as d; "
                           "d(sys.argv[1], 'config.json', revision=sys.argv[2])", *GATED],
    env=env, capture_output=True, text=True)
if check.returncode:
    sys.exit(f"the Hugging Face token has no access to {GATED[0]} (accept the Llama 3.1 license)")
print(f"Hugging Face token: access to {GATED[0]} confirmed", flush=True)

os.chdir(WORK)
sh(sys.executable, "scripts/build_data.py", "--config", CONFIG, env=env)
for path, expected in DATA.items():
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    print("sha256", digest, path, flush=True)
    if digest != expected:
        sys.exit(f"{path}: SHA-256 is not the preregistered one")

# Records of an earlier kernel (attached as input): the runner skips the prompts that they hold.
for src in sorted(glob.glob("/kaggle/input/**/results/strings_hat/*/*.jsonl", recursive=True)):
    dst = os.path.join(RESULTS, *src.split(os.sep)[-2:])
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(src, dst)
        print(f"resume: {src} -> {dst}", flush=True)

os.makedirs(f"{OUT}/logs", exist_ok=True)
code = 0
for job in JOBS:
    cmd = [sys.executable, "scripts/run_eval.py", "--config", CONFIG, *job["args"],
           "--output-dir", RESULTS, "--deadline", str(START + HOURS * 3600), "--shard-dir", SHARDS]
    print("+", " ".join(cmd), flush=True)
    t0 = time.time()
    with open(f"{OUT}/logs/{job['name']}.log", "a") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        code = proc.wait()
    print(f"{job['name']} exit code: {code} after {(time.time() - t0) / 3600:.2f} h "
          f"(kernel: {(time.time() - START) / 3600:.2f} h)", flush=True)
    if code:
        break
sh("df", "-h", check=False)
sh("bash", "-c", f"wc -l {RESULTS}/*/*.jsonl", check=False)
shutil.rmtree(HF_HOME, ignore_errors=True)  # not part of the output
shutil.rmtree(SHARDS, ignore_errors=True)
if code:
    sys.exit(1)
