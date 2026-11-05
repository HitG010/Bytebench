"""Kaggle script kernel (GPU T4 x2): T1 copy mode with noisy shots, as in docs/preregistration_noisy_shots.md.

Items t1-00100..t1-00999 and the noise draws of the T1 main run, configs/t1_noisy_shots.yaml (2 noisy +
2 clean matched shots). GPU type, float32 and decoding as in the T1 main run; no gold scoring. GPU 0:
final, then parent. GPU 1: Stage 1. The kernel builds the data and stops if its SHA-256 is not the
preregistered one, and it stops if the GPUs are not two T4s.

Environment check: before its noisy-shot prompts, each model runs the first 20 items and their noise
draws with clean shots, as in the T1 main run. scripts/confirmatory_shots.py compares these outputs
with the T1 main records, because the design contrast compares the two runs.

Output: /kaggle/working/results/noisy_shots_main/t1_identifiers/*.jsonl,
/kaggle/working/results/noisy_shots_check/t1_identifiers/*.jsonl and /kaggle/working/logs/*.log
"""
import glob
import hashlib
import os
import shlex
import shutil
import subprocess
import sys
import tarfile

WORK = "/kaggle/working/bytebench"
OUT = "/kaggle/working"
RESULTS = f"{OUT}/results/noisy_shots_main"
CHECK = f"{OUT}/results/noisy_shots_check"
CONFIG = "configs/t1_noisy_shots.yaml"
DATA = {  # files and SHA-256 as in docs/preregistration_noisy_shots.md (the data of the T1 main run)
    "data/processed/t1_identifiers.jsonl": "f65874cb3572720a70d2c3fc0cb93785439bb266be49d2a5c5e372994d090023",
    "data/processed/t1_main_perturbed.jsonl": "970b674efc734b9bca916929bfdb82f381a1956844019445e1d9c9e035a23c9b",
}


def sh(*cmd, env=None, check=True):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, env=env, check=check).returncode


def torch_version():
    r = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"], capture_output=True, text=True)
    return r.stdout.strip()


def run_eval(roles, device):
    return [sys.executable, "scripts/run_eval.py", "--config", CONFIG, "--offset", "100", "--roles", *roles,
            "--device", device, "--dtype", "float32", "--output-dir", RESULTS]


def run_check(roles, device):
    return [sys.executable, "scripts/run_eval.py", "--config", "configs/t1_main.yaml", "--offset", "100", "--limit", "20",
            "--roles", *roles, "--device", device, "--dtype", "float32", "--no-score-gold", "--output-dir", CHECK]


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
sh(sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.3", "xlstm==2.0.4")
sh(sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", WORK)
after = torch_version()
print(f"torch before={before} after={after}", flush=True)
if before != after:
    print("WARNING: pip changed the torch build; results may not be valid", flush=True)

os.chdir(WORK)
env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1", TRANSFORMERS_VERBOSITY="error")
sh(sys.executable, "scripts/build_data.py", "--config", CONFIG, env=env)
for path, expected in DATA.items():
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    print("sha256", digest, path, flush=True)
    if digest != expected:
        sys.exit(f"{path}: SHA-256 is not the preregistered one")

workers = {"gpu0": [run_check(["final", "parent"], "cuda:0"), run_eval(["final", "parent"], "cuda:0")],
           "gpu1": [run_check(["stage1"], "cuda:1"), run_eval(["stage1"], "cuda:1")]}
os.makedirs(f"{OUT}/logs", exist_ok=True)
procs = {}
for name, cmds in workers.items():
    chain = " && ".join(shlex.join(c) for c in cmds)
    print(f"+ [{name}] {chain}", flush=True)
    log = open(f"{OUT}/logs/{name}.log", "w")
    procs[name] = subprocess.Popen(["bash", "-c", chain], env=env, stdout=log, stderr=subprocess.STDOUT)
codes = {name: p.wait() for name, p in procs.items()}
print("exit codes:", codes, flush=True)
for f in sorted(glob.glob(f"{OUT}/logs/*.log")):
    print(f"\n===== {os.path.basename(f)} (last 20 lines) =====")
    print("".join(open(f).readlines()[-20:]), flush=True)
sh("bash", "-c", f"wc -l {RESULTS}/*/*.jsonl {CHECK}/*/*.jsonl", check=False)
if any(codes.values()):
    sys.exit(1)
