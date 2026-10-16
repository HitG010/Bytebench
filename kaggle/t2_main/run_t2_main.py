"""Kaggle script kernel (GPU T4 x2): T2 Devanagari main run, as in docs/preregistration_t2.md.

New items t2-00100..t2-00999, copy mode, 4 clean shots, span and shot answers in square brackets,
gold scoring (configs/t2_main.yaml). GPU type, kernels, float32 and decoding as in the T1 main run.
GPU 0: final, then parent. GPU 1: Stage 1. The kernel downloads MASSIVE 1.1 from Amazon (SHA-256
checked), builds the data and prints its SHA-256 for comparison with the preregistration.

Output: /kaggle/working/results/t2_main/t2_devanagari/*.jsonl and /kaggle/working/logs/*.log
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


def sh(*cmd, env=None, check=True):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, env=env, check=check).returncode


def torch_version():
    r = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"], capture_output=True, text=True)
    return r.stdout.strip()


def run_eval(roles, device):
    return [sys.executable, "scripts/run_eval.py", "--config", "configs/t2_main.yaml", "--offset", "100",
            "--roles", *roles, "--device", device, "--output-dir", f"{OUT}/results/t2_main"]


print("code build:", [os.path.basename(m) for m in glob.glob("/kaggle/input/**/build-*.txt", recursive=True)], flush=True)
shutil.rmtree(WORK, ignore_errors=True)
trees = glob.glob("/kaggle/input/**/src/bytebench/__init__.py", recursive=True)
tars = glob.glob("/kaggle/input/**/bytebench.tar.gz", recursive=True)
if trees:
    shutil.copytree(os.path.dirname(os.path.dirname(os.path.dirname(trees[0]))), WORK)
elif tars:
    os.makedirs(WORK)
    with tarfile.open(tars[0]) as tar:
        tar.extractall(WORK)
else:
    sys.exit("attach the dataset devyashb/bytebench-code")

before = torch_version()
sh(sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.3", "xlstm==2.0.4")
sh(sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", WORK)
after = torch_version()
print(f"torch before={before} after={after}", flush=True)
if before != after:
    print("WARNING: pip changed the torch build; results may not be valid", flush=True)

os.chdir(WORK)
env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1", TRANSFORMERS_VERBOSITY="error")
sh(sys.executable, "scripts/fetch_massive.py", env=env)
sh(sys.executable, "scripts/build_data.py", "--config", "configs/t2_main.yaml", env=env)
for path in ["data/processed/t2_clean.jsonl", "data/processed/t2_main_perturbed.jsonl"]:
    print("sha256", hashlib.sha256(open(path, "rb").read()).hexdigest(), path, flush=True)

workers = {"gpu0": [run_eval(["final", "parent"], "cuda:0")], "gpu1": [run_eval(["stage1"], "cuda:1")]}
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
sh("bash", "-c", f"wc -l {OUT}/results/t2_main/*/*.jsonl", check=False)
if any(codes.values()):
    sys.exit(1)
