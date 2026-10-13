"""Kaggle script kernel (GPU T4 x2): Phase 1 pilot of T1 on the Bolmo-1B triplet.

100 clean items and their seed-0 perturbations, copy mode, with gold scoring. GPU 0 runs the
parent and Stage 1, GPU 1 runs the final model (sequential on GPU 0 if only one GPU is present).
The data is rebuilt here; its SHA-256 is printed so that it can be compared with the local build.

Output: /kaggle/working/results/t1_identifiers/*.jsonl and /kaggle/working/logs/*.log
"""
import glob
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile

WORK = "/kaggle/working/bytebench"
OUT = "/kaggle/working"
PILOT = ["--limit", "100", "--seeds", "0", "--modes", "copy", "--output-dir", f"{OUT}/results"]


def sh(*cmd, env=None, check=True):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, env=env, check=check).returncode


def torch_version():
    r = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"], capture_output=True, text=True)
    return r.stdout.strip()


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
    sys.exit("attach the dataset hiteshfigureout/bytebench-code")

before = torch_version()
sh(sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.3", "xlstm==2.0.4")
sh(sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", WORK)
after = torch_version()
print(f"torch before={before} after={after}", flush=True)
if before != after:
    print("WARNING: pip changed the torch build; results may not be valid", flush=True)

os.chdir(WORK)
env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1", TRANSFORMERS_VERBOSITY="error")
sh(sys.executable, "scripts/build_data.py", env=env)
for path in ["data/processed/t1_identifiers.jsonl", "data/processed/t1_perturbed.jsonl"]:
    print("sha256", hashlib.sha256(open(path, "rb").read()).hexdigest(), path, flush=True)

n_gpu = int(subprocess.run([sys.executable, "-c", "import torch; print(torch.cuda.device_count())"],
                           capture_output=True, text=True).stdout.strip() or 0)
print("GPUs:", n_gpu, flush=True)
os.makedirs(f"{OUT}/logs", exist_ok=True)
jobs = [(["parent", "stage1"], "cuda:0"), (["final"], "cuda:1")] if n_gpu >= 2 else [(["parent", "stage1", "final"], "cuda:0")]
procs = []
for roles, device in jobs:
    cmd = [sys.executable, "scripts/run_eval.py", "--roles", *roles, "--device", device, *PILOT]
    log = open(f"{OUT}/logs/{'_'.join(roles)}.log", "w")
    print("+", " ".join(cmd), f"> logs/{'_'.join(roles)}.log", flush=True)
    procs.append((roles, subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)))
codes = {"+".join(roles): p.wait() for roles, p in procs}
print("exit codes:", codes, flush=True)
for f in sorted(glob.glob(f"{OUT}/logs/*.log")):
    print(f"\n===== {os.path.basename(f)} (last 15 lines) =====")
    print("".join(open(f).readlines()[-15:]), flush=True)
sh("bash", "-c", f"wc -l {OUT}/results/t1_identifiers/*.jsonl", check=False)
if any(codes.values()):
    sys.exit(1)
