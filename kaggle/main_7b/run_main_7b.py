"""Kaggle script kernel (GPU T4 x2): Bolmo-7B main runs, as in docs/preregistration_7b.md.

Each kernel runs the jobs in JOBS (kaggle/main_7b/prepare.py writes one kernel folder per job list). A job
is one task and one model of the Bolmo-7B set: the model is split over both T4s in float16 and loaded one
shard at a time (docs/smoke_7b.md). Items, noise draws, prompts and decoding are the same as in the 1B and
8B main runs (configs/t1_main.yaml, configs/t2_main.yaml, --offset 100). The kernel builds the data and stops
if its SHA-256 is not the preregistered one, and it stops if the GPUs are not two T4s.

Kaggle stops a kernel after 12 hours. No new prompt starts after 11 hours (--deadline); a kernel that has this
kernel's output as input continues from its records.

Output: /kaggle/working/results/main_7b/<task folder>/<model>.jsonl and /kaggle/working/logs/*.log
"""
import glob
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import time

JOBS = [("t2", "parent"), ("t1", "parent")]  # (task, role); set by prepare.py
HOURS = 11.0

START = time.time()
WORK = "/kaggle/working/bytebench"
OUT = "/kaggle/working"
RESULTS = f"{OUT}/results/main_7b"
DATA = {  # files and SHA-256 as in docs/preregistration_7b.md (the data of the 1B and 8B main runs)
    "t1": {"data/processed/t1_identifiers.jsonl": "f65874cb3572720a70d2c3fc0cb93785439bb266be49d2a5c5e372994d090023",
           "data/processed/t1_main_perturbed.jsonl": "970b674efc734b9bca916929bfdb82f381a1956844019445e1d9c9e035a23c9b"},
    "t2": {"data/processed/t2_clean.jsonl": "9a0c1377e111d69beaa2486ee98c7a9c6d7ff6f03df275064c29f927cf3e5c07",
           "data/processed/t2_main_perturbed.jsonl": "47d2b8922ad6143229b7648dbb35ef56e5a9f0d0477e16c68194a5d06352e1e2"},
}


def sh(*cmd, env=None, check=True):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, env=env, check=check).returncode


def torch_version():
    r = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"], capture_output=True, text=True)
    return r.stdout.strip()


print("jobs:", JOBS, flush=True)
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
sh("df", "-h", check=False)

HF_HOME, SHARDS = f"{OUT}/hf_home", f"{OUT}/shards"  # small files, and one checkpoint shard at a time
env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1", TRANSFORMERS_VERBOSITY="error",
           HF_HOME=HF_HOME, HF_HUB_DISABLE_XET="1")

os.chdir(WORK)
tasks = sorted({task for task, _ in JOBS})
if "t2" in tasks:
    sh(sys.executable, "scripts/fetch_massive.py", env=env)
for task in tasks:
    sh(sys.executable, "scripts/build_data.py", "--config", f"configs/{task}_main.yaml", env=env)
    for path, expected in DATA[task].items():
        digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
        print("sha256", digest, path, flush=True)
        if digest != expected:
            sys.exit(f"{path}: SHA-256 is not the preregistered one")

# Records of an earlier kernel (attached as input): the runner skips the prompts that they hold.
for src in sorted(glob.glob("/kaggle/input/**/results/main_7b/*/*.jsonl", recursive=True)):
    dst = os.path.join(RESULTS, *src.split(os.sep)[-2:])
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(src, dst)
        print(f"resume: {src} -> {dst}", flush=True)

os.makedirs(f"{OUT}/logs", exist_ok=True)
code = 0
for task, role in JOBS:
    cmd = [sys.executable, "scripts/run_eval.py", "--config", f"configs/{task}_main.yaml", "--offset", "100",
           "--triplets", "bolmo7b", "--roles", role, "--device", "split", "--dtype", "float16",
           "--shard-dir", SHARDS, "--output-dir", RESULTS, "--deadline", str(START + HOURS * 3600)]
    print("+", " ".join(cmd), flush=True)
    with open(f"{OUT}/logs/{task}-{role}.log", "w") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        code = proc.wait()
    print(f"{task}-{role} exit code: {code} after {(time.time() - START) / 3600:.2f} h", flush=True)
    if code:
        break
sh("df", "-h", check=False)
sh("bash", "-c", f"wc -l {RESULTS}/*/*.jsonl", check=False)
shutil.rmtree(HF_HOME, ignore_errors=True)  # not part of the output
shutil.rmtree(SHARDS, ignore_errors=True)
if code:
    sys.exit(1)
