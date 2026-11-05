"""Kaggle script kernel (GPU T4 x2): smoke test for the Bolmo-7B set (Phase B, run 3).

Question: do Olmo-3-1025-7B, Bolmo-7B-Stage1 and Bolmo-7B run on 2 x T4 as the Bwen-8B set does (float16,
split over both GPUs, shard-by-shard loading), and how long do they take per prompt?

Only pilot items run (T1 t1-00000..t1-00004, T2 t2-00000..t2-00009), so that no main-run item is seen
before the preregistration. Copy mode, clean shots, gold scoring, as in the main runs. Then each model
runs the first 3 T1 items in bfloat16 (emulated on a T4), to compare the answers with float16. The kernel
also prints what the 7B tokenizers do to the T2 noise (NFC or not).

Output: /kaggle/working/results/smoke_7b/<dtype>/<task folder>/<model>.jsonl and /kaggle/working/logs/*.log
"""
import glob
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import time

START = time.time()
WORK = "/kaggle/working/bytebench"
OUT = "/kaggle/working"
RESULTS = f"{OUT}/results/smoke_7b"
ROLES = ["parent", "stage1", "final"]
TASKS = {"t1": ("configs/t1_main.yaml", 5), "t2": ("configs/t2_main.yaml", 10)}


def sh(*cmd, env=None, check=True):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, env=env, check=check).returncode


def torch_version():
    r = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"], capture_output=True, text=True)
    return r.stdout.strip()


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

HF_HOME, SHARDS = f"{OUT}/hf_home", f"{OUT}/shards"
env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1", TRANSFORMERS_VERBOSITY="error",
           HF_HOME=HF_HOME, HF_HUB_DISABLE_XET="1")

os.chdir(WORK)
sh(sys.executable, "scripts/fetch_massive.py", env=env)
for task, (config, _) in TASKS.items():
    sh(sys.executable, "scripts/build_data.py", "--config", config, env=env)
for path in sorted(glob.glob("data/processed/*.jsonl")):
    print("sha256", hashlib.sha256(open(path, "rb").read()).hexdigest(), path, flush=True)
sh(sys.executable, "scripts/inspect_t2_tokenizers.py", "--config", "configs/t2_main.yaml", "--triplets", "bolmo7b", env=env, check=False)


def run(config, role, dtype, limit):
    cmd = [sys.executable, "scripts/run_eval.py", "--config", config, "--limit", str(limit), "--triplets", "bolmo7b",
           "--roles", role, "--device", "split", "--dtype", dtype, "--shard-dir", SHARDS,
           "--output-dir", f"{RESULTS}/{dtype}"]
    t0 = time.time()
    code = sh(*cmd, env=env, check=False)
    print(f"{role} {dtype} {config}: exit code {code} after {(time.time() - t0) / 60:.1f} minutes", flush=True)
    return code


codes = []
for role in ROLES:
    for task, (config, limit) in TASKS.items():
        codes.append(run(config, role, "float16", limit))
    codes.append(run(TASKS["t1"][0], role, "bfloat16", 3))
    sh("nvidia-smi", check=False)
sh("df", "-h", check=False)
sh("bash", "-c", f"wc -l {RESULTS}/*/*/*.jsonl", check=False)
shutil.rmtree(HF_HOME, ignore_errors=True)  # not part of the output
shutil.rmtree(SHARDS, ignore_errors=True)
print(f"total: {(time.time() - START) / 3600:.2f} h; exit codes {codes}", flush=True)
if any(codes):
    sys.exit(1)
