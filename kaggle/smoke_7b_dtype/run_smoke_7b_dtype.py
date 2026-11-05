"""Kaggle script kernel (GPU T4 x2): dtype check for the Bolmo-7B byte models (scripts/smoke_7b_dtype.py).

Pilot items only. Output: /kaggle/working/results/smoke_7b_dtype/ (records and summary.json)
"""
import glob
import os
import shutil
import subprocess
import sys
import tarfile

WORK = "/kaggle/working/bytebench"
OUT = "/kaggle/working"


def sh(*cmd, env=None, check=True):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, env=env, check=check).returncode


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

sh(sys.executable, "-m", "pip", "install", "-q", "transformers==4.57.3", "xlstm==2.0.4")
sh(sys.executable, "-m", "pip", "install", "-q", "--no-deps", "-e", WORK)

env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1", TRANSFORMERS_VERBOSITY="error",
           HF_HOME=f"{OUT}/hf_home", HF_HUB_DISABLE_XET="1", PYTORCH_CUDA_ALLOC_CONF="expandable_segments:True")
os.chdir(WORK)
sh(sys.executable, "scripts/fetch_massive.py", env=env)
for config in ["configs/t1_main.yaml", "configs/t2_main.yaml"]:
    sh(sys.executable, "scripts/build_data.py", "--config", config, env=env)
code = sh(sys.executable, "scripts/smoke_7b_dtype.py", "--out", f"{OUT}/results/smoke_7b_dtype", "--shards", f"{OUT}/shards",
          env=env, check=False)
shutil.rmtree(f"{OUT}/hf_home", ignore_errors=True)  # not part of the output
shutil.rmtree(f"{OUT}/shards", ignore_errors=True)
if code:
    sys.exit(code)
