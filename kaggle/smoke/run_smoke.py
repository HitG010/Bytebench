"""Kaggle script kernel (GPU T4 x2): bytebench smoke test for the Bolmo-1B triplet.

Code comes from the private dataset hiteshfigureout/bytebench-code (scripts/kaggle_code.py);
Kaggle unpacks the uploaded archive, so the kernel copies the unpacked tree.
The kernel installs transformers 4.57.3 and xlstm 2.0.4 but keeps Kaggle's PyTorch build: an
earlier kernel broke when pip replaced torch. If the Triton xLSTM kernels fail, the byte models
are tried again with TRITON_F32_DEFAULT=ieee.

Output: /kaggle/working/smoke_bolmo1b_T4*.json
"""
import glob
import json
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


def torch_version():
    r = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"], capture_output=True, text=True)
    return r.stdout.strip()


print("code build:", [os.path.basename(m) for m in glob.glob("/kaggle/input/**/build-*.txt", recursive=True)], flush=True)

# Kaggle unpacks the uploaded tar.gz, so look for the unpacked tree first.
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
first = f"{OUT}/smoke_bolmo1b_T4.json"
sh(sys.executable, "scripts/smoke_test.py", "--triplet", "bolmo1b", "--out", first, env=env, check=False)

if not os.path.exists(first):
    sys.exit("smoke test wrote no report; see the log above")
with open(first) as f:
    runs = json.load(f)["runs"]
if any(r["backend"] == "triton" and r["status"] != "ok" for r in runs):
    print("\nTriton failed; trying again with TRITON_F32_DEFAULT=ieee", flush=True)
    sh(
        sys.executable, "scripts/smoke_test.py", "--triplet", "bolmo1b", "--roles", "stage1", "final",
        "--backends", "triton", "--out", f"{OUT}/smoke_bolmo1b_T4_ieee.json",
        env=dict(env, TRITON_F32_DEFAULT="ieee"), check=False,
    )
