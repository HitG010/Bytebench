"""Kaggle script kernel (GPU T4 x2): smoke test for the Bwen-8B set (scripts/smoke_8b.py).

One model at a time, split over both T4s in float16. Part A checks the split on Bolmo-1B against
the T2 main run; part B runs the Bwen-8B set on the first T2 and T1 main-run items and compares
float16 with bfloat16. Builds the T1 and T2 main-run data and prints its SHA-256.

Output: /kaggle/working/results/smoke_8b/ (records and summary.json)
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
sh(sys.executable, "-c", "import accelerate, transformers, safetensors; print('accelerate', accelerate.__version__, "
   "'transformers', transformers.__version__, 'safetensors', safetensors.__version__)", check=False)
sh("nvidia-smi", check=False)
sh("df", "-h", check=False)
sh("free", "-g", check=False)

# The model files go to the largest disk outside /kaggle/working (its contents are saved as output).
candidates = [d for d in ["/tmp", "/root", "/kaggle/tmp"] if os.path.isdir(d)]
free = {d: shutil.disk_usage(d).free for d in candidates}
print("free GB:", {d: round(f / 1e9, 1) for d, f in free.items()}, flush=True)
base = max(free, key=free.get)
env = dict(os.environ, HF_HUB_DISABLE_PROGRESS_BARS="1", TRANSFORMERS_VERBOSITY="error",
           HF_HOME=os.path.join(base, "hf_home"))
print("HF_HOME:", env["HF_HOME"], flush=True)

os.chdir(WORK)
sh(sys.executable, "scripts/fetch_massive.py", env=env)
sh(sys.executable, "scripts/build_data.py", "--config", "configs/t2_main.yaml", env=env)
sh(sys.executable, "scripts/build_data.py", "--config", "configs/t1_main.yaml", env=env)
for path in ["data/processed/t2_clean.jsonl", "data/processed/t2_main_perturbed.jsonl",
             "data/processed/t1_identifiers.jsonl", "data/processed/t1_main_perturbed.jsonl"]:
    print("sha256", hashlib.sha256(open(path, "rb").read()).hexdigest(), path, flush=True)

code = sh(sys.executable, "scripts/smoke_8b.py", "--out", f"{OUT}/results/smoke_8b",
          "--scratch", os.path.join(base, "smoke_8b_fp16"), env=env, check=False)
print("smoke_8b exit code:", code, flush=True)
sh("df", "-h", check=False)
sh("bash", "-c", f"wc -l {OUT}/results/smoke_8b/*/*/*/*.jsonl", check=False)
if code:
    sys.exit(1)
