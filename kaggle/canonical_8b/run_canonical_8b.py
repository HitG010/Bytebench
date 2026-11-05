"""Kaggle script kernel (GPU T4 x2): T1 canonical mode at 8B, as in docs/preregistration_canonical_8b.md.

One model of the Bwen-8B set per kernel (prepare.py sets ROLE). The model is split over both T4s in
float16 and loaded one shard at a time, as in the Bwen-8B main runs. Items, noise draws, shots and
decoding are those of the 1B canonical run (configs/t1_canonical.yaml, --offset 1000). The kernel builds
the data and stops if its SHA-256 is not the preregistered one, and it stops if the GPUs are not two T4s.

No new prompt starts after 11 hours (--deadline; Kaggle stops a kernel after 12 hours). A kernel that
has this kernel's output as input continues from its records.

Output: /kaggle/working/results/canonical_8b/t1_identifiers/<model>.jsonl and /kaggle/working/logs/*.log
"""
import glob
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import time

ROLE = "parent"  # set by prepare.py
HOURS = 11.0

START = time.time()
WORK = "/kaggle/working/bytebench"
OUT = "/kaggle/working"
RESULTS = f"{OUT}/results/canonical_8b"
CONFIG = "configs/t1_canonical.yaml"
DATA = {  # files and SHA-256 as in docs/preregistration_canonical_8b.md (the data of the 1B canonical run)
    "data/processed/t1_canon_clean.jsonl": "d408e71974e3e09ee57b44a90f476320df0ed1c064b0440faf799dc2c0670277",
    "data/processed/t1_canon_perturbed.jsonl": "f2bbba5c680761e87bc18d2eb3512de26757e2bea49fe73be16c8fa0e886eba7",
}


def sh(*cmd, env=None, check=True):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, env=env, check=check).returncode


def torch_version():
    r = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"], capture_output=True, text=True)
    return r.stdout.strip()


print("role:", ROLE, flush=True)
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
sh(sys.executable, "scripts/build_data.py", "--config", CONFIG, env=env)
for path, expected in DATA.items():
    digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
    print("sha256", digest, path, flush=True)
    if digest != expected:
        sys.exit(f"{path}: SHA-256 is not the preregistered one")

# Records of an earlier kernel (attached as input): the runner skips the prompts that they hold.
for src in sorted(glob.glob("/kaggle/input/**/results/canonical_8b/*/*.jsonl", recursive=True)):
    dst = os.path.join(RESULTS, *src.split(os.sep)[-2:])
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(src, dst)
        print(f"resume: {src} -> {dst}", flush=True)

os.makedirs(f"{OUT}/logs", exist_ok=True)
cmd = [sys.executable, "scripts/run_eval.py", "--config", CONFIG, "--offset", "1000", "--triplets", "bwen8b",
       "--roles", ROLE, "--device", "split", "--dtype", "float16", "--shard-dir", SHARDS,
       "--output-dir", RESULTS, "--deadline", str(START + HOURS * 3600)]
print("+", " ".join(cmd), flush=True)
with open(f"{OUT}/logs/{ROLE}.log", "w") as log:
    proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    for line in proc.stdout:
        print(line, end="", flush=True)
        log.write(line)
        log.flush()
    code = proc.wait()
print(f"{ROLE} exit code: {code} after {(time.time() - START) / 3600:.2f} h", flush=True)
sh("df", "-h", check=False)
sh("bash", "-c", f"wc -l {RESULTS}/*/*.jsonl", check=False)
shutil.rmtree(HF_HOME, ignore_errors=True)  # not part of the output
shutil.rmtree(SHARDS, ignore_errors=True)
if code:
    sys.exit(1)
