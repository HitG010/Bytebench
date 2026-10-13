"""Kaggle script kernel (GPU T4 x2): T1 main run, as frozen in docs/preregistration.md (tag prereg-t1).

Primary: copy mode, items t1-00100..t1-00999, configs/t1_main.yaml.
Secondary (RQ2): canonical mode, items t1-00100..t1-00399.
GPU 0: Stage 1 (copy), then parent and Stage 1 (canonical).
GPU 1: parent and final (copy), then final (canonical).
The kernel rebuilds the data and prints its SHA-256 for comparison with the local build.

Output: /kaggle/working/results/{main,canonical}/t1_identifiers/*.jsonl and /kaggle/working/logs/*.log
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
CFG = ["--config", "configs/t1_main.yaml", "--offset", "100"]


def sh(*cmd, env=None, check=True):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, env=env, check=check).returncode


def torch_version():
    r = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"], capture_output=True, text=True)
    return r.stdout.strip()


def run_eval(roles, device, extra):
    return [sys.executable, "scripts/run_eval.py", *CFG, "--roles", *roles, "--device", device, *extra]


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
sh(sys.executable, "scripts/build_data.py", "--config", "configs/t1_main.yaml", env=env)
for path in ["data/processed/t1_identifiers.jsonl", "data/processed/t1_main_perturbed.jsonl"]:
    print("sha256", hashlib.sha256(open(path, "rb").read()).hexdigest(), path, flush=True)

copy = ["--output-dir", f"{OUT}/results/main"]
canon = ["--limit", "300", "--modes", "canonical", "--output-dir", f"{OUT}/results/canonical"]
n_gpu = int(subprocess.run([sys.executable, "-c", "import torch; print(torch.cuda.device_count())"],
                           capture_output=True, text=True).stdout.strip() or 0)
print("GPUs:", n_gpu, flush=True)
if n_gpu >= 2:
    workers = {
        "gpu0": [run_eval(["stage1"], "cuda:0", copy), run_eval(["parent", "stage1"], "cuda:0", canon)],
        "gpu1": [run_eval(["parent", "final"], "cuda:1", copy), run_eval(["final"], "cuda:1", canon)],
    }
else:
    workers = {"gpu0": [run_eval(["parent", "stage1", "final"], "cuda:0", copy),
                        run_eval(["parent", "stage1", "final"], "cuda:0", canon)]}

os.makedirs(f"{OUT}/logs", exist_ok=True)
procs = {}
for name, cmds in workers.items():
    chain = " && ".join(shlex.join(c) for c in cmds)  # canonical runs only if the copy run succeeded
    print(f"+ [{name}] {chain}", flush=True)
    log = open(f"{OUT}/logs/{name}.log", "w")
    procs[name] = subprocess.Popen(["bash", "-c", chain], env=env, stdout=log, stderr=subprocess.STDOUT)
codes = {name: p.wait() for name, p in procs.items()}
print("exit codes:", codes, flush=True)
for f in sorted(glob.glob(f"{OUT}/logs/*.log")):
    print(f"\n===== {os.path.basename(f)} (last 20 lines) =====")
    print("".join(open(f).readlines()[-20:]), flush=True)
sh("bash", "-c", f"wc -l {OUT}/results/*/t1_identifiers/*.jsonl", check=False)
if any(codes.values()):
    sys.exit(1)
