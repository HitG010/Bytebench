"""Kaggle script kernel (GPU T4 x2): the string probe and the bfloat16 check of the Bolmo-7B set, as in
docs/preregistration_digits.md, and the string probe of the Blama-8B set, as in docs/preregistration_blama.md.

Each kernel runs the jobs in JOBS (kaggle/strings/prepare.py writes one kernel folder per job list). A job is
one call of scripts/run_eval.py for one model. The 7B and 8B models are split over both T4s and loaded one shard
at a time, as in the main runs; the 1B models run in float32 on one T4. The kernel builds the data and stops if a
SHA-256 is not the preregistered one, and it stops if the GPUs are not two T4s.

No new prompt starts after 11 hours (--deadline); a kernel that has this kernel's output as input continues from
its records.

Output: /kaggle/working/results/<job output>/<task folder>/<model>.jsonl and /kaggle/working/logs/*.log
"""
import glob
import hashlib
import os
import shutil
import subprocess
import sys
import tarfile
import time

JOBS = []  # set by prepare.py: dicts with name, config, out and args (the arguments of scripts/run_eval.py)
HOURS = 11.0

START = time.time()
WORK = "/kaggle/working/bytebench"
OUT = "/kaggle/working"
DATA = {  # config -> files and SHA-256, as in docs/preregistration_digits.md
    "configs/strings_main.yaml": {
        "data/processed/tp_strings.jsonl": "7462fca1dc35d813e2f3482fd223fdebc7496b36b167f28e1ac89349af19fa19"},
    "configs/t1_main.yaml": {
        "data/processed/t1_identifiers.jsonl": "f65874cb3572720a70d2c3fc0cb93785439bb266be49d2a5c5e372994d090023",
        "data/processed/t1_main_perturbed.jsonl": "970b674efc734b9bca916929bfdb82f381a1956844019445e1d9c9e035a23c9b"},
    "configs/t2_main.yaml": {
        "data/processed/t2_clean.jsonl": "9a0c1377e111d69beaa2486ee98c7a9c6d7ff6f03df275064c29f927cf3e5c07",
        "data/processed/t2_main_perturbed.jsonl": "47d2b8922ad6143229b7648dbb35ef56e5a9f0d0477e16c68194a5d06352e1e2"},
}


def sh(*cmd, env=None, check=True):
    print("+", " ".join(cmd), flush=True)
    return subprocess.run(cmd, env=env, check=check).returncode


def torch_version():
    r = subprocess.run([sys.executable, "-c", "import torch; print(torch.__version__)"], capture_output=True, text=True)
    return r.stdout.strip()


print("jobs:", [j["name"] for j in JOBS], flush=True)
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

# Gated repositories: the Blama-8B set needs meta-llama/Meta-Llama-3-8B (parent and tokenizer). The token comes
# from the Kaggle secret HF_TOKEN or from hf_token.txt in an attached private dataset. It is never printed.
if any("blama8b" in j["args"] for j in JOBS):
    token = os.environ.get("HF_TOKEN", "")
    if not token:
        try:
            from kaggle_secrets import UserSecretsClient

            token = UserSecretsClient().get_secret("HF_TOKEN")
        except Exception as e:  # no secret attached to this kernel
            print("Kaggle secret HF_TOKEN is not available:", type(e).__name__, flush=True)
    if not token:
        files = sorted(glob.glob("/kaggle/input/**/hf_token.txt", recursive=True))
        token = open(files[0]).read().strip() if files else ""
    if not token:
        sys.exit("no Hugging Face token: attach the Kaggle secret HF_TOKEN or a dataset with hf_token.txt")
    env["HF_TOKEN"] = token
    check = subprocess.run(
        [sys.executable, "-c", "from huggingface_hub import hf_hub_download as d; "
                               "d('meta-llama/Meta-Llama-3-8B', 'config.json')"], env=env, capture_output=True, text=True)
    if check.returncode:
        sys.exit("the Hugging Face token has no access to meta-llama/Meta-Llama-3-8B (accept the Llama 3 license)")
    print("Hugging Face token: access to meta-llama/Meta-Llama-3-8B confirmed", flush=True)

os.chdir(WORK)
configs = sorted({j["config"] for j in JOBS})
if "configs/t2_main.yaml" in configs:
    sh(sys.executable, "scripts/fetch_massive.py", env=env)
for config in configs:
    sh(sys.executable, "scripts/build_data.py", "--config", config, env=env)
    for path, expected in DATA[config].items():
        digest = hashlib.sha256(open(path, "rb").read()).hexdigest()
        print("sha256", digest, path, flush=True)
        if digest != expected:
            sys.exit(f"{path}: SHA-256 is not the preregistered one")

# Records of an earlier kernel (attached as input): the runner skips the prompts that they hold.
for src in sorted(glob.glob("/kaggle/input/**/results/*/*/*.jsonl", recursive=True)):
    dst = os.path.join(OUT, "results", *src.split(os.sep)[-3:])
    if not os.path.exists(dst):
        os.makedirs(os.path.dirname(dst), exist_ok=True)
        shutil.copy(src, dst)
        print(f"resume: {src} -> {dst}", flush=True)

os.makedirs(f"{OUT}/logs", exist_ok=True)
code = 0
for job in JOBS:
    cmd = [sys.executable, "scripts/run_eval.py", "--config", job["config"], *job["args"],
           "--output-dir", f"{OUT}/results/{job['out']}", "--deadline", str(START + HOURS * 3600)]
    if "split" in job["args"]:
        cmd += ["--shard-dir", SHARDS]
    print("+", " ".join(cmd), flush=True)
    with open(f"{OUT}/logs/{job['name']}.log", "w") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
        for line in proc.stdout:
            print(line, end="", flush=True)
            log.write(line)
            log.flush()
        code = proc.wait()
    print(f"{job['name']} exit code: {code} after {(time.time() - START) / 3600:.2f} h", flush=True)
    if code:
        break
sh("df", "-h", check=False)
sh("bash", "-c", f"wc -l {OUT}/results/*/*/*.jsonl", check=False)
shutil.rmtree(HF_HOME, ignore_errors=True)  # not part of the output
shutil.rmtree(SHARDS, ignore_errors=True)
if code:
    sys.exit(1)
