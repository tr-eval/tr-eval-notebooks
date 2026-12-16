"""Clone the harness on the VM and start one eval run in the background.

Parameters come from `colab exec --env`: MODEL_ID, TRACK (base|instruct), optional REVISION, LIMIT,
THINK=on (instruct only: thinking enabled, with a longer answer limit),
REF (harness branch or tag to clone, default main; a full run needs main or a release tag such as v0.1.3).
For tests, with LIMIT only: TASKS (comma-separated),
GPU_MEM (default 0.90) and MAX_LEN (default 8192) to fit a model on a small card.
HF_TOKEN (sent to /root/.hf_token) is needed only for a gated or private model; an open model runs without it.
"""
import base64
import json
import os
import pathlib
import re
import shlex
import shutil
import subprocess

# The kernel outlives this call, so drop the parameters: a later launch must not inherit them.
MODEL_ID = os.environ.pop("MODEL_ID")
TRACK = os.environ.pop("TRACK")
REVISION = os.environ.pop("REVISION", None)
LIMIT = os.environ.pop("LIMIT", None)
REF = os.environ.pop("REF", "main")
TASKS = os.environ.pop("TASKS", None)
GPU_MEM = os.environ.pop("GPU_MEM", "0.90")
MAX_LEN = os.environ.pop("MAX_LEN", "8192")
assert LIMIT or ((TASKS, GPU_MEM, MAX_LEN) == (None, "0.90", "8192") and re.fullmatch(r"main|v\d+(\.\d+)+", REF)), \
    "full runs use every task on main or a release tag, with default memory settings"
THINK_ON = os.environ.pop("THINK", "off") == "on"
assert not THINK_ON or TRACK == "instruct"
THINK = "on" if THINK_ON else "auto" if TRACK == "base" else "off"

REPO = pathlib.Path("/content/tr-eval-harness")
JOB = pathlib.Path("/content/job.json")
EXIT = pathlib.Path("/content/job.exit")
LOG = pathlib.Path("/content/full_run.log")

assert not JOB.exists() or EXIT.exists(), "a run is already in progress on this VM"

for name, p in {"HF_TOKEN": "/root/.hf_token", "GH_TOKEN": "/root/.gh_token"}.items():
    if os.path.exists(p):
        os.environ[name] = open(p).read().strip()
        os.remove(p)

# HF_TOKEN is optional: an open model runs without one. A gated model needs it (checked below).
from huggingface_hub import HfApi
from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError

hf_token = os.environ.get("HF_TOKEN") or None
if not hf_token:
    os.environ.pop("HF_TOKEN", None)  # an empty value must not reach the harness as a token
try:
    # token=False: without a token, do not fall back to a token cached on the VM.
    info = HfApi(token=hf_token or False).model_info(MODEL_ID, revision=REVISION)
except (GatedRepoError, RepositoryNotFoundError) as e:
    raise SystemExit(f"{MODEL_ID}: model not found or not accessible"
                     + ("" if hf_token else " without a token; for a gated or private model send HF_TOKEN first")
                     + f" ({type(e).__name__})")
assert hf_token or not info.gated, \
    f"{MODEL_ID} is gated: send HF_TOKEN first (README step 2) and accept the model license on Hugging Face"

gpu = subprocess.check_output(
    ["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"], text=True).strip()
print("GPU:", gpu)

if not REPO.exists():
    # A token is only needed while the harness repo is private.
    basic = base64.b64encode(("x-access-token:" + os.environ.get("GH_TOKEN", "")).encode()).decode()
    auth = ["-c", "http.https://github.com/.extraheader=AUTHORIZATION: basic " + basic] if os.environ.get("GH_TOKEN") else []
    r = subprocess.run(["git", *auth, "clone", "--depth", "1", "--branch", REF,
                        "https://github.com/tr-eval/tr-eval-harness.git", str(REPO)],
                       capture_output=True, text=True)
    assert r.returncode == 0, "clone failed: " + r.stderr[-300:].replace(basic, "***")
os.environ.pop("GH_TOKEN", None)
commit = subprocess.check_output(["git", "-C", str(REPO), "rev-parse", "HEAD"], text=True).strip()
branch = subprocess.check_output(["git", "-C", str(REPO), "branch", "--show-current"], text=True).strip() or \
    subprocess.check_output(["git", "-C", str(REPO), "describe", "--tags", "--exact-match"], text=True).strip()
assert branch == REF, f"the VM already has the harness branch {branch}: use a new VM for {REF}"
print("harness:", branch, commit)

REVISION = REVISION or info.sha
print("model:", MODEL_ID, REVISION)

run_dir = f"out/{MODEL_ID.replace('/', '__')}/{TRACK}" + ("-think" if THINK_ON else "") + (f"-limit{LIMIT}" if LIMIT else "") + ("-tasks" if TASKS else "")
# The scorer searches the directory recursively, so samples from an earlier run would be mixed in.
assert not (REPO / run_dir).exists(), f"{run_dir} already exists: delete it or use a new VM"

cmd = ["tr-eval-run", "--model-id", MODEL_ID, "--track", TRACK, "--output-dir", run_dir,
       "--gpu-memory-utilization", GPU_MEM, "--max-model-len", MAX_LEN, "--think", THINK, "--revision", REVISION,
       # vLLM 0.35.0's prebuilt FlashAttention (2 and 4) crashes on the G4 with Colab's 580 driver
       # (cudaErrorUnsupportedPtxVersion). Triton works, and one backend everywhere keeps runs comparable.
       "--extra-model-args", 'attention_config={"backend":"TRITON_ATTN"}'
       # Gemma-3's image encoder ignores that setting and crashes the same way. The tasks are text only: skip it.
       + (',limit_mm_per_prompt={"image":0}' if "gemma-3-" in MODEL_ID else "")]
if LIMIT:
    cmd += ["--limit", LIMIT]
if TASKS:
    cmd += ["--tasks", TASKS]
if THINK_ON:
    # The harness's instruct tasks stop after 16 to 3072 tokens, before a thinking model answers.
    # Use a copy with a longer limit, outside the repo so that its commit stays clean.
    tasks = pathlib.Path("/content/tasks-think")
    shutil.rmtree(tasks, ignore_errors=True)
    shutil.copytree(REPO / "tasks", tasks)
    changed = 0
    for f in tasks.glob("*_instruct.yaml"):
        text, n = re.subn(r"max_gen_toks: \d+", "max_gen_toks: 6144", f.read_text())
        f.write_text(text)
        changed += n
    assert changed, "no max_gen_toks found in the instruct tasks"
    print("thinking on: max_gen_toks raised to 6144 in", changed, "tasks")
    cmd += ["--tasks-dir", str(tasks)]
script = f"""trap 'echo $? > {EXIT}' EXIT
cd {REPO}
python3 -m pip install -q -e '.[vllm,hf]' || exit 11
mkdir -p {shlex.quote(run_dir)}
python3 -m pip freeze > {shlex.quote(run_dir)}/requirements.lock.colab.txt
echo INSTALL_DONE
{shlex.join(cmd)}
"""
EXIT.unlink(missing_ok=True)
with open(LOG, "w") as log:
    proc = subprocess.Popen(["bash", "-c", script], stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
JOB.write_text(json.dumps({"pid": proc.pid, "model_id": MODEL_ID, "revision": REVISION, "track": TRACK,
                           "limit": LIMIT, "run_dir": run_dir,
                           "hf_track": TRACK + ("-think" if THINK_ON else "")}))
print("started pid", proc.pid, "| run dir:", run_dir)
