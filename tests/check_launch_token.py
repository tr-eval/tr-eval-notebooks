"""Dry check of jobs/launch.py's HF_TOKEN logic, without a GPU, network or Hugging Face account.

Runs launch.py up to the GPU probe with a stubbed huggingface_hub and checks that an open model
needs no token, and that a gated or private model without a token stops with a clear error.

    python3 tests/check_launch_token.py
"""
import os
import pathlib
import sys
import types

LAUNCH = pathlib.Path(__file__).resolve().parent.parent / "jobs" / "launch.py"
SRC = LAUNCH.read_text()
SRC = SRC[:SRC.index("gpu = subprocess")]  # stop before nvidia-smi and the clone


class RepositoryNotFoundError(Exception):
    pass


class GatedRepoError(RepositoryNotFoundError):
    pass


MODELS = {"open/m": dict(gated=False, private=False), "gated/m": dict(gated="manual", private=False),
          "private/m": dict(gated=False, private=True)}
calls = []


class HfApi:
    def __init__(self, token=None):
        self.token = token

    def model_info(self, mid, revision=None):
        calls.append(self.token)
        m = MODELS[mid]
        if m["private"] and not self.token:
            raise RepositoryNotFoundError("404")
        return types.SimpleNamespace(gated=m["gated"], sha=revision or "abc123")


hub = types.ModuleType("huggingface_hub")
hub.HfApi = HfApi
utils = types.ModuleType("huggingface_hub.utils")
utils.GatedRepoError, utils.RepositoryNotFoundError = GatedRepoError, RepositoryNotFoundError
sys.modules["huggingface_hub"], sys.modules["huggingface_hub.utils"] = hub, utils


def run(model, token):
    os.environ.update(MODEL_ID=model, TRACK="instruct", LIMIT="10")
    os.environ.pop("HF_TOKEN", None)
    if token is not None:
        os.environ["HF_TOKEN"] = token
    calls.clear()
    g = {"__name__": "launch"}
    try:
        exec(compile(SRC, str(LAUNCH), "exec"), g)
        return "ok", g["info"].sha, calls[:]
    except (AssertionError, SystemExit) as e:
        return "fail", str(e), calls[:]


# (model, token, expected result, expected token passed to HfApi)
cases = [("open/m", None, "ok", False), ("open/m", "", "ok", False), ("open/m", "hf_dummy", "ok", "hf_dummy"),
         ("gated/m", None, "fail", False), ("gated/m", "hf_dummy", "ok", "hf_dummy"),
         ("private/m", None, "fail", False), ("private/m", "hf_dummy", "ok", "hf_dummy")]
bad = 0
for model, tok, want, want_tok in cases:
    got = run(model, tok)
    ok = got[0] == want and got[2] == [want_tok]
    bad += not ok
    print("PASS" if ok else "FAIL", model, repr(tok), got)
sys.exit(bad)
