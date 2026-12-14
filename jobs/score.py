"""Score the finished run and print the summary."""
import json
import os
import pathlib
import subprocess

JOB = json.loads(pathlib.Path("/content/job.json").read_text())
REPO = pathlib.Path("/content/tr-eval-harness")
run_dir = REPO / JOB["run_dir"]
assert pathlib.Path("/content/job.exit").read_text().strip() == "0", "the run did not finish cleanly"

# Scoring executes model-written code and needs no token, so do not pass any.
env = {k: v for k, v in os.environ.items() if k not in ("HF_TOKEN", "GH_TOKEN")}
# The run already cached the tokenizer. Without a token, a gated one (Llama, Gemma 3) only loads offline.
env["HF_HUB_OFFLINE"] = "1"
r = subprocess.run(["tr-eval-score", "--samples-dir", str(run_dir), "--out-dir", str(run_dir / "scored"),
                    "--model-id", JOB["model_id"], "--track", JOB["track"], "--allow-code-exec",
                    "--bootstrap", "10000", "--seed", "42"], cwd=REPO, env=env, capture_output=True, text=True)
print(r.stdout[-3500:])
assert r.returncode == 0, r.stderr[-2000:]

S = json.loads((run_dir / "scored/summary.json").read_text())
print(json.dumps({k: S[k] for k in ["tr_eval_version", "run_id", "tr_eval_score", "tr_eval_score_raw", "ci95",
                                    "complete", "valid", "run_failed", "format_failures", "limit_failures", "flagged_domains",
                                    "n_items"]}, indent=1))
for k, v in S["tasks"].items():
    print(k, v["n"], v["metric"], round(v["score"], 4), round(v["score_norm"], 4),
          [round(x, 4) for x in v["ci95"]], v["parse_rate"], v["parse_gate"])
m = S["meta"]
print("meta:", m["revision"], m["git"], m["gpu"], m["wall_clock_s"], m["versions"])
