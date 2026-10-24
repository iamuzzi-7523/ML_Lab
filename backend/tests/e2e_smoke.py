"""End-to-end API smoke test — runs against the live backend on port 8000."""
import urllib.request, json, sys
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

base = "http://localhost:8000/api"

def get(path):
    with urllib.request.urlopen(f"{base}{path}", timeout=10) as r:
        return json.loads(r.read())

def post(path, data=None):
    body = json.dumps(data or {}).encode()
    req = urllib.request.Request(
        f"{base}{path}", data=body,
        headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())

errors = []

def check(label, cond, detail=""):
    if cond:
        print(f"[OK]  {label}")
    else:
        print(f"[FAIL] {label} — {detail}")
        errors.append(label)

# 1 — health
h = get("/health")
check("Health", h["status"] == "ok")

# 2 — samples
samples = get("/datasets/samples")
check("List samples", len(samples) == 5, str(len(samples)))

# 3 — load sample
ds = post("/datasets/samples/study_hours/load")
check("Load study_hours", "version_id" in ds)
vid = ds["version_id"]
print(f"      rows={ds['row_count']}  version={vid[:8]}")

# 4 — profile
prof = get(f"/datasets/{vid}/profile")
check("Profile row_count", prof["row_count"] == 80, str(prof.get("row_count")))
check("Profile col_count", prof["column_count"] == 2)

# 5 — preview
prev = get(f"/datasets/{vid}/preview?n=5")
check("Preview rows", len(prev["rows"]) == 5)
check("Preview columns", prev["columns"] == ["study_hours", "marks"])

# 6 — create experiment
exp = post("/experiments", {
    "dataset_version_id": vid,
    "algorithm":  "linear_regression",
    "task_type":  "regression",
    "method":     "gradient_descent",
    "features":   ["study_hours"],
    "target":     "marks",
    "parameters": {
        "learning_rate": 0.01, "iterations": 50,
        "scaling": "none", "init_strategy": "zeros"
    },
    "split": {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": 42}
})
eid = exp["id"]
check("Create experiment", len(eid) > 0)
print(f"      experiment={eid[:8]}")

# 7 — start run
run = post("/training/start", {"experiment_id": eid, "seed": 42})
rid = run["run_id"]
check("Start run", run["status"] == "queued")
print(f"      run={rid[:8]}")

# 8 — consume SSE stream
steps_seen = 0
final_type = None
with urllib.request.urlopen(f"{base}/training/{rid}/stream", timeout=60) as r:
    for raw in r:
        line = raw.decode().strip()
        if not line.startswith("data:"):
            continue
        evt = json.loads(line[5:].strip())
        if evt["type"] == "step":
            steps_seen += 1
        elif evt["type"] in ("complete", "error"):
            final_type = evt["type"]
            break

check("SSE step count", steps_seen == 50, str(steps_seen))
check("SSE final event = complete", final_type == "complete", str(final_type))

# 9 — run result + metrics
result = get(f"/runs/{rid}")
check("Run status complete", result["status"] == "complete")
m = result["final_metrics"]
check("train_mse > 0", m["train_mse"] > 0)
check("val_mse > 0",   m["validation_mse"] > 0)
check("test_mse > 0",  m["test_mse"] > 0)
check("train_r2 plausible", -1 <= m["train_r2"] <= 1)
print(f"      train_mse={m['train_mse']:.4f}  val_mse={m['validation_mse']:.4f}  r2={m['train_r2']:.4f}")

# 10 — history
hist = get(f"/runs/{rid}/history")
check("History step count", len(hist["steps"]) == 50, str(len(hist["steps"])))
s0 = hist["steps"][0]
check("Step 0 keys", all(k in s0 for k in ("theta_before","theta_after","gradient","loss_before","loss_after")))
check("Step 0 zero-init", s0["theta_before"] == [0.0, 0.0])

# 11 — prediction (no scaling → preprocessing steps empty)
pred = post(f"/runs/{rid}/predict", {"x": [6.5]})
check("Predict has prediction key",   "prediction"   in pred)
check("Predict has preprocessing",    "preprocessing" in pred)
check("Predict has explanation",      "explanation"   in pred)
check("No-scale preprocess steps empty", pred["preprocessing"]["steps"] == [])
check("Prediction is finite",  isinstance(pred["prediction"], float))
print(f"      study_hours=6.5 -> {pred['prediction']:.4f}")
print(f"      formula: {pred['explanation']['formula']}")

# 12 — cost surface
cs = post(f"/runs/{rid}/cost_surface")
check("Cost surface theta0",          "theta0" in cs)
check("Cost surface theta1",          "theta1" in cs)
check("Cost surface cost matrix",     "cost"   in cs)
check("Cost surface gradient_path",   "gradient_path" in cs)
check("Gradient path length matches", len(cs["gradient_path"]) == 50)

# Summary
print()
if errors:
    print(f"=== {len(errors)} FAILED: {errors} ===")
    sys.exit(1)
else:
    print("=== ALL END-TO-END CHECKS PASSED ===")
