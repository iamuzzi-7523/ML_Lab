"""Debug: inspect persisted run state for LogReg."""
import sys, urllib.request, json
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = "http://localhost:8000/api"

def post(path, data=None):
    body = json.dumps(data or {}).encode()
    req  = urllib.request.Request(
        f"{BASE}{path}", data=body,
        headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())

def get(path):
    with urllib.request.urlopen(f"{BASE}{path}", timeout=15) as r:
        return json.loads(r.read())

def stream(path):
    steps, final = 0, None
    with urllib.request.urlopen(f"{BASE}{path}", timeout=120) as r:
        for raw in r:
            line = raw.decode().strip()
            if line.startswith("data:"):
                evt = json.loads(line[5:].strip())
                if evt["type"] == "step": steps += 1
                elif evt["type"] in ("complete", "error"):
                    final = evt["type"]; break
    return steps, final

# Load two_moons
ds  = post("/datasets/samples/two_moons/load")
vid = ds["version_id"]

# Create experiment
exp = post("/experiments", {
    "dataset_version_id": vid,
    "algorithm":  "logistic_regression",
    "task_type":  "classification",
    "method":     "default",
    "features":   ["x1", "x2"],
    "target":     "label",
    "parameters": {"learning_rate": 0.5, "iterations": 5, "scaling": "standard"},
    "split":      {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": 42},
})
eid = exp["id"]
run = post("/training/start", {"experiment_id": eid})
rid = run["run_id"]
stream(f"/training/{rid}/stream")

result = get(f"/runs/{rid}")
ms  = json.loads(result.get("raw_model_state", "{}")) if "raw_model_state" in result else {}
# Get raw from DB
import sqlite3
conn = sqlite3.connect("mllab.db")
row  = conn.execute("SELECT final_model_state, training_history FROM runs WHERE id=?", (rid,)).fetchone()
conn.close()

model_state = json.loads(row[0])
history     = json.loads(row[1])

print("=== model_state keys:", list(model_state.keys()))
print("=== vis_state keys:", list(model_state.get("visualization", {}).keys()))
print("=== history[0] keys:", list(history[0].keys()) if history else "empty")
print("=== history[-1] keys:", list(history[-1].keys()) if history else "empty")
if history:
    print("=== history[-1]:", {k: str(v)[:60] for k, v in history[-1].items()})
