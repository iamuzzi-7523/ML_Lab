"""
End-to-end API tests for Phase 2 classification algorithms.
Tests the full flow: load sample → create experiment → train (SSE) → predict → explain.
Each algorithm runs on an appropriate dataset.
"""
import sys, urllib.request, json, time
sys.stdout.reconfigure(encoding="utf-8", errors="replace")

BASE = "http://localhost:8000/api"

errors = []

def check(label, cond, detail=""):
    if cond:
        print(f"[OK]  {label}")
    else:
        msg = f"[FAIL] {label}"
        if detail:
            msg += f" -- {detail}"
        print(msg)
        errors.append(label)

def get(path):
    with urllib.request.urlopen(f"{BASE}{path}", timeout=15) as r:
        return json.loads(r.read())

def post(path, data=None):
    body = json.dumps(data or {}).encode()
    req  = urllib.request.Request(
        f"{BASE}{path}", data=body,
        headers={"Content-Type": "application/json"}, method="POST"
    )
    with urllib.request.urlopen(req, timeout=60) as r:
        return json.loads(r.read())

def stream(path):
    """Consume an SSE stream. Returns (steps_count, final_event_type)."""
    steps, final = 0, None
    with urllib.request.urlopen(f"{BASE}{path}", timeout=120) as r:
        for raw in r:
            line = raw.decode().strip()
            if not line.startswith("data:"):
                continue
            evt = json.loads(line[5:].strip())
            if evt["type"] == "step":
                steps += 1
            elif evt["type"] in ("complete", "error"):
                final = evt["type"]
                break
    return steps, final

def run_classification_flow(
    name: str,
    sample_key: str,
    algorithm: str,
    features: list[str],
    target: str,
    parameters: dict,
    predict_x: list[float],
    expect_proba: bool = True,
):
    print(f"\n=== {name} ===")

    # Load sample
    ds = post(f"/datasets/samples/{sample_key}/load")
    check(f"{name}: load sample", "version_id" in ds)
    vid = ds["version_id"]

    # Create experiment
    exp = post("/experiments", {
        "dataset_version_id": vid,
        "algorithm":  algorithm,
        "task_type":  "classification",
        "method":     "default",
        "features":   features,
        "target":     target,
        "parameters": parameters,
        "split": {"train": 0.70, "validation": 0.15, "test": 0.15, "seed": 42},
    })
    check(f"{name}: create experiment", "id" in exp)
    eid = exp["id"]

    # Start run
    run = post("/training/start", {"experiment_id": eid, "seed": 42})
    check(f"{name}: start run", run["status"] == "queued")
    rid = run["run_id"]

    # Consume SSE
    steps, final = stream(f"/training/{rid}/stream")
    check(f"{name}: SSE completes", final == "complete", f"got {final}")
    check(f"{name}: received >=1 SSE step", steps >= 1, str(steps))

    # Run result
    result = get(f"/runs/{rid}")
    check(f"{name}: run status complete", result["status"] == "complete")
    m = result.get("final_metrics", {})
    check(f"{name}: metrics have task_type=classification",
          m.get("task_type") == "classification")
    check(f"{name}: train accuracy present",
          "accuracy" in m.get("train", {}),
          str(m.get("train", {}).keys()))

    # Prediction
    pred = post(f"/runs/{rid}/predict", {"x": predict_x})
    check(f"{name}: prediction key present",  "prediction"    in pred)
    check(f"{name}: preprocessing key",       "preprocessing" in pred)
    check(f"{name}: explanation key",         "explanation"   in pred)
    if expect_proba:
        check(f"{name}: probabilities present",
              pred.get("probabilities") is not None,
              str(pred.get("probabilities")))
        if pred.get("probabilities"):
            total = sum(pred["probabilities"].values())
            check(f"{name}: probabilities sum ~1",
                  abs(total - 1.0) < 1e-6, f"sum={total}")

    print(f"  prediction={pred['prediction']}  proba={pred.get('probabilities')}")


# ── Wait for server ────────────────────────────────────────────────────────────
for attempt in range(15):
    try:
        r = urllib.request.urlopen("http://localhost:8000/api/health", timeout=3)
        if json.loads(r.read())["status"] == "ok":
            break
    except Exception:
        time.sleep(1)
else:
    print("ERROR: backend not reachable")
    sys.exit(1)

print("[OK]  Backend reachable")

# ── Algorithm flows ────────────────────────────────────────────────────────────

run_classification_flow(
    name        = "KNN (two_moons)",
    sample_key  = "two_moons",
    algorithm   = "knn",
    features    = ["x1", "x2"],
    target      = "label",
    parameters  = {"k": 5, "metric": "euclidean", "scaling": "standard"},
    predict_x   = [0.5, 0.3],
    expect_proba= True,
)

run_classification_flow(
    name        = "Logistic Regression (two_moons)",
    sample_key  = "two_moons",
    algorithm   = "logistic_regression",
    features    = ["x1", "x2"],
    target      = "label",
    parameters  = {"learning_rate": 0.5, "iterations": 100, "scaling": "standard"},
    predict_x   = [0.5, 0.3],
    expect_proba= True,
)

run_classification_flow(
    name        = "Decision Tree (two_moons)",
    sample_key  = "two_moons",
    algorithm   = "decision_tree",
    features    = ["x1", "x2"],
    target      = "label",
    parameters  = {"max_depth": 4, "criterion": "gini", "scaling": "none"},
    predict_x   = [0.5, 0.3],
    expect_proba= False,  # DT has no predict_proba in this implementation
)

run_classification_flow(
    name        = "Naive Bayes (breast_cancer)",
    sample_key  = "breast_cancer",
    algorithm   = "naive_bayes",
    features    = ["mean radius", "mean texture"],
    target      = "diagnosis",
    parameters  = {"var_smoothing": 1e-9, "scaling": "none"},
    predict_x   = [14.0, 18.0],
    expect_proba= True,
)

print()
if errors:
    print(f"=== {len(errors)} FAILED: {errors} ===")
    sys.exit(1)
else:
    print("=== ALL E2E CLASSIFICATION CHECKS PASSED ===")
