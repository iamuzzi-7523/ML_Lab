"""
Decision Tree Classifier — BFS construction with stepwise animation.

Constraints (documented and enforced):
  MAX_DEPTH = 8   — depths above this rejected at __init__ with ValueError
  MAX_NODES = 100 — if exceeded, truncation event emitted and generation stops

Each step = one internal node being split.
Step dict includes left_child and right_child descriptors so the
visualizer knows which children are leaves and what they predict.
Leaf nodes do NOT emit events — their info is carried by their parent.

Phase 2 scope: classification-only. Regression trees deferred.
"""
from __future__ import annotations

from collections import deque
from typing import Iterator
import numpy as np

from app.ml.base import BaseModel, StepwiseTrainer
from app.ml.metrics import compute_classification_metrics

MAX_DEPTH = 8
MAX_NODES = 100


def _gini(y: np.ndarray) -> float:
    """Gini impurity: 1 - sum(p_i^2)."""
    if len(y) == 0:
        return 0.0
    classes, counts = np.unique(y, return_counts=True)
    probs = counts / len(y)
    return float(1.0 - (probs ** 2).sum())


def _entropy(y: np.ndarray) -> float:
    """Shannon entropy: -sum(p_i * log2(p_i))."""
    if len(y) == 0:
        return 0.0
    classes, counts = np.unique(y, return_counts=True)
    probs = counts / len(y)
    with np.errstate(divide="ignore", invalid="ignore"):
        return float(-np.where(probs > 0, probs * np.log2(probs), 0).sum())


def _impurity_fn(criterion: str):
    return _gini if criterion == "gini" else _entropy


def _majority_class(y: np.ndarray):
    """Return majority class; ties broken by smallest label (sorted)."""
    classes, counts = np.unique(y, return_counts=True)
    max_count = counts.max()
    candidates = classes[counts == max_count]
    return sorted(candidates.tolist())[0]


def _class_counts(y: np.ndarray) -> dict:
    classes, counts = np.unique(y, return_counts=True)
    return {str(c): int(n) for c, n in zip(classes.tolist(), counts.tolist())}


def _best_split(X: np.ndarray, y: np.ndarray, criterion: str, rng: np.random.Generator):
    """
    Find the best (feature_idx, threshold) split by impurity reduction.
    Ties broken by lowest feature_idx, then lowest threshold (deterministic).
    Returns None if no improvement is possible.
    """
    impurity = _impurity_fn(criterion)
    best_gain = 0.0
    best_feature = None
    best_threshold = None
    parent_imp = impurity(y)

    for feature_idx in range(X.shape[1]):
        vals = np.unique(X[:, feature_idx])
        if len(vals) < 2:
            continue
        # Candidate thresholds: midpoints between consecutive unique values
        thresholds = (vals[:-1] + vals[1:]) / 2.0
        for thr in thresholds:
            mask = X[:, feature_idx] <= thr
            y_l, y_r = y[mask], y[~mask]
            if len(y_l) == 0 or len(y_r) == 0:
                continue
            n = len(y)
            weighted = (len(y_l) / n) * impurity(y_l) + (len(y_r) / n) * impurity(y_r)
            gain = parent_imp - weighted
            # Strict > to prefer lower feature_idx / lower threshold on ties
            if gain > best_gain:
                best_gain      = gain
                best_feature   = feature_idx
                best_threshold = float(thr)

    if best_feature is None:
        return None
    return best_feature, best_threshold, best_gain


class DecisionTreeClassifier(BaseModel, StepwiseTrainer):
    """Decision Tree Classifier with BFS animated construction."""

    implementation_version = "1.0.0"

    def __init__(
        self,
        max_depth:         int = 5,
        criterion:         str = "gini",
        min_samples_split: int = 2,
        random_state:      int = 42,
    ):
        if max_depth < 1:
            raise ValueError(f"max_depth must be >= 1, got {max_depth}")
        if max_depth > MAX_DEPTH:
            raise ValueError(
                f"max_depth={max_depth} exceeds the allowed maximum of {MAX_DEPTH}. "
                f"Reduce max_depth to {MAX_DEPTH} or below."
            )
        if criterion not in ("gini", "entropy"):
            raise ValueError("criterion must be 'gini' or 'entropy'")

        self.max_depth         = max_depth
        self.criterion         = criterion
        self.min_samples_split = min_samples_split
        self.random_state      = random_state

        self._tree: dict | None = None
        self.classes_: list     = []
        self._fitted: bool      = False

    # ── BaseModel protocol ───────────────────────────────────────────────

    def fit(self, X: np.ndarray, y: np.ndarray) -> None:
        for _ in self.fit_steps(X, y):
            pass

    def predict(self, X: np.ndarray) -> np.ndarray:
        self._check_fitted()
        return np.array([self._predict_one(x, self._tree) for x in X])

    def evaluate(self, X: np.ndarray, y: np.ndarray) -> dict:
        self._check_fitted()
        preds = self.predict(X)
        return compute_classification_metrics(y, preds, self.classes_).to_dict()

    def explain(self, x: np.ndarray) -> dict:
        """Return the decision path from root to leaf."""
        self._check_fitted()
        x = np.asarray(x, dtype=float)
        path = []
        node = self._tree
        while not node["is_leaf"]:
            fi, thr = node["feature_idx"], node["threshold"]
            direction = "left" if x[fi] <= thr else "right"
            path.append({
                "node_id":   node["node_id"],
                "feature":   f"x{fi}",
                "threshold": thr,
                "direction": direction,
                "criterion_value": node["criterion_value"],
            })
            node = node["left"] if direction == "left" else node["right"]
        # Leaf
        leaf_class = str(node["predicted_class"])
        return {
            "decision_path": path,
            "leaf_class":    leaf_class,
            "leaf_distribution": node["class_counts"],
            "prediction":    leaf_class,
        }

    def get_visualization_state(self) -> dict:
        """Return a lightweight serialised tree for the canvas."""
        self._check_fitted()
        return {"tree": self._serialise_node(self._tree)}

    # ── StepwiseTrainer protocol ──────────────────────────────────────────

    def fit_steps(self, X: np.ndarray, y: np.ndarray) -> Iterator[dict]:
        """
        Build tree in BFS order (level by level).
        Each yield = one internal node being split.
        Leaf info included in parent's left_child/right_child descriptors.
        Emits truncation event if node count exceeds MAX_NODES.
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y)
        self.classes_ = sorted(set(y.tolist()))
        impurity = _impurity_fn(self.criterion)
        rng = np.random.default_rng(self.random_state)

        node_counter = 0
        step = 0

        # Node dict: {node_id, parent_id, is_left_child, depth, X_idx, ...}
        root_node = {
            "node_id":     node_counter,
            "parent_id":   None,
            "is_left_child": None,
            "depth":       0,
            "X_idx":       np.arange(len(X)),   # indices into X/y
            "is_leaf":     False,
        }
        node_counter += 1

        queue = deque([root_node])
        # Final tree nodes keyed by node_id
        tree_nodes: dict[int, dict] = {}

        while queue:
            node = queue.popleft()
            depth   = node["depth"]
            X_idx   = node["X_idx"]
            X_node  = X[X_idx]
            y_node  = y[X_idx]
            node_id = node["node_id"]

            # Truncation guard
            if node_counter > MAX_NODES:
                yield {
                    "truncated":  True,
                    "step":       step,
                    "node_count": node_counter,
                    "message":    (
                        f"Tree display truncated at {MAX_NODES} nodes. "
                        f"Reduce max_depth for a fully visible tree."
                    ),
                }
                # Drain remaining queued nodes so tree structure is complete and valid
                queue.appendleft(node)  # re-add current unexpanded node
                while queue:
                    rem = queue.popleft()
                    rem_id = rem["node_id"]
                    y_rem = y[rem["X_idx"]]
                    tree_nodes[rem_id] = {
                        "node_id":        rem_id,
                        "parent_id":      rem["parent_id"],
                        "is_left_child":  rem["is_left_child"],
                        "is_leaf":        True,
                        "predicted_class": _majority_class(y_rem),
                        "class_counts":   _class_counts(y_rem),
                        "depth":          rem["depth"],
                        "n_samples":      len(y_rem),
                    }
                break

            current_impurity = impurity(y_node)
            # Determine whether to split
            can_split = (
                depth < self.max_depth
                and len(y_node) >= self.min_samples_split
                and len(np.unique(y_node)) > 1
                and current_impurity > 0.0
            )
            best = _best_split(X_node, y_node, self.criterion, rng) if can_split else None

            if best is None:
                # Mark as leaf in tree, continue BFS without yielding
                tree_nodes[node_id] = {
                    "node_id":        node_id,
                    "parent_id":      node["parent_id"],
                    "is_left_child":  node["is_left_child"],
                    "is_leaf":        True,
                    "predicted_class": _majority_class(y_node),
                    "class_counts":   _class_counts(y_node),
                    "depth":          depth,
                    "n_samples":      len(y_node),
                }
                continue

            feature_idx, threshold, gain = best

            # Build left and right subsets
            mask   = X_node[:, feature_idx] <= threshold
            idx_l  = X_idx[mask]
            idx_r  = X_idx[~mask]
            y_l, y_r = y[idx_l], y[idx_r]

            # Create child node dicts
            left_node_id  = node_counter; node_counter += 1
            right_node_id = node_counter; node_counter += 1

            # Determine child leaf status
            def child_is_leaf(y_child, child_depth):
                return (
                    child_depth >= self.max_depth
                    or len(y_child) < self.min_samples_split
                    or len(np.unique(y_child)) == 1
                )

            left_leaf  = child_is_leaf(y_l, depth + 1)
            right_leaf = child_is_leaf(y_r, depth + 1)

            child_criterion_after = (
                (len(y_l) / len(y_node)) * impurity(y_l) +
                (len(y_r) / len(y_node)) * impurity(y_r)
            )

            # Store this internal node
            tree_nodes[node_id] = {
                "node_id":         node_id,
                "parent_id":       node["parent_id"],
                "is_left_child":   node["is_left_child"],
                "is_leaf":         False,
                "feature_idx":     feature_idx,
                "feature_name":    f"x{feature_idx}",
                "threshold":       threshold,
                "criterion_value": current_impurity,
                "depth":           depth,
                "n_samples":       len(y_node),
                "class_counts":    _class_counts(y_node),
                "left_child_id":   left_node_id,
                "right_child_id":  right_node_id,
            }

            # Yield step event with child descriptors
            step_event = {
                "step":             step,
                "node_id":          node_id,
                "parent_id":        node["parent_id"],
                "is_left_child":    node["is_left_child"],
                "feature_idx":      feature_idx,
                "feature_name":     f"x{feature_idx}",
                "threshold":        threshold,
                "criterion":        self.criterion,
                "criterion_before": current_impurity,
                "criterion_after":  float(child_criterion_after),
                "n_samples":        len(y_node),
                "class_counts":     _class_counts(y_node),
                "depth":            depth,
                "truncated":        False,
                # Child descriptors — always present
                "left_child": {
                    "node_id":           left_node_id,
                    "is_leaf":           left_leaf,
                    "predicted_class":   str(_majority_class(y_l)) if left_leaf else None,
                    "class_distribution": _class_counts(y_l) if left_leaf else None,
                },
                "right_child": {
                    "node_id":           right_node_id,
                    "is_leaf":           right_leaf,
                    "predicted_class":   str(_majority_class(y_r)) if right_leaf else None,
                    "class_distribution": _class_counts(y_r) if right_leaf else None,
                },
            }
            step += 1
            yield step_event

            # Enqueue non-leaf children for further splitting
            if not left_leaf:
                queue.append({
                    "node_id": left_node_id, "parent_id": node_id,
                    "is_left_child": True, "depth": depth + 1, "X_idx": idx_l,
                })
            else:
                tree_nodes[left_node_id] = {
                    "node_id": left_node_id, "parent_id": node_id,
                    "is_left_child": True, "is_leaf": True,
                    "predicted_class": _majority_class(y_l),
                    "class_counts": _class_counts(y_l),
                    "depth": depth + 1, "n_samples": len(y_l),
                }

            if not right_leaf:
                queue.append({
                    "node_id": right_node_id, "parent_id": node_id,
                    "is_left_child": False, "depth": depth + 1, "X_idx": idx_r,
                })
            else:
                tree_nodes[right_node_id] = {
                    "node_id": right_node_id, "parent_id": node_id,
                    "is_left_child": False, "is_leaf": True,
                    "predicted_class": _majority_class(y_r),
                    "class_counts": _class_counts(y_r),
                    "depth": depth + 1, "n_samples": len(y_r),
                }

        # Build navigable tree structure for predict/explain
        self._tree = self._build_tree(tree_nodes, root_id=0)
        self._fitted = True

    # ── Internal helpers ─────────────────────────────────────────────────

    def _build_tree(self, nodes: dict, root_id: int) -> dict:
        """Recursively build a navigable tree from the flat node dict."""
        node = dict(nodes[root_id])
        if not node["is_leaf"]:
            node["left"]  = self._build_tree(nodes, node.pop("left_child_id"))
            node["right"] = self._build_tree(nodes, node.pop("right_child_id"))
        return node

    def _predict_one(self, x: np.ndarray, node: dict):
        if node["is_leaf"]:
            return node["predicted_class"]
        if x[node["feature_idx"]] <= node["threshold"]:
            return self._predict_one(x, node["left"])
        return self._predict_one(x, node["right"])

    def _serialise_node(self, node: dict) -> dict:
        """Lightweight serialisation for the visualizer."""
        base = {
            "node_id":  node["node_id"],
            "is_leaf":  node["is_leaf"],
            "depth":    node.get("depth"),
            "n_samples": node.get("n_samples"),
            "class_counts": node.get("class_counts"),
        }
        if node["is_leaf"]:
            base["predicted_class"] = str(node["predicted_class"])
        else:
            base.update({
                "feature_idx": node["feature_idx"],
                "threshold":   node["threshold"],
                "criterion_value": node.get("criterion_value"),
                "left":  self._serialise_node(node["left"]),
                "right": self._serialise_node(node["right"]),
            })
        return base

    def _check_fitted(self):
        if not self._fitted:
            raise RuntimeError(
                "DecisionTreeClassifier must be fitted before calling predict/explain."
            )
