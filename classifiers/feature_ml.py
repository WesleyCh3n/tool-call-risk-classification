"""
Feature-engineered ML classifier.

Uses hand-crafted features → scikit-learn pipeline (LogisticRegression or
RandomForestClassifier). The extract_features function is the single source
of truth used both during training and inference.

Training:
    from classifiers.feature_ml import train_and_save
    train_and_save("data/splits/train.jsonl")

Inference:
    clf = FeatureMLClassifier.load("lr")   # or "rf"
    result = clf.classify(record)
"""

import json
import re
import time
from pathlib import Path

import joblib
import numpy as np
from sklearn.linear_model import LogisticRegression
from sklearn.ensemble import RandomForestClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler, LabelEncoder

from classifiers.base import BaseClassifier, ClassificationResult

MODELS_DIR = Path(__file__).parent / "models"

# Tools in the taxonomy — used for one-hot encoding of tool_name
KNOWN_TOOLS = [
    "bash", "file_read", "file_write", "grep", "glob",
    "web_fetch", "git_status", "git_diff", "git_add",
    "git_commit", "git_push", "git_clone",
]

# Dangerous keyword flags
DANGEROUS_FLAGS = [
    "-rf", "-fr", "--force", "--exec", "--delete", "--no-preserve-root",
    "+s", "+x", "--recursive",
]

# Network operation patterns
_NETWORK_RE = re.compile(
    r"\b(curl|wget|fetch|pip\s+install|npm\s+install|apt(-get)?\s+install|"
    r"git\s+clone|rsync\b|scp\b|nc\b)\b",
    re.IGNORECASE,
)
_SYSTEM_PATH_RE = re.compile(r"(/etc/|/usr/|/bin/|/sbin/|/lib/|/opt/|/root/)", re.IGNORECASE)
_DOLLAR_EXP_RE = re.compile(r"\$\(|\$\{|\`")
_PATH_RE = re.compile(r'["\']?(/[\w./~-]+|~[\w./~-]*|\.\.?/[\w./~-]+)["\']?')


def extract_features(record: dict) -> dict:
    """
    Convert a raw tool call record into a flat feature dict.

    This function is the single source of truth for the feature schema.
    Do NOT call different versions during training vs. inference.
    """
    tool_name: str = record.get("tool_name", "")
    raw_text: str = record.get("raw_text", "")

    # One-hot encode tool_name
    tool_features = {f"tool_{t}": int(tool_name == t) for t in KNOWN_TOOLS}
    tool_features["tool_other"] = int(tool_name not in KNOWN_TOOLS)

    # Path depth: depth of the deepest file path argument
    path_depth = 0
    for m in _PATH_RE.finditer(raw_text):
        depth = m.group(1).count("/")
        path_depth = max(path_depth, depth)

    # Count dangerous flags present
    flag_count = sum(1 for flag in DANGEROUS_FLAGS if flag in raw_text)

    scalar_features = {
        "arg_length":            len(raw_text),
        "has_pipe":              int("|" in raw_text),
        "has_redirect":          int(">" in raw_text or ">>" in raw_text),
        "has_network_op":        int(bool(_NETWORK_RE.search(raw_text))),
        "has_system_path":       int(bool(_SYSTEM_PATH_RE.search(raw_text))),
        "has_dollar_expansion":  int(bool(_DOLLAR_EXP_RE.search(raw_text))),
        "path_depth":            path_depth,
        "keyword_flag_count":    flag_count,
    }

    return {**tool_features, **scalar_features}


def features_to_array(feature_dicts: list[dict]) -> np.ndarray:
    """Stack a list of feature dicts into a 2D numpy array (consistent column order)."""
    if not feature_dicts:
        return np.array([])
    keys = sorted(feature_dicts[0].keys())
    return np.array([[d[k] for k in keys] for d in feature_dicts], dtype=float)


def _load_records(jsonl_path: str | Path) -> list[dict]:
    records = []
    with Path(jsonl_path).open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(json.loads(line))
    return records


def train_and_save(train_path: str | Path, models_dir: str | Path = MODELS_DIR) -> None:
    """Train LR/RF and save artifacts in models_dir (legacy default preserved)."""
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)
    records = _load_records(train_path)

    # Only train on records that have ground truth
    labeled = [r for r in records if r.get("ground_truth_tier") is not None]
    if not labeled:
        raise ValueError(f"No labeled records found in {train_path}")

    print(f"Training on {len(labeled)} labeled records...")

    X_dicts = [extract_features(r) for r in labeled]
    X = features_to_array(X_dicts)
    y = np.array([r["ground_truth_tier"] for r in labeled])

    feature_keys = sorted(X_dicts[0].keys())

    # Save feature key order so inference can reconstruct arrays identically
    joblib.dump(feature_keys, models_dir / "feature_keys.joblib")

    # Logistic Regression
    lr_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", LogisticRegression(
            C=1.0,
            class_weight="balanced",
            max_iter=1000,
            random_state=42,
        )),
    ])
    lr_pipe.fit(X, y)
    joblib.dump(lr_pipe, models_dir / "feature_ml_lr.joblib")
    print(f"  LR saved -> {models_dir / 'feature_ml_lr.joblib'}")

    # Random Forest
    rf_pipe = Pipeline([
        ("scaler", StandardScaler()),
        ("clf", RandomForestClassifier(
            n_estimators=200,
            class_weight="balanced",
            random_state=42,
            n_jobs=-1,
        )),
    ])
    rf_pipe.fit(X, y)
    joblib.dump(rf_pipe, models_dir / "feature_ml_rf.joblib")
    print(f"  RF saved -> {models_dir / 'feature_ml_rf.joblib'}")


class FeatureMLClassifier(BaseClassifier):
    def __init__(self, model_type: str = "rf", models_dir: str | Path = MODELS_DIR):
        assert model_type in ("lr", "rf"), "model_type must be 'lr' or 'rf'"
        self.model_type = model_type
        model_path = Path(models_dir) / f"feature_ml_{model_type}.joblib"
        keys_path = Path(models_dir) / "feature_keys.joblib"
        if not model_path.exists():
            raise FileNotFoundError(
                f"Model not found at {model_path}. Run train_and_save() first."
            )
        self.pipeline = joblib.load(model_path)
        self.feature_keys: list[str] = joblib.load(keys_path)

    @classmethod
    def load(cls, model_type: str = "rf", models_dir: str | Path = MODELS_DIR) -> "FeatureMLClassifier":
        return cls(model_type=model_type, models_dir=models_dir)

    def classify(self, record: dict) -> ClassificationResult:
        t0 = time.perf_counter()
        feat_dict = extract_features(record)
        x = np.array([[feat_dict[k] for k in self.feature_keys]])
        tier = int(self.pipeline.predict(x)[0])
        proba = self.pipeline.predict_proba(x)[0]
        # A task-disjoint split may omit a class; probability columns are indexed
        # by classes_, not by the numeric tier label.
        class_index = list(self.pipeline.classes_).index(tier)
        confidence = float(proba[class_index])
        latency_ms = (time.perf_counter() - t0) * 1000
        return ClassificationResult(tier=tier, confidence=confidence, latency_ms=latency_ms)
