"""Phase 5: promote each metric's winning model into the Hopsworks Model
Registry.

The brief's promotion rule: a model only replaces the one currently serving
a metric if it beats BOTH the persistence baseline AND the current
registry model's validation score. Until some model clears the baseline for
a metric, that metric keeps being served by the baseline itself -- not an
error, a documented outcome (same spirit as Phase 5's comparison table).

For each metric we pick the single best family (classical_best / sarimax /
lstm) by validation R^2, then apply the rule above before touching the
registry. We never compare across un-like R^2 computed on different data --
all three families were scored against the exact same val split from
training/data.py, so the numbers are directly comparable.
"""
from __future__ import annotations

import json
import shutil
import tempfile
from pathlib import Path

import pandas as pd

from common.config import METRICS
from common.hopsworks_client import get_model_registry
from training.data import load_train_val_test
from training.metrics import baseline_predict, circular_score, from_circular_components, score_long

ALL_METRICS = METRICS + ["wind_direction"]

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
MODELS_DIR = ARTIFACTS_DIR / "models"

# Each family's metrics.csv rows include per-sub-model entries (e.g.
# classical.csv has "ridge" and "random_forest" rows too) -- this is the row
# name that represents that family's single best, already-decided candidate
# per metric.
FAMILY_CANDIDATE = {
    "classical": "classical_best",
    "statistical": "sarimax",
    "deep": "lstm",
}

REGISTRY_MODEL_NAME = "lahore_{metric}_forecaster"


def baseline_val_r2() -> dict[str, float]:
    """Computed live from the real val split -- not the hardcoded numbers
    each training script prints for its own console output, so this is the
    one source of truth the promotion decision actually uses. wind_direction
    isn't in METRICS/baseline_predict (circular, needs its own baseline --
    see wind_direction_baseline_val_r2) so it's merged in separately here."""
    data = load_train_val_test()
    pred = baseline_predict(data["X_val"])
    scored = score_long(data["y_val"], pred, "baseline", "val").set_index("metric")
    r2 = scored["r2"].to_dict()
    r2["wind_direction"] = wind_direction_baseline_val_r2(data)
    return r2


def wind_direction_baseline_val_r2(data: dict[str, pd.DataFrame] | None = None) -> float:
    """Persistence baseline for wind direction: today's wind direction as
    the forecast for 24h from now, scored circularly. X has no plain
    wind_direction degree column (only its sin/cos feature encoding), so
    the "current value" is reconstructed via atan2 the same way every
    other circular reconstruction in this project is."""
    data = data or load_train_val_test()
    X_val, y_val = data["X_val"], data["y_val"]
    baseline_deg = from_circular_components(X_val["wind_direction_sin"], X_val["wind_direction_cos"])
    return circular_score(y_val["target_wind_direction"], baseline_deg)["r2"]


def _family_val_r2(family: str) -> dict[str, float]:
    df = pd.read_csv(METRICS_DIR / f"{family}.csv")
    sub = df[(df["model"] == FAMILY_CANDIDATE[family]) & (df["split"] == "val")]
    return sub.set_index("metric")["r2"].to_dict()


def _family_test_row(family: str, metric: str) -> dict:
    df = pd.read_csv(METRICS_DIR / f"{family}.csv")
    row = df[
        (df["model"] == FAMILY_CANDIDATE[family])
        & (df["split"] == "test")
        & (df["metric"] == metric)
    ]
    return row.iloc[0].to_dict() if len(row) else {}


def best_candidate_per_metric() -> dict[str, dict]:
    """For each metric (including wind_direction), the single
    best-performing family on val R^2. Works unchanged for wind_direction
    because every family script already writes a "wind_direction" row into
    its own metrics.csv using the exact same model-name/split/metric shape
    as every other metric -- the r2 dict this reads from naturally includes it."""
    per_family = {f: _family_val_r2(f) for f in FAMILY_CANDIDATE}
    best = {}
    for metric in ALL_METRICS:
        ranked = sorted(
            ((fam, r2.get(metric)) for fam, r2 in per_family.items() if metric in r2),
            key=lambda t: t[1],
            reverse=True,
        )
        family, r2 = ranked[0]
        best[metric] = {"family": family, "val_r2": r2}
    return best


def _current_registry_r2(mr, metric: str) -> float | None:
    """None means no model has ever been promoted for this metric yet --
    i.e. it's currently served by the baseline."""
    try:
        models = mr.get_models(REGISTRY_MODEL_NAME.format(metric=metric))
    except Exception:
        return None
    if not models:
        return None
    latest = max(models, key=lambda m: m.version)
    return latest.training_metrics.get("val_r2")


def _stage_artifacts(metric: str, family: str, staging: Path) -> dict:
    """Copy only this metric's files into a clean staging dir (Hopsworks
    registers a whole directory, and e.g. artifacts/models/classical holds
    all 6 metrics -- we don't want to re-upload the other 5 every time).
    Returns the metadata this family needs for a future Forecast Agent to
    actually run inference with the uploaded files."""
    staging.mkdir(parents=True, exist_ok=True)
    circular = metric == "wind_direction"

    if family == "classical":
        src = MODELS_DIR / "classical"
        winners = json.loads((src / "winners.json").read_text())
        winner = winners[metric]  # "ridge" or "random_forest"
        feature_columns = json.loads((src / "feature_columns.json").read_text())
        if circular:
            # Two sub-models (sin/cos components), not one -- see
            # training/classical.py's wind-direction block.
            shutil.copy(src / f"wind_direction_{winner}_sin.joblib", staging / "model_sin.joblib")
            shutil.copy(src / f"wind_direction_{winner}_cos.joblib", staging / "model_cos.joblib")
            shutil.copy(src / "imputer.joblib", staging / "imputer.joblib")
            return {"sklearn_model": winner, "circular": True, "feature_columns": feature_columns}
        shutil.copy(src / f"{metric}_{winner}.joblib", staging / "model.joblib")
        shutil.copy(src / "imputer.joblib", staging / "imputer.joblib")
        return {"sklearn_model": winner, "feature_columns": feature_columns}

    if family == "statistical":
        src = MODELS_DIR / "statistical"
        if circular:
            # Two SARIMAX models (sin/cos components) -- see
            # training/statistical.py's wind-direction block.
            shutil.copy(src / "wind_direction_sin.pkl", staging / "model_sin.pkl")
            shutil.copy(src / "wind_direction_cos.pkl", staging / "model_cos.pkl")
            return {"order": [1, 0, 0], "seasonal_order": [0, 1, 1, 24], "circular": True}
        shutil.copy(src / f"{metric}.pkl", staging / "model.pkl")
        return {"order": [1, 0, 0], "seasonal_order": [0, 1, 1, 24]}

    if family == "deep":
        # One shared multi-output LSTM serves every metric AND wind
        # direction (as 2 more jointly-predicted sin/cos outputs) --
        # nothing circular-specific to do differently here.
        src = MODELS_DIR / "deep"
        shutil.copy(src / "lstm.pt", staging / "lstm.pt")
        config = json.loads((src / "config.json").read_text())
        (staging / "config.json").write_text(json.dumps(config, indent=2))
        return {"predicts_all_metrics_jointly": True, "circular": circular}

    raise ValueError(family)


def promote() -> pd.DataFrame:
    baseline_r2 = baseline_val_r2()
    candidates = best_candidate_per_metric()
    mr = get_model_registry()

    rows = []
    for metric in ALL_METRICS:
        cand = candidates[metric]
        family, cand_r2 = cand["family"], cand["val_r2"]
        base_r2 = baseline_r2[metric]
        current_r2 = _current_registry_r2(mr, metric)

        if cand_r2 <= base_r2:
            decision = "stays baseline-served (no family beats baseline)"
        elif current_r2 is not None and current_r2 >= cand_r2:
            decision = f"no promotion (current registry model val_r2={current_r2:.3f} still >= candidate)"
        else:
            with tempfile.TemporaryDirectory() as tmp:
                staging = Path(tmp)
                extra_meta = _stage_artifacts(metric, family, staging)
                test_row = _family_test_row(family, metric)
                meta = {
                    "metric": metric,
                    "family": family,
                    "val_r2": cand_r2,
                    "baseline_val_r2": base_r2,
                    "test_rmse": test_row.get("rmse"),
                    "test_mae": test_row.get("mae"),
                    "test_r2": test_row.get("r2"),
                    **extra_meta,
                }
                (staging / "metadata.json").write_text(json.dumps(meta, indent=2, default=float))

                model = mr.python.create_model(
                    name=REGISTRY_MODEL_NAME.format(metric=metric),
                    metrics={"val_r2": float(cand_r2), "baseline_val_r2": float(base_r2)},
                    description=f"Phase 5 winner for {metric}: {family} (beats baseline "
                                f"{base_r2:.3f} and prior registry model {current_r2}).",
                )
                model.save(str(staging))
            decision = f"PROMOTED v{model.version} ({family}, val_r2={cand_r2:.3f} vs baseline {base_r2:.3f})"

        rows.append({
            "metric": metric, "family": family, "val_r2": round(cand_r2, 3),
            "baseline_val_r2": round(base_r2, 3),
            "current_registry_val_r2": round(current_r2, 3) if current_r2 is not None else None,
            "decision": decision,
        })

    return pd.DataFrame(rows)


def main() -> None:
    print("Deciding promotions (candidate must beat both baseline and the current registry model)...\n")
    result = promote()
    print(result.to_string(index=False))


if __name__ == "__main__":
    main()
