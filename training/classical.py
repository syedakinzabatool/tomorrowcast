"""Phase 5: classical ML model family (Ridge + RandomForest).

For each of the 6 metrics we train a Ridge regression and a
RandomForestRegressor on the full feature set (everything in X except
`timestamp`) to predict `target_<metric>` (the metric's raw value 24h
ahead). We score both individually on val+test, pick whichever has the
better val R^2 per metric ("classical_best"), and score that selection
too -- so the comparison table has three rows per metric (ridge,
random_forest, classical_best).

We also compute SHAP (TreeExplainer) summaries for the Random Forest
models, since tree explainers are fast/exact for RF and the brief wants
an explainability artifact for the capstone write-up.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import pandas as pd
import shap
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import Ridge
from sklearn.metrics import r2_score

from common.config import METRICS
from training.data import load_train_val_test
from training.metrics import (
    circular_score,
    from_circular_components,
    score_long,
    to_circular_components,
)

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
MODELS_DIR = ARTIFACTS_DIR / "models" / "classical"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
SHAP_DIR = ARTIFACTS_DIR / "shap"

RIDGE_ALPHA = 1.0
RF_PARAMS = dict(n_estimators=200, max_depth=12, min_samples_leaf=3, random_state=42, n_jobs=-1)
SHAP_SAMPLE_SIZE = 400


def _feature_cols(X: pd.DataFrame) -> list[str]:
    # Drop the primary `timestamp` plus any other timestamp-like join
    # artifact columns (e.g. Hopsworks' feature-view join sometimes carries
    # along a second timestamp column from the joined target feature group).
    return [
        c for c in X.columns
        if c != "timestamp" and "timestamp" not in c.lower() and X[c].dtype != object
    ]


def train_and_score() -> tuple[pd.DataFrame, dict[str, dict[str, object]]]:
    """Train ridge+RF per metric, return (stacked metrics df, per-metric model dict)."""
    data = load_train_val_test()
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    feat_cols = _feature_cols(X_train)
    # The *_roc_1h columns are NaN for the very first row of a split (no
    # prior hour to diff against) -- a handful of rows total. Impute with
    # the train median (fit once, applied consistently everywhere) rather
    # than dropping rows, since both Ridge and the SHAP step need no NaNs.
    imputer = SimpleImputer(strategy="median")
    imputer.fit(X_train[feat_cols])

    def _impute(X: pd.DataFrame) -> pd.DataFrame:
        return pd.DataFrame(imputer.transform(X[feat_cols]), columns=feat_cols, index=X.index)

    Xtr, Xv, Xte = _impute(X_train), _impute(X_val), _impute(X_test)

    models: dict[str, dict[str, object]] = {}
    pred_val = {"ridge": {}, "random_forest": {}, "classical_best": {}}
    pred_test = {"ridge": {}, "random_forest": {}, "classical_best": {}}
    winners: dict[str, str] = {}
    val_r2s: dict[str, dict[str, float]] = {}

    for metric in METRICS:
        target = f"target_{metric}"
        ytr = y_train[target]
        yv = y_val[target]

        ridge = Ridge(alpha=RIDGE_ALPHA)
        ridge.fit(Xtr, ytr)
        rf = RandomForestRegressor(**RF_PARAMS)
        rf.fit(Xtr, ytr)

        ridge_val_pred = ridge.predict(Xv)
        rf_val_pred = rf.predict(Xv)
        ridge_r2 = r2_score(yv, ridge_val_pred)
        rf_r2 = r2_score(yv, rf_val_pred)
        val_r2s[metric] = {"ridge": ridge_r2, "random_forest": rf_r2}

        winner = "ridge" if ridge_r2 >= rf_r2 else "random_forest"
        winners[metric] = winner

        pred_val["ridge"][target] = ridge_val_pred
        pred_val["random_forest"][target] = rf_val_pred
        pred_val["classical_best"][target] = ridge_val_pred if winner == "ridge" else rf_val_pred

        ridge_test_pred = ridge.predict(Xte)
        rf_test_pred = rf.predict(Xte)
        pred_test["ridge"][target] = ridge_test_pred
        pred_test["random_forest"][target] = rf_test_pred
        pred_test["classical_best"][target] = ridge_test_pred if winner == "ridge" else rf_test_pred

        models[metric] = {"ridge": ridge, "random_forest": rf}

    # --- Wind direction (circular): same Ridge/RF treatment as above, but
    # fit against sin/cos components and reconstruct degrees via atan2
    # before scoring. Kept as its own block instead of folded into the
    # METRICS loop -- two sub-models per candidate plus a reconstruction
    # step is different enough to make that loop harder to read for the
    # 6 metrics that don't need any of it.
    wd_train_sin, wd_train_cos = to_circular_components(y_train["target_wind_direction"])
    wd_models: dict[str, dict[str, object]] = {}
    wd_pred_val_deg: dict[str, object] = {}
    wd_pred_test_deg: dict[str, object] = {}
    for name, Model, kwargs in [("ridge", Ridge, dict(alpha=RIDGE_ALPHA)),
                                 ("random_forest", RandomForestRegressor, RF_PARAMS)]:
        m_sin, m_cos = Model(**kwargs), Model(**kwargs)
        m_sin.fit(Xtr, wd_train_sin)
        m_cos.fit(Xtr, wd_train_cos)
        wd_models[name] = {"sin": m_sin, "cos": m_cos}
        wd_pred_val_deg[name] = from_circular_components(m_sin.predict(Xv), m_cos.predict(Xv))
        wd_pred_test_deg[name] = from_circular_components(m_sin.predict(Xte), m_cos.predict(Xte))

    wd_val_r2 = {name: circular_score(y_val["target_wind_direction"], pred)["r2"]
                 for name, pred in wd_pred_val_deg.items()}
    wd_winner = max(wd_val_r2, key=wd_val_r2.get)
    winners["wind_direction"] = wd_winner
    val_r2s["wind_direction"] = wd_val_r2
    wd_pred_val_deg["classical_best"] = wd_pred_val_deg[wd_winner]
    wd_pred_test_deg["classical_best"] = wd_pred_test_deg[wd_winner]

    MODELS_DIR.mkdir(parents=True, exist_ok=True)
    for metric, mdl in models.items():
        joblib.dump(mdl["ridge"], MODELS_DIR / f"{metric}_ridge.joblib")
        joblib.dump(mdl["random_forest"], MODELS_DIR / f"{metric}_random_forest.joblib")
    for name, mdl in wd_models.items():
        joblib.dump(mdl["sin"], MODELS_DIR / f"wind_direction_{name}_sin.joblib")
        joblib.dump(mdl["cos"], MODELS_DIR / f"wind_direction_{name}_cos.joblib")
    # Persist what Phase 5's promotion step (and any future inference) needs
    # to actually reuse these models: the shared imputer, the exact feature
    # column order it was fit on, and which of ridge/rf won each metric
    # (train_and_score() decides this above but previously never wrote it
    # down anywhere -- a model file alone isn't enough to serve a prediction).
    joblib.dump(imputer, MODELS_DIR / "imputer.joblib")
    with open(MODELS_DIR / "feature_columns.json", "w") as f:
        json.dump(feat_cols, f, indent=2)
    with open(MODELS_DIR / "winners.json", "w") as f:
        json.dump(winners, f, indent=2)

    frames = []
    for name in ("ridge", "random_forest", "classical_best"):
        yv_pred = pd.DataFrame(pred_val[name])
        yte_pred = pd.DataFrame(pred_test[name])
        frames.append(score_long(y_val, yv_pred, name, "val"))
        frames.append(score_long(y_test, yte_pred, name, "test"))
    for name in ("ridge", "random_forest", "classical_best"):
        for split, y_true, pred in (("val", y_val, wd_pred_val_deg[name]), ("test", y_test, wd_pred_test_deg[name])):
            s = circular_score(y_true["target_wind_direction"], pred)
            if s is not None:
                frames.append(pd.DataFrame([{"model": name, "split": split, "metric": "wind_direction", **s}]))
    metrics_df = pd.concat(frames, ignore_index=True)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    metrics_df.to_csv(METRICS_DIR / "classical.csv", index=False)

    return metrics_df, {"models": models, "wd_models": wd_models, "winners": winners, "val_r2s": val_r2s, "X_test": Xte}


def compute_shap(models: dict[str, dict[str, object]], X_test: pd.DataFrame) -> None:
    SHAP_DIR.mkdir(parents=True, exist_ok=True)
    sample = X_test.sample(n=min(SHAP_SAMPLE_SIZE, len(X_test)), random_state=42)

    notes_lines = []
    for metric in METRICS:
        rf = models[metric]["random_forest"]
        explainer = shap.TreeExplainer(rf)
        shap_values = explainer.shap_values(sample)

        plt.figure()
        shap.summary_plot(shap_values, sample, show=False)
        plt.title(f"SHAP summary -- {metric} (Random Forest)")
        plt.tight_layout()
        plt.savefig(SHAP_DIR / f"{metric}_summary.png", dpi=120)
        plt.close()

        mean_abs = pd.Series(abs(shap_values).mean(axis=0), index=sample.columns).sort_values(ascending=False)
        top3 = mean_abs.head(3)
        top_feats = ", ".join(top3.index)
        own_value_col = f"{metric}_value"
        if top3.index[0] == own_value_col and top3.iloc[0] > 2 * top3.iloc[1]:
            note = (
                f"{metric}: {own_value_col} dominates the SHAP ranking by a wide margin "
                f"(top drivers: {top_feats}) -- the 24h-ahead forecast is mostly persistence "
                f"(today's reading) with a secondary seasonal/trend adjustment."
            )
        elif top3.index[0] == own_value_col:
            note = (
                f"{metric}: top SHAP drivers are {top_feats} -- {own_value_col} leads but "
                f"other features (recent trend/season) contribute comparable signal, so this "
                f"isn't pure persistence."
            )
        else:
            note = (
                f"{metric}: top SHAP drivers are {top_feats} -- notably, {own_value_col} is "
                f"NOT the top driver, meaning the model relies more on seasonal/weather-regime "
                f"cues than on the current reading for this metric."
            )
        notes_lines.append(note)

    (SHAP_DIR / "notes.txt").write_text("\n".join(notes_lines) + "\n", encoding="utf-8")


def main() -> None:
    t0 = time.time()
    print("Training classical ML models (Ridge + RandomForest) for all metrics...")
    metrics_df, extra = train_and_score()
    train_elapsed = time.time() - t0
    print(f"Training + scoring done in {train_elapsed:.1f}s")

    print("\nComputing SHAP summaries (RandomForest, TreeExplainer)...")
    t1 = time.time()
    compute_shap(extra["models"], extra["X_test"])
    shap_elapsed = time.time() - t1
    print(f"SHAP done in {shap_elapsed:.1f}s")

    baseline_val_r2 = {
        "temperature": 0.57, "humidity": 0.72, "uv_index": 0.92,
        "aqi": -0.08, "precipitation": -0.78, "wind": -0.51,
    }

    print("\n=== Per-metric val/test comparison (classical ML vs. persistence baseline) ===")
    for metric in METRICS:
        winner = extra["winners"][metric]
        r2s = extra["val_r2s"][metric]
        sub = metrics_df[metrics_df["metric"] == metric]
        print(f"\n-- {metric} -- winner: {winner} "
              f"(ridge val R2={r2s['ridge']:.3f}, rf val R2={r2s['random_forest']:.3f}, "
              f"baseline val R2={baseline_val_r2[metric]:.3f})")
        print(sub.to_string(index=False))

    wd_winner = extra["winners"]["wind_direction"]
    wd_r2s = extra["val_r2s"]["wind_direction"]
    wd_sub = metrics_df[metrics_df["metric"] == "wind_direction"]
    print(f"\n-- wind_direction (circular) -- winner: {wd_winner} "
          f"(ridge val R2={wd_r2s['ridge']:.3f}, rf val R2={wd_r2s['random_forest']:.3f})")
    print(wd_sub.to_string(index=False))

    total_elapsed = time.time() - t0
    print(f"\nTotal runtime: {total_elapsed:.1f}s")


if __name__ == "__main__":
    main()
