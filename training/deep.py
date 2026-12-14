"""Phase 5: deep-learning model family -- one multi-output LSTM predicting
all 6 target_<metric> values simultaneously.

Design
------
- Lookback window: 48 hours. Each training example is a sequence of 48
  consecutive rows' engineered X features (timestamp dropped); the label is
  the 6 target_<metric> values attached to the LAST row of that window. Since
  target_<metric> is already defined as "that metric's value 24h after this
  row's timestamp", a window ending at hour t predicts t+24 -- exactly the
  task, no extra shifting needed.
- Windows are built separately within each split (train/val/test) since the
  splits are contiguous-but-separate time ranges; we never slide a window
  across a split boundary.
- Features are standardized (z-score) with mean/std fit on train only, then
  applied to val/test. Targets are standardized the same way for training
  stability; predictions are inverted back to raw units before scoring, since
  score_long/RMSE/MAE need real units to be comparable with the other model
  families and the persistence baseline.
- Model: a small 1-layer LSTM (hidden=48) -> dropout -> linear head to 6
  outputs. Trained with Adam + MSE loss, early stopping on val loss (patience
  8, max 60 epochs). This is intentionally small and fast: CPU-only, meant to
  train in well under a minute for this data size.

Run as a script: `.venv/Scripts/python.exe -m training.deep`
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn

from common.config import METRICS
from common.lstm_model import LSTMForecaster
from training.data import load_train_val_test
from training.metrics import circular_score, from_circular_components, score_long, to_circular_components

ARTIFACTS_DIR = Path(__file__).resolve().parent.parent / "artifacts"
METRICS_DIR = ARTIFACTS_DIR / "metrics"
MODEL_DIR = ARTIFACTS_DIR / "models" / "deep"

LOOKBACK = 48  # hours of history fed into the LSTM per prediction
HIDDEN_SIZE = 48
NUM_LAYERS = 1
DROPOUT = 0.1
MAX_EPOCHS = 60
PATIENCE = 8
BATCH_SIZE = 64
LEARNING_RATE = 1e-3
SEED = 42

# Wind direction (circular) rides along as 2 more jointly-predicted
# outputs -- sin/cos of the 24h-ahead degree value, not the raw degree
# itself, since a plain regression on raw degrees would treat a 359->1
# wraparound as a huge miss. Reconstructed via atan2 after inference, same
# as the classical/statistical families.
TARGET_COLS = [f"target_{m}" for m in METRICS] + ["target_wind_direction_sin", "target_wind_direction_cos"]


def _feature_columns(X: pd.DataFrame) -> list[str]:
    # Drop the timestamp column plus any other non-numeric join artifacts
    # (e.g. Hopsworks sometimes carries a second event-time column through
    # the feature view join -- keep only actual numeric engineered features).
    return [c for c in X.columns if c != "timestamp" and pd.api.types.is_numeric_dtype(X[c])]


def _build_windows(
    X: pd.DataFrame, y: pd.DataFrame, feature_cols: list[str], lookback: int
) -> tuple[np.ndarray, np.ndarray]:
    """Slide a window of `lookback` consecutive rows over X's features; the
    label for a window ending at index i is y's row at index i (y's row i
    already holds target_<metric> = that metric's value 24h after X's row i,
    so no further offset between window-end and label is needed)."""
    feats = X[feature_cols].to_numpy(dtype=np.float32)
    targets = y[TARGET_COLS].to_numpy(dtype=np.float32)
    n = len(X)
    n_windows = n - lookback + 1
    if n_windows <= 0:
        raise ValueError(f"Split has {n} rows, shorter than lookback={lookback}")
    seqs = np.empty((n_windows, lookback, len(feature_cols)), dtype=np.float32)
    labels = np.empty((n_windows, len(TARGET_COLS)), dtype=np.float32)
    for i in range(n_windows):
        seqs[i] = feats[i : i + lookback]
        labels[i] = targets[i + lookback - 1]
    return seqs, labels


def _to_tensor(arr: np.ndarray) -> torch.Tensor:
    return torch.from_numpy(arr)


def main() -> None:
    torch.manual_seed(SEED)
    np.random.seed(SEED)

    t0 = time.time()
    print(f"[deep] loading cached train/val/test splits (lookback={LOOKBACK}h window)...")
    data = load_train_val_test()
    X_train, y_train = data["X_train"], data["y_train"]
    X_val, y_val = data["X_val"], data["y_val"]
    X_test, y_test = data["X_test"], data["y_test"]

    # Keep the true (pre-window) raw-degree wind direction targets around
    # for circular scoring later, before deriving the sin/cos columns
    # _build_windows actually trains against.
    yval_true_deg = y_val["target_wind_direction"].to_numpy(dtype=np.float64)
    ytest_true_deg = y_test["target_wind_direction"].to_numpy(dtype=np.float64)
    for y in (y_train, y_val, y_test):
        sin_, cos_ = to_circular_components(y["target_wind_direction"])
        y["target_wind_direction_sin"] = sin_
        y["target_wind_direction_cos"] = cos_

    feature_cols = _feature_columns(X_train)
    print(f"[deep] {len(feature_cols)} feature columns, {len(X_train)}/{len(X_val)}/{len(X_test)} rows train/val/test")

    # Each split's very first row has no prior hour, so its *_roc_1h columns
    # are NaN (nothing to compute a rate-of-change against). That's only
    # 1 row per split out of thousands; fill with 0 ("no known change") so it
    # doesn't poison scaling/training with NaNs.
    for df in (X_train, X_val, X_test):
        df[feature_cols] = df[feature_cols].fillna(0.0)

    # ---- feature scaling: fit on train only ----
    train_feats = X_train[feature_cols].to_numpy(dtype=np.float64)
    feat_mean = train_feats.mean(axis=0)
    feat_std = train_feats.std(axis=0)
    feat_std[feat_std < 1e-8] = 1.0  # guard constant columns

    # ---- target scaling: fit on train only ----
    train_targets = y_train[TARGET_COLS].to_numpy(dtype=np.float64)
    target_mean = train_targets.mean(axis=0)
    target_std = train_targets.std(axis=0)
    target_std[target_std < 1e-8] = 1.0

    def scale_X(X: pd.DataFrame) -> pd.DataFrame:
        scaled = X.copy()
        scaled[feature_cols] = (X[feature_cols].to_numpy(dtype=np.float64) - feat_mean) / feat_std
        return scaled

    def scale_y(y: pd.DataFrame) -> np.ndarray:
        return (y[TARGET_COLS].to_numpy(dtype=np.float64) - target_mean) / target_std

    X_train_s, X_val_s, X_test_s = scale_X(X_train), scale_X(X_val), scale_X(X_test)

    # Build windows with SCALED features but keep raw targets for scoring;
    # train on scaled targets for stability.
    y_train_scaled_df = pd.DataFrame(scale_y(y_train), columns=TARGET_COLS)
    y_val_scaled_df = pd.DataFrame(scale_y(y_val), columns=TARGET_COLS)

    Xtr_seq, ytr_scaled = _build_windows(X_train_s, y_train_scaled_df, feature_cols, LOOKBACK)
    Xval_seq, yval_scaled = _build_windows(X_val_s, y_val_scaled_df, feature_cols, LOOKBACK)
    # also need raw-unit labels (for final scoring) aligned with the same windows
    _, yval_raw = _build_windows(X_val_s, y_val, feature_cols, LOOKBACK)
    Xtest_seq, ytest_raw = _build_windows(X_test_s, y_test, feature_cols, LOOKBACK)

    print(f"[deep] windows: train={Xtr_seq.shape}, val={Xval_seq.shape}, test={Xtest_seq.shape}")

    device = torch.device("cpu")
    model = LSTMForecaster(
        n_features=len(feature_cols),
        hidden_size=HIDDEN_SIZE,
        num_layers=NUM_LAYERS,
        n_outputs=len(TARGET_COLS),
        dropout=DROPOUT,
    ).to(device)

    optimizer = torch.optim.Adam(model.parameters(), lr=LEARNING_RATE)
    loss_fn = nn.MSELoss()

    Xtr_t = _to_tensor(Xtr_seq)
    ytr_t = _to_tensor(ytr_scaled)
    Xval_t = _to_tensor(Xval_seq)
    yval_t = _to_tensor(yval_scaled)

    n_train = Xtr_t.shape[0]
    best_val_loss = float("inf")
    best_state = None
    epochs_without_improve = 0
    history = []

    rng = np.random.default_rng(SEED)

    for epoch in range(1, MAX_EPOCHS + 1):
        model.train()
        perm = rng.permutation(n_train)
        epoch_loss = 0.0
        for start in range(0, n_train, BATCH_SIZE):
            idx = perm[start : start + BATCH_SIZE]
            xb = Xtr_t[idx]
            yb = ytr_t[idx]
            optimizer.zero_grad()
            pred = model(xb)
            loss = loss_fn(pred, yb)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item() * len(idx)
        epoch_loss /= n_train

        model.eval()
        with torch.no_grad():
            val_pred = model(Xval_t)
            val_loss = loss_fn(val_pred, yval_t).item()
        history.append((epoch, epoch_loss, val_loss))

        improved = val_loss < best_val_loss - 1e-5
        if improved:
            best_val_loss = val_loss
            best_state = {k: v.clone() for k, v in model.state_dict().items()}
            epochs_without_improve = 0
        else:
            epochs_without_improve += 1

        if epoch == 1 or epoch % 5 == 0 or improved:
            print(f"[deep] epoch {epoch:3d}  train_loss={epoch_loss:.4f}  val_loss={val_loss:.4f}{'  *' if improved else ''}")

        if epochs_without_improve >= PATIENCE:
            print(f"[deep] early stopping at epoch {epoch} (no val improvement for {PATIENCE} epochs)")
            break

    assert best_state is not None
    model.load_state_dict(best_state)
    model.eval()

    with torch.no_grad():
        val_pred_scaled = model(Xval_t).numpy()
        test_pred_scaled = model(_to_tensor(Xtest_seq)).numpy()

    val_pred_raw = val_pred_scaled * target_std + target_mean
    test_pred_raw = test_pred_scaled * target_std + target_mean

    val_pred_df = pd.DataFrame(val_pred_raw, columns=TARGET_COLS)
    test_pred_df = pd.DataFrame(test_pred_raw, columns=TARGET_COLS)
    yval_raw_df = pd.DataFrame(yval_raw, columns=TARGET_COLS)
    ytest_raw_df = pd.DataFrame(ytest_raw, columns=TARGET_COLS)

    val_scores = score_long(yval_raw_df, val_pred_df, "lstm", "val")
    test_scores = score_long(ytest_raw_df, test_pred_df, "lstm", "test")

    # Wind direction: reconstruct degrees from the predicted sin/cos
    # columns and score circularly against the true (pre-window) degree
    # targets, sliced to line up with _build_windows' label indexing
    # (window i's label is row i+LOOKBACK-1).
    val_pred_deg = from_circular_components(val_pred_df["target_wind_direction_sin"], val_pred_df["target_wind_direction_cos"])
    test_pred_deg = from_circular_components(test_pred_df["target_wind_direction_sin"], test_pred_df["target_wind_direction_cos"])
    wd_val_score = circular_score(pd.Series(yval_true_deg[LOOKBACK - 1:]), pd.Series(val_pred_deg))
    wd_test_score = circular_score(pd.Series(ytest_true_deg[LOOKBACK - 1:]), pd.Series(test_pred_deg))
    wd_scores = pd.DataFrame([
        {"model": "lstm", "split": "val", "metric": "wind_direction", **wd_val_score},
        {"model": "lstm", "split": "test", "metric": "wind_direction", **wd_test_score},
    ])

    all_scores = pd.concat([val_scores, test_scores, wd_scores], ignore_index=True)

    METRICS_DIR.mkdir(parents=True, exist_ok=True)
    all_scores.to_csv(METRICS_DIR / "deep.csv", index=False)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), MODEL_DIR / "lstm.pt")

    config = {
        "lookback": LOOKBACK,
        "hidden_size": HIDDEN_SIZE,
        "num_layers": NUM_LAYERS,
        "dropout": DROPOUT,
        "n_features": len(feature_cols),
        "feature_columns": feature_cols,
        "target_columns": TARGET_COLS,
        "feature_mean": feat_mean.tolist(),
        "feature_std": feat_std.tolist(),
        "target_mean": target_mean.tolist(),
        "target_std": target_std.tolist(),
        "best_val_loss_scaled": best_val_loss,
        "epochs_trained": len(history),
        "seed": SEED,
    }
    with open(MODEL_DIR / "config.json", "w") as f:
        json.dump(config, f, indent=2)

    elapsed = time.time() - t0
    print(f"\n[deep] done in {elapsed:.1f}s. Saved model -> {MODEL_DIR / 'lstm.pt'}, config -> {MODEL_DIR / 'config.json'}")
    print(f"[deep] scores -> {METRICS_DIR / 'deep.csv'}\n")

    baseline_val_r2 = {
        "temperature": 0.57, "humidity": 0.72, "uv_index": 0.92,
        "aqi": -0.08, "precipitation": -0.78, "wind": -0.51,
    }
    print("--- val: lstm vs persistence baseline (R^2) ---")
    val_r2 = val_scores.set_index("metric")["r2"]
    for m in METRICS:
        lstm_r2 = val_r2.get(m, float("nan"))
        base_r2 = baseline_val_r2[m]
        beat = "BEAT baseline" if lstm_r2 > base_r2 else "below baseline"
        print(f"  {m:14s}  lstm={lstm_r2:7.3f}  baseline={base_r2:7.3f}  ({beat})")
    print(f"  {'wind_direction':14s}  lstm={wd_val_score['r2']:7.3f}  (circular R^2, no persistence baseline row above)")

    print("\n--- val scores ---")
    print(val_scores.to_string(index=False))
    print("\n--- test scores ---")
    print(test_scores.to_string(index=False))


if __name__ == "__main__":
    main()
