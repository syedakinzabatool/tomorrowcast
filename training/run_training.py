"""Phase 7: the daily workflow's single training step.

Runs all three model families, then promotes each metric's winner into
the Model Registry -- one call so the GitHub Actions workflow YAML stays
a thin wrapper around version-controlled Python rather than embedding
this sequencing in the workflow file itself.

Run as a script: `.venv/Scripts/python.exe -m training.run_training`
"""
from __future__ import annotations

from training import classical, deep, promote, statistical


def main() -> None:
    # Keeps lahore_targets v2 current with live data before every training
    # run -- without this, the rolling train/val/test window in
    # training/data.py recomputes its calendar boundaries daily but has no
    # fresh target rows to roll into, so training silently keeps refitting
    # on the same frozen window. See ingestion/backfill.py's refresh_targets().
    #
    # Non-fatal by design, same as every other "nice to have, don't block
    # the run" call in this project (OpenWeather secondary source, rain
    # probability pass-through): if today's refresh fails -- e.g. a
    # transient Hopsworks job failure, or the offline store not yet
    # reflecting a just-inserted batch -- training still proceeds against
    # whatever's already in lahore_targets v2, which is only ever a day
    # stale at worst, not the frozen multi-week-old gap this refresh exists
    # to prevent in the first place.
    print("=== Refreshing training targets (lahore_targets v2) ===")
    from ingestion.backfill import refresh_targets
    try:
        refresh_targets()
    except Exception as exc:
        print(f"WARNING: refresh_targets() failed, training will proceed on existing targets: {exc}")

    print("\n=== Statistical (SARIMAX) ===")
    statistical.main()

    print("\n=== Classical ML (Ridge + RandomForest) ===")
    classical.main()

    print("\n=== Deep learning (LSTM) ===")
    deep.main()

    print("\n=== Model Registry promotion ===")
    promote.main()

    # Phase 8: export the freshly-written artifacts/metrics CSVs + SHAP
    # plots into the dashboard's static JSON/image folder before this
    # job's artifacts/ directory (gitignored, local to this CI run) disappears.
    from dashboard.export_data import export_training_artifacts
    export_training_artifacts()


if __name__ == "__main__":
    main()
