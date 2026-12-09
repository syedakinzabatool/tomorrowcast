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
    print("=== Statistical (SARIMAX) ===")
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
