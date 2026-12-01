
from pathlib import Path

import pandas as pd
import numpy as np


ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "experiments/dashboard_data"

DEPTH = ROOT / "experiments/depth_comparison"

FINAL = DEPTH / "final_evaluation"

OUTPUT = DATA / "selected_model"


def main():

    if OUTPUT.exists() and any(OUTPUT.iterdir()):
        raise FileExistsError(
            "Selected model data already exists."
        )

    summary = pd.read_csv(
        FINAL / "E19_final_summary.csv"
    ).iloc[0]

    molecules = pd.read_csv(
        DATA / "all_molecules.csv"
    )

    validation = pd.read_csv(
        DEPTH
        / "E19_gat4_random42_seed42_validation_predictions.csv"
    )

    testing = pd.read_csv(
        FINAL / "E19_test_predictions.csv"
    )

    assert summary["experiment"] == "E19"
    assert summary["model"] == "GAT4"
    assert str(summary["test_evaluated"]).lower() == "true"

    # Standardize prediction columns.

    predictions = pd.concat(
        [validation, testing],
        ignore_index=True
    )

    predictions = predictions.rename(
        columns={"partition": "split"}
    )

    predictions["error"] = (
        predictions["predicted_logS"]
        - predictions["actual_logS"]
    )

    predictions["absolute_error"] = (
        predictions["error"].abs()
    )

    predictions["squared_error"] = (
        predictions["error"] ** 2
    )

    columns = [
        "molecule_id",
        "actual_logS",
        "predicted_logS",
        "error",
        "absolute_error",
        "squared_error",
        "experiment",
        "model",
        "seed",
        "split"
    ]

    predictions = predictions[columns].copy()

    assert len(predictions) == 226

    assert predictions["molecule_id"].is_unique

    assert set(predictions["model"]) == {"GAT4"}

    assert set(predictions["seed"]) == {42}

    assert set(predictions["experiment"]) == {"E19"}

    assert np.isfinite(
        predictions[
            ["actual_logS", "predicted_logS"]
        ].to_numpy()
    ).all()

    # Verify prediction records and dataset partitions.

    for split in ["Validation", "Testing"]:

        selected = predictions[
            predictions["split"] == split
        ]

        expected = molecules[
            molecules["split"] == split
        ]

        assert len(selected) == 113

        assert set(selected["molecule_id"]) == set(
            expected["molecule_id"]
        )

        prefix = (
            "val" if split == "Validation"
            else "test"
        )

        rmse = np.sqrt(
            selected["squared_error"].mean()
        )

        mae = selected["absolute_error"].mean()

        actual = selected["actual_logS"]

        r2 = (
            1
            - selected["squared_error"].sum()
            / ((actual - actual.mean()) ** 2).sum()
        )

        for metric, value in {
            "rmse": rmse,
            "mae": mae,
            "r2": r2
        }.items():

            assert np.isclose(
                value,
                summary[f"{prefix}_{metric}"],
                atol=1e-5,
                rtol=0
            )

        print(f"\n{split} verification passed.")
        print(f"Molecules: {len(selected)}")
        print(f"RMSE: {rmse:.4f}")
        print(f"MAE: {mae:.4f}")
        print(f"R2: {r2:.4f}")

    # Prepare aggregate metrics for all partitions.

    rows = []

    for split, prefix, count in [
        ("Training", "train", 902),
        ("Validation", "val", 113),
        ("Testing", "test", 113)
    ]:

        selected = predictions[
            predictions["split"] == split
        ]

        rows.append({
            "experiment": "E19",
            "model": "GAT4",
            "seed": 42,
            "split": split,
            "molecules": count,
            "rmse": summary[f"{prefix}_rmse"],
            "mae": summary[f"{prefix}_mae"],
            "r2": summary[f"{prefix}_r2"],
            "mean_signed_error": (
                selected["error"].mean()
                if not selected.empty
                else np.nan
            )
        })

    metrics = pd.DataFrame(rows)

    # Save separate dashboard-ready files.

    OUTPUT.mkdir(
        parents=True,
        exist_ok=True
    )

    predictions.to_csv(
        OUTPUT / "predictions.csv",
        index=False
    )

    metrics.to_csv(
        OUTPUT / "metrics.csv",
        index=False
    )

    print("\n" + "=" * 65)
    print("SELECTED MODEL DATA PREPARED")
    print("=" * 65)

    print(
        metrics.round(4).to_string(index=False)
    )

    print("\nPrediction records:", len(predictions))

    print("\nSaved files:")

    for path in sorted(OUTPUT.glob("*.csv")):
        print(path)

    print("\nOriginal dashboard data preserved.")
    print("No retraining performed.")


if __name__ == "__main__":
    main()
