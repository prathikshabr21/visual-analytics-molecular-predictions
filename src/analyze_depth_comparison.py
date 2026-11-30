
from pathlib import Path

import numpy as np
import pandas as pd


# ==================================================
# 1. Paths
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "experiments" / "dashboard_data"

OUTPUT_DIR = ROOT / "experiments" / "depth_comparison"


# ==================================================
# 2. Load molecular properties and predictions
# ==================================================

molecules = pd.read_csv(
    DATA_DIR / "all_molecules.csv"
)

all_predictions = pd.read_csv(
    DATA_DIR / "all_split_predictions.csv"
)

deep_predictions = pd.read_csv(
    OUTPUT_DIR
    / "E19_gat4_random42_seed42_validation_predictions.csv"
)

original_predictions = all_predictions[
    (all_predictions["model"].str.upper() == "GAT")
    & (all_predictions["seed"] == 42)
    & (all_predictions["split"] == "Validation")
].copy()


# ==================================================
# 3. Match identical validation molecules
# ==================================================

columns = [
    "molecule_id",
    "actual_logS",
    "predicted_logS",
    "absolute_error"
]

comparison = original_predictions[columns].merge(
    deep_predictions[columns],
    on="molecule_id",
    suffixes=("_gat2", "_gat4"),
    validate="one_to_one"
)

assert len(original_predictions) == 113
assert len(deep_predictions) == 113
assert len(comparison) == 113

assert np.allclose(
    comparison["actual_logS_gat2"],
    comparison["actual_logS_gat4"],
    atol=1e-6,
    rtol=0
)

comparison = comparison.merge(
    molecules[
        [
            "molecule_id",
            "Number of Atoms",
            "Number of Bonds",
            "Molecular Weight",
            "smiles"
        ]
    ],
    on="molecule_id",
    validate="one_to_one"
)

assert len(comparison) == 113

assert not comparison.isna().any().any()

print("Validation molecule matching successful.")
print("Matched molecules:", len(comparison))


# ==================================================
# 4. Calculate prediction improvements
# ==================================================

comparison["error_gat2"] = (
    comparison["predicted_logS_gat2"]
    - comparison["actual_logS_gat2"]
)

comparison["error_gat4"] = (
    comparison["predicted_logS_gat4"]
    - comparison["actual_logS_gat4"]
)

comparison["absolute_error_gat2"] = (
    comparison["error_gat2"].abs()
)

comparison["absolute_error_gat4"] = (
    comparison["error_gat4"].abs()
)

comparison["error_reduction"] = (
    comparison["absolute_error_gat2"]
    - comparison["absolute_error_gat4"]
)

tolerance = 1e-6

comparison["prediction_status"] = np.select(
    [
        comparison["error_reduction"] > tolerance,
        comparison["error_reduction"] < -tolerance
    ],
    [
        "Improved",
        "Deteriorated"
    ],
    default="Unchanged"
)


# ==================================================
# 5. Group molecules by size
# ==================================================

comparison["size_group"] = pd.cut(
    comparison["Number of Atoms"],
    bins=[0, 10, 20, np.inf],
    labels=[
        "Small (1-10 atoms)",
        "Medium (11-20 atoms)",
        "Large (21+ atoms)"
    ],
    include_lowest=True
)

assert comparison["size_group"].notna().all()


# ==================================================
# 6. Calculate error metrics by molecular size
# ==================================================

size_results = []

for group_name, group in comparison.groupby(
    "size_group",
    observed=True
):

    rmse_gat2 = np.sqrt(
        np.mean(group["error_gat2"] ** 2)
    )

    rmse_gat4 = np.sqrt(
        np.mean(group["error_gat4"] ** 2)
    )

    mae_gat2 = group[
        "absolute_error_gat2"
    ].mean()

    mae_gat4 = group[
        "absolute_error_gat4"
    ].mean()

    rmse_reduction = (
        (rmse_gat2 - rmse_gat4)
        / rmse_gat2 * 100
        if rmse_gat2 > 0
        else np.nan
    )

    mae_reduction = (
        (mae_gat2 - mae_gat4)
        / mae_gat2 * 100
        if mae_gat2 > 0
        else np.nan
    )

    size_results.append({
        "size_group": str(group_name),
        "molecules": len(group),
        "rmse_gat2": rmse_gat2,
        "rmse_gat4": rmse_gat4,
        "mae_gat2": mae_gat2,
        "mae_gat4": mae_gat4,
        "rmse_reduction_percent": rmse_reduction,
        "mae_reduction_percent": mae_reduction,
        "improved_molecules": (
            group["prediction_status"] == "Improved"
        ).sum(),
        "deteriorated_molecules": (
            group["prediction_status"] == "Deteriorated"
        ).sum()
    })

size_summary = pd.DataFrame(size_results)


# ==================================================
# 7. Molecular property correlations
# ==================================================

properties = [
    "Number of Atoms",
    "Number of Bonds",
    "Molecular Weight"
]

correlation_results = []

for prop in properties:

    correlation_results.append({
        "property": prop,

        "pearson_gat2": comparison[prop].corr(
            comparison["absolute_error_gat2"]
        ),

        "pearson_gat4": comparison[prop].corr(
            comparison["absolute_error_gat4"]
        ),

        "spearman_gat2": comparison[prop].rank().corr(
            comparison["absolute_error_gat2"].rank()
        ),

        "spearman_gat4": comparison[prop].rank().corr(
            comparison["absolute_error_gat4"].rank()
        ),

        "spearman_error_reduction": (
            comparison[prop].rank().corr(
                comparison["error_reduction"].rank()
            )
        )
    })

correlation_summary = pd.DataFrame(
    correlation_results
)


# ==================================================
# 8. Overall performance
# ==================================================

overall_results = []

for model in ["gat2", "gat4"]:

    errors = comparison[f"error_{model}"]

    overall_results.append({
        "model": model,
        "molecules": len(comparison),
        "rmse": np.sqrt(np.mean(errors ** 2)),
        "mae": np.mean(np.abs(errors)),
        "median_absolute_error": np.median(
            np.abs(errors)
        ),
        "within_0_5_logS_percent": (
            np.mean(np.abs(errors) <= 0.5) * 100
        ),
        "within_1_logS_percent": (
            np.mean(np.abs(errors) <= 1.0) * 100
        )
    })

overall_summary = pd.DataFrame(overall_results)

assert np.isclose(
    overall_summary.iloc[0]["rmse"],
    0.7346,
    atol=0.0001
)

assert np.isclose(
    overall_summary.iloc[1]["rmse"],
    0.6581,
    atol=0.0001
)


# ==================================================
# 9. Identify individual molecular examples
# ==================================================

most_improved = comparison.sort_values(
    "error_reduction",
    ascending=False
).head(10)

most_deteriorated = comparison.sort_values(
    "error_reduction",
    ascending=True
).head(10)

status_summary = (
    comparison["prediction_status"]
    .value_counts()
    .reindex(
        ["Improved", "Deteriorated", "Unchanged"],
        fill_value=0
    )
    .rename_axis("status")
    .reset_index(name="molecules")
)

status_summary["percentage"] = (
    status_summary["molecules"]
    / len(comparison)
    * 100
)


# ==================================================
# 10. Save all analysis results
# ==================================================

outputs = {
    "depth_molecule_comparison.csv": comparison,
    "depth_size_summary.csv": size_summary,
    "depth_property_correlations.csv": correlation_summary,
    "depth_overall_comparison.csv": overall_summary,
    "depth_most_improved.csv": most_improved,
    "depth_most_deteriorated.csv": most_deteriorated,
    "depth_prediction_status.csv": status_summary
}

for filename in outputs:

    if (OUTPUT_DIR / filename).exists():

        raise FileExistsError(
            f"Existing analysis file: {filename}"
        )

for filename, dataframe in outputs.items():

    dataframe.to_csv(
        OUTPUT_DIR / filename,
        index=False
    )


# ==================================================
# 11. Display results
# ==================================================

print("\n" + "=" * 80)
print("GAT DEPTH COMPARISON")
print("=" * 80)

print("\nOVERALL VALIDATION PERFORMANCE")

print(
    overall_summary.round(4).to_string(index=False)
)

print("\nPERFORMANCE BY MOLECULAR SIZE")

print(
    size_summary.round(4).to_string(index=False)
)

print("\nMOLECULAR PROPERTY CORRELATIONS")

print(
    correlation_summary.round(4).to_string(index=False)
)

print("\nPREDICTION IMPROVEMENT STATISTICS")

print(
    status_summary.round(4).to_string(index=False)
)

display_columns = [
    "molecule_id",
    "Number of Atoms",
    "absolute_error_gat2",
    "absolute_error_gat4",
    "error_reduction"
]

print("\nTOP 5 MOST IMPROVED MOLECULES")

print(
    most_improved[display_columns]
    .head(5)
    .round(4)
    .to_string(index=False)
)

print("\nTOP 5 MOST DETERIORATED MOLECULES")

print(
    most_deteriorated[display_columns]
    .head(5)
    .round(4)
    .to_string(index=False)
)

print("\nSaved analysis files:")

for filename in outputs:
    print(filename)

print("\nAnalysis completed successfully.")
print("No retraining or test evaluation performed.")
