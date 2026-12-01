
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "experiments/dashboard_data"

OUTPUT = ROOT / "experiments/rq1_final_e19"

OUTPUT.mkdir(parents=True, exist_ok=True)

# ==================================================
# 1. Load selected model predictions
# ==================================================

predictions = pd.read_csv(
    DATA / "selected_model/predictions.csv"
)

molecules = pd.read_csv(
    DATA / "all_molecules.csv"
)

test = predictions[
    (predictions["experiment"] == "E19")
    & (predictions["model"] == "GAT4")
    & (predictions["seed"] == 42)
    & (predictions["split"] == "Testing")
].copy()

assert len(test) == 113
assert test["molecule_id"].is_unique

df = test.merge(
    molecules,
    on=["molecule_id", "split"],
    how="left",
    validate="one_to_one"
)

assert len(df) == 113

df["error"] = (
    df["predicted_logS"] - df["actual_logS"]
)

df["absolute_error"] = df["error"].abs()

df["squared_error"] = df["error"] ** 2

rmse = np.sqrt(df["squared_error"].mean())

mae = df["absolute_error"].mean()

r2 = 1 - (
    df["squared_error"].sum()
    / (
        (df["actual_logS"] - df["actual_logS"].mean()) ** 2
    ).sum()
)

assert np.isclose(rmse, 0.73317626, atol=1e-5)
assert np.isclose(mae, 0.50689803, atol=1e-5)
assert np.isclose(r2, 0.87373596, atol=1e-5)

print("\n" + "=" * 70)
print("FINAL RQ1 ANALYSIS — E19")
print("=" * 70)

print(f"Test molecules: {len(df)}")
print(f"RMSE: {rmse:.4f}")
print(f"MAE: {mae:.4f}")
print(f"R2: {r2:.4f}")
print(f"Mean signed error: {df['error'].mean():.4f}")
print(f"Median absolute error: {df['absolute_error'].median():.4f}")


# ==================================================
# 2. Solubility-dependent errors
# ==================================================

bins = [-np.inf, -6, -4, -2, 0, np.inf]

labels = [
    "<= -6",
    "-6 to -4",
    "-4 to -2",
    "-2 to 0",
    "> 0"
]

df["solubility_range"] = pd.cut(
    df["actual_logS"],
    bins=bins,
    labels=labels,
    right=True
)

solubility = df.groupby(
    "solubility_range",
    observed=True
).agg(
    molecules=("molecule_id", "count"),
    mae=("absolute_error", "mean"),
    mse=("squared_error", "mean"),
    mean_signed_error=("error", "mean"),
    median_absolute_error=("absolute_error", "median")
).reset_index()

solubility["rmse"] = np.sqrt(solubility["mse"])

solubility = solubility.drop(columns="mse")

print("\nSOLUBILITY RANGE ANALYSIS")
print(solubility.round(4).to_string(index=False))

solubility.to_csv(
    OUTPUT / "solubility_range_errors.csv",
    index=False
)


# ==================================================
# 3. Molecular property correlations
# ==================================================

properties = [
    "Molecular Weight",
    "Polar Surface Area",
    "Number of Rings",
    "Number of Rotatable Bonds",
    "Number of H-Bond Donors",
    "Minimum Degree",
    "LogP",
    "Number of H-Bond Acceptors",
    "Number of Aromatic Rings",
    "Heavy Atom Count",
    "Fraction Csp3",
    "Number of Heteroatoms",
    "Molar Refractivity",
    "Number of Atoms",
    "Number of Bonds"
]

correlation_records = []

for prop in properties:

    valid = df[[prop, "absolute_error"]].dropna()

    pearson = valid[prop].corr(
        valid["absolute_error"]
    )

    spearman = valid[prop].rank().corr(
        valid["absolute_error"].rank()
    )

    correlation_records.append({
        "property": prop,
        "molecules": len(valid),
        "pearson": pearson,
        "spearman": spearman
    })

correlations = pd.DataFrame(correlation_records)

correlations["absolute_spearman"] = (
    correlations["spearman"].abs()
)

correlations = correlations.sort_values(
    "absolute_spearman",
    ascending=False
)

print("\nMOLECULAR PROPERTY CORRELATIONS")

print(
    correlations.round(4).to_string(index=False)
)

correlations.to_csv(
    OUTPUT / "property_correlations.csv",
    index=False
)


# ==================================================
# 4. Accurate and inaccurate predictions
# ==================================================

columns = [
    "molecule_id",
    "actual_logS",
    "predicted_logS",
    "error",
    "absolute_error",
    "Number of Atoms",
    "Number of Bonds",
    "Molecular Weight",
    "Number of Rings",
    "Number of H-Bond Acceptors"
]

name_candidates = [
    "name",
    "Compound ID",
    "molecule_name",
    "compound_name",
    "Molecule"
]

for candidate in name_candidates:

    if candidate in df.columns:

        columns.insert(1, candidate)
        break

accurate = df.nsmallest(
    5, "absolute_error"
)[columns]

inaccurate = df.nlargest(
    5, "absolute_error"
)[columns]

print("\nTOP 5 ACCURATE PREDICTIONS")
print(accurate.round(4).to_string(index=False))

print("\nTOP 5 INACCURATE PREDICTIONS")
print(inaccurate.round(4).to_string(index=False))

accurate.to_csv(
    OUTPUT / "accurate_examples.csv",
    index=False
)

inaccurate.to_csv(
    OUTPUT / "inaccurate_examples.csv",
    index=False
)


# ==================================================
# 5. Selected report examples
# ==================================================

examples = df[
    df["molecule_id"].isin([436, 922])
][columns]

assert len(examples) == 2

print("\nSELECTED REPORT EXAMPLES")
print(examples.round(4).to_string(index=False))

examples.to_csv(
    OUTPUT / "selected_molecular_examples.csv",
    index=False
)


# ==================================================
# 6. Error thresholds
# ==================================================

threshold_records = []

for threshold in [0.25, 0.5, 1.0, 1.5, 2.0]:

    count = int(
        (df["absolute_error"] <= threshold).sum()
    )

    threshold_records.append({
        "threshold_logS": threshold,
        "molecules": count,
        "percentage": count / len(df) * 100
    })

thresholds = pd.DataFrame(threshold_records)

print("\nERROR THRESHOLD ANALYSIS")
print(thresholds.round(4).to_string(index=False))

thresholds.to_csv(
    OUTPUT / "error_thresholds.csv",
    index=False
)

print("\n" + "=" * 70)
print("FINAL RQ1 ANALYSIS COMPLETED")
print("=" * 70)

print("Selected model: E19")
print("Output directory:", OUTPUT)
print("No retraining performed.")
print("Original experimental results preserved.")
