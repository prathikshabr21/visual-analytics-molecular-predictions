
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch_geometric.loader import DataLoader

from model import GATRegressor


# ==================================================
# 1. Configuration
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"

RESULTS_DIR = (
    ROOT / "experiments" / "split_comparison"
)

CHECKPOINT_DIR = (
    ROOT / "checkpoints" / "split_comparison"
)

OUTPUT_DIR = RESULTS_DIR / "final_evaluation"

SEED = 42
BATCH_SIZE = 32
DEVICE = torch.device("cpu")

EXPERIMENTS = [
    {
        "experiment": "S01",
        "split_id": "random123",
        "dataset": "esol_random123_original.pt",
        "run_name": "S01_gat_random123_seed42"
    },
    {
        "experiment": "S02",
        "split_id": "scaffold42",
        "dataset": "esol_scaffold42_original.pt",
        "run_name": "S02_gat_scaffold42_seed42"
    }
]


# ==================================================
# 2. Reproducibility
# ==================================================

def set_seed():

    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)


# ==================================================
# 3. Dataset verification
# ==================================================

def load_dataset(filename):

    dataset = torch.load(
        DATA_DIR / filename,
        map_location="cpu",
        weights_only=False
    )

    train_graphs = dataset["train"]
    val_graphs = dataset["val"]
    test_graphs = dataset["test"]

    train_ids = {
        int(g.molecule_id)
        for g in train_graphs
    }

    val_ids = {
        int(g.molecule_id)
        for g in val_graphs
    }

    test_ids = {
        int(g.molecule_id)
        for g in test_graphs
    }

    assert len(train_graphs) == 902
    assert len(val_graphs) == 113
    assert len(test_graphs) == 113

    assert len(train_ids) == 902
    assert len(val_ids) == 113
    assert len(test_ids) == 113

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    assert (
        train_ids | val_ids | test_ids
    ) == set(range(1128))

    # Verify molecular features and targets
    # against the original dataset.

    original = torch.load(
        DATA_DIR / "esol_graphs.pt",
        map_location="cpu",
        weights_only=False
    )

    original_graphs = (
        original["train"]
        + original["val"]
        + original["test"]
    )

    original_lookup = {
        int(g.molecule_id): g
        for g in original_graphs
    }

    for graph in (
        train_graphs + val_graphs + test_graphs
    ):

        reference = original_lookup[
            int(graph.molecule_id)
        ]

        assert graph.x.shape[1] == 6

        assert torch.equal(
            graph.x,
            reference.x
        )

        assert torch.equal(
            graph.edge_index,
            reference.edge_index
        )

        assert torch.equal(
            graph.y,
            reference.y
        )

    print("Dataset integrity checks passed.")

    return train_graphs, val_graphs, test_graphs


# ==================================================
# 4. Load the trained model
# ==================================================

def load_model(checkpoint_path):

    model = GATRegressor(
        input_dim=6,
        hidden_dim=64,
        dropout=0.1,
        heads=4,
        pooling="combined"
    ).to(DEVICE)

    state_dict = torch.load(
        checkpoint_path,
        map_location=DEVICE,
        weights_only=True
    )

    model.load_state_dict(state_dict)

    model.eval()

    return model


# ==================================================
# 5. Generate predictions
# ==================================================

def predict(model, graphs):

    loader = DataLoader(
        graphs,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    molecule_ids = []
    actual_values = []
    predicted_values = []

    with torch.no_grad():

        for batch in loader:

            batch = batch.to(DEVICE)

            predictions = model(
                batch.x,
                batch.edge_index,
                batch.batch
            ).view(-1)

            targets = batch.y.view(-1)

            molecule_ids.extend(
                batch.molecule_id
                .cpu()
                .view(-1)
                .tolist()
            )

            actual_values.extend(
                targets.cpu().tolist()
            )

            predicted_values.extend(
                predictions.cpu().tolist()
            )

    actual = np.asarray(actual_values)
    predicted = np.asarray(predicted_values)

    assert np.isfinite(actual).all()
    assert np.isfinite(predicted).all()

    errors = predicted - actual

    predictions_df = pd.DataFrame({
        "molecule_id": molecule_ids,
        "actual_logS": actual,
        "predicted_logS": predicted,
        "error": errors,
        "absolute_error": np.abs(errors),
        "squared_error": errors ** 2
    })

    assert not predictions_df[
        "molecule_id"
    ].duplicated().any()

    assert len(predictions_df) == len(graphs)

    return predictions_df


# ==================================================
# 6. Calculate evaluation metrics
# ==================================================

def calculate_metrics(predictions_df):

    actual = predictions_df[
        "actual_logS"
    ].to_numpy()

    predicted = predictions_df[
        "predicted_logS"
    ].to_numpy()

    errors = predicted - actual

    absolute_errors = np.abs(errors)

    rmse = float(
        np.sqrt(np.mean(errors ** 2))
    )

    mae = float(
        np.mean(absolute_errors)
    )

    denominator = np.sum(
        (actual - actual.mean()) ** 2
    )

    r2 = (
        float(
            1 - np.sum(errors ** 2) / denominator
        )
        if denominator > 0
        else float("nan")
    )

    return {
        "molecules": len(actual),
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "mean_signed_error": float(
            np.mean(errors)
        ),
        "median_absolute_error": float(
            np.median(absolute_errors)
        ),
        "maximum_absolute_error": float(
            np.max(absolute_errors)
        ),
        "within_0_5_logS_percent": float(
            np.mean(absolute_errors <= 0.5) * 100
        ),
        "within_1_logS_percent": float(
            np.mean(absolute_errors <= 1.0) * 100
        ),
        "within_2_logS_percent": float(
            np.mean(absolute_errors <= 2.0) * 100
        )
    }


# ==================================================
# 7. Evaluate a saved experiment
# ==================================================

def evaluate_experiment(config):

    experiment = config["experiment"]
    split_id = config["split_id"]
    run_name = config["run_name"]

    print("\n" + "=" * 70)
    print(f"EVALUATING {experiment}: {split_id}")
    print("=" * 70)

    summary_path = (
        RESULTS_DIR / f"{run_name}_summary.csv"
    )

    checkpoint_path = (
        CHECKPOINT_DIR / f"{run_name}.pt"
    )

    summary = pd.read_csv(
        summary_path
    ).iloc[0]

    assert summary["model"] == "GAT"
    assert summary["split_id"] == split_id
    assert int(summary["training_seed"]) == 42
    assert int(summary["hidden_dim"]) == 64
    assert int(summary["message_passing_layers"]) == 2
    assert int(summary["attention_heads"]) == 4
    assert int(summary["batch_size"]) == 32
    assert int(summary["max_epochs"]) == 300
    assert int(summary["patience"]) == 40
    assert summary["pooling"] == "combined"

    assert np.isclose(
        float(summary["dropout"]),
        0.1
    )

    assert np.isclose(
        float(summary["learning_rate"]),
        0.001
    )

    train_graphs, val_graphs, test_graphs = (
        load_dataset(config["dataset"])
    )

    model = load_model(checkpoint_path)

    # Verify that the loaded checkpoint reproduces
    # the previously recorded validation performance.

    val_predictions = predict(
        model,
        val_graphs
    )

    val_metrics = calculate_metrics(
        val_predictions
    )

    assert np.isclose(
        val_metrics["rmse"],
        float(summary["val_rmse"]),
        atol=1e-5,
        rtol=0
    ), "Validation RMSE mismatch."

    assert np.isclose(
        val_metrics["mae"],
        float(summary["val_mae"]),
        atol=1e-5,
        rtol=0
    ), "Validation MAE mismatch."

    saved_val = pd.read_csv(
        RESULTS_DIR
        / f"{run_name}_validation_predictions.csv"
    )

    checked_val = val_predictions.merge(
        saved_val,
        on="molecule_id",
        suffixes=("_new", "_saved"),
        validate="one_to_one"
    )

    assert len(checked_val) == 113

    assert np.allclose(
        checked_val["actual_logS_new"],
        checked_val["actual_logS_saved"],
        atol=1e-6,
        rtol=0
    )

    assert np.allclose(
        checked_val["predicted_logS_new"],
        checked_val["predicted_logS_saved"],
        atol=1e-4,
        rtol=0
    )

    print("Validation checkpoint verified.")

    # Evaluate the held-out test partition.

    test_predictions = predict(
        model,
        test_graphs
    )

    test_metrics = calculate_metrics(
        test_predictions
    )

    test_predictions["experiment"] = experiment
    test_predictions["model"] = "GAT"
    test_predictions["seed"] = SEED
    test_predictions["split_id"] = split_id
    test_predictions["partition"] = "Testing"

    result = {
        "experiment": experiment,
        "model": "GAT",
        "split_id": split_id,
        "training_seed": SEED,
        "best_epoch": int(summary["best_epoch"]),
        "epochs_completed": int(
            summary["epochs_completed"]
        ),
        "train_rmse": float(summary["train_rmse"]),
        "train_mae": float(summary["train_mae"]),
        "train_r2": float(summary["train_r2"]),
        "val_rmse": val_metrics["rmse"],
        "val_mae": val_metrics["mae"],
        "val_r2": val_metrics["r2"],
        "test_rmse": test_metrics["rmse"],
        "test_mae": test_metrics["mae"],
        "test_r2": test_metrics["r2"]
    }

    detailed_metrics = {
        "experiment": experiment,
        "split_id": split_id,
        **test_metrics
    }

    print("\nTest performance:")

    print(
        f"RMSE: {test_metrics['rmse']:.4f}"
    )

    print(
        f"MAE: {test_metrics['mae']:.4f}"
    )

    print(
        f"R2: {test_metrics['r2']:.4f}"
    )

    print(
        "Within 1 logS unit: "
        f"{test_metrics['within_1_logS_percent']:.2f}%"
    )

    return result, detailed_metrics, test_predictions


# ==================================================
# 8. Load original E11 reference results
# ==================================================

def load_reference():

    metrics = pd.read_csv(
        ROOT
        / "experiments"
        / "dashboard_data"
        / "all_split_metrics.csv"
    )

    predictions = pd.read_csv(
        ROOT
        / "experiments"
        / "dashboard_data"
        / "all_split_predictions.csv"
    )

    reference_metrics = metrics[
        (metrics["model"].str.upper() == "GAT")
        & (metrics["seed"] == 42)
    ]

    assert len(reference_metrics) == 3

    train = reference_metrics[
        reference_metrics["split"] == "Training"
    ].iloc[0]

    val = reference_metrics[
        reference_metrics["split"] == "Validation"
    ].iloc[0]

    test = reference_metrics[
        reference_metrics["split"] == "Testing"
    ].iloc[0]

    reference_predictions = predictions[
        (predictions["model"].str.upper() == "GAT")
        & (predictions["seed"] == 42)
        & (predictions["split"] == "Testing")
    ].copy()

    assert len(reference_predictions) == 113

    assert not reference_predictions[
        "molecule_id"
    ].duplicated().any()

    reference_predictions["error"] = (
        reference_predictions["predicted_logS"]
        - reference_predictions["actual_logS"]
    )

    reference_predictions["absolute_error"] = (
        reference_predictions["error"].abs()
    )

    reference_predictions["squared_error"] = (
        reference_predictions["error"] ** 2
    )

    reference_predictions["experiment"] = "E11"
    reference_predictions["model"] = "GAT"
    reference_predictions["split_id"] = "random42"
    reference_predictions["partition"] = "Testing"

    reference_predictions = (
        reference_predictions.drop(
            columns=["split"],
            errors="ignore"
        )
    )

    reference_test_metrics = calculate_metrics(
        reference_predictions
    )

    assert np.isclose(
        reference_test_metrics["rmse"],
        float(test["rmse"]),
        atol=1e-4,
        rtol=0
    )

    assert np.isclose(
        reference_test_metrics["mae"],
        float(test["mae"]),
        atol=1e-4,
        rtol=0
    )

    result = {
        "experiment": "E11",
        "model": "GAT",
        "split_id": "random42",
        "training_seed": 42,
        "best_epoch": 170,
        "epochs_completed": 210,
        "train_rmse": float(train["rmse"]),
        "train_mae": float(train["mae"]),
        "train_r2": float(train["r2"]),
        "val_rmse": float(val["rmse"]),
        "val_mae": float(val["mae"]),
        "val_r2": float(val["r2"]),
        "test_rmse": reference_test_metrics["rmse"],
        "test_mae": reference_test_metrics["mae"],
        "test_r2": reference_test_metrics["r2"]
    }

    detailed_metrics = {
        "experiment": "E11",
        "split_id": "random42",
        **reference_test_metrics
    }

    return (
        result,
        detailed_metrics,
        reference_predictions
    )


# ==================================================
# 9. Compare performance across splits
# ==================================================

def create_comparison(results):

    comparison = pd.DataFrame(results)

    comparison["validation_generalization_gap"] = (
        comparison["val_rmse"]
        - comparison["train_rmse"]
    )

    comparison["test_generalization_gap"] = (
        comparison["test_rmse"]
        - comparison["train_rmse"]
    )

    baseline = comparison[
        comparison["split_id"] == "random42"
    ].iloc[0]

    for metric in [
        "val_rmse",
        "val_mae",
        "test_rmse",
        "test_mae"
    ]:

        comparison[
            f"{metric}_change_percent"
        ] = (
            (
                comparison[metric]
                - baseline[metric]
            )
            / baseline[metric]
            * 100
        )

    return comparison


# ==================================================
# 10. Main evaluation
# ==================================================

def main():

    set_seed()

    if OUTPUT_DIR.exists() and any(
        OUTPUT_DIR.iterdir()
    ):

        raise FileExistsError(
            "Final evaluation output already exists. "
            "Stopping to protect previous results."
        )

    print("\nFINAL DATASET SPLIT EVALUATION")

    print("Architecture: GAT")
    print("Training seed: 42")
    print("Retraining: Disabled")
    print("Hyperparameter changes: Disabled")

    results = []
    detailed_results = []
    prediction_frames = []

    # Load the previously evaluated original split.

    reference = load_reference()

    results.append(reference[0])
    detailed_results.append(reference[1])
    prediction_frames.append(reference[2])

    # Evaluate the two new saved checkpoints.

    for config in EXPERIMENTS:

        result, details, predictions = (
            evaluate_experiment(config)
        )

        results.append(result)
        detailed_results.append(details)
        prediction_frames.append(predictions)

    # Combine the results.

    comparison = create_comparison(results)

    detailed_df = pd.DataFrame(
        detailed_results
    )

    all_predictions = pd.concat(
        prediction_frames,
        ignore_index=True
    )

    assert len(all_predictions) == 339

    assert not all_predictions.duplicated(
        subset=["experiment", "molecule_id"]
    ).any()

    # Create output directory only after successful
    # evaluation of all three experiments.

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    comparison.to_csv(
        OUTPUT_DIR / "split_comparison_results.csv",
        index=False
    )

    detailed_df.to_csv(
        OUTPUT_DIR / "split_test_error_metrics.csv",
        index=False
    )

    all_predictions.to_csv(
        OUTPUT_DIR / "all_split_test_predictions.csv",
        index=False
    )

    # Save individual test prediction files.

    for experiment in ["E11", "S01", "S02"]:

        subset = all_predictions[
            all_predictions["experiment"]
            == experiment
        ]

        assert len(subset) == 113

        subset.to_csv(
            OUTPUT_DIR
            / f"{experiment}_test_predictions.csv",
            index=False
        )

    # Display final comparison.

    display_columns = [
        "experiment",
        "split_id",
        "train_rmse",
        "val_rmse",
        "val_mae",
        "test_rmse",
        "test_mae",
        "test_r2"
    ]

    print("\n" + "=" * 90)

    print("FINAL SPLIT COMPARISON")

    print("=" * 90)

    print(
        comparison[display_columns]
        .round(4)
        .to_string(index=False)
    )

    print("\nGENERALIZATION GAPS")

    print(
        comparison[[
            "split_id",
            "validation_generalization_gap",
            "test_generalization_gap"
        ]]
        .round(4)
        .to_string(index=False)
    )

    print("\nTEST ERROR STATISTICS")

    print(
        detailed_df[[
            "split_id",
            "mean_signed_error",
            "median_absolute_error",
            "maximum_absolute_error",
            "within_1_logS_percent"
        ]]
        .round(4)
        .to_string(index=False)
    )

    print("\nSaved files:")

    for path in sorted(OUTPUT_DIR.glob("*.csv")):

        print(path.name)

    print(
        "\nTotal test prediction records:",
        len(all_predictions)
    )

    print("\nAll evaluations completed successfully.")

    print(
        "No model weights or existing "
        "experiment files were modified."
    )


if __name__ == "__main__":

    main()
