
import hashlib

import numpy as np
import pandas as pd
import torch

from torch_geometric.loader import DataLoader

from model_deep import DeepGATRegressor

from train_split_comparison import (
    ROOT,
    SEED,
    DEVICE,
    HIDDEN_DIM,
    DROPOUT,
    LEARNING_RATE,
    BATCH_SIZE,
    MAX_EPOCHS,
    PATIENCE,
    POOLING,
    set_seed,
    load_dataset,
    create_loaders,
    evaluate
)


# ==================================================
# 1. Experiment configuration
# ==================================================

EXPERIMENT = "E19"
SPLIT = "random42"
RUN_NAME = "E19_gat4_random42_seed42"

DEPTH_DIR = (
    ROOT / "experiments" / "depth_comparison"
)

OUTPUT_DIR = DEPTH_DIR / "final_evaluation"

CHECKPOINT = (
    ROOT / "checkpoints" / "depth_comparison"
    / f"{RUN_NAME}.pt"
)

SUMMARY = DEPTH_DIR / f"{RUN_NAME}_summary.csv"

VALIDATION = (
    DEPTH_DIR
    / f"{RUN_NAME}_validation_predictions.csv"
)

REFERENCE_PREDICTIONS = (
    ROOT / "experiments" / "dashboard_data"
    / "all_split_predictions.csv"
)


def require(condition, message):

    if not condition:
        raise RuntimeError(message)


def calculate_metrics(df):

    actual = df["actual_logS"].to_numpy(
        dtype=float
    )

    predicted = df["predicted_logS"].to_numpy(
        dtype=float
    )

    error = predicted - actual

    return {
        "rmse": float(
            np.sqrt(np.mean(error ** 2))
        ),
        "mae": float(
            np.mean(np.abs(error))
        ),
        "r2": float(
            1 - np.sum(error ** 2)
            / np.sum(
                (actual - actual.mean()) ** 2
            )
        )
    }


def main():

    # ==============================================
    # 2. Protect existing results
    # ==============================================

    if OUTPUT_DIR.exists() and any(
        OUTPUT_DIR.iterdir()
    ):
        raise FileExistsError(
            "Final evaluation already exists. "
            "Existing results will not be overwritten."
        )

    for path in [
        CHECKPOINT,
        SUMMARY,
        VALIDATION,
        REFERENCE_PREDICTIONS
    ]:

        require(
            path.exists(),
            f"Missing required file: {path}"
        )

    print("=" * 70)
    print("FOUR-LAYER GAT: FINAL TEST EVALUATION")
    print("=" * 70)

    print("Experiment:", EXPERIMENT)
    print("Retraining: Disabled")
    print("Checkpoint selection: Validation RMSE")

    # ==============================================
    # 3. Verify saved configuration
    # ==============================================

    summary_df = pd.read_csv(SUMMARY)

    require(
        len(summary_df) == 1,
        "Expected exactly one experiment summary."
    )

    summary = summary_df.iloc[0]

    expected = {
        "experiment": EXPERIMENT,
        "split_id": SPLIT,
        "model": "GAT4",
        "dataset_file": "esol_graphs.pt",
        "training_seed": SEED,
        "message_passing_layers": 4,
        "num_node_features": 6,
        "num_edge_features": 0,
        "attention_heads": 4,
        "hidden_dim": HIDDEN_DIM,
        "dropout": DROPOUT,
        "learning_rate": LEARNING_RATE,
        "pooling": POOLING,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "parameters": 13633,
        "best_epoch": 173,
        "checkpoint_selection": "validation_rmse"
    }

    for key, value in expected.items():

        require(
            summary[key] == value,
            f"Configuration mismatch: {key}"
        )

    print("\nSaved configuration verified.")

    # ==============================================
    # 4. Load original dataset partitions
    # ==============================================

    set_seed(SEED)

    train_graphs, val_graphs, test_graphs = (
        load_dataset(SPLIT)
    )

    require(
        len(train_graphs) == 902,
        "Unexpected training partition size."
    )

    require(
        len(val_graphs) == 113,
        "Unexpected validation partition size."
    )

    require(
        len(test_graphs) == 113,
        "Unexpected testing partition size."
    )

    def graph_ids(graphs):

        return {
            int(g.molecule_id.item())
            if torch.is_tensor(g.molecule_id)
            else int(g.molecule_id)
            for g in graphs
        }

    train_ids = graph_ids(train_graphs)
    val_ids = graph_ids(val_graphs)
    test_ids = graph_ids(test_graphs)

    require(
        len(train_ids) == 902
        and len(val_ids) == 113
        and len(test_ids) == 113,
        "Duplicate molecule IDs detected."
    )

    require(
        not (train_ids & val_ids)
        and not (train_ids & test_ids)
        and not (val_ids & test_ids),
        "Dataset partition overlap detected."
    )

    require(
        train_ids | val_ids | test_ids
        == set(range(1128)),
        "Unexpected dataset molecule IDs."
    )

    _, train_eval_loader, val_loader = (
        create_loaders(
            train_graphs,
            val_graphs
        )
    )

    test_loader = DataLoader(
        test_graphs,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    print("\nDataset partitions verified.")
    print("Training:", len(train_graphs))
    print("Validation:", len(val_graphs))
    print("Testing:", len(test_graphs))

    # ==============================================
    # 5. Restore frozen checkpoint
    # ==============================================

    checkpoint_hash = hashlib.sha256(
        CHECKPOINT.read_bytes()
    ).hexdigest()

    model = DeepGATRegressor(
        input_dim=6,
        hidden_dim=HIDDEN_DIM,
        dropout=DROPOUT,
        heads=4,
        pooling=POOLING
    ).to(DEVICE)

    model.load_state_dict(
        torch.load(
            CHECKPOINT,
            map_location=DEVICE,
            weights_only=True
        ),
        strict=True
    )

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    require(
        parameters == 13633,
        "Unexpected model parameter count."
    )

    model.eval()

    for parameter in model.parameters():

        parameter.requires_grad_(False)

    print("\nCheckpoint loaded and frozen.")
    print("Parameters:", parameters)
    print("SHA256:", checkpoint_hash)

    # ==============================================
    # 6. Reproduce validation results
    # ==============================================

    with torch.inference_mode():

        val_metrics = evaluate(
            model,
            val_loader
        )

    for metric in ["rmse", "mae", "r2"]:

        require(
            np.isclose(
                val_metrics[metric],
                summary[f"val_{metric}"],
                atol=1e-5,
                rtol=0
            ),
            f"Validation {metric} mismatch."
        )

    saved_val = pd.read_csv(VALIDATION)

    reproduced_val = val_metrics[
        "predictions"
    ].copy()

    require(
        set(saved_val["molecule_id"])
        == set(reproduced_val["molecule_id"])
        == val_ids,
        "Validation molecule IDs do not match."
    )

    paired_val = saved_val.merge(
        reproduced_val,
        on="molecule_id",
        suffixes=("_saved", "_reproduced"),
        validate="one_to_one"
    )

    for column in [
        "actual_logS",
        "predicted_logS"
    ]:

        require(
            np.allclose(
                paired_val[f"{column}_saved"],
                paired_val[f"{column}_reproduced"],
                atol=1e-4,
                rtol=0
            ),
            f"Validation prediction mismatch: {column}"
        )

    print("\nVALIDATION REPRODUCTION PASSED")

    print(
        f"RMSE: {val_metrics['rmse']:.4f}"
    )

    print(
        f"MAE: {val_metrics['mae']:.4f}"
    )

    print(
        f"R2: {val_metrics['r2']:.4f}"
    )

    # ==============================================
    # 7. Verify two-layer reference predictions
    # ==============================================

    reference = pd.read_csv(
        REFERENCE_PREDICTIONS
    )

    reference = reference[
        (reference["experiment"] == "E11")
        & (reference["model"] == "GAT")
        & (reference["seed"] == 42)
        & (reference["split"] == "Testing")
    ].copy()

    require(
        len(reference) == 113
        and reference["molecule_id"].is_unique,
        "Unexpected reference prediction records."
    )

    require(
        set(reference["molecule_id"]) == test_ids,
        "Reference test molecules do not match."
    )

    reference_metrics = calculate_metrics(
        reference
    )

    for metric, expected_value in {
        "rmse": 0.7792,
        "mae": 0.5319,
        "r2": 0.8574
    }.items():

        require(
            np.isclose(
                reference_metrics[metric],
                expected_value,
                atol=1e-4,
                rtol=0
            ),
            f"Reference {metric} mismatch."
        )

    # ==============================================
    # 8. Evaluate frozen model on test partition
    # ==============================================

    print("\nStarting held-out test evaluation...")

    with torch.inference_mode():

        test_metrics = evaluate(
            model,
            test_loader
        )

    predictions = test_metrics[
        "predictions"
    ].copy()

    require(
        len(predictions) == 113
        and predictions["molecule_id"].is_unique,
        "Unexpected test prediction records."
    )

    require(
        set(predictions["molecule_id"]) == test_ids,
        "Four-layer test molecule IDs do not match."
    )

    require(
        np.isfinite(
            predictions[
                ["actual_logS", "predicted_logS"]
            ].to_numpy()
        ).all(),
        "Non-finite test predictions detected."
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

    predictions["experiment"] = EXPERIMENT
    predictions["model"] = "GAT4"
    predictions["seed"] = SEED
    predictions["split_id"] = SPLIT
    predictions["partition"] = "Testing"

    # ==============================================
    # 9. Paired architecture comparison
    # ==============================================

    columns = [
        "molecule_id",
        "actual_logS",
        "predicted_logS"
    ]

    paired = reference[columns].merge(
        predictions[columns],
        on="molecule_id",
        suffixes=("_gat2", "_gat4"),
        validate="one_to_one"
    )

    require(
        len(paired) == 113,
        "Incomplete paired comparison."
    )

    require(
        np.allclose(
            paired["actual_logS_gat2"],
            paired["actual_logS_gat4"],
            atol=1e-6,
            rtol=0
        ),
        "Measured solubility values do not match."
    )

    paired["absolute_error_gat2"] = (
        paired["predicted_logS_gat2"]
        - paired["actual_logS_gat2"]
    ).abs()

    paired["absolute_error_gat4"] = (
        paired["predicted_logS_gat4"]
        - paired["actual_logS_gat4"]
    ).abs()

    paired["error_reduction"] = (
        paired["absolute_error_gat2"]
        - paired["absolute_error_gat4"]
    )

    tolerance = 1e-6

    paired["status"] = np.where(
        paired["error_reduction"] > tolerance,
        "Improved",
        np.where(
            paired["error_reduction"] < -tolerance,
            "Deteriorated",
            "Unchanged"
        )
    )

    improved = int(
        (paired["status"] == "Improved").sum()
    )

    deteriorated = int(
        (paired["status"] == "Deteriorated").sum()
    )

    unchanged = int(
        (paired["status"] == "Unchanged").sum()
    )

    rmse_reduction = (
        1 - test_metrics["rmse"]
        / reference_metrics["rmse"]
    ) * 100

    mae_reduction = (
        1 - test_metrics["mae"]
        / reference_metrics["mae"]
    ) * 100

    # ==============================================
    # 10. Prepare final results
    # ==============================================

    final_summary = summary.to_dict()

    final_summary.update({
        "test_evaluated": True,
        "test_rmse": test_metrics["rmse"],
        "test_mae": test_metrics["mae"],
        "test_r2": test_metrics["r2"],
        "test_generalization_gap": (
            test_metrics["rmse"]
            - summary["train_rmse"]
        ),
        "test_mean_signed_error": (
            predictions["error"].mean()
        ),
        "test_median_absolute_error": (
            predictions["absolute_error"].median()
        ),
        "test_within_0_5_logS_percent": (
            predictions["absolute_error"] <= 0.5
        ).mean() * 100,
        "test_within_1_logS_percent": (
            predictions["absolute_error"] <= 1
        ).mean() * 100,
        "test_rmse_reduction_percent": rmse_reduction,
        "test_mae_reduction_percent": mae_reduction,
        "improved_molecules": improved,
        "deteriorated_molecules": deteriorated,
        "unchanged_molecules": unchanged,
        "checkpoint_sha256": checkpoint_hash,
        "retrained": False
    })

    comparison = pd.DataFrame([
        {
            "experiment": "E11",
            "model": "GAT2",
            "layers": 2,
            "parameters": 5057,
            "val_rmse": 0.7346,
            "val_mae": 0.5373,
            "val_r2": 0.8953,
            "test_rmse": reference_metrics["rmse"],
            "test_mae": reference_metrics["mae"],
            "test_r2": reference_metrics["r2"]
        },
        {
            "experiment": "E19",
            "model": "GAT4",
            "layers": 4,
            "parameters": 13633,
            "val_rmse": val_metrics["rmse"],
            "val_mae": val_metrics["mae"],
            "val_r2": val_metrics["r2"],
            "test_rmse": test_metrics["rmse"],
            "test_mae": test_metrics["mae"],
            "test_r2": test_metrics["r2"]
        }
    ])

    require(
        hashlib.sha256(
            CHECKPOINT.read_bytes()
        ).hexdigest() == checkpoint_hash,
        "Checkpoint changed during evaluation."
    )

    # ==============================================
    # 11. Save results separately
    # ==============================================

    OUTPUT_DIR.mkdir(
        parents=True,
        exist_ok=True
    )

    predictions.to_csv(
        OUTPUT_DIR / "E19_test_predictions.csv",
        index=False
    )

    pd.DataFrame([final_summary]).to_csv(
        OUTPUT_DIR / "E19_final_summary.csv",
        index=False
    )

    comparison.to_csv(
        OUTPUT_DIR / "depth_test_comparison.csv",
        index=False
    )

    paired.to_csv(
        OUTPUT_DIR / "depth_test_molecule_comparison.csv",
        index=False
    )

    # ==============================================
    # 12. Display final evaluation
    # ==============================================

    print("\n" + "=" * 70)
    print("FINAL ARCHITECTURE COMPARISON")
    print("=" * 70)

    print(
        comparison.round(4).to_string(index=False)
    )

    print("\nTEST ERROR REDUCTIONS")

    print(
        f"RMSE reduction: {rmse_reduction:.2f}%"
    )

    print(
        f"MAE reduction: {mae_reduction:.2f}%"
    )

    print("\nPAIRED TEST PREDICTIONS")

    print("Improved:", improved)
    print("Deteriorated:", deteriorated)
    print("Unchanged:", unchanged)

    print("\nSaved files:")

    for path in sorted(OUTPUT_DIR.glob("*.csv")):

        print(path.name)

    print("\nEvaluation completed successfully.")
    print("No retraining performed.")
    print("Original checkpoint preserved.")
    print("Original training results preserved.")


if __name__ == "__main__":

    main()
