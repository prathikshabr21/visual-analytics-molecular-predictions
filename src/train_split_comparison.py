
import argparse
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from torch_geometric.loader import DataLoader

from model import GATRegressor


# ==================================================
# 1. Paths and experimental configuration
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

DATA_DIR = ROOT / "data"

OUTPUT_DIR = (
    ROOT / "experiments" / "split_comparison"
)

CHECKPOINT_DIR = (
    ROOT / "checkpoints" / "split_comparison"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

SEED = 42
HIDDEN_DIM = 64
DROPOUT = 0.1
LEARNING_RATE = 0.001
BATCH_SIZE = 32
MAX_EPOCHS = 300
PATIENCE = 40
POOLING = "combined"

DEVICE = torch.device("cpu")

DATASETS = {
    "random42": "esol_graphs.pt",
    "random123": "esol_random123_original.pt",
    "scaffold42": "esol_scaffold42_original.pt"
}

EXPERIMENTS = {
    "random42": "S00",
    "random123": "S01",
    "scaffold42": "S02"
}


# ==================================================
# 2. Command-line arguments
# ==================================================

def parse_arguments():

    parser = argparse.ArgumentParser(
        description="Controlled GAT split comparison"
    )

    parser.add_argument(
        "--split",
        choices=list(DATASETS.keys()),
        required=True
    )

    return parser.parse_args()


# ==================================================
# 3. Reproducibility
# ==================================================

def set_seed(seed):

    random.seed(seed)

    np.random.seed(seed)

    torch.manual_seed(seed)


# ==================================================
# 4. Dataset loading and verification
# ==================================================

def load_dataset(split_name):

    dataset_path = (
        DATA_DIR / DATASETS[split_name]
    )

    if not dataset_path.exists():

        raise FileNotFoundError(
            f"Dataset not found: {dataset_path}"
        )

    dataset = torch.load(
        dataset_path,
        map_location="cpu",
        weights_only=False
    )

    train_graphs = dataset["train"]
    val_graphs = dataset["val"]
    test_graphs = dataset["test"]

    partitions = {
        "Training": train_graphs,
        "Validation": val_graphs,
        "Testing": test_graphs
    }

    partition_ids = {}

    for name, graphs in partitions.items():

        ids = [
            int(graph.molecule_id)
            for graph in graphs
        ]

        if len(ids) != len(set(ids)):

            raise ValueError(
                f"Duplicate molecule IDs in {name}"
            )

        partition_ids[name] = set(ids)

        for graph in graphs:

            if graph.x.shape[1] != 6:

                raise ValueError(
                    "Expected six atomic features."
                )

            if not torch.isfinite(graph.x).all():

                raise ValueError(
                    "Non-finite atomic features."
                )

            if not torch.isfinite(graph.y).all():

                raise ValueError(
                    "Non-finite target values."
                )

    train_ids = partition_ids["Training"]
    val_ids = partition_ids["Validation"]
    test_ids = partition_ids["Testing"]

    assert train_ids.isdisjoint(val_ids)
    assert train_ids.isdisjoint(test_ids)
    assert val_ids.isdisjoint(test_ids)

    all_ids = (
        train_ids
        | val_ids
        | test_ids
    )

    assert all_ids == set(range(1128))

    assert len(train_graphs) == 902
    assert len(val_graphs) == 113
    assert len(test_graphs) == 113

    # Verify membership against the original
    # prepared split documentation.

    membership = pd.read_csv(
        OUTPUT_DIR / "split_membership.csv"
    )

    if split_name == "scaffold42":

        scaffold_groups = pd.read_csv(
            OUTPUT_DIR / "scaffold_groups.csv"
        )

        print(
            "Scaffold documentation loaded:",
            len(scaffold_groups),
            "rows"
        )

    print(
        "Split membership documentation loaded:",
        len(membership),
        "rows"
    )

    print("\nDataset integrity checks passed.")

    print(
        f"Training molecules: {len(train_graphs)}"
    )

    print(
        f"Validation molecules: {len(val_graphs)}"
    )

    print(
        f"Testing molecules: {len(test_graphs)}"
    )

    return train_graphs, val_graphs, test_graphs


# ==================================================
# 5. Data loaders
# ==================================================

def create_loaders(train_graphs, val_graphs):

    generator = torch.Generator()

    generator.manual_seed(SEED)

    train_loader = DataLoader(
        train_graphs,
        batch_size=BATCH_SIZE,
        shuffle=True,
        generator=generator
    )

    train_eval_loader = DataLoader(
        train_graphs,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    val_loader = DataLoader(
        val_graphs,
        batch_size=BATCH_SIZE,
        shuffle=False
    )

    return (
        train_loader,
        train_eval_loader,
        val_loader
    )


# ==================================================
# 6. Model construction
# ==================================================

def create_model():

    model = GATRegressor(
        input_dim=6,
        hidden_dim=HIDDEN_DIM,
        dropout=DROPOUT,
        heads=4,
        pooling=POOLING
    )

    return model.to(DEVICE)


# ==================================================
# 7. Train one epoch
# ==================================================

def train_epoch(
    model,
    loader,
    optimizer,
    criterion
):

    model.train()

    total_loss = 0.0
    total_graphs = 0

    for batch in loader:

        batch = batch.to(DEVICE)

        optimizer.zero_grad()

        predictions = model(
            batch.x,
            batch.edge_index,
            batch.batch
        ).view(-1)

        targets = batch.y.view(-1)

        loss = criterion(
            predictions,
            targets
        )

        if not torch.isfinite(loss):

            raise RuntimeError(
                "Non-finite training loss."
            )

        loss.backward()

        optimizer.step()

        total_loss += (
            loss.item()
            * batch.num_graphs
        )

        total_graphs += batch.num_graphs

    return total_loss / total_graphs


# ==================================================
# 8. Evaluation
# ==================================================

def evaluate(model, loader):

    model.eval()

    actual_values = []
    predicted_values = []
    molecule_ids = []

    with torch.no_grad():

        for batch in loader:

            batch = batch.to(DEVICE)

            predictions = model(
                batch.x,
                batch.edge_index,
                batch.batch
            ).view(-1)

            targets = batch.y.view(-1)

            actual_values.extend(
                targets.cpu().numpy().tolist()
            )

            predicted_values.extend(
                predictions.cpu().numpy().tolist()
            )

            molecule_ids.extend(
                batch.molecule_id
                .cpu()
                .view(-1)
                .numpy()
                .tolist()
            )

    actual = np.asarray(actual_values)

    predicted = np.asarray(predicted_values)

    if not np.isfinite(predicted).all():

        raise RuntimeError(
            "Non-finite model predictions."
        )

    errors = predicted - actual

    rmse = float(
        np.sqrt(
            np.mean(errors ** 2)
        )
    )

    mae = float(
        np.mean(
            np.abs(errors)
        )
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

    predictions_df = pd.DataFrame({
        "molecule_id": molecule_ids,
        "actual_logS": actual,
        "predicted_logS": predicted,
        "error": errors,
        "absolute_error": np.abs(errors),
        "squared_error": errors ** 2
    })

    return {
        "rmse": rmse,
        "mae": mae,
        "r2": r2,
        "predictions": predictions_df
    }


# ==================================================
# 9. Main experiment
# ==================================================

def main():

    args = parse_arguments()

    split_name = args.split

    experiment_id = EXPERIMENTS[split_name]

    run_name = (
        f"{experiment_id}_gat_"
        f"{split_name}_seed{SEED}"
    )

    checkpoint_path = (
        CHECKPOINT_DIR / f"{run_name}.pt"
    )

    history_path = (
        OUTPUT_DIR / f"{run_name}_history.csv"
    )

    summary_path = (
        OUTPUT_DIR / f"{run_name}_summary.csv"
    )

    validation_path = (
        OUTPUT_DIR
        / f"{run_name}_validation_predictions.csv"
    )

    # Protect previous experimental results.

    for path in [
        checkpoint_path,
        history_path,
        summary_path,
        validation_path
    ]:

        if path.exists():

            raise FileExistsError(
                f"Existing experiment file: {path}\n"
                "Training stopped to prevent overwriting."
            )

    set_seed(SEED)

    print("\n" + "=" * 70)

    print("CONTROLLED DATASET SPLIT EXPERIMENT")

    print("=" * 70)

    print(f"Experiment: {experiment_id}")
    print(f"Dataset split: {split_name}")
    print("Architecture: GAT")
    print(f"Training seed: {SEED}")
    print(f"Hidden dimension: {HIDDEN_DIM}")
    print(f"Dropout: {DROPOUT}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Pooling: {POOLING}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Maximum epochs: {MAX_EPOCHS}")
    print(f"Early stopping patience: {PATIENCE}")
    print(f"Device: {DEVICE}")

    print(
        "Checkpoint selection: "
        "Minimum validation RMSE"
    )

    print(
        "Test evaluation: Disabled"
    )

    # Load the dataset.

    train_graphs, val_graphs, test_graphs = (
        load_dataset(split_name)
    )

    (
        train_loader,
        train_eval_loader,
        val_loader
    ) = create_loaders(
        train_graphs,
        val_graphs
    )

    # Build the same GAT architecture.

    model = create_model()

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    print(
        f"\nTrainable parameters: {parameters}"
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    criterion = torch.nn.MSELoss()

    best_val_rmse = float("inf")

    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    print("\nStarting training...\n")

    # ==============================================
    # Training loop
    # ==============================================

    for epoch in range(
        1,
        MAX_EPOCHS + 1
    ):

        train_loss = train_epoch(
            model,
            train_loader,
            optimizer,
            criterion
        )

        train_metrics = evaluate(
            model,
            train_eval_loader
        )

        val_metrics = evaluate(
            model,
            val_loader
        )

        train_rmse = train_metrics["rmse"]

        train_mae = train_metrics["mae"]

        val_rmse = val_metrics["rmse"]

        val_mae = val_metrics["mae"]

        history.append({
            "epoch": epoch,
            "train_loss": train_loss,
            "train_rmse": train_rmse,
            "train_mae": train_mae,
            "val_rmse": val_rmse,
            "val_mae": val_mae
        })

        improved = (
            val_rmse < best_val_rmse
        )

        if improved:

            best_val_rmse = val_rmse

            best_epoch = epoch

            epochs_without_improvement = 0

            torch.save(
                model.state_dict(),
                checkpoint_path
            )

        else:

            epochs_without_improvement += 1

        marker = (
            " | Best checkpoint"
            if improved
            else ""
        )

        print(
            f"Epoch {epoch:03d} | "
            f"Loss: {train_loss:.4f} | "
            f"Train RMSE: {train_rmse:.4f} | "
            f"Val RMSE: {val_rmse:.4f} | "
            f"Val MAE: {val_mae:.4f}"
            f"{marker}"
        )

        if (
            epochs_without_improvement
            >= PATIENCE
        ):

            print(
                f"\nEarly stopping at epoch {epoch}."
            )

            break

    # ==============================================
    # Reload the best validation checkpoint
    # ==============================================

    model.load_state_dict(
        torch.load(
            checkpoint_path,
            map_location=DEVICE,
            weights_only=True
        )
    )

    final_train = evaluate(
        model,
        train_eval_loader
    )

    final_val = evaluate(
        model,
        val_loader
    )

    assert np.isclose(
        final_val["rmse"],
        best_val_rmse,
        atol=1e-6
    )

    # ==============================================
    # Save training history
    # ==============================================

    history_df = pd.DataFrame(history)

    history_df.to_csv(
        history_path,
        index=False
    )

    # ==============================================
    # Save validation predictions
    # ==============================================

    validation_predictions = (
        final_val["predictions"].copy()
    )

    validation_predictions["experiment"] = (
        experiment_id
    )

    validation_predictions["model"] = "GAT"

    validation_predictions["seed"] = SEED

    validation_predictions["split_id"] = (
        split_name
    )

    validation_predictions["partition"] = (
        "Validation"
    )

    validation_predictions.to_csv(
        validation_path,
        index=False
    )

    # ==============================================
    # Save experimental summary
    # ==============================================

    summary = {
        "experiment": experiment_id,
        "run_name": run_name,
        "model": "GAT",
        "split_id": split_name,
        "dataset_file": DATASETS[split_name],
        "training_seed": SEED,
        "num_node_features": 6,
        "num_edge_features": 0,
        "message_passing_layers": 2,
        "attention_heads": 4,
        "hidden_dim": HIDDEN_DIM,
        "dropout": DROPOUT,
        "pooling": POOLING,
        "learning_rate": LEARNING_RATE,
        "batch_size": BATCH_SIZE,
        "max_epochs": MAX_EPOCHS,
        "patience": PATIENCE,
        "parameters": parameters,
        "training_molecules": len(train_graphs),
        "validation_molecules": len(val_graphs),
        "testing_molecules": len(test_graphs),
        "best_epoch": best_epoch,
        "epochs_completed": len(history),
        "train_rmse": final_train["rmse"],
        "train_mae": final_train["mae"],
        "train_r2": final_train["r2"],
        "val_rmse": final_val["rmse"],
        "val_mae": final_val["mae"],
        "val_r2": final_val["r2"],
        "checkpoint_selection": "validation_rmse",
        "test_evaluated": False,
        "torch_version": str(torch.__version__),
        "device": str(DEVICE),
        "checkpoint": str(
            checkpoint_path.relative_to(ROOT)
        )
    }

    pd.DataFrame(
        [summary]
    ).to_csv(
        summary_path,
        index=False
    )

    # ==============================================
    # Final results
    # ==============================================

    print("\n" + "=" * 70)

    print("EXPERIMENT COMPLETED")

    print("=" * 70)

    print(f"Experiment: {experiment_id}")

    print(f"Dataset split: {split_name}")

    print(f"Best epoch: {best_epoch}")

    print(
        f"Epochs completed: {len(history)}"
    )

    print("\nTraining performance:")

    print(
        f"RMSE: {final_train['rmse']:.4f}"
    )

    print(
        f"MAE: {final_train['mae']:.4f}"
    )

    print(
        f"R2: {final_train['r2']:.4f}"
    )

    print("\nValidation performance:")

    print(
        f"RMSE: {final_val['rmse']:.4f}"
    )

    print(
        f"MAE: {final_val['mae']:.4f}"
    )

    print(
        f"R2: {final_val['r2']:.4f}"
    )

    print(
        "\nTesting partition has not been evaluated."
    )

    print("\nSaved files:")

    print(checkpoint_path)

    print(history_path)

    print(summary_path)

    print(validation_path)

    print("\nExperiment finished successfully.")


if __name__ == "__main__":

    main()
