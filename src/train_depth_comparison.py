
import numpy as np
import pandas as pd
import torch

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
    train_epoch,
    evaluate
)


# ==================================================
# 1. Experiment configuration
# ==================================================

EXPERIMENT = "E19"

SPLIT = "random42"

NUM_LAYERS = 4

RUN_NAME = "E19_gat4_random42_seed42"

OUTPUT_DIR = (
    ROOT / "experiments" / "depth_comparison"
)

CHECKPOINT_DIR = (
    ROOT / "checkpoints" / "depth_comparison"
)

OUTPUT_DIR.mkdir(
    parents=True,
    exist_ok=True
)

CHECKPOINT_DIR.mkdir(
    parents=True,
    exist_ok=True
)


# ==================================================
# 2. Main experiment
# ==================================================

def main():

    checkpoint_path = (
        CHECKPOINT_DIR / f"{RUN_NAME}.pt"
    )

    history_path = (
        OUTPUT_DIR / f"{RUN_NAME}_history.csv"
    )

    summary_path = (
        OUTPUT_DIR / f"{RUN_NAME}_summary.csv"
    )

    validation_path = (
        OUTPUT_DIR
        / f"{RUN_NAME}_validation_predictions.csv"
    )

    # Protect existing experimental results.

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
    print("GAT MESSAGE-PASSING DEPTH EXPERIMENT")
    print("=" * 70)

    print(f"Experiment: {EXPERIMENT}")
    print(f"Dataset split: {SPLIT}")
    print("Architecture: Deep GAT")
    print(f"Message-passing layers: {NUM_LAYERS}")
    print(f"Training seed: {SEED}")
    print(f"Hidden dimension: {HIDDEN_DIM}")
    print(f"Dropout: {DROPOUT}")
    print(f"Learning rate: {LEARNING_RATE}")
    print(f"Pooling: {POOLING}")
    print(f"Batch size: {BATCH_SIZE}")
    print(f"Maximum epochs: {MAX_EPOCHS}")
    print(f"Early stopping patience: {PATIENCE}")
    print(f"Device: {DEVICE}")
    print("Test evaluation: Disabled")

    # ==============================================
    # 3. Load original dataset
    # ==============================================

    train_graphs, val_graphs, test_graphs = (
        load_dataset(SPLIT)
    )

    (
        train_loader,
        train_eval_loader,
        val_loader
    ) = create_loaders(
        train_graphs,
        val_graphs
    )

    # ==============================================
    # 4. Initialize four-layer GAT
    # ==============================================

    model = DeepGATRegressor(
        input_dim=6,
        hidden_dim=HIDDEN_DIM,
        dropout=DROPOUT,
        heads=4,
        pooling=POOLING
    ).to(DEVICE)

    parameters = sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )

    assert parameters == 13633

    print("\nModel architecture:")
    print(model)

    print(
        f"\nTrainable parameters: {parameters}"
    )

    optimizer = torch.optim.Adam(
        model.parameters(),
        lr=LEARNING_RATE
    )

    criterion = torch.nn.MSELoss()

    # ==============================================
    # 5. Training and validation
    # ==============================================

    best_val_rmse = float("inf")

    best_epoch = 0

    epochs_without_improvement = 0

    history = []

    print("\nStarting training...\n")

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
    # 6. Reload best validation checkpoint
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
        atol=1e-6,
        rtol=0
    )

    # ==============================================
    # 7. Save training history
    # ==============================================

    pd.DataFrame(history).to_csv(
        history_path,
        index=False
    )

    # ==============================================
    # 8. Save validation predictions
    # ==============================================

    validation_predictions = (
        final_val["predictions"].copy()
    )

    validation_predictions["experiment"] = (
        EXPERIMENT
    )

    validation_predictions["model"] = "GAT4"

    validation_predictions["seed"] = SEED

    validation_predictions["split_id"] = SPLIT

    validation_predictions["partition"] = (
        "Validation"
    )

    validation_predictions.to_csv(
        validation_path,
        index=False
    )

    # ==============================================
    # 9. Save experimental configuration
    # ==============================================

    summary = {
        "experiment": EXPERIMENT,
        "run_name": RUN_NAME,
        "model": "GAT4",
        "split_id": SPLIT,
        "dataset_file": "esol_graphs.pt",
        "training_seed": SEED,
        "num_node_features": 6,
        "num_edge_features": 0,
        "message_passing_layers": NUM_LAYERS,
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
        "validation_generalization_gap": (
            final_val["rmse"]
            - final_train["rmse"]
        ),
        "checkpoint_selection": "validation_rmse",
        "test_evaluated": False,
        "torch_version": str(torch.__version__),
        "device": str(DEVICE),
        "checkpoint": str(
            checkpoint_path.relative_to(ROOT)
        )
    }

    pd.DataFrame([summary]).to_csv(
        summary_path,
        index=False
    )

    # ==============================================
    # 10. Final results
    # ==============================================

    print("\n" + "=" * 70)
    print("DEPTH EXPERIMENT COMPLETED")
    print("=" * 70)

    print(f"Experiment: {EXPERIMENT}")
    print(f"Dataset split: {SPLIT}")
    print(f"Message-passing layers: {NUM_LAYERS}")
    print(f"Trainable parameters: {parameters}")
    print(f"Best epoch: {best_epoch}")
    print(f"Epochs completed: {len(history)}")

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

    # ==============================================
    # 11. Compare with existing two-layer GAT
    # ==============================================

    reference_rmse = 0.7346
    reference_mae = 0.5373

    rmse_improvement = (
        (reference_rmse - final_val["rmse"])
        / reference_rmse
        * 100
    )

    mae_improvement = (
        (reference_mae - final_val["mae"])
        / reference_mae
        * 100
    )

    print("\nCOMPARISON WITH TWO-LAYER GAT (E11)")

    print(
        f"Original validation RMSE: "
        f"{reference_rmse:.4f}"
    )

    print(
        f"Deep GAT validation RMSE: "
        f"{final_val['rmse']:.4f}"
    )

    print(
        f"RMSE improvement: "
        f"{rmse_improvement:.2f}%"
    )

    print(
        f"Original validation MAE: "
        f"{reference_mae:.4f}"
    )

    print(
        f"Deep GAT validation MAE: "
        f"{final_val['mae']:.4f}"
    )

    print(
        f"MAE improvement: "
        f"{mae_improvement:.2f}%"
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
