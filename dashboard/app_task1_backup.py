
from pathlib import Path

import pandas as pd
import plotly.express as px
import streamlit as st


# ==================================================
# 1. Configuration
# ==================================================

st.set_page_config(
    page_title="Understanding Molecular Predictions",
    layout="wide",
    initial_sidebar_state="expanded"
)

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "experiments/dashboard_data"
SELECTED_DATA = DATA / "selected_model"
FINAL_DEPTH = ROOT / "experiments/depth_comparison/final_evaluation"
ASSETS = ROOT / "dashboard/assets/molecules"

# Selected Task 1 experimental configuration

MODEL = "GAT4"
SEED = 42
SPLIT = "Testing"
SPLIT_METHOD = "Original random split"

PROPERTIES = [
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

TEAL = "#0D9488"
BLUE = "#2563EB"
RED = "#B91C1C"
GRAY = "#64748B"

SPLIT_ORDER = [
    "Training",
    "Validation",
    "Testing"
]

RANGE_ORDER = [
    "≤ -6",
    "-6 to -4",
    "-4 to -2",
    "-2 to 0",
    "> 0"
]

MODEL_SETTINGS = {
    "Experiment": "E19",
    "Architecture": "Four-layer GAT",
    "Training seed": str(SEED),
    "Atomic input features": "6",
    "Edge input features": "0",
    "Message-passing layers": "4",
    "Hidden dimension": "64",
    "Attention heads": "4, 1, 1, 1",
    "Trainable parameters": "13,633",
    "Activation": "ReLU",
    "Graph pooling": "Mean + Sum + Max",
    "Graph representation": "192 features",
    "Optimizer": "Adam",
    "Loss function": "Mean Squared Error",
    "Learning rate": "0.001",
    "Dropout": "0.1",
    "Batch size": "32",
    "Maximum epochs": "300",
    "Early stopping patience": "40",
    "Best checkpoint epoch": "173",
    "Epochs completed": "213",
    "Checkpoint selection": "Minimum validation RMSE",
    "Model selection partition": "Validation",
    "Final evaluation partition": "Testing",
    "Dataset split": SPLIT_METHOD,
    "Device": "CPU",
    "Test evaluation": "Completed"
}

REFERENCE_SETTINGS = MODEL_SETTINGS.copy()

REFERENCE_SETTINGS.update({
    "Experiment": "E11",
    "Architecture": "Two-layer GAT",
    "Message-passing layers": "2",
    "Attention heads": "4, 1",
    "Trainable parameters": "5,057",
    "Best checkpoint epoch": "170",
    "Epochs completed": "210"
})


# ==================================================
# 2. Load dashboard data
# ==================================================

@st.cache_data
def load_data(model, seed, split):

    molecules = pd.read_csv(
        DATA / "all_molecules.csv"
    )

    predictions = pd.read_csv(
        SELECTED_DATA / "predictions.csv"
    )

    metrics = pd.read_csv(
        SELECTED_DATA / "metrics.csv"
    )

    selected = predictions[
        (predictions["model"] == model)
        & (predictions["seed"] == seed)
        & (predictions["split"] == split)
    ].copy()

    if selected.empty:
        raise ValueError(
            "No predictions found for the "
            "selected experimental configuration."
        )

    data = selected.merge(
        molecules,
        on=["molecule_id", "split"],
        validate="one_to_one"
    )

    if len(data) != len(selected):
        raise ValueError(
            "Incomplete molecule and prediction merge."
        )

    if data["molecule_id"].duplicated().any():
        raise ValueError(
            "Duplicate molecule predictions."
        )

    required = [
        "actual_logS",
        "predicted_logS",
        "Compound ID",
        "smiles"
    ]

    if data[required].isna().any().any():
        raise ValueError(
            "Missing values in required columns."
        )

    for prop in PROPERTIES:

        data[prop] = pd.to_numeric(
            data[prop],
            errors="coerce"
        )

    data["error"] = (
        data["predicted_logS"]
        - data["actual_logS"]
    )

    data["absolute_error"] = (
        data["error"].abs()
    )

    data["squared_error"] = (
        data["error"] ** 2
    )

    selected_metrics = metrics[
        (metrics["model"] == model)
        & (metrics["seed"] == seed)
    ].copy()

    selected_metrics["split"] = pd.Categorical(
        selected_metrics["split"],
        categories=SPLIT_ORDER,
        ordered=True
    )

    selected_metrics = (
        selected_metrics.sort_values("split")
    )

    return molecules, data, selected_metrics


try:

    molecules, data, split_metrics = load_data(
        MODEL,
        SEED,
        SPLIT
    )

except Exception as error:

    st.error(
        f"Unable to load dashboard data: {error}"
    )

    st.stop()


# ==================================================
# 3. Evaluation metrics
# ==================================================

rmse = data["squared_error"].mean() ** 0.5

mae = data["absolute_error"].mean()

denominator = (
    (
        data["actual_logS"]
        - data["actual_logS"].mean()
    ) ** 2
).sum()

r2 = (
    1 - data["squared_error"].sum() / denominator
    if denominator > 0
    else float("nan")
)

mean_bias = data["error"].mean()

# Confirm that the interactive data matches E19.

expected_summary = pd.read_csv(
    FINAL_DEPTH / "E19_final_summary.csv"
).iloc[0]

if (
    len(data) != 113
    or set(data["experiment"]) != {"E19"}
    or set(data["model"]) != {"GAT4"}
    or abs(rmse - expected_summary["test_rmse"]) > 1e-5
    or abs(mae - expected_summary["test_mae"]) > 1e-5
    or abs(r2 - expected_summary["test_r2"]) > 1e-5
):

    st.error(
        "Selected model predictions do not match "
        "the verified E19 evaluation."
    )

    st.stop()



# ==================================================
# 4. Solubility range analysis
# ==================================================

def solubility_summary(df):

    result = df.copy()

    result["Solubility range"] = pd.cut(
        result["actual_logS"],
        bins=[
            float("-inf"),
            -6,
            -4,
            -2,
            0,
            float("inf")
        ],
        labels=RANGE_ORDER,
        right=True
    )

    summary = (
        result.groupby(
            "Solubility range",
            observed=True
        )
        .agg(
            Molecules=("molecule_id", "count"),
            MAE=("absolute_error", "mean"),
            Bias=("error", "mean"),
            MSE=("squared_error", "mean")
        )
        .reset_index()
    )

    summary["RMSE"] = (
        summary["MSE"] ** 0.5
    )

    return summary


ranges = solubility_summary(data)


# ==================================================
# 5. Molecular property correlations
# ==================================================

def calculate_correlations(values, errors):

    paired = pd.DataFrame({
        "Property": values,
        "Error": errors
    }).dropna()

    if (
        len(paired) < 2
        or paired["Property"].nunique() < 2
        or paired["Error"].nunique() < 2
    ):

        return float("nan"), float("nan")

    pearson = paired["Property"].corr(
        paired["Error"]
    )

    # Spearman correlation is Pearson correlation
    # calculated on ranked observations.

    spearman = paired["Property"].rank().corr(
        paired["Error"].rank()
    )

    return pearson, spearman


def property_correlations(df):

    records = []

    for prop in PROPERTIES:

        pearson, spearman = calculate_correlations(
            df[prop],
            df["absolute_error"]
        )

        records.append({
            "Property": prop,
            "Pearson": pearson,
            "Spearman": spearman
        })

    result = pd.DataFrame(records)

    result = result.dropna(
        subset=["Spearman"]
    )

    result["Strength"] = (
        result["Spearman"].abs()
    )

    return result.sort_values(
        "Strength",
        ascending=False
    )


correlations = property_correlations(data)


# ==================================================
# 6. Reusable display functions
# ==================================================

def display_chart(fig, height=420, **kwargs):

    fig.update_layout(
        height=height,
        margin=dict(
            l=20,
            r=20,
            t=35,
            b=20
        ),
        legend_title_text=""
    )

    return st.plotly_chart(
        fig,
        width="stretch",
        **kwargs
    )


def display_metrics():

    a, b, c, d = st.columns(4)

    a.metric(
        "Test molecules",
        len(data)
    )

    b.metric(
        "RMSE",
        f"{rmse:.4f}"
    )

    c.metric(
        "MAE",
        f"{mae:.4f}"
    )

    d.metric(
        "R²",
        f"{r2:.4f}"
    )


def display_structure(molecule_id, width=280):

    path = (
        ASSETS
        / f"{int(molecule_id)}.svg"
    )

    if path.exists():

        st.image(
            str(path),
            width=width
        )

    else:

        st.caption(
            "Molecular structure unavailable."
        )


def display_molecule(row):

    molecule_id = int(
        row["molecule_id"]
    )

    st.markdown(
        f"**{row['Compound ID']}**"
    )

    display_structure(molecule_id)

    st.caption(
        f"Molecule ID: {molecule_id}"
    )

    a, b, c = st.columns(3)

    a.metric(
        "Measured logS",
        f"{row['actual_logS']:.4f}"
    )

    b.metric(
        "Predicted logS",
        f"{row['predicted_logS']:.4f}"
    )

    c.metric(
        "Absolute error",
        f"{row['absolute_error']:.4f}"
    )

    if row["error"] > 0:

        direction = "Overprediction"

    elif row["error"] < 0:

        direction = "Underprediction"

    else:

        direction = "Exact prediction"

    st.caption(
        f"{direction} | "
        f"Signed error: {row['error']:+.4f}"
    )

    with st.expander(
        "Molecular characteristics and SMILES"
    ):

        properties = pd.DataFrame({
            "Property": PROPERTIES,
            "Value": [
                row[p] for p in PROPERTIES
            ]
        })

        st.dataframe(
            properties.round(4),
            hide_index=True,
            width="stretch"
        )

        st.caption("SMILES")

        st.code(
            str(row["smiles"]),
            language=None
        )


def select_molecule(df, key):

    if df.empty:

        st.info(
            "No molecules match the selection."
        )

        return None

    names = df.set_index(
        "molecule_id"
    )["Compound ID"].to_dict()

    selected_id = st.selectbox(
        "Select molecule",
        options=df["molecule_id"].tolist(),
        format_func=lambda i: (
            f"{i} — {names[i]}"
        ),
        key=key
    )

    return df[
        df["molecule_id"] == selected_id
    ].iloc[0]


def inspect_molecule(df, key):

    row = select_molecule(
        df,
        key
    )

    if row is not None:

        display_molecule(row)

    return row


def prediction_table(df):

    columns = [
        "molecule_id",
        "Compound ID",
        "actual_logS",
        "predicted_logS",
        "error",
        "absolute_error"
    ]

    table = df[columns].copy()

    table.columns = [
        "ID",
        "Molecule",
        "Measured logS",
        "Predicted logS",
        "Signed error",
        "Absolute error"
    ]

    st.dataframe(
        table.round(4),
        hide_index=True,
        width="stretch",
        column_config={
            "Measured logS":
                st.column_config.NumberColumn(
                    format="%.4f"
                ),
            "Predicted logS":
                st.column_config.NumberColumn(
                    format="%.4f"
                ),
            "Signed error":
                st.column_config.NumberColumn(
                    format="%.4f"
                ),
            "Absolute error":
                st.column_config.NumberColumn(
                    format="%.4f"
                )
        }
    )


def solubility_chart(summary, metric="MAE"):

    labels = {
        "MAE": "Mean absolute error (logS)",
        "Bias": "Mean signed error (logS)",
        "RMSE": "Root mean squared error (logS)"
    }

    fig = px.bar(
        summary,
        x="Solubility range",
        y=metric,
        text="Molecules",
        hover_data=[
            "Molecules",
            "MAE",
            "RMSE",
            "Bias"
        ],
        color_discrete_sequence=[TEAL],
        labels={
            metric: labels[metric]
        }
    )

    fig.update_traces(
        texttemplate="n=%{text}",
        textposition="outside",
        cliponaxis=False
    )

    fig.update_xaxes(
        categoryorder="array",
        categoryarray=RANGE_ORDER
    )

    if metric == "Bias":

        fig.add_hline(
            y=0,
            line_dash="dash"
        )

    return fig


def molecule_comparison_chart(rows):

    records = []

    for row in rows:

        label = (
            f"{row['Compound ID']} "
            f"(ID {int(row['molecule_id'])})"
        )

        records.extend([
            {
                "Molecule": label,
                "Type": "Measured",
                "logS": row["actual_logS"]
            },
            {
                "Molecule": label,
                "Type": "Predicted",
                "logS": row["predicted_logS"]
            }
        ])

    comparison = pd.DataFrame(records)

    fig = px.bar(
        comparison,
        x="Molecule",
        y="logS",
        color="Type",
        barmode="group",
        color_discrete_map={
            "Measured": GRAY,
            "Predicted": TEAL
        },
        labels={
            "logS": "Aqueous solubility (logS)"
        }
    )

    return fig


def inspect_selected_point(event):

    points = event.selection.points

    if points:

        customdata = points[0].get(
            "customdata"
        )

        if customdata is not None:

            selected_id = int(
                customdata[0]
            )

            selected = data[
                data["molecule_id"] == selected_id
            ]

            if not selected.empty:

                display_molecule(
                    selected.iloc[0]
                )

                return

    st.caption(
        "Select a point to inspect "
        "the corresponding molecule."
    )


# ==================================================
# 7. Sidebar navigation
# ==================================================

st.sidebar.title(
    "Molecular Predictions"
)

st.sidebar.caption(
    "Visual Analytics Project · WS 2026/27"
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Project Overview",
        "Prediction Analysis",
        "Molecular Property Analysis",
        "Molecular Explorer",
        "RQ1 Key Findings"
    ]
)

st.sidebar.divider()

st.sidebar.markdown(
    "**Experimental configuration**"
)

st.sidebar.write(
    "Architecture: Four-layer GAT (E19)"
)

st.sidebar.write(
    f"Training seed: {SEED}"
)

st.sidebar.write(
    "Model selection: Validation"
)

st.sidebar.write(
    f"Error analysis: {SPLIT}"
)

st.sidebar.caption(
    SPLIT_METHOD
)

st.sidebar.caption(
    "Selected Task 1 model. Shared configuration "
    "for subsequent tasks remains pending."
)


# ==================================================
# 8. Project Overview
# ==================================================

if page == "Project Overview":

    st.title(
        "Understanding Molecular Predictions"
    )

    st.markdown(
        "#### Graph Neural Networks for "
        "Aqueous Solubility Prediction"
    )

    st.caption(
        "Visual Analytics Project | "
        "Winter Semester 2026/27"
    )

    st.divider()

    # Research objective

    st.subheader(
        "Research Objective"
    )

    st.markdown(
        "**RQ1: Where does the model perform well, "
        "and where does it fail?**"
    )

    st.write(
        "This project investigates the predictive "
        "performance of graph neural networks for "
        "aqueous molecular solubility. The analysis "
        "focuses on solubility-dependent errors, "
        "molecular descriptor associations and "
        "structural differences between accurate "
        "and inaccurate predictions."
    )

    st.divider()

    # Experimental methodology

    st.subheader(
        "Experimental Methodology"
    )

    st.markdown(
        "**ESOL Dataset** → "
        "**Molecular Graph Construction** → "
        "**GNN Training** → "
        "**Validation-Based Model Selection** → "
        "**Held-out Evaluation** → "
        "**Visual Error Analysis**"
    )

    st.write(
        "The training partition is used to optimize "
        "model parameters. The validation partition "
        "is used for architecture comparison, "
        "hyperparameter selection and checkpoint "
        "selection based on validation RMSE."
    )

    st.write(
        "The testing partition is used to evaluate "
        "the selected checkpoint and investigate "
        "prediction error patterns without further "
        "model optimization."
    )

    st.divider()

    # Dataset information

    st.subheader(
        "Molecular Dataset and Partitioning"
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "ESOL molecules",
        len(molecules)
    )

    b.metric(
        "Training",
        int(
            (
                molecules["split"] == "Training"
            ).sum()
        )
    )

    c.metric(
        "Validation",
        int(
            (
                molecules["split"] == "Validation"
            ).sum()
        )
    )

    d.metric(
        "Testing",
        int(
            (
                molecules["split"] == "Testing"
            ).sum()
        )
    )

    st.caption(
        "Dataset: ESOL (Delaney) | "
        "Target: aqueous solubility (log10 mol/L)"
    )

    st.divider()

    # Performance across all partitions

    st.subheader(
        "Selected Model Predictive Performance"
    )

    performance = split_metrics[
        [
            "split",
            "molecules",
            "rmse",
            "mae",
            "r2"
        ]
    ].copy()

    performance.columns = [
        "Partition",
        "Molecules",
        "RMSE",
        "MAE",
        "R²"
    ]

    if (
        len(performance) == 3
        and performance["Partition"].nunique() == 3
    ):

        st.dataframe(
            performance.round(4),
            hide_index=True,
            width="stretch",
            column_config={
                "RMSE":
                    st.column_config.NumberColumn(
                        format="%.4f"
                    ),
                "MAE":
                    st.column_config.NumberColumn(
                        format="%.4f"
                    ),
                "R²":
                    st.column_config.NumberColumn(
                        format="%.4f"
                    )
            }
        )

    else:

        st.warning(
            "Performance metrics are incomplete "
            "or contain duplicate partitions."
        )

    st.caption(
        "RMSE and MAE are expressed in logS units. "
        "Lower RMSE and MAE indicate better "
        "predictive performance."
    )

    st.divider()


    # Validation performance comparison

    st.subheader(
        "Validation Predictive Performance"
    )

    st.markdown("**Two-layer GAT (E11)**")

    a, b, c, d = st.columns(4)

    a.metric("Validation molecules", "113")
    b.metric("RMSE", "0.7346")
    c.metric("MAE", "0.5373")
    d.metric("R²", "0.8953")

    st.markdown("**Four-layer GAT (E19)**")

    a, b, c, d = st.columns(4)

    a.metric("Validation molecules", "113")

    b.metric(
        "RMSE",
        "0.6581",
        "-10.41%",
        delta_color="inverse"
    )

    c.metric(
        "MAE",
        "0.4547",
        "-15.38%",
        delta_color="inverse"
    )

    d.metric(
        "R²",
        "0.9160",
        "+0.0207"
    )

    st.caption(
        "Both architectures were evaluated on the "
        "same 113 validation molecules. RMSE and MAE "
        "are expressed in logS units."
    )

    st.markdown(
        "**Selected Task 1 architecture: "
        "Four-layer GAT (E19)**"
    )

    st.write(
        "The four-layer architecture achieved lower "
        "validation errors and improved predictions "
        "for 68 of the 113 validation molecules. "
        "The subsequent held-out evaluation also showed lower RMSE and MAE than the two-layer reference."
    )

    st.divider()

    st.subheader(
        "Model Selection and Architecture Comparison"
    )

    with st.expander("Detailed Architecture and Performance Comparison"):
        # Architecture comparison



        st.write(
            "Two-layer and four-layer Graph Attention Networks "
            "were compared using the same original dataset "
            "partition and training seed."
        )

        comparison = pd.DataFrame({
            "Metric": [
                "Message-passing layers",
                "Trainable parameters",
                "Training RMSE",
                "Training MAE",
                "Validation RMSE",
                "Validation MAE",
                "Validation R²",
                "Test RMSE",
                "Test MAE",
                "Test R²"
            ],
            "Two-layer GAT (E11)": [
                "2", "5,057", "0.6523", "0.4836",
                "0.7346", "0.5373", "0.8953",
                "0.7792", "0.5319", "0.8574"
            ],
            "Four-layer GAT (E19)": [
                "4", "13,633", "0.5269", "0.3878",
                "0.6581", "0.4547", "0.9160",
                "0.7332", "0.5069", "0.8737"
            ]
        })

        st.dataframe(
            comparison,
            hide_index=True,
            width="stretch"
        )

        a, b, c = st.columns(3)

        a.metric(
            "Validation RMSE",
            "0.6581",
            "-10.41%",
            delta_color="inverse"
        )

        b.metric(
            "Validation MAE",
            "0.4547",
            "-15.38%",
            delta_color="inverse"
        )

        c.metric(
            "Improved predictions",
            "68 / 113"
        )

        depth_results = pd.DataFrame({
            "Metric": [
                "Validation RMSE",
                "Validation RMSE",
                "Validation MAE",
                "Validation MAE",
                "Test RMSE",
                "Test RMSE",
                "Test MAE",
                "Test MAE"
            ],
            "Architecture": [
                "Two-layer GAT",
                "Four-layer GAT"
            ] * 4,
            "Error": [
                0.7346, 0.6581,
                0.5373, 0.4547,
                0.7792, 0.7332,
                0.5319, 0.5069
            ]
        })

        depth_fig = px.bar(
            depth_results,
            x="Metric",
            y="Error",
            color="Architecture",
            barmode="group",
            text="Error",
            color_discrete_map={
                "Two-layer GAT": "#64748B",
                "Four-layer GAT": "#0D9488"
            }
        )

        depth_fig.update_traces(
            texttemplate="%{text:.4f}",
            textposition="outside"
        )

        depth_fig.update_layout(
            height=350,
            yaxis_title="Error (logS units)",
            xaxis_title=None,
            legend_title=None,
            margin=dict(l=20, r=20, t=30, b=20)
        )

        depth_fig.update_yaxes(
            range=[0, 0.90]
        )

        st.plotly_chart(
            depth_fig,
            width="stretch"
        )

        st.markdown(
            "**Selected Task 1 architecture: "
            "Four-layer GAT (E19)**"
        )

        st.write(
            "The four-layer GAT achieved lower validation "
            "RMSE and MAE and improved predictions for "
            "68 of the 113 validation molecules. Additional "
            "message-passing layers allow information to "
            "propagate across larger molecular neighborhoods."
        )

        with st.container():

            st.markdown("**Two-layer GAT**")

            st.markdown(
                "Molecular graph → GAT 1 → GAT 2 → "
                "Combined pooling → Linear regression"
            )

            st.markdown("**Four-layer GAT**")

            st.markdown(
                "Molecular graph → GAT 1 → GAT 2 → "
                "GAT 3 → GAT 4 → Combined pooling → "
                "Linear regression"
            )


            st.markdown(
                "**Molecular-size analysis — validation partition**"
            )

            size_results = pd.DataFrame({
                "Molecular size": [
                    "Small (1-10 atoms)",
                    "Medium (11-20 atoms)",
                    "Large (21+ atoms)"
                ],
                "Molecules": [47, 49, 17],
                "Two-layer RMSE": [
                    0.5573, 0.7674, 1.0153
                ],
                "Four-layer RMSE": [
                    0.4770, 0.6405, 1.0333
                ],
                "RMSE reduction (%)": [
                    14.41, 16.55, -1.78
                ]
            })

            st.dataframe(
                size_results,
                hide_index=True,
                width="stretch"
            )

            st.write(
                "Increasing depth improved validation RMSE "
                "for small and medium-sized molecules. "
                "For larger molecules, RMSE increased "
                "slightly despite an improvement in MAE."
            )

            st.caption(
                "This comparison is exploratory because "
                "the deeper model also has more parameters "
                "and only one training seed was investigated."
            )

        st.info(
            "E19 was selected based on validation RMSE. "
            "The frozen checkpoint subsequently achieved "
            "lower test RMSE and MAE than E11. "
            "All interactive prediction analyses now "
            "use the selected four-layer GAT."
        )

        st.caption(
            "On the testing partition, 55 molecules "
            "improved and 58 deteriorated. Despite fewer "
            "individual improvements, the overall RMSE "
            "and MAE decreased."
        )

        st.divider()


    # Final held-out performance

    st.subheader(
        "Held-out Predictive Performance"
    )

    st.markdown("**Two-layer GAT (E11) — Reference**")

    a, b, c, d = st.columns(4)

    a.metric("Test molecules", 113)
    b.metric("RMSE", "0.7792")
    c.metric("MAE", "0.5319")
    d.metric("R²", "0.8574")

    st.markdown("**Four-layer GAT (E19) — Selected model**")

    a, b, c, d = st.columns(4)

    a.metric("Test molecules", len(data))

    b.metric(
        "RMSE",
        f"{rmse:.4f}",
        "-5.91%",
        delta_color="inverse"
    )

    c.metric(
        "MAE",
        f"{mae:.4f}",
        "-4.70%",
        delta_color="inverse"
    )

    d.metric(
        "R²",
        f"{r2:.4f}",
        "+0.0163"
    )

    st.caption(
        "Both architectures were evaluated on the same "
        "113 test molecules. E19 was selected using "
        "validation RMSE before its test evaluation."
    )

    st.write(
        "The four-layer GAT achieved lower aggregate "
        "test errors without retraining or modifying "
        "the selected checkpoint."
    )

    st.caption(
        "All subsequent dashboard pages investigate "
        "the testing predictions of the four-layer "
        "GAT checkpoint E19."
    )

    st.divider()

    # Experimental configuration

    with st.expander(
        "GNN Architecture and Experimental Configuration"
    ):

        configuration = pd.DataFrame({
            "Parameter": list(MODEL_SETTINGS.keys()),
            "Two-layer GAT (E11)": [
                REFERENCE_SETTINGS[key]
                for key in MODEL_SETTINGS
            ],
            "Four-layer GAT (E19)": [
                MODEL_SETTINGS[key]
                for key in MODEL_SETTINGS
            ]
        })

        st.dataframe(
            configuration,
            hide_index=True,
            width="stretch"
        )

        st.caption(
            "E19 is the selected Task 1 model. "
            "E11 is retained only as an experimental reference."
        )

    # Limitations

    with st.expander(
        "Experimental Limitations"
    ):

        st.write(
            "The four-layer GAT achieved the lowest "
            "observed validation errors and lower test "
            "errors than E11. However, the depth comparison "
            "used one training seed and increased model "
            "capacity as well as message-passing depth. "
            "The improvement cannot be attributed to "
            "depth alone."
        )

        st.write(
            "Generalization to external molecular "
            "datasets has not been established."
        )


        st.write(
            "The current analysis uses the selected "
            "four-layer GAT checkpoint E19, evaluated "
            "on the original random dataset split."
        )

        st.write(
            "The original test partition was previously "
            "examined for other architectures. It is not "
            "a completely untouched external evaluation. "
            "No further model tuning should be based "
            "on these test results."
        )

        st.write(
            "Alternative random and scaffold-based evaluations were conducted using the two-layer GAT. The scaffold-separated partition produced higher test errors than both random partitions. Only one scaffold partition was investigated, and the scaffold extraction workaround has not been independently validated. These results do not establish scaffold generalization for E19."
        )

        st.write(
            "The final experimental configuration "
            "will be updated once the shared model, "
            "training parameters and evaluation split "
            "are confirmed."
        )


# ==================================================
# 9. Prediction Analysis
# ==================================================

elif page == "Prediction Analysis":

    st.title(
        "Prediction Analysis"
    )

    st.caption(
        "Selected model: Four-layer GAT (E19) | "
        "Original random split | 113 test molecules"
    )

    st.caption(
        "Prediction accuracy and "
        "solubility-dependent error patterns"
    )

    threshold = st.slider(
        "Absolute error threshold (logS)",
        min_value=0.1,
        max_value=3.0,
        value=1.0,
        step=0.1
    )

    plot_data = data.copy()

    plot_data["Error group"] = (
        plot_data["absolute_error"].apply(
            lambda error: (
                "Within threshold"
                if error <= threshold
                else "Above threshold"
            )
        )
    )

    within = (
        plot_data["absolute_error"] <= threshold
    ).sum()

    a, b = st.columns(2)

    a.metric(
        "Within selected threshold",
        f"{100 * within / len(data):.1f}%"
    )

    b.metric(
        "Above selected threshold",
        len(data) - within
    )

    # Graph 1: Prediction scatter

    st.subheader(
        "Predicted vs. Measured Solubility"
    )

    fig = px.scatter(
        plot_data,
        x="actual_logS",
        y="predicted_logS",
        color="Error group",
        color_discrete_map={
            "Within threshold": TEAL,
            "Above threshold": RED
        },
        hover_name="Compound ID",
        hover_data=[
            "molecule_id",
            "absolute_error"
        ],
        custom_data=[
            "molecule_id"
        ],
        labels={
            "actual_logS": "Measured logS",
            "predicted_logS": "Predicted logS"
        }
    )

    low = min(
        data["actual_logS"].min(),
        data["predicted_logS"].min()
    )

    high = max(
        data["actual_logS"].max(),
        data["predicted_logS"].max()
    )

    fig.add_shape(
        type="line",
        x0=low,
        y0=low,
        x1=high,
        y1=high,
        line=dict(
            color="gray",
            dash="dash"
        )
    )

    fig.update_traces(
        marker=dict(
            size=9,
            opacity=0.8
        )
    )

    fig.update_xaxes(
        range=[
            low - 0.3,
            high + 0.3
        ]
    )

    fig.update_yaxes(
        range=[
            low - 0.3,
            high + 0.3
        ],
        scaleanchor="x",
        scaleratio=1
    )

    event = display_chart(
        fig,
        key="prediction_scatter",
        on_select="rerun",
        selection_mode="points"
    )

    inspect_selected_point(event)

    st.divider()

    # Graph 2: Error by solubility range

    st.subheader(
        "Errors Across Solubility Ranges"
    )

    metric = st.radio(
        "Error measure",
        [
            "Mean absolute error",
            "Mean signed error"
        ],
        horizontal=True
    )

    column = (
        "MAE"
        if metric == "Mean absolute error"
        else "Bias"
    )

    fig = solubility_chart(
        ranges,
        column
    )

    display_chart(fig)

    st.caption(
        "Positive signed errors indicate "
        "overprediction; negative signed errors "
        "indicate underprediction. "
        "n denotes the number of molecules "
        "within each solubility interval."
    )

    with st.expander(
        "Explore Molecules Above Error Threshold"
    ):

        failures = data[
            data["absolute_error"] > threshold
        ].sort_values(
            "absolute_error",
            ascending=False
        )

        prediction_table(failures)

        inspect_molecule(
            failures,
            "prediction_failures"
        )


# ==================================================
# 10. Molecular Property Analysis
# ==================================================

elif page == "Molecular Property Analysis":

    st.title(
        "Molecular Property Analysis"
    )

    st.caption(
        "Selected model: Four-layer GAT (E19) | "
        "Original random split | 113 test molecules"
    )

    st.caption(
        "Associations between molecular "
        "descriptors and prediction errors"
    )

    selected_property = st.selectbox(
        "Molecular characteristic",
        PROPERTIES,
        index=0
    )

    pearson, spearman = calculate_correlations(
        data[selected_property],
        data["absolute_error"]
    )

    a, b = st.columns(2)

    a.metric(
        "Pearson correlation",
        f"{pearson:.3f}"
    )

    b.metric(
        "Spearman correlation",
        f"{spearman:.3f}"
    )

    # Graph 3: Property scatter

    st.subheader(
        f"{selected_property} vs. Prediction Error"
    )

    fig = px.scatter(
        data,
        x=selected_property,
        y="absolute_error",
        hover_name="Compound ID",
        hover_data=[
            "molecule_id",
            "actual_logS",
            "predicted_logS"
        ],
        custom_data=[
            "molecule_id"
        ],
        color_discrete_sequence=[
            TEAL
        ],
        labels={
            "absolute_error": "Absolute error (logS)"
        }
    )

    fig.update_traces(
        marker=dict(
            size=9,
            opacity=0.75
        )
    )

    event = display_chart(
        fig,
        key="property_scatter",
        on_select="rerun",
        selection_mode="points"
    )

    inspect_selected_point(event)

    st.divider()

    # Graph 4: Descriptor correlations

    st.subheader(
        "Molecular Descriptor Correlations"
    )

    if not correlations.empty:

        ranking = correlations.sort_values(
            "Strength",
            ascending=True
        )

        fig = px.bar(
            ranking,
            x="Spearman",
            y="Property",
            orientation="h",
            color_discrete_sequence=[
                TEAL
            ],
            hover_data=[
                "Pearson"
            ],
            labels={
                "Spearman": "Spearman correlation"
            }
        )

        fig.add_vline(
            x=0,
            line_dash="dash"
        )

        fig.update_xaxes(
            range=[-1, 1]
        )

        display_chart(
            fig,
            height=480
        )

        st.caption(
            "Descriptors are ranked by the magnitude "
            "of their Spearman correlation with "
            "absolute prediction error. "
            "Correlation does not establish causation."
        )

        with st.expander(
            "Correlation Statistics"
        ):

            st.dataframe(
                correlations[
                    [
                        "Property",
                        "Pearson",
                        "Spearman"
                    ]
                ].round(4),
                hide_index=True,
                width="stretch"
            )

    else:

        st.info(
            "No valid descriptor correlations "
            "are available."
        )


# ==================================================
# 11. Molecular Explorer
# ==================================================

elif page == "Molecular Explorer":

    st.title(
        "Molecular Explorer"
    )

    st.caption(
        "Selected model: Four-layer GAT (E19) | "
        "Original random split | 113 test molecules"
    )

    st.caption(
        "Individual molecular predictions, "
        "structural comparisons and error rankings"
    )

    # Molecular rankings

    st.subheader(
        "Molecular Rankings"
    )

    ranking_options = {
        "Most accurately predicted": (
            "absolute_error",
            True
        ),
        "Least accurately predicted": (
            "absolute_error",
            False
        ),
        "Highest measured solubility": (
            "actual_logS",
            False
        ),
        "Lowest measured solubility": (
            "actual_logS",
            True
        ),
        "Highest predicted solubility": (
            "predicted_logS",
            False
        ),
        "Lowest predicted solubility": (
            "predicted_logS",
            True
        )
    }

    criterion = st.selectbox(
        "Ranking criterion",
        list(ranking_options.keys())
    )

    count = st.selectbox(
        "Number of molecules",
        [5, 10, 20],
        index=0
    )

    sort_column, ascending = (
        ranking_options[criterion]
    )

    ranked = data.sort_values(
        sort_column,
        ascending=ascending
    ).head(count)

    prediction_table(ranked)

    if "solubility" in criterion:

        st.caption(
            "Measured solubility, predicted solubility "
            "and prediction accuracy are distinct "
            "quantities. A highly soluble molecule "
            "does not necessarily have a small "
            "prediction error."
        )

    with st.expander(
        "Inspect Ranked Molecules"
    ):

        inspect_molecule(
            ranked,
            "ranked_molecule"
        )

    st.divider()

    # Individual molecule comparison

    st.subheader(
        "Comparative Molecular Investigation"
    )

    comparison_mode = st.radio(
        "Comparison criterion",
        [
            "Accurate vs. inaccurate prediction",
            "High vs. low measured solubility",
            "Custom molecule comparison"
        ]
    )

    if comparison_mode == (
        "Accurate vs. inaccurate prediction"
    ):

        left_data = data.sort_values(
            "absolute_error",
            ascending=True
        )

        right_data = data.sort_values(
            "absolute_error",
            ascending=False
        )

        left_title = "Lower prediction error"
        right_title = "Higher prediction error"

    elif comparison_mode == (
        "High vs. low measured solubility"
    ):

        left_data = data.sort_values(
            "actual_logS",
            ascending=False
        )

        right_data = data.sort_values(
            "actual_logS",
            ascending=True
        )

        left_title = "Higher measured solubility"
        right_title = "Lower measured solubility"

    else:

        left_data = data.sort_values(
            "Compound ID"
        )

        right_data = data.sort_values(
            "Compound ID",
            ascending=False
        )

        left_title = "Molecule A"
        right_title = "Molecule B"

    left, right = st.columns(2)

    with left:

        st.markdown(
            f"#### {left_title}"
        )

        row_a = inspect_molecule(
            left_data,
            f"comparison_a_{comparison_mode}"
        )

    with right:

        st.markdown(
            f"#### {right_title}"
        )

        row_b = inspect_molecule(
            right_data,
            f"comparison_b_{comparison_mode}"
        )

    if (
        row_a is not None
        and row_b is not None
    ):

        if (
            row_a["molecule_id"]
            == row_b["molecule_id"]
        ):

            st.info(
                "Select two different molecules "
                "for a comparative investigation."
            )

        else:

            # Graph 5: Measured and predicted comparison

            st.subheader(
                "Measured and Predicted Solubility"
            )

            fig = molecule_comparison_chart(
                [
                    row_a,
                    row_b
                ]
            )

            display_chart(
                fig,
                height=350
            )

            st.subheader(
                "Molecular Descriptor Comparison"
            )

            comparison = pd.DataFrame({
                "Molecular descriptor": PROPERTIES,
                (
                    f"{row_a['Compound ID']} "
                    f"({int(row_a['molecule_id'])})"
                ): [
                    row_a[p]
                    for p in PROPERTIES
                ],
                (
                    f"{row_b['Compound ID']} "
                    f"({int(row_b['molecule_id'])})"
                ): [
                    row_b[p]
                    for p in PROPERTIES
                ]
            })

            st.dataframe(
                comparison.round(4),
                hide_index=True,
                width="stretch"
            )

            difference = abs(
                row_a["absolute_error"]
                - row_b["absolute_error"]
            )

            st.caption(
                f"Difference in absolute prediction "
                f"error: {difference:.4f} logS units."
            )

    st.divider()

    with st.expander(
        "Search All Test Molecules"
    ):

        search = st.text_input(
            "Molecule name or ID"
        )

        results = data.copy()

        if search:

            results = results[
                results["Compound ID"]
                .astype(str)
                .str.contains(
                    search,
                    case=False,
                    regex=False
                )
                |
                results["molecule_id"]
                .astype(str)
                .str.contains(
                    search,
                    regex=False
                )
            ]

        prediction_table(results)

        inspect_molecule(
            results,
            "molecule_search"
        )


# ==================================================
# 12. RQ1 Key Findings
# ==================================================

elif page == "RQ1 Key Findings":

    st.title(
        "RQ1 — Key Findings"
    )

    st.markdown(
        "**Where does the model perform well, "
        "and where does it fail?**"
    )

    st.caption(
        "Model: Four-layer GAT (E19) | "
        f"Seed: {SEED} | "
        f"Evaluation: {SPLIT_METHOD}"
    )

    # Finding 1: Overall predictive performance

    st.subheader(
        "1. Overall Predictive Performance"
    )

    display_metrics()

    within_one = (
        data["absolute_error"] <= 1.0
    ).sum()

    within_half = (
        data["absolute_error"] <= 0.5
    ).sum()

    a, b = st.columns(2)

    a.metric(
        "Absolute error ≤ 0.5 logS",
        f"{100 * within_half / len(data):.1f}%"
    )

    b.metric(
        "Absolute error ≤ 1.0 logS",
        f"{100 * within_one / len(data):.1f}%"
    )

    st.write(
        f"{within_one} out of {len(data)} "
        "test molecules have an absolute "
        "prediction error of at most one "
        "logS unit."
    )

    st.caption(
        "An error of one logS unit corresponds "
        "to a tenfold difference in solubility "
        "on the original concentration scale. "
        "These thresholds are exploratory."
    )

    st.divider()

    # Finding 2: Solubility-dependent errors

    st.subheader(
        "2. Solubility-Dependent Performance"
    )

    best_range = ranges.loc[
        ranges["MAE"].idxmin()
    ]

    worst_range = ranges.loc[
        ranges["MAE"].idxmax()
    ]

    summary = ranges.copy()

    summary["Performance"] = "Other ranges"

    if len(summary) > 1:

        summary.loc[
            summary["Solubility range"]
            == best_range["Solubility range"],
            "Performance"
        ] = "Lowest MAE"

        summary.loc[
            summary["Solubility range"]
            == worst_range["Solubility range"],
            "Performance"
        ] = "Highest MAE"

    # Graph 6: Summary of solubility-dependent errors

    fig = px.bar(
        summary,
        x="Solubility range",
        y="MAE",
        color="Performance",
        text="Molecules",
        hover_data=[
            "Molecules",
            "RMSE",
            "Bias"
        ],
        color_discrete_map={
            "Lowest MAE": TEAL,
            "Highest MAE": RED,
            "Other ranges": GRAY
        },
        labels={
            "MAE": "Mean absolute error (logS)"
        }
    )

    fig.update_traces(
        texttemplate="n=%{text}",
        textposition="outside",
        cliponaxis=False
    )

    fig.update_xaxes(
        categoryorder="array",
        categoryarray=RANGE_ORDER
    )

    display_chart(
        fig,
        height=340
    )

    st.markdown(
        "**Interpretation**"
    )

    st.write(
        f"The lowest mean absolute error "
        f"({best_range['MAE']:.3f}) occurs "
        f"in the solubility range "
        f"{best_range['Solubility range']}, "
        f"containing "
        f"{int(best_range['Molecules'])} molecules."
    )

    st.write(
        f"The highest mean absolute error "
        f"({worst_range['MAE']:.3f}) occurs "
        f"in the range "
        f"{worst_range['Solubility range']}, "
        f"containing "
        f"{int(worst_range['Molecules'])} molecules."
    )

    if worst_range["Molecules"] < 10:

        st.caption(
            "The highest-error interval contains "
            "fewer than ten molecules. Its mean "
            "error may be sensitive to individual "
            "predictions and should be interpreted "
            "with caution."
        )

    else:

        st.caption(
            "Differences between solubility ranges "
            "should be interpreted in relation to "
            "their sample sizes."
        )

    with st.expander(
        "Prediction Bias Across Solubility Ranges"
    ):

        st.metric(
            "Overall mean signed error",
            f"{mean_bias:+.4f}"
        )

        for _, row in ranges.iterrows():

            bias = row["Bias"]

            direction = (
                "Overprediction"
                if bias > 0
                else "Underprediction"
                if bias < 0
                else "No mean bias"
            )

            st.write(
                f"**{row['Solubility range']}:** "
                f"{direction}, "
                f"mean signed error = {bias:+.3f}, "
                f"n = {int(row['Molecules'])}."
            )

        low_solubility = data[
            data["actual_logS"] <= -4
        ]

        high_solubility = data[
            data["actual_logS"] > 0
        ]

        if (
            not low_solubility.empty
            and not high_solubility.empty
            and low_solubility["error"].mean() > 0
            and high_solubility["error"].mean() < 0
        ):

            st.write(
                "The model tends to overpredict "
                "poorly soluble molecules and "
                "underpredict highly soluble molecules. "
                "This pattern is consistent with "
                "predictions being compressed toward "
                "the middle of the solubility range."
            )

        st.caption(
            "Positive and negative errors can "
            "cancel when averaged across the dataset."
        )

    st.divider()

    # Finding 3: Molecular characteristics

    st.subheader(
        "3. Molecular Characteristics and Error"
    )

    if not correlations.empty:

        summary_correlations = correlations.copy()

        # Avoid duplicate atom-count descriptors
        # in the compact RQ1 summary.

        if (
            data["Number of Atoms"]
            .eq(data["Heavy Atom Count"])
            .all()
        ):

            summary_correlations = (
                summary_correlations[
                    summary_correlations["Property"]
                    != "Heavy Atom Count"
                ]
            )

        strongest = summary_correlations.head(5)

        ranking = strongest.sort_values(
            "Strength",
            ascending=True
        )

        # Graph 7: Strongest descriptor associations

        fig = px.bar(
            ranking,
            x="Spearman",
            y="Property",
            orientation="h",
            color_discrete_sequence=[
                TEAL
            ],
            hover_data=[
                "Pearson"
            ],
            labels={
                "Spearman": "Spearman correlation"
            }
        )

        fig.add_vline(
            x=0,
            line_dash="dash"
        )

        fig.update_xaxes(
            range=[-1, 1]
        )

        display_chart(
            fig,
            height=320
        )

        strongest_property = strongest.iloc[0]

        direction = (
            "positive"
            if strongest_property["Spearman"] > 0
            else "negative"
        )

        st.markdown(
            "**Interpretation**"
        )

        st.write(
            f"The strongest displayed descriptor "
            f"association is observed for "
            f"{strongest_property['Property']}, "
            f"with a {direction} Spearman "
            f"correlation of "
            f"{strongest_property['Spearman']:.3f} "
            f"with absolute prediction error."
        )

        size_properties = [
            "Molecular Weight",
            "Number of Atoms",
            "Number of Bonds"
        ]

        size_results = correlations[
            correlations["Property"].isin(
                size_properties
            )
        ]

        if (
            len(size_results)
            == len(size_properties)
            and (
                size_results["Spearman"] > 0
            ).all()
        ):

            st.write(
                "Molecular weight, atom count and "
                "bond count show positive associations "
                "with prediction error in the current "
                "evaluation."
            )

            if (
                size_results["Spearman"] >= 0.3
            ).all():

                st.write(
                    "The observed associations suggest "
                    "that larger molecules tend to have "
                    "higher prediction errors, although "
                    "this does not apply to every molecule."
                )

        st.caption(
            "These associations do not demonstrate "
            "that molecular size causes prediction "
            "errors. Related descriptors may also "
            "contain overlapping information."
        )

    else:

        st.info(
            "No valid descriptor correlations "
            "are available."
        )

    st.divider()

    # Finding 4: Molecular prediction examples

    st.subheader(
        "4. Accurate and Inaccurate Predictions"
    )

    best_five = data.nsmallest(
        5,
        "absolute_error"
    )

    worst_five = data.nlargest(
        5,
        "absolute_error"
    )

    st.markdown(
        "#### Five Most Accurate Predictions"
    )

    prediction_table(best_five)

    st.markdown(
        "#### Five Least Accurate Predictions"
    )

    prediction_table(worst_five)

    best = best_five.iloc[0]
    worst = worst_five.iloc[0]

    st.markdown(
        "#### Representative Molecular Examples"
    )

    left, right = st.columns(2)

    with left:

        st.caption(
            "Most accurate prediction"
        )

        display_molecule(best)

    with right:

        st.caption(
            "Largest prediction error"
        )

        display_molecule(worst)

    st.markdown(
        "**Interpretation**"
    )

    st.write(
        f"{best['Compound ID']} has a measured "
        f"solubility of {best['actual_logS']:.4f} "
        f"and a predicted solubility of "
        f"{best['predicted_logS']:.4f}, "
        f"resulting in an absolute error of "
        f"{best['absolute_error']:.4f}."
    )

    st.write(
        f"In contrast, {worst['Compound ID']} "
        f"has a measured solubility of "
        f"{worst['actual_logS']:.4f} "
        f"and a predicted solubility of "
        f"{worst['predicted_logS']:.4f}, "
        f"resulting in an absolute error of "
        f"{worst['absolute_error']:.4f}."
    )

    st.markdown(
        "**Relationship to Overall Error Patterns**"
    )

    st.write(
        f"{best['Compound ID']} contains "
        f"{int(best['Number of Atoms'])} atoms "
        f"and {int(best['Number of Bonds'])} bonds, "
        f"whereas {worst['Compound ID']} contains "
        f"{int(worst['Number of Atoms'])} atoms "
        f"and {int(worst['Number of Bonds'])} bonds."
    )

    if (
        worst["Number of Atoms"]
        > best["Number of Atoms"]
        and worst["Number of Bonds"]
        > best["Number of Bonds"]
    ):

        st.write(
            "The higher-error example is structurally "
            "larger than the lower-error example. "
            "Compare this observation with the descriptor "
            "correlations above before drawing conclusions "
            "about molecular size and prediction error."
        )

    st.caption(
        "Two individual examples cannot establish "
        "a general causal relationship. Explanation "
        "methods are required to investigate which "
        "input features influence model predictions."
    )

    st.write(
        "The Molecular Explorer supports further "
        "investigation of these examples through "
        "structural comparisons, molecular descriptor "
        "comparisons and measured-versus-predicted "
        "solubility visualization."
    )

    st.divider()

    # Finding 5: Limitations

    st.subheader(
        "5. Experimental Limitations"
    )

    st.write(
        "The reported observations describe the "
        "selected four-layer GAT checkpoint E19, "
        "evaluated on the original random dataset split. "
        "The depth comparison uses one training seed, "
        "and the original test partition was previously "
        "examined for other architectures."
    )

    st.write(
        "Prediction error patterns and molecular "
        "descriptor correlations are descriptive "
        "and should not be interpreted as causal "
        "explanations of model behavior."
    )

    st.write(
        "Alternative random and scaffold-based evaluations were conducted using the two-layer GAT. The scaffold-separated partition produced higher test errors than both random partitions. Only one scaffold partition was investigated, and the scaffold extraction workaround has not been independently validated. These results do not establish scaffold generalization for E19."
    )

    st.write(
        "All performance metrics, rankings and "
        "empirical findings will be recalculated "
        "after the shared experimental configuration "
        "has been finalized."
    )
