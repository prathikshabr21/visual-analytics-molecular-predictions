
from pathlib import Path
import json
import pandas as pd
import plotly.express as px
import streamlit as st

from ui_helpers import page_heading, section_heading


# ==================================================
# 1. PATHS AND CONFIGURATION
# ==================================================

ROOT = Path(__file__).resolve().parent.parent

DATA = ROOT / "dashboard/shared_data"

ASSETS = ROOT / "dashboard/assets/molecules"

PROPERTIES = [
    "Molecular Weight",
    "Polar Surface Area",
    "Number of Rings",
    "Number of Rotatable Bonds",
    "Number of H-Bond Donors",
    "Number of H-Bond Acceptors",
    "Number of Aromatic Rings",
    "Heavy Atom Count",
    "Fraction Csp3",
    "Number of Heteroatoms",
    "Molar Refractivity",
    "Number of Atoms",
    "Number of Bonds",
    "Minimum Degree",
    "LogP",
]

COLORS = {
    "train": "#2563eb",
    "validation": "#d97706",
    "test": "#0d9488",
}

RANKING_OPTIONS = {
    "Most accurate predictions": (
        "absolute_error", True
    ),
    "Least accurate predictions": (
        "absolute_error", False
    ),
    "Highest predicted solubility": (
        "predicted_logS", False
    ),
    "Lowest predicted solubility": (
        "predicted_logS", True
    ),
    "Highest measured solubility": (
        "actual_logS", False
    ),
    "Lowest measured solubility": (
        "actual_logS", True
    ),
    "Most overpredicted": (
        "error", False
    ),
    "Most underpredicted": (
        "error", True
    ),
    "Molecule name": (
        "Compound ID", True
    ),
}


# ==================================================
# 2. LOAD SHARED MODEL DATA
# ==================================================

@st.cache_data
def load_shared_data():

    predictions = pd.read_csv(
        DATA / "predictions.csv"
    )

    molecules = pd.read_csv(
        ROOT / "experiments/dashboard_data/all_molecules.csv"
    )

    history = pd.read_csv(
        DATA / "history.csv"
    )

    config = json.loads(
        (DATA / "config.json").read_text()
    )

    metrics = json.loads(
        (DATA / "metrics.json").read_text()
    )

    predictions = predictions.rename(columns={
        "row_index": "molecule_id",
        "y_true": "actual_logS",
        "y_pred": "predicted_logS",
    })

    molecules = molecules.drop(
        columns=["split"],
        errors="ignore"
    )

    merged = predictions.merge(
        molecules,
        on="molecule_id",
        suffixes=("", "_original"),
        validate="one_to_one"
    )

    assert len(merged) == 1128

    assert merged["molecule_id"].nunique() == 1128

    assert (
        merged["actual_logS"] -
        merged["Measured logS"]
    ).abs().max() < 1e-5

    assert (
        merged["smiles"].str.strip() ==
        merged["smiles_original"].str.strip()
    ).all(), "SMILES alignment failed"

    assert merged.groupby("split").size().to_dict() == {
        "train": 902,
        "validation": 113,
        "test": 113,
    }

    merged["error"] = (
        merged["predicted_logS"] -
        merged["actual_logS"]
    )

    merged["absolute_error"] = (
        merged["error"].abs()
    )

    merged["squared_error"] = (
        merged["error"] ** 2
    )

    history["training_rmse"] = (
        history["train_mse_during_training"] ** 0.5
    )

    for split in ["train", "validation", "test"]:

        subset = merged[
            merged["split"] == split
        ]

        calculated_rmse = (
            subset["squared_error"].mean() ** 0.5
        )

        assert abs(
            calculated_rmse -
            metrics[split]["rmse"]
        ) < 1e-5

    return merged, history, config, metrics


# ==================================================
# 3. LOAD ATTRIBUTION RESULTS
# ==================================================

@st.cache_data
def load_attributions():

    summary = pd.read_csv(
        DATA / "molecule_summary.csv"
    )

    atoms = pd.read_csv(
        DATA / "atom_attributions.csv"
    )

    features = pd.read_csv(
        DATA / "feature_attributions.csv"
    )

    assert len(summary) == 113

    assert summary["molecule_id"].nunique() == 113

    assert set(atoms["molecule_id"]) == set(
        summary["molecule_id"]
    )

    assert set(features["molecule_id"]) == set(
        summary["molecule_id"]
    )

    assert len(features) == len(atoms) * 11

    return summary, atoms, features


# ==================================================
# 4. VISUALIZATION HELPERS
# ==================================================

def chart(fig, height=340):

    fig.update_layout(
        height=height,
        margin=dict(
            l=15,
            r=15,
            t=25,
            b=15
        ),
        legend_title_text="",
        font=dict(size=12)
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )


def show_metrics(data):

    rmse = (
        data["squared_error"].mean() ** 0.5
    )

    mae = data["absolute_error"].mean()

    denominator = (
        (
            data["actual_logS"] -
            data["actual_logS"].mean()
        ) ** 2
    ).sum()

    r2 = (
        1 - data["squared_error"].sum() / denominator
        if denominator > 0
        else float("nan")
    )

    a, b, c, d = st.columns(4)

    a.metric(
        "Molecules",
        len(data),
        help="Number of molecules in this partition."
    )

    b.metric(
        "RMSE",
        f"{rmse:.3f}",
        help=(
            "Root mean squared error in logS units. "
            "Larger errors receive more weight."
        )
    )

    c.metric(
        "MAE",
        f"{mae:.3f}",
        help=(
            "Mean absolute prediction error "
            "in logS units."
        )
    )

    d.metric(
        "R²",
        f"{r2:.3f}",
        help="Coefficient of determination."
    )


def solubility_ranges(data):

    q = data.copy()

    q["Solubility range"] = pd.cut(
        q["actual_logS"],
        bins=[
            -float("inf"),
            -6,
            -4,
            -2,
            0,
            float("inf")
        ],
        labels=[
            "≤ −6",
            "(−6, −4]",
            "(−4, −2]",
            "(−2, 0]",
            "> 0"
        ]
    )

    return q.groupby(
        "Solubility range",
        observed=True
    ).agg(
        MAE=("absolute_error", "mean"),
        Bias=("error", "mean"),
        Molecules=("molecule_id", "size")
    ).reset_index()


def property_correlations(data):

    records = []

    for prop in PROPERTIES:

        if prop not in data.columns:
            continue

        records.append({
            "Property": prop,
            "Spearman": data[prop].rank().corr(
                data["absolute_error"].rank()
            ),
            "Pearson": data[prop].corr(
                data["absolute_error"]
            )
        })

    result = pd.DataFrame(records).dropna(
        subset=["Spearman"]
    )

    return result.sort_values(
        "Spearman",
        key=lambda x: x.abs(),
        ascending=False
    )


def show_structure(molecule_id):

    path = ASSETS / f"{int(molecule_id)}.svg"

    if path.exists():

        st.image(
            str(path),
            width=280
        )

    else:

        st.caption("Structure unavailable")


def select_molecule(
    data,
    key,
    label="Select molecule",
    default_id=None
):

    names = data.set_index(
        "molecule_id"
    )["Compound ID"].to_dict()

    ids = data["molecule_id"].tolist()

    index = (
        ids.index(default_id)
        if default_id in ids
        else 0
    )

    return st.selectbox(
        label,
        ids,
        index=index,
        format_func=lambda i: f"{i} — {names[i]}",
        key=key
    )


def molecule_details(row):

    st.markdown(
        f"**{row['Compound ID']}**"
    )

    show_structure(
        row["molecule_id"]
    )

    a, b, c = st.columns(3)

    a.metric(
        "Measured",
        f"{row['actual_logS']:.3f}"
    )

    b.metric(
        "Predicted",
        f"{row['predicted_logS']:.3f}"
    )

    c.metric(
        "Abs. error",
        f"{row['absolute_error']:.3f}"
    )

    st.caption(
        f"Signed error: {row['error']:+.3f} logS"
    )

    with st.expander("Molecular characteristics"):

        props = [
            p for p in PROPERTIES
            if p in row.index
        ]

        table = pd.DataFrame({
            "Property": props,
            "Value": [
                round(float(row[p]), 3)
                for p in props
            ]
        })

        st.dataframe(
            table,
            hide_index=True,
            use_container_width=True
        )

    with st.expander("SMILES"):

        st.code(row["smiles"])


# ==================================================
# 5. TASK 2 APPLICATION
# ==================================================

def render_task2():

    try:

        data, history, config, metrics = (
            load_shared_data()
        )

    except Exception as error:

        st.error(
            f"Shared data validation failed: {error}"
        )

        st.stop()

    test = data[
        data["split"] == "test"
    ].copy()

    model = config["model"]

    run = config["run"]

    st.sidebar.markdown("### Task 2")

    page = st.sidebar.radio(
        "Navigation",
        [
            "Model Overview",
            "Prediction Analysis",
            "Molecular Property Analysis",
            "Molecular Explorer",
            "Attribution Explorer",
        ],
        key="task2_navigation"
    )

    st.sidebar.divider()

    st.sidebar.caption(
        "Shared pretrained GNN"
    )

    st.sidebar.caption(
        "DeepChem scaffold split"
    )

    st.sidebar.caption(
        "Input × Gradient"
    )

    st.sidebar.caption(
        "113 test molecules"
    )


    # ==============================================
    # PAGE 1: MODEL OVERVIEW
    # ==============================================

    if page == "Model Overview":

        page_heading(
            "Shared Model Overview",
            "The provided pretrained GNN is used "
            "with fixed weights and the original "
            "DeepChem scaffold split. "
            "No retraining was performed."
        )

        st.caption(
            "ESOL · Fixed shared checkpoint · Scaffold split"
        )

        show_metrics(test)

        left, right = st.columns([1.5, 1])

        with left:

            section_heading(
                "Learning curves",
                "Training-time RMSE is calculated as "
                "the square root of the recorded "
                "training MSE. The dashed line marks "
                "the selected checkpoint at epoch 450."
            )

            curves = history[
                [
                    "epoch",
                    "training_rmse",
                    "validation_rmse"
                ]
            ].rename(columns={
                "training_rmse": "Training-time RMSE",
                "validation_rmse": "Validation RMSE"
            })

            fig = px.line(
                curves,
                x="epoch",
                y=[
                    "Training-time RMSE",
                    "Validation RMSE"
                ],
                labels={
                    "epoch": "Epoch",
                    "value": "RMSE (logS)",
                    "variable": ""
                },
                color_discrete_sequence=[
                    "#2563eb",
                    "#d97706"
                ]
            )

            fig.add_vline(
                x=config["best_epoch"],
                line_dash="dash",
                line_color="#64748b",
                annotation_text="Best epoch"
            )

            chart(fig, height=340)

        with right:

            section_heading(
                "Performance by split",
                "RMSE measures prediction error in "
                "logS units. Lower values indicate "
                "more accurate predictions."
            )

            performance = pd.DataFrame([
                {
                    "Partition": name,
                    "RMSE": metrics[name]["rmse"],
                    "Molecules": metrics[name]["n"]
                }
                for name in [
                    "train",
                    "validation",
                    "test"
                ]
            ])

            fig = px.bar(
                performance,
                x="Partition",
                y="RMSE",
                color="Partition",
                color_discrete_map=COLORS,
                text_auto=".3f",
                hover_data=["Molecules"]
            )

            fig.update_layout(
                showlegend=False
            )

            chart(fig, height=340)

        left, right = st.columns(2)

        with left:

            section_heading(
                "Model settings",
                "Architecture and feature configuration "
                "of the provided shared model."
            )

            settings = pd.DataFrame([
                ["Architecture", "ResGatedGraphConv"],
                ["GNN layers", model["num_layers"]],
                ["Hidden dimension", model["dim"]],
                ["Node features", model["num_node_features"]],
                ["Edge features", model["num_edge_features"]],
                ["Dropout", model["dropout"]],
                ["Pooling", run["pooling"]],
            ], columns=[
                "Parameter",
                "Value"
            ])

            settings["Value"] = (
                settings["Value"].astype(str)
            )

            st.dataframe(
                settings,
                hide_index=True,
                use_container_width=True
            )

        with right:

            section_heading(
                "Training configuration",
                "Original training settings supplied "
                "with the shared checkpoint."
            )

            settings = pd.DataFrame([
                ["Optimizer", run["optimizer"]],
                ["Learning rate", run["lr"]],
                ["Batch size", run["batch_size"]],
                ["Epochs", run["epochs"]],
                ["Best epoch", config["best_epoch"]],
                ["Seed", run["seed"]],
                ["Split", run["split_type"]],
            ], columns=[
                "Parameter",
                "Value"
            ])

            settings["Value"] = (
                settings["Value"].astype(str)
            )

            st.dataframe(
                settings,
                hide_index=True,
                use_container_width=True
            )

        st.caption(
            "902 training · 113 validation · 113 testing"
        )


    # ==============================================
    # PAGE 2: PREDICTION ANALYSIS
    # ==============================================

    elif page == "Prediction Analysis":

        page_heading(
            "Prediction Analysis",
            "Compare measured and predicted solubility. "
            "Positive signed errors indicate overprediction; "
            "negative errors indicate underprediction."
        )

        st.caption(
            "Shared model · Held-out test molecules"
        )

        show_metrics(test)

        threshold = st.slider(
            "Absolute error threshold (logS)",
            min_value=0.1,
            max_value=3.0,
            value=0.5,
            step=0.1
        )

        q = test.copy()

        q["Prediction group"] = q[
            "absolute_error"
        ].apply(
            lambda x: (
                "Within threshold"
                if x <= threshold
                else "Above threshold"
            )
        )

        left, right = st.columns(2)

        with left:

            section_heading(
                "Measured vs predicted",
                "The dashed diagonal represents perfect "
                "predictions. Points farther from the "
                "diagonal have larger errors."
            )

            fig = px.scatter(
                q,
                x="actual_logS",
                y="predicted_logS",
                color="Prediction group",
                color_discrete_map={
                    "Within threshold": "#0d9488",
                    "Above threshold": "#dc2626"
                },
                hover_name="Compound ID",
                hover_data=[
                    "molecule_id",
                    "absolute_error"
                ],
                labels={
                    "actual_logS": "Measured logS",
                    "predicted_logS": "Predicted logS"
                }
            )

            low = min(
                q["actual_logS"].min(),
                q["predicted_logS"].min()
            )

            high = max(
                q["actual_logS"].max(),
                q["predicted_logS"].max()
            )

            fig.add_shape(
                type="line",
                x0=low,
                y0=low,
                x1=high,
                y1=high,
                line=dict(
                    dash="dash",
                    color="#64748b"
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

            chart(fig, height=360)

        with right:

            section_heading(
                "Prediction error distribution",
                "Signed error is predicted minus measured "
                "logS. The distribution reveals prediction bias."
            )

            fig = px.histogram(
                q,
                x="error",
                nbins=25,
                labels={
                    "error": "Predicted − measured logS"
                },
                color_discrete_sequence=[
                    "#0d9488"
                ]
            )

            fig.add_vline(
                x=0,
                line_dash="dash"
            )

            chart(fig, height=360)

        a, b, c = st.columns(3)

        a.metric(
            "Within threshold",
            f"{q.absolute_error.le(threshold).mean():.1%}"
        )

        b.metric(
            "Mean signed error",
            f"{q.error.mean():.3f}"
        )

        c.metric(
            "Median absolute error",
            f"{q.absolute_error.median():.3f}"
        )

        section_heading(
            "Error by solubility range",
            "Mean absolute error grouped by measured "
            "solubility. Interpret groups containing "
            "few molecules cautiously."
        )

        ranges = solubility_ranges(q)

        fig = px.bar(
            ranges,
            x="Solubility range",
            y="MAE",
            text_auto=".3f",
            hover_data=[
                "Molecules",
                "Bias"
            ],
            color_discrete_sequence=[
                "#0d9488"
            ]
        )

        chart(fig, height=280)

        with st.expander("Prediction records"):

            st.dataframe(
                q[[
                    "molecule_id",
                    "Compound ID",
                    "actual_logS",
                    "predicted_logS",
                    "error",
                    "absolute_error"
                ]].sort_values(
                    "absolute_error",
                    ascending=False
                ),
                hide_index=True,
                use_container_width=True
            )


    # ==============================================
    # PAGE 3: MOLECULAR PROPERTY ANALYSIS
    # ==============================================

    elif page == "Molecular Property Analysis":

        page_heading(
            "Molecular Property Analysis",
            "Explore associations between molecular "
            "descriptors and absolute prediction errors. "
            "These associations do not establish causality."
        )

        st.caption(
            "Shared model · Test-set prediction errors"
        )

        prop = st.selectbox(
            "Molecular property",
            [
                p for p in PROPERTIES
                if p in test.columns
            ]
        )

        left, right = st.columns(2)

        with left:

            section_heading(
                "Property vs absolute error",
                "Each point represents one test molecule. "
                "The plot shows how prediction error varies "
                "with the selected molecular descriptor."
            )

            fig = px.scatter(
                test,
                x=prop,
                y="absolute_error",
                hover_name="Compound ID",
                hover_data=[
                    "molecule_id",
                    "actual_logS",
                    "predicted_logS"
                ],
                labels={
                    "absolute_error": "Absolute error (logS)"
                },
                color_discrete_sequence=[
                    "#0d9488"
                ]
            )

            chart(fig, height=370)

        with right:

            section_heading(
                "Property correlations",
                "Spearman measures rank association. "
                "Pearson measures linear association. "
                "Neither proves causality."
            )

            correlations = property_correlations(test)

            fig = px.bar(
                correlations.head(10).sort_values(
                    "Spearman"
                ),
                x="Spearman",
                y="Property",
                orientation="h",
                range_x=[-1, 1],
                color="Spearman",
                color_continuous_scale="RdBu",
                color_continuous_midpoint=0,
                range_color=[-1, 1]
            )

            fig.update_layout(
                coloraxis_showscale=False
            )

            chart(fig, height=370)

        a, b = st.columns(2)

        a.metric(
            "Pearson correlation",
            f"{test[prop].corr(test.absolute_error):.3f}"
        )

        b.metric(
            "Spearman correlation",
            f"{test[prop].rank().corr(test.absolute_error.rank()):.3f}"
        )

        with st.expander("All property correlations"):

            st.dataframe(
                correlations,
                hide_index=True,
                use_container_width=True
            )


    # ==============================================
    # PAGE 4: MOLECULAR EXPLORER
    # ==============================================

    elif page == "Molecular Explorer":

        page_heading(
            "Molecular Explorer",
            "Rank and compare individual test molecules "
            "using their structures, solubility predictions, "
            "prediction errors and molecular descriptors."
        )

        st.caption(
            "Shared model · Compare individual predictions"
        )

        # Ranking and search controls

        left, right = st.columns([1, 1])

        with left:

            order = st.selectbox(
                "Ranking criteria",
                list(RANKING_OPTIONS.keys()),
                help=(
                    "Rank molecules by prediction accuracy, "
                    "measured or predicted solubility, "
                    "or signed prediction error."
                ),
                key="task2_ranking"
            )

        with right:

            search = st.text_input(
                "Search molecule",
                placeholder="Molecule name or ID",
                key="task2_molecule_search"
            )

        sort_column, ascending = (
            RANKING_OPTIONS[order]
        )

        q = test.sort_values(
            sort_column,
            ascending=ascending
        ).copy()

        q["Rank"] = range(
            1,
            len(q) + 1
        )

        if search:

            q = q[
                q["Compound ID"].astype(str).str.contains(
                    search,
                    case=False,
                    regex=False
                )
                |
                q["molecule_id"].astype(str).str.contains(
                    search,
                    regex=False
                )
            ]

        if q.empty:

            st.info("No matching molecules.")

            return

        st.caption(
            f"{len(q)} matching molecules · "
            f"{order}"
        )

        # Ranked molecular records

        ranking_table = q[[
            "Rank",
            "molecule_id",
            "Compound ID",
            "actual_logS",
            "predicted_logS",
            "absolute_error",
            "error"
        ]].rename(columns={
            "molecule_id": "ID",
            "Compound ID": "Molecule",
            "actual_logS": "Measured logS",
            "predicted_logS": "Predicted logS",
            "absolute_error": "Absolute error",
            "error": "Signed error"
        })

        with st.expander(
            "Ranked molecule records",
            expanded=False
        ):

            st.dataframe(
                ranking_table.round(3),
                hide_index=True,
                use_container_width=True,
                height=280
            )

        # Molecule comparison

        left, right = st.columns(2)

        with left:

            st.subheader("Molecule A")

            mid_a = select_molecule(
                q,
                key=f"task2_molecule_a_{order}_{search}",
                label="Select ranked molecule"
            )

            row_a = q[
                q["molecule_id"] == mid_a
            ].iloc[0]

            st.caption(
                f"Rank #{int(row_a['Rank'])}"
            )

            molecule_details(row_a)

        with right:

            st.subheader("Molecule B")

            comparison_order = st.selectbox(
                "Comparison ranking",
                list(RANKING_OPTIONS.keys()),
                index=1,
                key="task2_comparison_ranking"
            )

            comparison_column, comparison_ascending = (
                RANKING_OPTIONS[comparison_order]
            )

            comparison_data = test.sort_values(
                comparison_column,
                ascending=comparison_ascending
            ).copy()

            comparison_data["Rank"] = range(
                1,
                len(comparison_data) + 1
            )

            mid_b = select_molecule(
                comparison_data,
                key=f"task2_molecule_b_{comparison_order}",
                label="Select comparison molecule"
            )

            row_b = comparison_data[
                comparison_data["molecule_id"] == mid_b
            ].iloc[0]

            st.caption(
                f"Rank #{int(row_b['Rank'])}"
            )

            molecule_details(row_b)

        # Compare measured and predicted values

        section_heading(
            "Solubility comparison",
            "Compare measured and predicted logS "
            "for the two selected molecules."
        )

        comparison = pd.DataFrame([
            {
                "Molecule": f"A — {row_a['Compound ID']}",
                "Measured": row_a["actual_logS"],
                "Predicted": row_a["predicted_logS"]
            },
            {
                "Molecule": f"B — {row_b['Compound ID']}",
                "Measured": row_b["actual_logS"],
                "Predicted": row_b["predicted_logS"]
            }
        ])

        fig = px.bar(
            comparison,
            x="Molecule",
            y=[
                "Measured",
                "Predicted"
            ],
            barmode="group",
            color_discrete_sequence=[
                "#64748b",
                "#0d9488"
            ],
            labels={
                "value": "logS",
                "variable": ""
            },
            text_auto=".3f"
        )

        chart(fig, height=280)

        # Compare molecular characteristics

        with st.expander(
            "Compare molecular properties"
        ):

            comparison_properties = pd.DataFrame([
                {
                    "Property": prop,
                    "Molecule A": row_a[prop],
                    "Molecule B": row_b[prop]
                }
                for prop in PROPERTIES
                if prop in row_a.index
                and prop in row_b.index
            ])

            st.dataframe(
                comparison_properties.round(3),
                hide_index=True,
                use_container_width=True
            )


    # ==============================================
    # PAGE 5: ATTRIBUTION EXPLORER
    # ==============================================

    elif page == "Attribution Explorer":

        page_heading(
            "Attribution Explorer",
            "Input × Gradient multiplies each input "
            "feature by its local gradient with respect "
            "to predicted solubility. "
            "The model weights remain fixed."
        )

        st.caption(
            "Input × Gradient · Shared fixed model"
        )

        summary, atoms, features = (
            load_attributions()
        )

        assert set(summary["molecule_id"]) == set(
            test["molecule_id"]
        )

        verified = summary.merge(
            test[[
                "molecule_id",
                "predicted_logS"
            ]],
            on="molecule_id",
            suffixes=("", "_reference"),
            validate="one_to_one"
        )

        assert (
            verified["predicted_logS"] -
            verified["predicted_logS_reference"]
        ).abs().max() < 1e-4

        # Attribution ranking controls

        attribution_rankings = {
            "Default": None,
            "Most accurate predictions": (
                "absolute_error", True
            ),
            "Least accurate predictions": (
                "absolute_error", False
            ),
            "Highest predicted solubility": (
                "predicted_logS", False
            ),
            "Lowest predicted solubility": (
                "predicted_logS", True
            ),
            "Highest mean atom importance": (
                "mean_atom_importance", False
            ),
            "Lowest mean atom importance": (
                "mean_atom_importance", True
            ),
            "Highest maximum atom importance": (
                "max_atom_importance", False
            ),
            "Molecule name": (
                "compound", True
            )
        }

        left, right = st.columns([1, 2])

        with left:

            attribution_order = st.selectbox(
                "Ranking criteria",
                list(attribution_rankings.keys()),
                key="task2_attribution_ranking",
                help=(
                    "Importance measures attribution magnitude, "
                    "not explanation quality."
                )
            )

        ranked = summary.copy()

        if attribution_rankings[attribution_order]:

            column, ascending = (
                attribution_rankings[attribution_order]
            )

            ranked = ranked.sort_values(
                column,
                ascending=ascending
            )

        names = ranked.set_index(
            "molecule_id"
        )["compound"].to_dict()

        ids = ranked["molecule_id"].tolist()

        default_index = (
            ids.index(650)
            if attribution_order == "Default"
            and 650 in ids
            else 0
        )

        with right:

            mid = st.selectbox(
                "Select molecule",
                ids,
                index=default_index,
                format_func=lambda i: f"{i} — {names[i]}",
                key=f"task2_attribution_molecule_{attribution_order}"
            )

        row = summary[
            summary["molecule_id"] == mid
        ].iloc[0]

        atom_data = atoms[
            atoms["molecule_id"] == mid
        ].sort_values(
            "atom_id"
        ).copy()

        # Prediction metrics

        a, b, c, d = st.columns(4)

        a.metric(
            "Measured logS",
            f"{row['actual_logS']:.3f}"
        )

        b.metric(
            "Predicted logS",
            f"{row['predicted_logS']:.3f}"
        )

        c.metric(
            "Absolute error",
            f"{row['absolute_error']:.3f}"
        )

        d.metric(
            "Atoms",
            int(row["num_atoms"])
        )

        # Global attribution scales

        signed_max = (
            atoms["signed_score"].abs().max()
        )

        importance_max = (
            atoms["importance"].max()
        )

        left, right = st.columns(2)

        with left:

            section_heading(
                "Signed attribution",
                "Sum of signed feature attributions "
                "for each atom. Positive and negative "
                "values may cancel. Red indicates negative "
                "attribution and blue indicates positive "
                "attribution."
            )

            path = (
                DATA / "molecule_images/signed"
                / f"{int(mid)}.svg"
            )

            if path.exists():

                st.image(
                    str(path),
                    width=340
                )

            else:

                st.warning(
                    "Signed attribution image unavailable."
                )

            st.markdown(
                """
                <div style="
                height:14px;
                border-radius:4px;
                background:linear-gradient(
                    to right,
                    #cc2e2e,
                    #ffffff,
                    #2666d9
                );
                "></div>
                """,
                unsafe_allow_html=True
            )

            st.caption(
                f"−{signed_max:.3f} · Negative | "
                f"0 | Positive · +{signed_max:.3f}"
            )

        with right:

            section_heading(
                "Atom importance",
                "Sum of absolute feature attributions "
                "for each atom. This captures attribution "
                "magnitude without cancellation. "
                "Darker orange indicates greater magnitude."
            )

            path = (
                DATA / "molecule_images/importance"
                / f"{int(mid)}.svg"
            )

            if path.exists():

                st.image(
                    str(path),
                    width=340
                )

            else:

                st.warning(
                    "Atom importance image unavailable."
                )

            st.markdown(
                """
                <div style="
                height:14px;
                border-radius:4px;
                background:linear-gradient(
                    to right,
                    #ffffff,
                    #f27a14
                );
                "></div>
                """,
                unsafe_allow_html=True
            )

            st.caption(
                f"0 · Low importance | "
                f"High importance · {importance_max:.3f}"
            )

        # Atom-level scores

        section_heading(
            "Atom-level scores",
            "Compare attribution scores across atoms. "
            "Atom indices correspond to the molecular "
            "structures shown above."
        )

        mode = st.radio(
            "Attribution measure",
            [
                "Signed attribution",
                "Atom importance"
            ],
            horizontal=True,
            key="task2_attribution_measure"
        )

        if mode == "Signed attribution":

            score = "signed_score"

            atom_data["Direction"] = atom_data[
                score
            ].apply(
                lambda x: (
                    "Positive" if x > 0
                    else "Negative" if x < 0
                    else "Zero"
                )
            )

            fig = px.bar(
                atom_data,
                x="atom_id",
                y=score,
                color="Direction",
                color_discrete_map={
                    "Positive": "#2666d9",
                    "Negative": "#cc2e2e",
                    "Zero": "#94a3b8"
                },
                hover_data=[
                    "element",
                    "importance"
                ]
            )

            fig.add_hline(
                y=0,
                line_color="#64748b"
            )

        else:

            fig = px.bar(
                atom_data,
                x="atom_id",
                y="importance",
                hover_data=[
                    "element",
                    "signed_score"
                ],
                color_discrete_sequence=[
                    "#f27a14"
                ]
            )

        fig.update_xaxes(
            title="Atom index",
            type="category",
            categoryorder="array",
            categoryarray=atom_data[
                "atom_id"
            ].tolist()
        )

        fig.update_yaxes(
            title=mode
        )

        chart(fig, height=280)

        # Feature-level attribution

        with st.expander(
            "Feature-level attribution"
        ):

            atom_labels = atom_data.set_index(
                "atom_id"
            )["element"].to_dict()

            atom_id = st.selectbox(
                "Select atom",
                atom_data["atom_id"].tolist(),
                format_func=lambda i: (
                    f"Atom {i} — {atom_labels[i]}"
                ),
                key=f"task2_feature_atom_{mid}"
            )

            selected = features[
                (features["molecule_id"] == mid)
                &
                (features["atom_id"] == atom_id)
            ].copy()

            selected["Direction"] = selected[
                "attribution"
            ].apply(
                lambda x: (
                    "Positive" if x > 0
                    else "Negative" if x < 0
                    else "Zero"
                )
            )

            left, right = st.columns(2)

            with left:

                fig = px.bar(
                    selected,
                    x="attribution",
                    y="feature_name",
                    orientation="h",
                    color="Direction",
                    color_discrete_map={
                        "Positive": "#2666d9",
                        "Negative": "#cc2e2e",
                        "Zero": "#94a3b8"
                    }
                )

                chart(fig, height=330)

            with right:

                st.dataframe(
                    selected[[
                        "feature_name",
                        "input_value",
                        "gradient",
                        "attribution"
                    ]].round(5),
                    hide_index=True,
                    use_container_width=True
                )

        # Atom attribution table

        with st.expander(
            "Atom attribution records"
        ):

            st.dataframe(
                atom_data[[
                    "atom_id",
                    "element",
                    "signed_score",
                    "importance"
                ]].sort_values(
                    "importance",
                    ascending=False
                ).round(5),
                hide_index=True,
                use_container_width=True
            )

        # Explanation method documentation

        with st.expander(
            "Explanation method and settings"
        ):

            settings = pd.DataFrame([
                ["Method", "Input × Gradient"],
                ["Model", "Fixed shared GNN"],
                ["Evaluation partition", "Test"],
                ["Molecules", str(len(summary))],
                ["Atoms", str(len(atoms))],
                ["Feature attributions", str(len(features))],
                ["Input features per atom", "11"],
                ["Attribution level", "Node features"],
                ["Signed aggregation", "Sum of feature scores"],
                ["Importance aggregation", "Sum of absolute feature scores"],
                ["Color normalization", "Global across test molecules"],
                ["Model retraining", "None"],
                ["Fidelity evaluation", "Preliminary; not displayed"],
            ], columns=[
                "Setting",
                "Value"
            ])

            st.dataframe(
                settings,
                hide_index=True,
                use_container_width=True
            )

            st.latex(
                r"A_{ij}=x_{ij}"
                r"\frac{\partial \hat{y}}{\partial x_{ij}}"
            )

            st.latex(
                r"S_i=\sum_j A_{ij}"
            )

            st.latex(
                r"I_i=\sum_j |A_{ij}|"
            )

        with st.expander("Interpretation and limitations"):

            st.markdown(
                """
                - Signed attribution preserves the direction
                  of local feature attribution.

                - Atom importance measures attribution magnitude.

                - High importance does not necessarily mean
                  high explanation quality.

                - Input × Gradient describes local model
                  behavior, not chemical causality.

                - Bond-feature attribution is not included
                  in the current implementation.

                - Fidelity evaluation is required to assess
                  how well these explanations reflect
                  model behavior.
                """
            )

        st.caption(
            "Global color scales · Node-feature attributions"
        )
