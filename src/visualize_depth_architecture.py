
from pathlib import Path

import matplotlib.pyplot as plt
from matplotlib.patches import FancyBboxPatch


ROOT = Path(__file__).resolve().parent.parent

OUTPUT_DIR = ROOT / "experiments" / "figures"

OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

fig, ax = plt.subplots(figsize=(8, 10))

fig.patch.set_facecolor("white")

ax.set_xlim(0, 10)
ax.set_ylim(0, 13)
ax.axis("off")


def draw_box(y, heading, detail, color):

    box = FancyBboxPatch(
        (2, y),
        6,
        0.85,
        boxstyle="round,pad=0.08",
        facecolor=color,
        edgecolor="#475569",
        linewidth=1.1
    )

    ax.add_patch(box)

    ax.text(
        5, y + 0.55,
        heading,
        ha="center",
        va="center",
        fontsize=12,
        fontweight="bold"
    )

    ax.text(
        5, y + 0.23,
        detail,
        ha="center",
        va="center",
        fontsize=10
    )


def arrow(top, bottom):

    ax.annotate(
        "",
        xy=(5, bottom),
        xytext=(5, top),
        arrowprops={
            "arrowstyle": "->",
            "color": "#475569",
            "lw": 1.3
        }
    )


ax.text(
    5, 12.65,
    "Four-Layer Graph Attention Network",
    ha="center",
    fontsize=18,
    fontweight="bold"
)

ax.text(
    5, 12.15,
    "Experiment E19 | Molecular Solubility Regression",
    ha="center",
    fontsize=11,
    color="#475569"
)

blocks = [
    (
        10.8,
        "Molecular Graph",
        "6 atomic input features",
        "#F1F5F9"
    ),
    (
        9.5,
        "GAT Layer 1 + ReLU",
        "4 attention heads x 16 features",
        "#DBEAFE"
    ),
    (
        8.2,
        "GAT Layer 2 + ReLU",
        "1 attention head x 64 features",
        "#DBEAFE"
    ),
    (
        6.9,
        "GAT Layer 3 + ReLU",
        "1 attention head x 64 features",
        "#DBEAFE"
    ),
    (
        5.6,
        "GAT Layer 4 + ReLU",
        "1 attention head x 64 features",
        "#DBEAFE"
    ),
    (
        4.3,
        "Combined Graph Pooling",
        "Mean + Sum + Max = 192 features",
        "#CCFBF1"
    ),
    (
        3.0,
        "Dropout + Linear Regression",
        "Dropout = 0.1 | Linear: 192 to 1",
        "#F1F5F9"
    ),
    (
        1.7,
        "Predicted Molecular Solubility",
        "Single continuous logS value",
        "#E2E8F0"
    )
]

for y, heading, detail, color in blocks:

    draw_box(y, heading, detail, color)

for i in range(len(blocks) - 1):

    arrow(
        blocks[i][0] - 0.08,
        blocks[i + 1][0] + 0.93
    )

ax.text(
    5, 0.95,
    "Trainable parameters: 13,633",
    ha="center",
    fontsize=11,
    fontweight="bold"
)

ax.text(
    5, 0.55,
    "Validation RMSE: 0.6581 | MAE: 0.4547",
    ha="center",
    fontsize=11
)

ax.text(
    5, 0.15,
    "Preliminary model - test performance not evaluated",
    ha="center",
    fontsize=9,
    color="#64748B"
)

plt.tight_layout()

output_path = OUTPUT_DIR / "gat4_architecture.png"

fig.savefig(
    output_path,
    dpi=300,
    bbox_inches="tight",
    facecolor="white"
)

plt.close(fig)

print("Architecture figure saved:")
print(output_path)
