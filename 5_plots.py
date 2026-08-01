import pandas as pd
import matplotlib.pyplot as plt
import numpy as np

# -----------------------------------------------------------------------------
# Config
# -----------------------------------------------------------------------------
PATHS = {
    "Baseline 1 (Raw BERT)":   "eval_output_baseline1/summary_all_categories_all_layers.csv",
    "Baseline 2 (BERT + Def)": "eval_output_baseline2/summary_all_categories_all_layers.csv",
    "HEA (Our Approach)":      "Evaluation_BATS/summary_all_categories_all_layers.csv",
}

LAYER_ORDER = ["first", "first_two", "first_three",
               "last", "last_two", "last_three"]

LAYER_LABELS = ["first", "first_two", "first_three",
                "last", "last_two", "last_three"]

COLORS = {
    "Baseline 1 (Raw BERT)":   "#FF6384",
    "Baseline 2 (BERT + Def)": "#FFA940",
    "HEA (Our Approach)":      "#36A2EB",
}

METRICS = ["min", "q1", "median", "q3", "max"]

# -----------------------------------------------------------------------------
# Plot each metric
# -----------------------------------------------------------------------------
for metric in METRICS:

    results = {}

    for label, path in PATHS.items():
        df = pd.read_csv(path)

        values = (
            df.groupby("layer")[metric]
              .mean()
              .reindex(LAYER_ORDER)
        )

        results[label] = values.values

    n_layers = len(LAYER_ORDER)
    n_groups = len(PATHS)

    bar_width = 0.25
    x = np.arange(n_layers)

    fig, ax = plt.subplots(figsize=(12,6))

    for i, (label, values) in enumerate(results.items()):

        offset = (i - n_groups/2 + 0.5) * bar_width

        bars = ax.bar(
            x + offset,
            values,
            width=bar_width,
            label=label,
            color=COLORS[label],
            edgecolor="white",
            linewidth=0.5,
        )

        for bar in bars:
            height = bar.get_height()
            ax.text(
                bar.get_x() + bar.get_width()/2,
                height + max(values)*0.01,
                f"{height:.0f}",
                ha="center",
                va="bottom",
                fontsize=7,
            )

    ax.set_xticks(x)
    ax.set_xticklabels(LAYER_LABELS, fontsize=11)

    ax.set_xlabel("Layer Strategy", fontsize=12)
    ax.set_ylabel(f"{metric.capitalize()} Rank (lower = better)", fontsize=12)
    ax.set_title(f"BATS Analogy Evaluation — {metric.capitalize()} Rank by Layer",
                 fontsize=14, pad=15)

    ax.legend(fontsize=10)
    ax.grid(axis="y", linestyle="--", alpha=0.4)

    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)

    plt.tight_layout()

    output_file = f"bats_comparison_{metric}.png"
    plt.savefig(output_file, dpi=150)
    plt.close()

    print(f"[SAVED] {output_file}")