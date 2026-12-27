"""Stage 5: illicit F1 for each test time step, using the saved predictions."""
import matplotlib

matplotlib.use("Agg")  # save plots to a file; no window needed
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import ILLICIT, OUTPUT_DIR, SPLITS, UNKNOWN, load_data
from stage2_baseline import THRESHOLD, illicit_scores, to_labels

SHUTDOWN_STEP = 42  # last step before the dark market shutdown
PERIODS = {"35-42 (before)": (35, 42), "43-49 (after)": (43, 49)}
SOFT_TEXT = "#666666"
STYLES = {  # colour and marker both identify the model
    "Forest": ("#2a78d6", "o"),
    "GraphSAGE": ("#eb6834", "s"),
    "Hybrid": ("#4a3aa7", "^"),
}


def load_predictions():
    """Illicit probabilities, shape [seeds, nodes], for each trained model."""
    stage2 = np.load(OUTPUT_DIR / "stage2_rf_probs.npz")
    stage3b = np.load(OUTPUT_DIR / "stage3b_probs.npz")
    stage4b = np.load(OUTPUT_DIR / "stage4b_probs.npz")
    return {
        "1-29": {
            "Forest": stage2["probs"],
            "GraphSAGE": stage3b["sage_1_29"],
            "Hybrid": stage4b["hybrid_1_29"],
        },
        "1-34": {
            "Forest": stage3b["forest_1_34"],
            "GraphSAGE": stage3b["sage_1_34"],
            "Hybrid": stage4b["hybrid_1_34"],
        },
    }


def measure(probs, y, mask):
    """Average scores and counts over the seeds, for the chosen transactions."""
    f1 = [illicit_scores(y[mask], to_labels(p[mask]))["f1"] for p in probs]
    flagged = probs[:, mask] >= THRESHOLD
    illicit = y[mask] == ILLICIT
    caught = (flagged & illicit).sum(axis=1).mean()
    return {
        "illicit": int(illicit.sum()),
        "f1": np.mean(f1),
        "f1_std": np.std(f1, ddof=1),
        "caught": caught,
        "missed": illicit.sum() - caught,
        "false_alarms": (flagged & ~illicit).sum(axis=1).mean(),
    }


def measure_ranges(predictions, y, time_step, ranges):
    """One row per training period, model and range of time steps."""
    rows = []
    for trained_on, models in predictions.items():
        for model, probs in models.items():
            for label, (first, last) in ranges.items():
                mask = (time_step >= first) & (time_step <= last) & (y != UNKNOWN)
                rows.append(
                    {
                        "trained_on": trained_on,
                        "model": model,
                        "steps": label,
                        **measure(probs, y, mask),
                    }
                )
    return pd.DataFrame(rows)


def plot(per_step, path):
    fig, axes = plt.subplots(
        3, 1, figsize=(11, 10), sharex=True, height_ratios=[3, 3, 1.6]
    )

    for ax, trained_on in zip(axes, ["1-29", "1-34"]):
        for model, (color, marker) in STYLES.items():
            part = per_step[
                (per_step["trained_on"] == trained_on) & (per_step["model"] == model)
            ]
            ax.plot(
                part["steps"], part["f1"], color=color, marker=marker,
                markersize=7, linewidth=2, label=model,
            )
        ax.set_title(f"Illicit F1, trained on steps {trained_on}", loc="left", fontsize=11)
        ax.set_ylim(0, 1.05)
    axes[0].legend(loc="lower left", ncol=3, frameon=False)

    # With few illicit transactions, F1 jumps around, so show the counts too.
    counts = per_step.drop_duplicates("steps")
    bars = axes[2].bar(counts["steps"], counts["illicit"], color="#8c8c8c", width=0.7)
    axes[2].bar_label(bars, color=SOFT_TEXT, fontsize=9, padding=2)
    axes[2].set_ylim(0, counts["illicit"].max() * 1.25)
    axes[2].set_title("Illicit transactions in each step", loc="left", fontsize=11)
    axes[2].set_xlabel("Time step", color=SOFT_TEXT)
    axes[2].set_xticks(counts["steps"])

    for ax in axes:
        ax.axvline(SHUTDOWN_STEP + 0.5, color=SOFT_TEXT, linewidth=1, linestyle="--")
        ax.grid(axis="y", color="#e7e7e7", linewidth=0.8)
        ax.set_axisbelow(True)
        ax.spines[["top", "right", "left"]].set_visible(False)
        ax.tick_params(colors=SOFT_TEXT, length=0)
    axes[2].text(
        SHUTDOWN_STEP + 0.6, axes[2].get_ylim()[1] * 0.95, "after market shutdown",
        color=SOFT_TEXT, va="top", fontsize=9,
    )

    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    data = load_data()
    y, time_step = data.y.numpy(), data.time_step.numpy()
    predictions = load_predictions()

    first, last = SPLITS["test"]
    each_step = {step: (step, step) for step in range(first, last + 1)}
    per_step = measure_ranges(predictions, y, time_step, each_step)
    per_period = measure_ranges(predictions, y, time_step, PERIODS)

    per_step.to_csv(OUTPUT_DIR / "stage5_f1_per_step.csv", index=False)
    per_period.to_csv(OUTPUT_DIR / "stage5_before_after.csv", index=False)
    plot(per_step, OUTPUT_DIR / "stage5_f1_over_time.png")

    print("\n=== Illicit F1 per test step (mean over seeds) ===")
    table = per_step.pivot(index="steps", columns=["trained_on", "model"], values="f1")
    table.insert(0, "illicit", per_step.drop_duplicates("steps").set_index("steps")["illicit"])
    print(table.round(2).to_string())

    print("\n=== Before and after the shutdown (counts averaged over seeds) ===")
    print(per_period.round({"f1": 3, "f1_std": 3, "caught": 0, "missed": 0,
                            "false_alarms": 0}).to_string(index=False))
    print(f"\nSaved stage5_* files in {OUTPUT_DIR}")


if __name__ == "__main__":
    main()
