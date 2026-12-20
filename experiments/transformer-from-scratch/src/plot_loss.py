"""Regenerate the figure from the recorded notebook log."""
import csv
import matplotlib.pyplot as plt

with open("results/loss.csv", encoding="utf8") as f:
    rows = list(csv.DictReader(f))
epochs = [int(r["epoch"]) for r in rows]
fig, axes = plt.subplots(1, 2, figsize=(10, 3.8), layout="constrained")
for ax, start, title in zip(axes, [0, 9], ["Full run", "Final five epochs · expanded scale"]):
    for key, label, color in [("train_loss", "Training", "#146987"), ("val_loss", "Validation", "#bc4c24")]:
        y = [float(r[key]) for r in rows]
        ax.plot(epochs[start:], y[start:], ".-", color=color, label=label, lw=2)
        ax.text(14.2, y[-1], f"{y[-1]:.3f}", va="center", color=color)
    ax.set_xlim(epochs[start] - .2, 14 + (3 if not start else 1.25))
    ax.set_xticks(epochs[start::2] + [14] if not start else epochs[start:])
    ax.set_xlabel("Epoch")
    ax.set_title(title, loc="left")
    ax.spines[["top", "right"]].set_visible(False)
    ax.grid(axis="y", alpha=.2)
axes[0].set_ylabel("Mean batch cross-entropy")
axes[0].legend(frameon=False)
fig.savefig("results/loss.png", dpi=160)
