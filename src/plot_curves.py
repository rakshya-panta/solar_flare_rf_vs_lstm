import matplotlib.pyplot as plt
import pandas as pd

from config import RESULTS_DIR, ROOT

# Run: python src/plot_curves.py   to plot the training curves of lstm_ordered
history = pd.read_csv(RESULTS_DIR / "lstm_epochs" / "lstm_ordered.csv")
best_epoch = history.loc[history["val_CSS"].idxmax(), "epoch"]  # epoch whose weights are kept

fig, axes = plt.subplots(1, 2, figsize=(10, 4))
for ax, metric in zip(axes, ["loss", "CSS"]):
    ax.plot(history["epoch"], history[f"train_{metric}"], label="Train")
    ax.plot(history["epoch"], history[f"val_{metric}"], label="Validation")
    ax.axvline(best_epoch, color="gray", linestyle="--", label=f"Kept epoch {best_epoch}")
    ax.set_title(metric)
    ax.set_xlabel("Epoch")
    ax.legend()
fig.tight_layout()
fig.savefig(ROOT / "plots" / "lstm_ordered_curves.png", dpi=200)
print(f"Plot saved in {ROOT / 'plots' / 'lstm_ordered_curves.png'}")
