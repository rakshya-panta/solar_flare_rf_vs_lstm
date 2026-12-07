import json

import pandas as pd
import wandb

from config import load_model_config
from metrics import TUNING_DIR

# Run: python src/select_trials.py   after the lstm and rf_summary tuning and seed checks
# Picks the best tuning trial of each model.

# LSTM: mean validation CSS over the best 3 consecutive epochs of each sweep trial
api = wandb.Api()
project = f"{api.default_entity}/{load_model_config('lstm')['wandb_project']}"
trials = []
for run in api.runs(project, filters={"group": "lstm_tuning", "state": "finished"}):
    val_css = run.history(keys=["val_CSS"], pandas=True)["val_CSS"]
    trials.append({**run.config, "best3_val_CSS": val_css.rolling(3).mean().max()})
lstm_trials = pd.DataFrame(trials).sort_values("best3_val_CSS", ascending=False)
lstm_trials.to_csv(TUNING_DIR / "lstm_trials_best3.csv", index=False)
lstm_best = lstm_trials.drop(columns="best3_val_CSS").to_dict("records")[0]

# RF has no epochs so mean validation CSS over the 3 seeds of the seed check
rf_runs = pd.read_csv(TUNING_DIR / "rf_summary_seed_check.csv", float_precision="round_trip")
best_trial = rf_runs.groupby("trial")["val_CSS"].mean().idxmax()
rf_best = rf_runs[rf_runs["trial"] == best_trial].drop(columns=["trial", "seed", "val_CSS"]).to_dict("records")[0]
rf_best["max_depth"] = None if pd.isna(rf_best["max_depth"]) else int(rf_best["max_depth"])  # empty = no limit

for name, best in [("lstm", lstm_best), ("rf_summary", rf_best)]:
    (TUNING_DIR / f"{name}_selected_params.json").write_text(json.dumps(best, indent=2))
print(f"Saved in {TUNING_DIR}")
