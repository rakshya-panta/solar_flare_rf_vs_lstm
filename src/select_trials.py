import json

import pandas as pd

from metrics import TUNING_DIR

# Run: python src/select_trials.py   after the lstm and rf_summary tuning and seed checks
# Picks the best tuning trial of each model, same rule for both: mean validation CSS over the 3 seeds of the seed check.


def select(name, score):
    runs = pd.read_csv(TUNING_DIR / f"{name}_seed_check.csv", float_precision="round_trip")
    best_trial = runs.groupby("trial")[score].mean().idxmax()
    return runs[runs["trial"] == best_trial].drop(columns=["trial", "seed", score]).to_dict("records")[0]


lstm_best = select("lstm", "best_val_CSS")
rf_best = select("rf_summary", "val_CSS")
rf_best["max_depth"] = None if pd.isna(rf_best["max_depth"]) else int(rf_best["max_depth"])  # empty = no limit

for name, best in [("lstm", lstm_best), ("rf_summary", rf_best)]:
    (TUNING_DIR / f"{name}_selected_params.json").write_text(json.dumps(best, indent=2))
print(f"Saved in {TUNING_DIR}")
