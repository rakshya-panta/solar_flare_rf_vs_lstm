# Solar Flare Prediction: Random Forest vs LSTM

Predicts whether an M- or X-class flare happens in the next 24 hours from 12 hours of SWAN-SF
magnetic-field data. Partitions 1–3 train, 4 validation, 5 test. All models use threshold 0.5.

## Setup

Tested with Python 3.14.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
wandb login   # LSTM training and all tuning log to Weights & Biases
```

Run every command from the project root.

## 1. Data

```bash
python src/download_data.py   # SWAN-SF partitions 1-5 -> data/raw/
python src/prepare_data.py    # 24 parameters, 60 steps -> data/processed/*.npz
python src/explore_data.py    # class counts and missing values -> results/
python src/plots.py           # data plots -> plots/
```

## 2. Hyperparameter tuning (optional)

The tuned values are already in [configs/](configs/), so skip this step to reproduce the reported results.

```bash
python src/random_forest.py --hyp_tuning --model rf_summary   # 20-trial W&B sweep
python src/random_forest.py --seed_check --model rf_summary   # top 5 trials, 3 seeds
python src/lstm.py --hyp_tuning                               # 20-trial W&B sweep
python src/lstm.py --seed_check
python src/select_trials.py   # -> results/hyperparameter_tuning/*_selected_params.json
```

Copy the values from `*_selected_params.json` into `params` in [configs/random_forest.yaml](configs/random_forest.yaml) and [configs/lstm.yaml](configs/lstm.yaml).

## 3. Train and evaluate

```bash
python src/baseline.py        # always predicts "no flare"
python src/random_forest.py   # rf_last, rf_summary
python src/lstm.py            # lstm_last, lstm_shuffled, lstm_ordered
python src/compare_models.py  # tables and comparison plots
```

Results:
- `results/val_results.csv`, `results/test_results.csv`: scores of every model
- `plots/`: comparison plots, `plots/confusion_matrices/`: confusion matrices
- `models/`: trained models
- W&B runs (tuning sweeps and LSTM training): [data-mining-project-sf](https://wandb.ai/rakshya-panta-texas-christian-university/data-mining-project-sf)
