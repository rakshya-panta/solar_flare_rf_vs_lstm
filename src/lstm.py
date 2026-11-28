import argparse
import copy
import os

import numpy as np
import pandas as pd
import torch
import wandb
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from config import MODELS_DIR, RESULTS_DIR, SEED, load_model_config
from data import calc_pos_weight, load_splits
from metrics import CONFUSION_DIR, best_threshold, evaluate, load_top_trials, report, save_hyp_tuning_results, save_seed_check_results

CONFIG = load_model_config("lstm")
PARAMS = CONFIG["params"]

# Run: python src/lstm.py               to train lstm_last, lstm_shuffled and lstm_ordered
#      python src/lstm.py --seed 43     to train them with another seed
#      python src/lstm.py --fixed_threshold   to train them with threshold 0.5 instead of tuning it on validation
#      python src/lstm.py --hyp_tuning       for W&B sweep over the search space in the config (on lstm_ordered)
#      python src/lstm.py --seed_check        to re-train the top 5 sweep trials with 3 seeds
parser = argparse.ArgumentParser()
parser.add_argument("--seed", type=int, default=SEED)
parser.add_argument("--hyp_tuning", action="store_true")
parser.add_argument("--seed_check", action="store_true")
parser.add_argument("--trials", type=int, default=20)
parser.add_argument("--fixed_threshold", action="store_true")
args = parser.parse_args()
RANDOM_SEED = args.seed
FOLDER = ""
if RANDOM_SEED != SEED:  # try other seeds to check stability
    FOLDER = f"extra_seeds/lstm/seed_{RANDOM_SEED}"
if args.fixed_threshold:
    FOLDER = os.path.join(FOLDER, "fixed_threshold")

if torch.cuda.is_available():
    device = "cuda"
elif torch.backends.mps.is_available():
    device = "mps"
else:
    device = "cpu"

# Same results for the same seed
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")
torch.use_deterministic_algorithms(True)


class FlareLSTM(nn.Module):
    def __init__(self, hidden_size, num_layers, dropout, n_params=24):
        super().__init__()
        self.lstm = nn.LSTM(n_params, hidden_size, num_layers=num_layers, batch_first=True,
                            dropout=dropout if num_layers > 1 else 0.0)
        self.dropout = nn.Dropout(dropout)
        self.out = nn.Linear(hidden_size, 1)

    def forward(self, x):
        _, (h, _) = self.lstm(x)
        return self.out(self.dropout(h[-1])).squeeze(1)


def standardize(X, mean, std):
    X = (X - mean) / std
    X = np.nan_to_num(X, nan=0.0, copy=False)  # missing value replaced with training mean
    return X.astype(np.float32)


def load_standardized_splits():
    """Train, validation and test data, each parameter standardised with training-set statistics only."""
    (X_train, y_train), (X_val, y_val), (X_test, y_test) = load_splits()
    mean = np.nanmean(X_train, axis=(0, 1))
    std = np.nanstd(X_train, axis=(0, 1)) + 1e-8
    X_train = standardize(X_train, mean, std)
    X_val = standardize(X_val, mean, std)
    X_test = standardize(X_test, mean, std)
    return (X_train, y_train), (X_val, y_val), (X_test, y_test)


def shuffle_time(X):
    """Randomly reorder the 60 time steps inside each instance."""
    rng = np.random.default_rng(RANDOM_SEED)
    X = X.copy()
    for instance in X:
        rng.shuffle(instance)
    return X


def predict_logits(model, X):
    """Model outputs before the sigmoid"""
    model.eval()
    logits = []
    with torch.no_grad():
        for (xb,) in DataLoader(TensorDataset(torch.from_numpy(X)), batch_size=1024):
            logits.append(model(xb.to(device)))
    return torch.cat(logits)


def predict(model, X):
    return torch.sigmoid(predict_logits(model, X)).cpu().numpy()


def fit(X_train, y_train, X_val, y_val, params, on_epoch=None, seed=SEED):
    """Train with early stopping on validation CSS. Returns the model at the epoch with best CSS."""
    torch.manual_seed(seed)
    pos_weight = params["pos_weight"]  # weight of an M/X instance in the loss
    if pos_weight == "full_weight":
        pos_weight = calc_pos_weight(y_train)
    train_data = TensorDataset(torch.from_numpy(X_train), torch.from_numpy(y_train).float())
    train_loader = DataLoader(train_data, batch_size=params["batch_size"], shuffle=True)

    model = FlareLSTM(params["hidden_size"], params["num_layers"], params["dropout"]).to(device)
    loss_fn = nn.BCEWithLogitsLoss(pos_weight=torch.tensor([pos_weight], dtype=torch.float32, device=device))
    optimizer = torch.optim.Adam(model.parameters(), lr=params["learning_rate"], weight_decay=params["weight_decay"])

    best_css, best_state, epochs_without_gain = -1, None, 0
    for epoch in range(1, params["max_epochs"] + 1):
        model.train()
        losses = []
        for xb, yb in train_loader:
            optimizer.zero_grad()
            loss = loss_fn(model(xb.to(device)), yb.to(device))
            loss.backward()
            optimizer.step()
            losses.append(loss.item())

        # Validation CSS at its best threshold, so different M/X weights are compared fairly
        val_logits = predict_logits(model, X_val)
        prob_val = torch.sigmoid(val_logits).cpu().numpy()
        threshold = 0.5 if args.fixed_threshold else best_threshold(y_val, prob_val)
        val_scores = evaluate(y_val, prob_val, threshold)
        train_scores = evaluate(y_train, predict(model, X_train), threshold)  # same threshold as validation
        val_loss = loss_fn(val_logits, torch.from_numpy(y_val).float().to(device)).item()
        val_css = val_scores["CSS"]
        if on_epoch:
            on_epoch(epoch, {
                "train_loss": np.mean(losses), "val_loss": val_loss,
                "train_CSS": train_scores["CSS"], "train_TSS": train_scores["TSS"], "train_HSS": train_scores["HSS"],
                "val_CSS": val_scores["CSS"], "val_TSS": val_scores["TSS"], "val_HSS": val_scores["HSS"],
                "val_precision": val_scores["precision"], "val_recall": val_scores["recall"],
                "val_F1": val_scores["F1"], "val_ROC-AUC": val_scores["ROC-AUC"],
            })

        if val_css > best_css:
            best_css, best_state, epochs_without_gain = val_css, copy.deepcopy(model.state_dict()), 0
        else:
            epochs_without_gain += 1
            if epochs_without_gain >= params["patience"]:
                break

    model.load_state_dict(best_state)
    return model, best_css


def sections(metrics):
    """train_loss to train/loss, so W&B shows train/ and val/ charts in separate sections."""
    return {key.replace("_", "/", 1): value for key, value in metrics.items()}


def train(name, X_train, y_train, X_val, y_val, X_test, y_test):
    run_name = f"{name} seed={RANDOM_SEED}" + (" threshold=0.5" if args.fixed_threshold else "")
    run = wandb.init(project=CONFIG["wandb_project"], group="lstm_training", name=run_name, config={
        **PARAMS,
        "sequence_length": X_train.shape[1],
        "seed": RANDOM_SEED,
        "fixed_threshold": args.fixed_threshold,
    })
    run.define_metric("epoch")
    run.define_metric("train/*", step_metric="epoch")
    run.define_metric("val/*", step_metric="epoch")

    history = []  # scores of every epoch

    def log(epoch, metrics):
        wandb.log({"epoch": epoch, **sections(metrics)})
        history.append({"epoch": epoch, **metrics})

    model, _ = fit(X_train, y_train, X_val, y_val, PARAMS, on_epoch=log, seed=RANDOM_SEED)
    if RANDOM_SEED == SEED and not args.fixed_threshold:
        torch.save(model.state_dict(), MODELS_DIR / f"{name}.pt")

    epochs_dir = RESULTS_DIR / FOLDER / "lstm_epochs"
    epochs_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(history).to_csv(epochs_dir / f"{name}.csv", index=False)

    best = max(history, key=lambda row: row["val_CSS"])
    epochs = {"best_epoch": best["epoch"], "epochs_run": len(history)}
    results = report(name, y_val, predict(model, X_val), y_test, predict(model, X_test),
                     tune_threshold=not args.fixed_threshold, folder=FOLDER)

    run.summary.update({"threshold": results["threshold"], **epochs, **sections(best)})
    wandb.log({f"test/{metric}": value for metric, value in results["test"].items()})
    wandb.log({"confusion_matrix": wandb.Image(str(CONFUSION_DIR / FOLDER / f"confusion_matrix_{name}.png"))})
    run.finish()


def hyperparameter_tuning(X_train, y_train, X_val, y_val, trials):
    """Bayesian search (W&B sweep) over the search space in the config, scored by validation CSS."""
    results = []

    def run_trial():
        with wandb.init(group="lstm_tuning") as run:
            params = {**PARAMS, **dict(run.config)}  # settings not in the search space come from the config
            run.name = (f"hidden={params['hidden_size']} layers={params['num_layers']} dropout={params['dropout']:.2f} "
                        f"lr={params['learning_rate']:.1e} wd={params['weight_decay']:.1e} batch={params['batch_size']} weight={params['pos_weight']:.1f}")

            def log(epoch, metrics):
                run.log({"epoch": epoch, **metrics})

            _, best_css = fit(X_train, y_train, X_val, y_val, params, on_epoch=log)
            run.log({"best_val_CSS": best_css})
            results.append({**dict(run.config), "best_val_CSS": best_css})

    CONFIG["sweep"]["parameters"]["pos_weight"]["max"] = calc_pos_weight(y_train)
    sweep_id = wandb.sweep(CONFIG["sweep"], project=CONFIG["wandb_project"])
    wandb.agent(sweep_id, function=run_trial, count=trials)
    save_hyp_tuning_results("lstm", results, "best_val_CSS")


def tuning_seed_check(X_train, y_train, X_val, y_val, seeds=(SEED, SEED + 1, SEED + 2)):
    """Before selecting the optimal hyperparameters, re-train the top 5 tuning trials with different seeds to see how much validation CSS changes by chance."""
    runs = []
    for rank, trial in enumerate(load_top_trials("lstm", "best_val_CSS"), start=1):
        for seed in seeds:
            _, css = fit(X_train, y_train, X_val, y_val, {**PARAMS, **trial}, seed=seed)
            runs.append({"trial": rank, **trial, "seed": seed, "best_val_CSS": css})
            print(f"trial {rank} seed {seed}: best val CSS={css:.4f}")
    save_seed_check_results("lstm", runs, "best_val_CSS")


(X_train, y_train), (X_val, y_val), (X_test, y_test) = load_standardized_splits()

if args.hyp_tuning:
    # Search on full ordered sequences
    hyperparameter_tuning(X_train, y_train, X_val, y_val, args.trials)
elif args.seed_check:
    tuning_seed_check(X_train, y_train, X_val, y_val)
else:
    # Latest measurement only (a sequence of length 1)
    train("lstm_last", X_train[:, -1:], y_train, X_val[:, -1:], y_val, X_test[:, -1:], y_test)

    # 12-hour history, order removed
    train("lstm_shuffled", shuffle_time(X_train), y_train, shuffle_time(X_val), y_val, shuffle_time(X_test), y_test)

    # 12-hour history, in order
    train("lstm_ordered", X_train, y_train, X_val, y_val, X_test, y_test)
