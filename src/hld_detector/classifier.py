"""Optuna-tuned XGBoost aggregation for the four HLD likelihood ratios."""

from __future__ import annotations

import joblib
import logging
import numpy as np
import optuna
import xgboost as xgb
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import StratifiedKFold, train_test_split
from sklearn.preprocessing import StandardScaler

MACHINE_LABEL = 1
LOGGER = logging.getLogger(__name__)


def _machine_probability(model: xgb.XGBClassifier, features: np.ndarray) -> np.ndarray:
    """Predict through DMatrix so CUDA boosters do not use CPU inplace prediction."""
    return model.get_booster().predict(xgb.DMatrix(features))


def tune_xgboost(features: np.ndarray, labels: np.ndarray, device: str, trials: int,
                  folds: int, seed: int):
    positive = float((labels == MACHINE_LABEL).sum())
    negative = float(len(labels) - positive)
    class_weight = negative / (positive + 1e-6)
    smallest_class = int(min(positive, negative))
    if smallest_class < 2:
        raise ValueError("classifier training requires at least two examples per class")
    splitter = StratifiedKFold(n_splits=min(folds, smallest_class), shuffle=True,
                              random_state=seed)

    def objective(trial: optuna.Trial) -> float:
        params = {
            "objective": "binary:logistic", "eval_metric": "auc", "device": device,
            "tree_method": "hist", "n_jobs": -1, "random_state": seed,
            "scale_pos_weight": class_weight, "early_stopping_rounds": 30,
            "n_estimators": trial.suggest_int("n_estimators", 400, 1200),
            "learning_rate": trial.suggest_float("learning_rate", 1e-3, 0.15, log=True),
            "max_depth": trial.suggest_int("max_depth", 4, 10),
            "min_child_weight": trial.suggest_float("min_child_weight", 0.1, 8.0, log=True),
            "gamma": trial.suggest_float("gamma", 0.0, 5.0),
            "subsample": trial.suggest_float("subsample", 0.6, 1.0),
            "colsample_bytree": trial.suggest_float("colsample_bytree", 0.6, 1.0),
            "reg_alpha": trial.suggest_float("reg_alpha", 1e-8, 1.0, log=True),
            "reg_lambda": trial.suggest_float("reg_lambda", 1e-8, 5.0, log=True),
            "max_delta_step": trial.suggest_float("max_delta_step", 0.0, 4.0),
        }
        scores = []
        for train_indices, validation_indices in splitter.split(features, labels):
            model = xgb.XGBClassifier(**params)
            model.fit(features[train_indices], labels[train_indices],
                      eval_set=[(features[validation_indices], labels[validation_indices])], verbose=False)
            probability = _machine_probability(model, features[validation_indices])
            scores.append(roc_auc_score(labels[validation_indices], probability))
        return float(np.mean(scores))

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    LOGGER.info("Tuning XGBoost with %d Optuna trials and %d-fold CV",
                trials, splitter.n_splits)
    study = optuna.create_study(direction="maximize", sampler=optuna.samplers.TPESampler(seed=seed))
    study.optimize(objective, n_trials=trials, show_progress_bar=True)
    LOGGER.info("Optuna tuning complete: best CV AUROC=%.6f", study.best_value)
    params = dict(study.best_params, objective="binary:logistic", eval_metric="auc", device=device,
                  tree_method="hist", n_jobs=-1, random_state=seed, scale_pos_weight=class_weight,
                  early_stopping_rounds=30)
    validation_size = min(max(2, int(np.ceil(len(labels) * 0.12))), len(labels) - 2)
    train_x, validation_x, train_y, validation_y = train_test_split(
        features, labels, test_size=validation_size, random_state=seed, stratify=labels)
    model = xgb.XGBClassifier(**params)
    model.fit(train_x, train_y, eval_set=[(validation_x, validation_y)], verbose=False)
    return model


class HLDClassifier:
    def __init__(self) -> None:
        self.scaler = StandardScaler()
        self.model = None
        self.feature_names: list[str] = []

    def fit(self, features: np.ndarray, labels: np.ndarray, names: list[str], device: str,
            trials: int, folds: int, seed: int) -> float:
        self.feature_names = names
        scaled = self.scaler.fit_transform(features)
        self.model = tune_xgboost(scaled, labels, device, trials, folds, seed)
        probabilities = _machine_probability(self.model, scaled)
        return float(roc_auc_score(labels, probabilities))

    def predict(self, features: np.ndarray) -> np.ndarray:
        scaled = self.scaler.transform(features)
        return _machine_probability(self.model, scaled)

    def save(self, path: str) -> None:
        joblib.dump({"model": self.model, "scaler": self.scaler, "feature_names": self.feature_names}, path)

    def load(self, path: str) -> None:
        data = joblib.load(path)
        self.model, self.scaler, self.feature_names = data["model"], data["scaler"], data["feature_names"]
