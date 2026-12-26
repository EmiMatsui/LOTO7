"""Feature-based classifiers: one row per (draw, number), shared across numbers.

Sharing one classifier gives about 37 times more rows than fitting a separate
model per number, which matters with only a few hundred draws.
"""
import warnings

import numpy as np
from sklearn.ensemble import ExtraTreesClassifier, RandomForestClassifier
from sklearn.kernel_approximation import Nystroem
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.svm import LinearSVC

from src.evaluation.probability import to_logit
from src.models.base import Model


# LightGBM names its columns internally, then warns that our arrays have no names.
warnings.filterwarnings("ignore", message="X does not have valid feature names")


def usable(ctx, idx):
    idx = np.asarray(idx)
    return idx[idx >= ctx.warmup]


class Tabular(Model):
    uses_features = True
    seeded = True

    def rows(self, ctx, idx):
        self.columns = list(ctx.columns)
        X = ctx.F[idx][:, :, self.columns].reshape(-1, len(self.columns))
        return X, ctx.Y[idx].reshape(-1)

    def fit(self, ctx, idx):
        X, y = self.rows(ctx, usable(ctx, idx))
        self.estimator = self.build().fit(X, y)
        return self

    def score_rows(self, X):
        return to_logit(self.estimator.predict_proba(X)[:, 1])

    def score(self, ctx, t):
        return self.score_rows(ctx.F[t][:, self.columns])


class Logistic(Tabular):
    name, label, family = "logistic_regression", "Logistic regression", "Statistical"

    @staticmethod
    def defaults():
        return {"C": 0.001}

    @staticmethod
    def space(trial):
        return {"C": trial.suggest_float("C", 1e-6, 1, log=True)}

    def build(self):
        return make_pipeline(StandardScaler(), LogisticRegression(max_iter=500, **self.params))


class Forest(Tabular):
    family = "Tree / kernel"

    @staticmethod
    def defaults():
        return {"max_depth": 4, "min_samples_leaf": 200, "max_features": 0.4}

    @staticmethod
    def space(trial):
        return {"max_depth": trial.suggest_int("max_depth", 2, 7),
                "min_samples_leaf": trial.suggest_int("min_samples_leaf", 30, 600, log=True),
                "max_features": trial.suggest_float("max_features", 0.15, 0.9)}

    def build(self):
        return self.estimator_class(n_estimators=150, n_jobs=1, random_state=self.seed,
                                    **self.params)


class RandomForest(Forest):
    name, label = "random_forest", "Random forest"
    estimator_class = RandomForestClassifier


class ExtraTrees(Forest):
    name, label = "extra_trees", "Extra trees"
    estimator_class = ExtraTreesClassifier


class XGBoost(Tabular):
    name, label, family = "xgboost", "XGBoost", "Tree / kernel"

    @staticmethod
    def defaults():
        return {"n_estimators": 60, "learning_rate": 0.03, "max_depth": 2,
                "min_child_weight": 50.0, "reg_lambda": 10.0}

    @staticmethod
    def space(trial):
        return {"n_estimators": trial.suggest_int("n_estimators", 10, 200, log=True),
                "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
                "max_depth": trial.suggest_int("max_depth", 1, 4),
                "min_child_weight": trial.suggest_float("min_child_weight", 5, 200, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1, 200, log=True)}

    def build(self):
        from xgboost import XGBClassifier
        return XGBClassifier(subsample=0.8, colsample_bytree=0.7, tree_method="hist",
                             n_jobs=1, random_state=self.seed, **self.params)


class LightGBM(Tabular):
    name, label, family = "lightgbm", "LightGBM", "Tree / kernel"

    @staticmethod
    def defaults():
        return {"n_estimators": 60, "learning_rate": 0.03, "num_leaves": 4,
                "min_child_samples": 200, "reg_lambda": 10.0}

    @staticmethod
    def space(trial):
        return {"n_estimators": trial.suggest_int("n_estimators", 10, 200, log=True),
                "learning_rate": trial.suggest_float("learning_rate", 0.005, 0.1, log=True),
                "num_leaves": trial.suggest_int("num_leaves", 2, 15),
                "min_child_samples": trial.suggest_int("min_child_samples", 30, 800, log=True),
                "reg_lambda": trial.suggest_float("reg_lambda", 1, 200, log=True)}

    def build(self):
        from lightgbm import LGBMClassifier
        return LGBMClassifier(subsample=0.8, subsample_freq=1, colsample_bytree=0.7,
                              n_jobs=1, random_state=self.seed, deterministic=True,
                              force_row_wise=True, verbose=-1, **self.params)


class SVM(Tabular):
    """RBF-kernel SVM using the Nystroem approximation.

    An exact kernel SVM scales quadratically with the ~20,000 rows. Margins are
    turned into log-odds by a logistic fit on the last 15% of training draws,
    which the SVM itself does not see.
    """
    name, label, family = "svm", "Support vector machine", "Tree / kernel"

    @staticmethod
    def defaults():
        return {"C": 0.001, "gamma": 0.01}

    @staticmethod
    def space(trial):
        return {"C": trial.suggest_float("C", 1e-5, 0.1, log=True),
                "gamma": trial.suggest_float("gamma", 0.001, 0.2, log=True)}

    def fit(self, ctx, idx):
        idx = np.sort(usable(ctx, idx))
        cut = int(len(idx) * 0.85)
        X, y = self.rows(ctx, idx[:cut])
        self.estimator = make_pipeline(
            StandardScaler(),
            Nystroem(gamma=self.params["gamma"], n_components=100, random_state=self.seed),
            LinearSVC(C=self.params["C"], class_weight="balanced", dual=False)).fit(X, y)
        X_late, y_late = self.rows(ctx, idx[cut:])
        margin = self.estimator.decision_function(X_late)
        self.scale = float(margin.std()) or 1.0
        platt = LogisticRegression().fit(margin[:, None] / self.scale, y_late)
        # A negative slope would invert the SVM; keep its order, with ~no confidence.
        self.slope = max(float(platt.coef_[0, 0]), 1e-3) / self.scale
        return self

    def score_rows(self, X):
        return self.slope * self.estimator.decision_function(X)
