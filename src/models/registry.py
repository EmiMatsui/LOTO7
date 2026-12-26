from src.models.baselines import (BayesianFrequency, Frequency, Markov, RecencyFrequency,
                                  Uniform)
from src.models.neural import GRU, LSTM, MLP, Transformer
from src.models.tabular import SVM, ExtraTrees, LightGBM, Logistic, RandomForest, XGBoost

MODELS = {m.name: m for m in (
    Uniform, Frequency, RecencyFrequency, BayesianFrequency, Logistic, Markov,
    RandomForest, ExtraTrees, XGBoost, LightGBM, SVM, MLP, LSTM, GRU, Transformer)}
ENSEMBLES = {
    "equal_weight": "Equal-weight ensemble",
    "performance_weighted": "Performance-weighted ensemble",
    "rank_aggregation": "Rank-aggregation ensemble",
    "stacking": "Stacking ensemble",
    "diversity_aware": "Diversity-aware ensemble",
}
LABELS = {**{k: m.label for k, m in MODELS.items()}, **ENSEMBLES}
FAMILIES = {**{k: m.family for k, m in MODELS.items()},
            **{k: "Ensemble" for k in ENSEMBLES}}
