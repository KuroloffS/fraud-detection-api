"""The model: one scikit-learn Pipeline = features + encoding + XGBoost."""

from __future__ import annotations

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder
from xgboost import XGBClassifier

from fraud.features import (
    CATEGORICAL_FEATURES,
    CATEGORIES,
    GENDERS,
    NUMERIC_FEATURES,
    build_features,
)


def build_pipeline(
    scale_pos_weight: float = 1.0,
    n_estimators: int = 400,
    max_depth: int = 6,
    learning_rate: float = 0.08,
    seed: int = 42,
) -> Pipeline:
    """Build an untrained pipeline.

    `scale_pos_weight` (negatives / positives) tells XGBoost to pay more attention to the
    rare fraud class. Probabilities are then not calibrated, which is fine: we choose the
    decision threshold on a validation set instead of using 0.5.
    """
    encoder = ColumnTransformer(
        transformers=[
            (
                "categorical",
                OneHotEncoder(categories=[CATEGORIES, GENDERS], handle_unknown="ignore"),
                CATEGORICAL_FEATURES,
            ),
            ("numeric", "passthrough", NUMERIC_FEATURES),
        ]
    )
    classifier = XGBClassifier(
        n_estimators=n_estimators,
        max_depth=max_depth,
        learning_rate=learning_rate,
        subsample=0.8,
        colsample_bytree=0.8,
        min_child_weight=2,
        scale_pos_weight=scale_pos_weight,
        eval_metric="aucpr",
        tree_method="hist",
        n_jobs=-1,
        random_state=seed,
    )
    return Pipeline(
        steps=[
            ("features", FunctionTransformer(build_features)),
            ("encode", encoder),
            ("model", classifier),
        ]
    )
