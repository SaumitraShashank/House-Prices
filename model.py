from sklearn.pipeline import Pipeline

from sklearn.linear_model import Ridge
from sklearn.ensemble import (
    RandomForestRegressor,
    ExtraTreesRegressor
)

from preprocessing import build_preprocessor

def get_models():

    models = {
        "Ridge": Ridge(
            alpha=10.0
        ),
        "Random Forest": RandomForestRegressor(
            n_estimators=300,
            max_depth=None,
            min_samples_split=2,
            random_state=42,
            n_jobs=-1
        ),
        "Extra Trees": ExtraTreesRegressor(
            n_estimators=300,
            random_state=42,
            n_jobs=-1
        )
    }
    try:
        from xgboost import XGBRegressor

        models["XGBoost"] = XGBRegressor(
            n_estimators=300,
            learning_rate=0.03,
            max_depth=3,
            subsample=0.8,
            colsample_bytree=0.8,
            objective="reg:squarederror",
            random_state=42,
            n_jobs=-1
        )

    except ImportError:
        print("XGBoost is not installed. Skipping.")

    return models

def create_pipeline(model):

    pipeline = Pipeline([
        (
            "preprocessor", build_preprocessor()
        ),
        (
            "regressor", model
        )
    ])

    return pipeline