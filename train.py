import numpy as np
import pandas as pd
import joblib

from sklearn.model_selection import train_test_split

from config import (
    TARGET,
    ID_COLUMN,
    RANDOM_STATE,
    TEST_SIZE,
    MODEL_PATH,
    RESULT_PATH,
    ARTIFACT_DIR
)

from model import get_models, create_pipeline
from evaluation import evaluate_model
from logger import get_logger

logger = get_logger(__name__)

class Model_Trainer():
    def __init__(self):
        self.models = get_models()

    def train_models(self, train_df):
        try:
            logger.info("Starting model training")

            # Separate features and target
            X = train_df.drop(
                columns=[TARGET, ID_COLUMN]
            )

            y = np.log1p(train_df[TARGET])

            # Train validation split
            X_train, X_val, y_train, y_val = (
                train_test_split(
                    X,
                    y,
                    test_size=TEST_SIZE,
                    random_state=RANDOM_STATE
                )
            )
            results = []
            trained_models = {}

            # Train multiple algorithms
            for name, algorithm in self.models.items():

                logger.info(f"Training {name}")

                pipeline = create_pipeline(algorithm)

                pipeline.fit(X_train, y_train)

                predictions_log = pipeline.predict(X_val)

                metrics = evaluate_model(
                    np.expm1(y_val),
                    predictions_log
                )

                results.append({
                    "Model": name,
                    **metrics
                })

                trained_models[name] = pipeline

                logger.info(
                    f"{name} RMSLE: {metrics['RMSLE']:.5f}"
                )

            # Compare model results
            results_df = pd.DataFrame(results)

            results_df = results_df.sort_values(
                by="RMSLE"
            )

            ARTIFACT_DIR.mkdir(
                parents=True,
                exist_ok=True
            )

            results_df.to_csv(
                RESULT_PATH,
                index=False
            )

            # Select best model
            best_model_name = results_df.iloc[0]["Model"]

            logger.info(
                f"Best model: {best_model_name}"
            )

            # Refit best model on complete dataset
            best_model = create_pipeline(
                self.models[best_model_name]
            )

            best_model.fit(X, y)

            # Save model
            joblib.dump(
                best_model,
                MODEL_PATH
            )

            logger.info("Best model saved successfully")

            return best_model, results_df

        except Exception:
            logger.exception("Model training failed")
            raise