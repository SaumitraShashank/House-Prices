
import joblib
import pandas as pd
import numpy as np

from config import (
    MODEL_PATH,
    SUBMISSION_PATH,
    ID_COLUMN,
    ARTIFACT_DIR
)

from logger import get_logger

logger = get_logger(__name__)


class HousePricePredictor:

    def __init__(self):

        try:
            self.model = joblib.load(MODEL_PATH)

            logger.info("Model loaded successfully")

        except FileNotFoundError:
            logger.exception("Saved model not found")
            raise

    def predict(self, test_df):

        try:
            logger.info("Generating predictions")

            # Preserve IDs
            test_ids = test_df[ID_COLUMN].copy()

            # Remove identifier
            X_test = test_df.drop(
                columns=[ID_COLUMN]
            )

            # Generate log predictions
            predictions_log = self.model.predict(
                X_test
            )

            # Reverse log transformation
            predictions = np.expm1(
                predictions_log
            )

            predictions = np.maximum(
                predictions, 0
            )

            # Create submission
            submission = pd.DataFrame({
                ID_COLUMN: test_ids,
                "SalePrice": predictions
            })

            ARTIFACT_DIR.mkdir(
                parents=True,
                exist_ok=True
            )

            submission.to_csv(
                SUBMISSION_PATH,
                index=False
            )

            logger.info(
                f"Submission saved: {SUBMISSION_PATH}"
            )

            return submission

        except Exception:
            logger.exception("Prediction failed")
            raise
