import pandas as pd

from config import TRAIN_PATH, TEST_PATH, TARGET
from logger import get_logger

logger = get_logger(__name__)

class DataLoader:

    def load_data(self):

        try:
            logger.info("Loading training and testing datasets")

            train_df = pd.read_csv(TRAIN_PATH)
            test_df = pd.read_csv(TEST_PATH)

            if TARGET not in train_df.columns:
                raise ValueError(
                    f"Target column {TARGET} not found"
                )

            if "Id" not in train_df.columns:
                raise ValueError("Id column missing")

            logger.info(
                f"Training shape: {train_df.shape}"
            )

            logger.info(
                f"Test shape: {test_df.shape}"
            )

            return train_df, test_df

        except FileNotFoundError:
            logger.exception("Dataset file not found")
            raise

        except Exception:
            logger.exception("Error loading dataset")
            raise