from data_loader import DataLoader
from feature_engineering import create_features
from train import Model_Trainer
from predict import HousePricePredictor

from logger import get_logger

logger = get_logger(__name__)

def main():

    try:
        logger.info("House Price ML Pipeline Started")

        # Step 1: Load datasets
        loader = DataLoader()

        train_df, test_df = loader.load_data()

        # Step 2: Feature engineering
        train_df = create_features(train_df)

        test_df = create_features(test_df)

        # Step 3: Model training
        trainer = Model_Trainer()

        best_model, results = trainer.train_models(
            train_df
        )

        print("\nModel Comparison:")
        print(results)

        # Step 4: Generate predictions
        predictor = HousePricePredictor()

        submission = predictor.predict(test_df)

        print("\nSubmission Preview:")
        print(submission.head())

        logger.info("ML Pipeline Completed Successfully")

    except Exception:
        logger.exception("Pipeline execution failed")
        raise

if __name__ == "__main__":
    main()