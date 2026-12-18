import pandas as pd

from logger import get_logger

logger = get_logger(__name__)

def create_features(df):

    try:
        logger.info("Starting feature engineering")

        df = df.copy()

        # Total square footage
        df["TotalSF"] = (
            df["TotalBsmtSF"].fillna(0)
            +df["1stFlrSF"].fillna(0)
            +df["2ndFlrSF"].fillna(0))

        # Total bathrooms
        df["TotalBathrooms"] = (
            df["FullBath"].fillna(0)
            + 0.5 * df["HalfBath"].fillna(0)
            + df["BsmtFullBath"].fillna(0)
            + 0.5 * df["BsmtHalfBath"].fillna(0)
        )

        # House age at sale
        df["HouseAge"] = (
            df["YrSold"] - df["YearBuilt"]
        )

        # Years since remodeling
        df["RemodAge"] = (
            df["YrSold"] - df["YearRemodAdd"]
        )

        # Total porch area
        porch_columns = [
            "WoodDeckSF",
            "OpenPorchSF",
            "EnclosedPorch",
            "3SsnPorch",
            "ScreenPorch"
        ]

        df["TotalPorchSF"] = (
            df[porch_columns].fillna(0).sum(axis=1)
        )

        # Quality and living area interaction
        df["QualityLivingArea"] = (
            df["OverallQual"] * df["GrLivArea"]
        )

        # Garage and basement availability
        df["HasGarage"] = (
            df["GarageArea"].fillna(0) > 0
        ).astype(int)

        df["HasBasement"] = (
            df["TotalBsmtSF"].fillna(0) > 0
        ).astype(int)

        logger.info("Feature engineering completed")

        return df

    except Exception:
        logger.exception("Feature engineering failed")
        raise