from sklearn.compose import ColumnTransformer, make_column_selector
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import (
    StandardScaler,
    OneHotEncoder
)

def build_preprocessor():

    numerical_pipeline = Pipeline([
        (
            "imputer", SimpleImputer(strategy="median")
        ),
        (
            "scaler", StandardScaler()
        )
    ])

    categorical_pipeline = Pipeline([
        (
            "imputer", SimpleImputer(strategy="constant", fill_value="Missing")
        ),
        (
            "encoder", OneHotEncoder(handle_unknown="ignore", sparse_output=True)
        )
    ])

    preprocessor = ColumnTransformer(
        transformers=[
            (
                "numerical", 
                numerical_pipeline, 
                make_column_selector(
                    dtype_include="number"
                    )
                ),
            (
                "categorical", 
                categorical_pipeline,
                make_column_selector(
                    dtype_include="object"
                    )
                )
        ],
        remainder="drop"
    )

    return preprocessor