import numpy as np

from sklearn.metrics import (
    mean_absolute_error,
    mean_squared_error,
    r2_score
)

def evaluate_model(y_true, y_pred_log):

     # Convert log predictions to original prices
     y_pred = np.expm1(y_pred_log)

     # Prevent invalid negative predictions
     y_pred =np.maximum(y_pred,0)

     # Competition metric
     rmsle= np.sqrt(
          mean_squared_error(
               np.log1p(y_true),
               np.log1p(y_pred)
          )
     )

     # Additional business metrics
     rmse=np.sqrt(
          mean_squared_error(y_true, y_pred)
     )

     mae = mean_absolute_error(
          y_true, y_pred
     )

     r2 = r2_score(
          y_true, y_pred
     )

     return {
          "RMSLE": rmsle,
          "RMSE": rmse,
          "MAE": mae,
          "R2": r2
     }