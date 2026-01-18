import joblib
import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from src.utils.logger import get_logger

logger = get_logger("TRAINER")

def train_and_save(X_train, X_test, y_train, y_test, model, filename='model_house_prices.pkl'):
    logger.info("Training started...")
    
    # Train the model
    model.fit(X_train, y_train)
    
    # Make predictions on test data and evaluate
    predictions = model.predict(X_test)
    
    mae = mean_absolute_error(y_test, predictions)
    mse = mean_squared_error(y_test, predictions)
    rmse = np.sqrt(mse)
    r2 = r2_score(y_test, predictions)

    # Log the evaluation metrics
    logger.info("------------------------------------------------")
    logger.info("Training complete. Model performance evaluation:")
    logger.info(f"Mean Absolute Error (MAE): ${mae:,.2f}")
    logger.info(f"Root Mean Squared Error (RMSE): ${rmse:,.2f}")
    logger.info(f"R² Score (Accuracy): {r2:.3f}")
    logger.info("------------------------------------------------")

    # Save the model
    logger.info(f"Saving model to {filename}...")
    joblib.dump(model, filename)
    logger.info("Model saved successfully!")