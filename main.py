# Import all the parts we built
from src.data.data_loader import load_data
from src.data.data_preprocessor import preprocess_data
from src.models.model import build_model
from src.models.trainer import train_and_save
from sklearn.model_selection import learning_curve
import numpy as np
import pandas as pd

def generate_learning_curve_data(model, X, y, filename):
    print(f"Generating Learning Curve for {filename} (This takes time)...")
    
    # Calculate learning curve
    train_sizes, train_scores, test_scores = learning_curve(
        model, X, y, cv=5, scoring='neg_mean_absolute_error', n_jobs=-1,
        train_sizes=np.linspace(0.1, 1.0, 5)
    )
    
    # Convert negative MAE to positive
    train_scores_mean = -np.mean(train_scores, axis=1)
    test_scores_mean = -np.mean(test_scores, axis=1)
    
    # Save to DataFrame
    lc_df = pd.DataFrame({
        'Training_Size': train_sizes,
        'Training_Error': train_scores_mean,
        'Validation_Error': test_scores_mean
    })
    
    lc_df.to_csv(filename, index=False)
    print(f"Success! '{filename}' created.")

def main():
    # 1. Load data
    df = load_data('train.csv')
    
    # 2. Clean and split data
    X_train, X_test, y_train, y_test = preprocess_data(df)
    
    # ----------------------------------------
    # 3. Train Model A: Random Forest
    # ----------------------------------------
    print("\n--- Training Random Forest ---")
    model_rf = build_model(algorithm='random_forest')

    generate_learning_curve_data(model_rf, X_train, y_train, "lc_rf.csv")
    
    # Train and save model
    train_and_save(X_train, X_test, y_train, y_test, model_rf, filename='model_rf.pkl')

    # ----------------------------------------
    # 4. Train Model B: Linear Regression
    # ----------------------------------------
    print("\n--- Training Linear Regression ---")
    model_lr = build_model(algorithm='linear_regression')

    generate_learning_curve_data(model_lr, X_train, y_train, "lc_lr.csv")

    # We save it as 'model_lr.pkl'
    train_and_save(X_train, X_test, y_train, y_test, model_lr, filename='model_lr.pkl')

    # 5. Save test set for later evaluation in app.py
    print("Saving test data...")
    test_data = X_test.copy()
    test_data['Actual_Price'] = y_test
    test_data.to_csv("test_data.csv", index=False)
    print("Success! 'test_data.csv' created.")

if __name__ == "__main__":
    main()