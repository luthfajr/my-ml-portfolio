import pandas as pd
from sklearn.model_selection import train_test_split
from src.utils.logger import get_logger

logger = get_logger("PREPROCESSOR")

def preprocess_data(df):
    logger.info("Starting preprocessing...")
    
    # Select top 10 most important features + target
    features = [
        'OverallQual', 'GrLivArea', '2ndFlrSF', 'TotalBsmtSF', 'BsmtFinSF1', 
        '1stFlrSF', 'LotArea', 'GarageCars', 'YearBuilt', 'TotRmsAbvGrd', 
        'SalePrice'
    ]
    
    # Check if columns exist
    missing_cols = [col for col in features if col not in df.columns]
    if missing_cols:
        raise KeyError(f"Missing columns in dataset: {missing_cols}")

    df_clean = df[features].copy()
    
    # 2. Drop missing values
    initial_rows = len(df_clean)
    df_clean = df_clean.dropna()
    dropped_rows = initial_rows - len(df_clean)
    logger.info(f"Dropped {dropped_rows} rows with missing values.")

    # 3. Split into X (features) and y (target)
    X = df_clean.drop('SalePrice', axis=1)
    y = df_clean['SalePrice']

    # 4. Split into Train and Test sets
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
    
    logger.info("Preprocessing complete. Data split into Train/Test.")
    return X_train, X_test, y_train, y_test