from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from src.utils.logger import get_logger

logger = get_logger("MODEL_BUILDER")

def build_model(algorithm='random_forest'):
    """
    Builds a model based on the selected algorithm.
    Options: 'random_forest', 'linear_regression'
    """
    if algorithm == 'random_forest':
        logger.info("Building Random Forest model...")
        model = RandomForestRegressor(n_estimators=250, random_state=42)
    
    elif algorithm == 'linear_regression':
        logger.info("Building Linear Regression model...")
        model = LinearRegression()
        
    else:
        raise ValueError(f"Algorithm {algorithm} is currently not supported.")
        
    return model