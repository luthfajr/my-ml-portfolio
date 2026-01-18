import pandas as pd
from src.utils.logger import get_logger

logger = get_logger("DATA_LOADER")

def load_data(file_path):
    try:
        logger.info(f"Loading data from {file_path}...")
        df = pd.read_csv(file_path)
        logger.info("Data loaded successfully.")
        return df
    except FileNotFoundError:
        logger.error(f"File not found: {file_path}")
        raise