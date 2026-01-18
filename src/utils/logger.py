import logging

def get_logger(name):
    # Create a custom logger
    logger = logging.getLogger(name)
    
    # Set level to INFO (it will print everything important)
    logger.setLevel(logging.INFO)
    
    # Create handlers (print to console)
    c_handler = logging.StreamHandler()
    
    # Create text formatters
    c_format = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
    c_handler.setFormatter(c_format)
    
    # Add handler to logger
    if not logger.handlers:
        logger.addHandler(c_handler)
        
    return logger