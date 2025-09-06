import logging
from logging.handlers import RotatingFileHandler
import os
import time

base_dir = './logs/'
if not os.path.exists(base_dir):
    os.makedirs(base_dir)

# Priority:
# DEBUG <= INFO <= WARNING <= ERROR <= CRITICAL

# Avoid using os.remove(log_filename) in multiprocessing to have errors
def rename_old_log(file_path):
    if os.path.exists(file_path):
        base, extension = os.path.splitext(file_path)
        new_name = "{}_{}{}".format(base, int(time.time()), extension)
        os.rename(file_path, new_name)

def setup_client_logger(mainid):
    log_filename = os.path.join(base_dir, f'{mainid}_algorithm.log')
    error_filename = os.path.join(base_dir, f'{mainid}_error.log')
    logger = logging.getLogger(__name__)
    formatter = logging.Formatter('%(asctime)s || %(levelname)s || %(message)s')

    if not logger.handlers:  # Prevent logging from being duplicated in the output
        
        file_handler = RotatingFileHandler(log_filename, maxBytes=10*1024*1024, backupCount=5)
        file_handler.setLevel(logging.INFO) # Set the level to INFO or another level of your choice
        file_handler.setFormatter(formatter)
        file_handler.addFilter(lambda record: record.levelno <= logging.WARNING)

        error_file_handler = RotatingFileHandler(error_filename, maxBytes=10*1024*1024, backupCount=5) # For multiprocesing used
        error_file_handler.setLevel(logging.ERROR) # Capture ERROR and CRITICAL
        error_file_handler.setFormatter(formatter)

        # Create stream handler for console output
        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)
        console_handler.setFormatter(formatter)
        
        # Add handlers to the logger
        logger.addHandler(file_handler)
        logger.addHandler(error_file_handler)
        logger.addHandler(console_handler)

        # Set logger level to INFO to capture DEBUG and above
        logger.setLevel(logging.DEBUG)

    return logger

def setup_logging(log_filename=None, from_main=True, mainid=None):
    # basic config: no need to avoid duplicate cmd logging
    # logging.basicConfig(level=logging.INFO, format='%(asctime)s || %(levelname)s || %(message)s')

    if from_main:
        main_pid = os.getenv('MAIN_PID')
        if os.getpid() != int(main_pid):
            return

    # Create formatters
    logger = logging.getLogger()
    formatter = logging.Formatter('%(asctime)s || %(levelname)s || %(message)s')

    # upgrade matplotlib log to WARNING so that it won't show in DEBUG
    mpl_logger = logging.getLogger('matplotlib')
    mpl_logger.setLevel(logging.WARNING)

    # Create file handler for general logs (INFO to WARNING)
    if log_filename == None and mainid != None:
        log_filename = os.path.join(base_dir, f'{mainid}_algorithm.log')
        error_filename = os.path.join(base_dir, f'{mainid}_error.log')
    else:
        str = log_filename[:-4].split('/')
        file_element = str[-1].split('_')
        file_name = '_'.join(file_element[:3]) + '_error.log'
        error_filename = os.path.join(*str[:-1], file_name)
  
    # if os.path.exists(log_filename):
    #     os.remove(log_filename)
    rename_old_log(log_filename)
    # file_handler = logging.FileHandler(log_filename)
    file_handler = RotatingFileHandler(log_filename, maxBytes=50*1024*1024, backupCount=5) # For multiprocesing used
    file_handler.setLevel(logging.INFO)  # Capture INFO and WARNING
    file_handler.setFormatter(formatter)
      # Exclude ERROR and CRITICAL

    # Create file handler for error logs
    # if os.path.exists(error_filename):
    #     os.remove(error_filename)
    rename_old_log(error_filename)
    # error_file_handler = logging.FileHandler(error_filename)
    error_file_handler = RotatingFileHandler(error_filename, maxBytes=10*1024*1024, backupCount=5) # For multiprocesing used
    error_file_handler.setLevel(logging.ERROR) # Capture ERROR and CRITICAL
    error_file_handler.setFormatter(formatter)

    # # Create file handler for detailed logs (DEBUG)
    # details_filename = os.path.join(base_dir, 'details.log')
    # # if os.path.exists(details_filename):
    # #     os.remove(details_filename)
    # rename_old_log(details_filename)
    # # details_file_handler = logging.FileHandler(details_filename)
    # details_file_handler = RotatingFileHandler(details_filename, maxBytes=10*1024*1024, backupCount=5) # For multiprocesing used
    # details_file_handler.setLevel(logging.DEBUG)  # Set level to DEBUG or another level of your choice
    # #details_file_handler.setFormatter(formatter)
    # details_file_handler.addFilter(lambda record: record.levelno == logging.DEBUG)

    # Create stream handler for console output
    console_handler = logging.StreamHandler()
    console_handler.setLevel(logging.INFO)  # Capture INFO and above, including INFO, WARNING, ERROR & CRITICAL 
    console_handler.setFormatter(formatter)

    # Add handlers to the logger
    logger.addHandler(file_handler)
    logger.addHandler(error_file_handler)
    # logger.addHandler(details_file_handler)
    logger.addHandler(console_handler)

    # Set logger level to INFO to capture DEBUG and above
    logger.setLevel(logging.DEBUG)
