import difflib
import os
import pandas as pd
from collections import OrderedDict
import glob

def diff_str(first, second):
    firstlines = first.splitlines(keepends=True)
    secondlines = second.splitlines(keepends=True)
    if len(firstlines) == 1 and first.strip('\r\n') == first:
        firstlines = [first + '\n']
        secondlines = [second + '\n']
    return ''.join(difflib.unified_diff(firstlines, secondlines))


def mkdirs(paths):
    if isinstance(paths, list) and not isinstance(paths, str):
        for path in paths:
            mkdir(path)
    else:
        mkdir(paths)


def mkdir(path):
    if not os.path.exists(path):
        try:
            os.makedirs(path)
        except FileExistsError:
            pass


def load_data(dir_name, client_id, data_type):
    """Load data from a CSV file that matches the pattern *_{data_type}_{client_id}.csv."""
    # construct the file pattern
    file_pattern = f'datasets/{dir_name}/*_{data_type}_{client_id}.csv'
    # find files that match the pattern
    matching_files = glob.glob(file_pattern)
    
    if matching_files:
        # if files are found, load the first one
        file_path = matching_files[0]
        return pd.read_csv(file_path)
    else:
        print(f"No files found matching the pattern {file_pattern}")
        return None


def load_multi_data(dir_name):
    """
    Load multiple training and testing datasets for each client from the specified directory.

    Parameters:
    dir_name (str): Directory name where client datasets are stored.
    """
    train_data = OrderedDict()
    test_data = OrderedDict()

    dir_name = f'datasets/{dir_name}'

    # List all files and sort them to ensure consistent order
    files = [f for f in os.listdir(dir_name) if f.endswith('.csv')]
    files.sort(key=lambda x: (x.split('_')[1], int(x.split('_')[-1].split('.')[0])))

    for file_name in files:
        file_path = os.path.join(dir_name, file_name)
        client_id = int(file_name.split('_')[-1].split('.')[0])
        if "train" in file_name:
            train_data[client_id] = pd.read_csv(file_path)
        elif "test" in file_name:
            test_data[client_id] = pd.read_csv(file_path)

    return train_data, test_data


def rename_log_files(mainid):
    log_files = ['algorithm.log', 'error.log'] # , 'details.log'
    log_folder = 'logs'
    
    for log_file in log_files:
        original_path = os.path.join(log_folder, log_file)
        if os.path.exists(original_path):
            new_file_name = f"{mainid}_{os.path.splitext(log_file)[0]}{os.path.splitext(log_file)[1]}"
            new_path = os.path.join(log_folder, new_file_name)
            # check if the new file name already exists
            if os.path.exists(new_path):
                os.remove(new_path)
            os.rename(original_path, new_path)
        else:
            print(f"File {original_path} not found.")
