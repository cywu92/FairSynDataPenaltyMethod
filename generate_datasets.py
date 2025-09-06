import logging
import pandas as pd
import numpy as np
import os
import time
from datetime import datetime
from sklearn.utils import shuffle
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
import matplotlib.ticker as mticker
#-------------------------
from utils import utils
from utils import loggingConfig
from mydatasets.DatasetFactory import get_raw_dataset
from mycodes.datasetsPreprocess import scale_data, detect_outliers, preprocess_data

# Set a global random seed for reproducibility
RANDOM_SEED = 42 #48, 42
np.random.seed(RANDOM_SEED)

# config: multi-client
alpha = None # if split heteogeneous dataset: alpha = 5, 2, 1
number_of_clients = 2
client_dr_ratio = [0.5, 0.5] # 0.6:0.4, 0.8:0.2, 0.25, 0.25, 0.25, 0.25, 1/3, 1/3, 1/3, 0.5, 0.5
if number_of_clients == 1:
    client_dr_ratio = [1]
if number_of_clients != len(client_dr_ratio):
    raise ValueError("[generate_datasets.py] The number of clients should be equal to the length of client_cnt_ratio.")
if sum(client_dr_ratio) != 1:
    raise ValueError("[generate_datasets.py] The sum of client_cnt_ratio should be 1.")

client_data_counts = [
    {(1, 1): 10074, (1, 0): 714, (0, 1): 845, (0, 0): 266},  # Client 1
    {(1, 1): 6040, (1, 0): 663, (0, 1): 1546, (0, 0): 650}   # Client 2
]

# config
bPlotData = True
date_str = datetime.now().strftime('%Y%m%d')
time_str = datetime.now().strftime('%H%M%S')
base_dir = f'./datasets/{date_str}_{time_str}_{number_of_clients}'
utils.mkdir(base_dir)
dataset_name = 'law' # law, dutch
log_filename = f'{dataset_name}_{date_str}_{number_of_clients}.log'
test_size=0.2
bScaleData = True
scaling_method = 'robust' # 'minmax', 'standard', 'robust'

num_samples=[2000, 6000]
pos_proportions=[0.6, 0.8]
neg_proportions=[0.4, 0.2]

# Set up logging
# logging.basicConfig(filename='algorithm.log', level=logging.INFO, format='%(asctime)s - %(message)s')
loggingConfig.setup_logging(os.path.join(base_dir, log_filename), from_main=False)
logger = logging.getLogger(__name__)

def get_dataset_property(dataset_combs, df):

    # Create a dictionary to store the filtered DataFrames
    dfs = {}

    for idx, comb in enumerate(dataset_combs):
        # comb is like {'race': [1, ['White'], 'White'], 'pass_bar': [1, 1.0, 'pass']}
        # Initialize a boolean series with all True values
        combined_conditions = pd.Series([True] * len(df), index=df.index)

        # Iterate over each key, value pair in the combination
        for key, value in comb.items():
            # Check if the value is a list, and if so, extract the single value
            compare_value = value[1] if not isinstance(value[1], list) else value[1][0]

            # Apply the condition to the combined_conditions
            combined_conditions &= (df[key] == compare_value)

        # Filter the dataset using the combined conditions
        df_filtered = df[combined_conditions]

        # Define a tuple key for the filtered DataFrame
        df_key = tuple([value[0] for value in comb.values()])
        dfs[df_key] = df_filtered

    return dfs

def log_dataset_statistics(dfs, dataset_type):
    total_rows = sum(len(df) for df in dfs.values())
    # Check the number of rows in each DataFrame
    logger.info(f"The DataFrame '(sensitive attr, label)' of {dataset_type} count as below (total: {total_rows}):")  
    for df_key, dataframe in dfs.items():
        data_count = len(dataframe)
        logger.info(f"The DataFrame '{df_key}' has {data_count} rows; % of total: {data_count/total_rows*100:.2f}%.") 

def one_client_given_ratio(dataset, dfs, num_samples, pos_proportions, neg_proportions):
    logger.info(f"Split dataset to specific given ratio.")
    # Log the settings
    logger.info(f"{dataset_name}.csv has {len(dataset.df)} rows.")
    logger.info(f"Numbers of data sample are {num_samples} for each sensitive attribute group.")
    logger.info(f"Numbers of positive label(1) are {pos_proportions} for each sensitive attribute group.")
    logger.info(f"Numbers of negative label(0) are {neg_proportions} for each sensitive attribute group.")
    # Check for requested sizes and raise an error if not enough data is available
    # Sample and combine data for new dataset
    df_combined = pd.DataFrame()
    for idx, (sens_attr, label) in enumerate(dfs):
        proportion = pos_proportions[sens_attr] if label == 1 else neg_proportions[sens_attr]
        requested_size = num_samples[sens_attr] * proportion
        if len(dfs[(sens_attr, label)]) < requested_size:
            logger.error(f"Not enough data for group (sensitive_attribute={sens_attr}, label={label}).")
            raise ValueError(f"Not enough data for group (sensitive_attribute={sens_attr}, label={label}).")
        else:
            df_sampled = dfs[(sens_attr, label)].sample(n=int(requested_size), random_state=RANDOM_SEED)
            df_combined = pd.concat([df_combined, df_sampled])

    # Shuffle combined dataset
    df_combined = shuffle(df_combined, random_state=RANDOM_SEED)

    return df_combined

def split_dataset_for_clients(dataset, client_dr_ratio):
    # Calculate the number of samples per client based on the distribution ratio
    total_samples = len(dataset)
    client_samples = [int(ratio * total_samples) for ratio in client_dr_ratio]
    client_samples[-1] = total_samples - sum(client_samples[:-1])  # Adjust the last element to make sum correct

    # Split the dataset according to the calculated indices
    start_idx = 0
    client_datasets = []
    for samples in client_samples:
        end_idx = start_idx + samples
        client_datasets.append(dataset.iloc[start_idx:end_idx])
        start_idx = end_idx
    return client_datasets

def plot_all_bar_chart(dataset, client_datasets, dataset_name):
    num_clients = len(client_datasets)
    categories = ['S=1, Y=1', 'S=1, Y=-1', 'S=0, Y=1', 'S=0, Y=-1']
    colors = ['dodgerblue', 'lightblue', 'indianred', 'pink']

    sensitive_col = list(dataset.combs[0].keys())[0]  # eg: 'race'
    label_col = list(dataset.combs[0].keys())[1]  # eg: 'pass_bar'

    # calculate the data for each category
    data = {category: [] for category in categories}
    for client_data in client_datasets:
        # S=1, Y=1
        data['S=1, Y=1'].append(len(client_data[
            (client_data[sensitive_col] == dataset.combs[0][sensitive_col][-1]) & 
            (client_data[label_col] == dataset.combs[0][label_col][1])
        ]))
        # S=1, Y=-1
        data['S=1, Y=-1'].append(len(client_data[
            (client_data[sensitive_col] == dataset.combs[1][sensitive_col][-1]) & 
            (client_data[label_col] == dataset.combs[1][label_col][1])
        ]))
        # S=0, Y=1
        data['S=0, Y=1'].append(len(client_data[
            (client_data[sensitive_col] == dataset.combs[2][sensitive_col][-1]) & 
            (client_data[label_col] == dataset.combs[2][label_col][1])
        ]))
        # S=0, Y=-1
        data['S=0, Y=-1'].append(len(client_data[
            (client_data[sensitive_col] == dataset.combs[3][sensitive_col][-1]) & 
            (client_data[label_col] == dataset.combs[3][label_col][1])
        ]))

    # plot bar chart
    fig, ax = plt.subplots(figsize=(8, 6))
    bottom = np.zeros(num_clients)

    for category, color in zip(categories, colors):
        ax.bar(range(1, num_clients + 1), data[category], bottom=bottom, label=category, color=color)
        bottom += np.array(data[category])

    ax.set_xlabel('Client', fontsize=18)
    ax.set_ylabel('Count', fontsize=18)
    ax.yaxis.set_major_formatter(mticker.FuncFormatter(lambda x, pos: f'{int(x/1000)}k'))
    str_title = f'{dataset_name} - data distribution for {num_clients} clients, $\\alpha$ = {alpha}' if alpha is not None else f'{dataset_name} - data distribution for {num_clients} clients'
    # str_title = f'Law Dataset'
    ax.set_title(str_title, fontsize=20)
    ax.legend(fontsize=14, loc='lower right') # 'upper right'
    ax.set_xticks(range(1, num_clients + 1))
    ax.tick_params(axis='both', labelsize=14)

    # save the plot
    filename = f"{dataset_name}_all_clients_bar_a{alpha}.png" if alpha is not None else f"{dataset_name}_all_clients_bar.png"
    save_path = os.path.join(base_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Bar chart for all clients saved to {save_path}.")

def plot_client_pie_chart(dataset, client_data, dataset_name, client_idx):

    sensitive_col = list(dataset.combs[0].keys())[0]  # eg: 'race'
    label_col = list(dataset.combs[0].keys())[1]  # eg: 'pass_bar'

    # calculate the data for each category
    categories = {
        'S=1, Y=1': len(client_data[
            (client_data[sensitive_col] == dataset.combs[0][sensitive_col][-1]) & 
            (client_data[label_col] == dataset.combs[0][label_col][1])
        ]),
        'S=1, Y=-1': len(client_data[
            (client_data[sensitive_col] == dataset.combs[1][sensitive_col][-1]) & 
            (client_data[label_col] == dataset.combs[1][label_col][1])
        ]),
        'S=0, Y=1': len(client_data[
            (client_data[sensitive_col] == dataset.combs[2][sensitive_col][-1]) & 
            (client_data[label_col] == dataset.combs[2][label_col][1])
        ]),
        'S=0, Y=-1': len(client_data[
            (client_data[sensitive_col] == dataset.combs[3][sensitive_col][-1]) & 
            (client_data[label_col] == dataset.combs[3][label_col][1])
        ]),
    }

    # prepare data for pie chart
    labels = list(categories.keys())
    sizes = list(categories.values())
    colors = ['dodgerblue', 'lightblue', 'indianred', 'pink']
    # explode = (0.05, 0.05, 0.05, 0.05)  # separate the slices
    explode = [0] * len(labels)

    # filter out categories with zero size
    labels = [label for label, size in zip(labels, sizes) if size > 0]
    sizes = [size for size in sizes if size > 0]
    colors = [color for color, size in zip(colors, sizes) if size > 0]
    explode = [explode[i] for i, size in enumerate(sizes) if size > 0]

    if not sizes:
        logger.warning(f"Client {client_idx} has no data to plot pie chart.")
        return

    # plot pie chart
    plt.figure(figsize=(8, 6))
    patches, texts, autotexts = plt.pie(
        sizes, explode=explode, colors=colors, #, labels=labels
        autopct='%1.1f%%', shadow=False, startangle=140
    )

    for text in texts:
        text.set_fontsize(16)
    for autotext in autotexts:
        autotext.set_fontsize(16)

    plt.legend(labels, loc='lower right', bbox_to_anchor=(1.1, 0.02), fontsize=14)

    plt.axis('equal')  # ensure the pie is drawn as a circle
    str_title = f'{dataset_name} - data distribution for Client {client_idx}, $\\alpha$ = {alpha}' if alpha is not None else f'{dataset_name} - data distribution for Client {client_idx}'
    plt.title(str_title, fontsize=18)

    # save the plot
    filename = f"{dataset_name}_client_{client_idx}_pie_a{alpha}.png" if alpha is not None else f"{dataset_name}_client_{client_idx}_pie.png"
    save_path = os.path.join(base_dir, filename)
    plt.savefig(save_path, dpi=300, bbox_inches='tight')
    plt.close()
    logger.info(f"Pie chart for Client {client_idx} saved to {save_path}.")

def process_datasets_for_clients(dataset, client_datasets):
    client_train_datas = []
    client_test_datas = []
    logger.info(f"Split {test_size*100}% of the raw dataset as test sets for each client.")
    if bScaleData:
        logger.info(f"Client data scaled using {scaling_method.upper()} method.")
    
    if bPlotData:
        plot_all_bar_chart(dataset, client_datasets, dataset_name)

    for i, client_data in enumerate(client_datasets, start=1):

        if bPlotData:
            plot_client_pie_chart(dataset, client_data, dataset_name, i)

        train_filename = f"{dataset_name}_{date_str}_train_{i}.csv"
        test_filename = f"{dataset_name}_{date_str}_test_{i}.csv"
        
        # Split into train and test datasets
        df_train, df_test = train_test_split(client_data, test_size=test_size, random_state=RANDOM_SEED)
        
        # Detect and remove outliers from train data
        X_train = df_train.iloc[:, :-1]
        y_train = df_train.iloc[:, -1]
        outlier = detect_outliers(X_train)
        logger.info(f"Outliers detected for client {i}: {outlier}")

        # Scale the data if enabled
        if bScaleData:
            X_test = df_test.iloc[:, :-1]
            y_test = df_test.iloc[:, -1]
            X_train, X_test = scale_data(X_train, X_test, dataset_name, scaling_method)
            df_train = pd.concat([X_train, y_train], axis=1)
            df_test = pd.concat([X_test, y_test], axis=1)

        # Log the process
        logger.info(f"Client {i} data statistics:")
        dfs = get_dataset_property(dataset.combs, df_train)
        log_dataset_statistics(dfs, train_filename)

        dfs = get_dataset_property(dataset.combs, df_test)
        log_dataset_statistics(dfs, test_filename)

        # Save the datasets to files
        train_path = os.path.join(base_dir, train_filename)
        test_path = os.path.join(base_dir, test_filename)
        df_train = preprocess_data(df_train, dataset_name) # sensitive attribute {1,0} and label {-1,1}
        df_test = preprocess_data(df_test, dataset_name)
        df_train.to_csv(train_path, index=False)
        df_test.to_csv(test_path, index=False)

        logger.info(f"Client {i}: Train dataset saved to {train_path}.")
        logger.info(f"Client {i}: Test dataset saved to {test_path}.")
        
        # Append tuple of DataFrames to the return list
        client_train_datas.append(df_train)
        client_test_datas.append(df_test)
        
    return client_train_datas, client_test_datas

def split_client_hetero_given_alpha(dataset, dfs, alpha, number_of_clients):
    # Log the settings
    logger.info(f"Splitting {number_of_clients} clients with heterogenous data.")
    logger.info(f"Using alpha={alpha} for Dirichlet distribution.")

    # Ensure the random seed is set
    np.random.seed(RANDOM_SEED)
    dataset.df = shuffle(dataset.df, random_state=RANDOM_SEED)

    # check if all required categories are available
    required_categories = [(1, 1), (1, 0), (0, 1), (0, 0)]
    for category in required_categories:
        if category not in dfs:
            logger.error(f"Missing data for group (sensitive_attribute={category[0]}, label={category[1]}).")
            raise ValueError(f"Missing data for group (sensitive_attribute={category[0]}, label={category[1]}).")

    # calculate the number of samples for each category
    category_counts = {
        (1, 1): len(dfs[(1, 1)]),  # (s=1, y=1)
        (1, 0): len(dfs[(1, 0)]),  # (s=1, y=0)
        (0, 1): len(dfs[(0, 1)]),  # (s=0, y=1)
        (0, 0): len(dfs[(0, 0)]),  # (s=0, y=0)
    }

    # check if there is enough data for each category (at least 1 sample)
    for category, count in category_counts.items():
        if count == 0:
            logger.error(f"No data available for group (sensitive_attribute={category[0]}, label={category[1]}).")
            raise ValueError(f"No data available for group (sensitive_attribute={category[0]}, label={category[1]}).")

    # Use Dirichlet distribution to sample the proportions for each client
    # For each category q_i = (s, y), sample a proportion for each client
    # The sum of proportions for each category should be 1 (sum_i^{clients_cnt} q_i = 1)
    ratios = {}
    for category in required_categories:
        # Sample the proportions for each client
        ratios[category] = np.random.dirichlet([alpha] * number_of_clients)
        logger.info(f"Proportions for {category} for {number_of_clients} clients: {ratios[category]}")

    # Distribute the data to each client based on the proportions
    client_dfs = []
    for client_idx in range(number_of_clients):
        df_client = pd.DataFrame()
        for category in required_categories:
            # calculate the requested size for each category
            proportion = ratios[category][client_idx]
            requested_size = int(category_counts[category] * proportion)

            # ensure that the requested size does not exceed the available data (float errors)
            available_data = len(dfs[category])
            if requested_size > available_data:
                logger.warning(
                    f"Requested size {requested_size} for client {client_idx + 1}, "
                    f"category {category} exceeds available data ({available_data}). Adjusting to available data."
                )
                requested_size = available_data

            # Distribute the data to the client
            if requested_size > 0:
                df_selected = dfs[category].iloc[:requested_size]
                df_client = pd.concat([df_client, df_selected])

            # Remove the selected data from the original DataFrame
            dfs[category] = dfs[category].iloc[requested_size:]

        # shuffle the combined dataset
        if not df_client.empty:
            df_client = shuffle(df_client, random_state=RANDOM_SEED)
        else:
            logger.warning(f"Client {client_idx + 1} has no data after allocation.")

        client_dfs.append(df_client)
        logger.info(f"Client {client_idx + 1} data shape: {df_client.shape}")

    return client_dfs


def split_existing_dataset(dataset_name='law', ratio_given=False, fair_ratio=False, alpha=None, number_of_clients=1):

    # Load dataset
    dataset = get_raw_dataset(dataset_name)

    start_time = time.strftime(r"%Y-%m-%d %H:%M:%S")
    logger.info("=" * 30 + " " + start_time + " " + "=" * 30)
    logger.info("=" * 30 + " (Start split_existing_dataset) " + "=" * 30)
    logger.info(f"Dataset: {dataset_name}")
    logger.info(f"Number_of_clients: {number_of_clients}")
    logger.info(f"Client_dr_ratio: {client_dr_ratio}")
    logger.info('Base directory: {}'.format(base_dir))

    # Preprocess the data
    dataset.df = dataset.preprocess() # in Dataset.py

    # Get the DataFrames for each group
    dfs = get_dataset_property(dataset.combs, dataset.df)
    # Log the dataset statistics
    log_dataset_statistics(dfs, dataset_name)

    # one client but extract specific ratio from raw dataset
    if ratio_given:
        df_combined = one_client_given_ratio(dataset, dfs, num_samples, pos_proportions, neg_proportions)
    elif alpha is not None:
        df_combined = split_client_hetero_given_alpha(dataset, dfs, alpha, number_of_clients)
    else:
        df_combined = dataset.df

    # Split the dataset for clients
    if alpha is not None:
        client_datasets = df_combined
    else:
        client_datasets = split_dataset_for_clients(df_combined, client_dr_ratio)
    
    # Split train and test datasets for each client
    client_train_datas, client_test_datas = process_datasets_for_clients(dataset, client_datasets)

    return client_train_datas, client_test_datas

def split_dataset_with_specified_counts(dataset_name, client_data_counts):
    """
    Specify the amount of data for each client and split the data into train and test sets.
    
    :param dataset_name: Name of the dataset
    :param client_data_counts: Number of samples for each (sensitive attribute, label) per client
    :param test_size: Proportion of the test set, default is 0.2
    :return: Train and test datasets for each client
    """
    # Load the dataset
    dataset = get_raw_dataset(dataset_name)

    start_time = time.strftime(r"%Y-%m-%d %H:%M:%S")
    logger.info("=" * 30 + " " + start_time + " " + "=" * 30)
    logger.info("=" * 30 + " (Start split_dataset_with_specified_count) " + "=" * 30)
    logger.info(f"Dataset: {dataset_name}")
    logger.info('Base directory: {}'.format(base_dir))

    # Preprocess the dataset
    dataset.df = dataset.preprocess() # in Dataset.py

    # Get the DataFrames for each group
    dfs = get_dataset_property(dataset.combs, dataset.df)
    log_dataset_statistics(dfs, dataset_name)  # Log dataset statistics

    # Store data for each client
    client_datasets = {i: pd.DataFrame() for i in range(len(client_data_counts))}

    # Track used indices to avoid overlap
    used_indices = set()

    # Assign data for each client according to the specified counts
    for client_idx, client_count in enumerate(client_data_counts):
        logger.info(f"Processing client {client_idx+1}, specified data counts: {client_count}")
        
        for key, count in client_count.items():
            sens_attr, label = key  # Get the sensitive attribute and label
            available_data = dfs[(sens_attr, label)].loc[~dfs[(sens_attr, label)].index.isin(used_indices)]

            if len(available_data) < count:
                logger.error(f"Not enough data: client {client_idx+1} does not have sufficient data for (sensitive attribute={sens_attr}, label={label}).")
                raise ValueError(f"Not enough data: client {client_idx+1} does not have sufficient data for (sensitive attribute={sens_attr}, label={label}).")
            else:
                # Select the specified number of records without replacement
                df_selected = available_data.iloc[:int(count)]
                client_datasets[client_idx] = pd.concat([client_datasets[client_idx], df_selected])

                # Update the used indices to avoid reusing the same data for another client
                used_indices.update(df_selected.index)

    # Shuffle the combined data for each client
    for client_idx in client_datasets:
        client_datasets[client_idx] = shuffle(client_datasets[client_idx], random_state=RANDOM_SEED)

    # Split the data for each client into train and test sets
    client_train_datas, client_test_datas = process_datasets_for_clients(dataset, list(client_datasets.values()))

    return client_train_datas, client_test_datas



if __name__ == '__main__':
    try:
        # Homogeneous client dataset; Heterogeneous if given alpha
        split_existing_dataset(dataset_name, ratio_given=False, fair_ratio=False, alpha=alpha, number_of_clients=number_of_clients)
        
        # Heterogeneous client dataset
        # split_dataset_with_specified_counts(dataset_name, client_data_counts)
        # logger.info("=" * 30 + " (Done successfully) " + "=" * 30)

    except Exception as e:
        logger.exception(f"Fatal error: {e}")
        logger.info("=" * 30 + " (Done with error) " + "=" * 30)
        raise