import numpy as np
import torch
import logging
from sklearn.utils import shuffle

logger = logging.getLogger(__name__)

# Initialize \shat
def initialize_shat(df=None, N_s=None, dataset_name=None, method=None):
    """
    Initialize shat based on the number of 1s in the training data.

    Args:
    df (pd.DataFrame): The training data frame.
    N_s (int): The number of samples in the synthetic data.

    Returns:
    torch.Tensor: The initialized shat tensor.
    """
    if dataset_name == 'law':
        s = df['race']
    elif dataset_name == 'adult':
        s = df['gender']

    # Check if N_s is equal to df.shape[0]
    if N_s == df.shape[0]:
        # Ensure the number of 1s in shat is the same as in df
        num_ones = np.sum(s)
        shat = np.concatenate((np.zeros(N_s - num_ones), np.ones(num_ones)))
    else:
        # Initialize shat based on the ratio of 1s
        proportion = np.mean(s)
        num_zeros = int(N_s * (1 - proportion))
        num_ones = int(N_s * proportion)
        shat = np.concatenate((np.zeros(num_zeros), np.ones(num_ones)))

    return torch.tensor(shat, dtype=torch.float32)


def initialize_xhat(df=None, N_s=None, method='normal_01'):
    """
    Initialize synthetic data features (xhat) based on the specified method.
    
    Args:
    df (pd.DataFrame): The training data frame.
    N_s (int): The number of samples in the synthetic data.
    method (str): The method to use for initialization.
        - 'normal_01': all columns being Nor(0, 1).
        - 'normal_tr': calculate each column (mean, std), and generate Nor(mean, std) for each column.
        - 'all_0': all columns being 0. # useless: results in gradient_norm = 0 and terminate the algorithm
        - 'all_1': all columns being 1.
        - 'small_perturbation': Add small noise in the scale of 1e-5 to 1e-6 to the values of x as xhat.
        
    Returns:
    torch.Tensor: The initialized xhat tensor.
    """
    num_features = df.shape[1] - 2  # Excluding sensitive attribute and label columns

    if method == 'normal_01':
        xhat = np.random.normal(0, 1, size=(N_s, num_features))
    elif method == 'normal_tr':
        means = df.iloc[:, :-2].mean()  # Calculate means of each column excluding sensitive and label
        stds = df.iloc[:, :-2].std()   # Calculate standard deviations
        xhat = np.random.normal(means, stds, size=(N_s, num_features))
    elif method == 'small_perturbation':
        base = df.iloc[:, :-2].to_numpy()
        noise = np.random.uniform(-1, 1, size=base.shape)  # Generate noise uniformly between -1e-6 and 1e-6
        xhat = base + noise
    elif method == 'all_1':
        xhat = np.ones((N_s, num_features))
    else:
        logger.error(f'{__name__}.py: Unknown initialize_xhat method')
        raise ValueError("Unknown initialize_xhat method")

    return torch.tensor(xhat, dtype=torch.float32)

        
def initialize_shat_yhat(df=None, alg_params=None, method='as_Setting'):

    shat = []
    yhat = []
    N_s = alg_params.N_s

    if method == 'as_Setting':
        # calculate group count
        priv_cnt = round(N_s * alg_params.priv_row_ratio)
        upriv_cnt = round(N_s * alg_params.upriv_row_ratio)

        # ensure total_cnt = N_s
        total_cnt = priv_cnt + upriv_cnt
        if total_cnt != N_s:
            diff = N_s - total_cnt
            if diff > 0:
                upriv_cnt += diff
            else:
                priv_cnt += diff

        # generate (shat, yhat)
        shat = [1] * priv_cnt + [0] * upriv_cnt
        priv_pos_cnt = round(priv_cnt * alg_params.priv_label_pos)
        priv_neg_cnt = priv_cnt - priv_pos_cnt
        upriv_pos_cnt = round(upriv_cnt * alg_params.upriv_label_pos)
        upriv_neg_cnt = upriv_cnt - upriv_pos_cnt

        yhat.extend([1] * priv_pos_cnt + [-1] * priv_neg_cnt)
        yhat.extend([1] * upriv_pos_cnt + [-1] * upriv_neg_cnt)

        # shuffle (shat, yhat) pair
        pairs = list(zip(shat, yhat))
        pairs = shuffle(pairs)
        shat, yhat = zip(*pairs)

        shat = torch.Tensor(shat)
        yhat = torch.Tensor(yhat)
    
    return shat, yhat

def initialize_yhat(df, N_s=None, dataset_name=None, method='normal_n1p1', proportion=(0.4, 0.6)):
    """
    Initialize synthetic data labels (yhat) based on the specified method.
    
    Args:
    N_s (int): The number of samples in the synthetic data.
    method (str): The method to use for initialization.
        - 'normal_n1p1': yhat column being Nor(-1, 1).
        - 'exact_n1p1': yhat column being exactly {-1, 1} according to the given proportion.
        - 'uniform_n1p1': yhat column being Unif(-1, 1).
        - 'all_0': yhat column being 0.  # useless: results in gradient_norm = 0 and terminate the algorithm
        - 'all_1': yhat column being 1.
        - 'all_n1': yhat column being -1.
    proportion (tuple): The proportion of -1 and 1 for 'exact_n1p1' method.

    Returns:
    torch.Tensor: The initialized yhat tensor.
    """

    df_copy = df.copy()

    if dataset_name == 'law':
        sensitive_attr = 'race'
        label = 'pass_bar'
        # flip_num = 480
        flip_num_prive = 5868
        flip_num_uprive = 589
    elif dataset_name == 'adult':
        sensitive_attr = 'gender'
        label = 'income'
        flip_num = 500
    else:
        logger.error(f'{__name__}.py: Unknown dataset_name')
        raise ValueError("Unknown dataset_name")

    # make all (sensitive_attr, label) = 25%
    # priv: 1 => 0
    condition = (df_copy[sensitive_attr] == 1) & (df_copy[label] == 1)
    indices_to_change = df_copy[condition].sample(n=flip_num_prive, random_state=42).index
    df_copy.loc[indices_to_change, label] = -1  

    # upriv: 1 => 0
    condition = (df_copy[sensitive_attr] == 0) & (df_copy[label] == 1)
    indices_to_change = df_copy[condition].sample(n=flip_num_uprive, random_state=42).index
    df_copy.loc[indices_to_change, label] = -1 

    return torch.tensor(df_copy.iloc[:, -1].values, dtype=torch.float32)

def initialize_theta(num_features=None, method='all_0'):
    """
    Initialize theta based on the specified method.
    
    Args:
    num_features (int): The number of non-sensitive features in the synthetic data.
    method (str): The method to use for initialization.
        - 'all_0': all theta being 0.
        - 'normal_01': all theta being Nor(0, 1).

    Returns:
    torch.Tensor: The initialized theta tensor.
    """
    if method == 'all_0':
        theta = torch.zeros(num_features, dtype=torch.float32)
    elif method == 'normal_01':
        theta = torch.normal(mean=0, std=1, size=(num_features,))
    else:
        logger.error(f'{__name__}.py: Unknown initialize_theta method')
        raise ValueError("Unknown initialize_theta method")

    return theta

