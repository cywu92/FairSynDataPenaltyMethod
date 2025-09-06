import pandas as pd
from mycodes import sqlscript

def dict_to_df(obj, config_group):
    d = obj.__dict__
    df = pd.DataFrame(list(d.items()), columns=['param', 'value'])
    df['config_group'] = config_group
    return df

def arrange_df_param_record(mainid, alg_params, t_p_params):
    alg_params_df = dict_to_df(alg_params, 'AlgorithmParams')
    t_p_params_df = dict_to_df(t_p_params, 'TrainPredParams')
    params_df = pd.concat([alg_params_df, t_p_params_df], ignore_index=True)

    original_df = sqlscript.select_write_params_record()
    merged_df = pd.merge(original_df, params_df, on=['config_group', 'param'], how='left')

    merged_df.sort_values(by=['config_group', 'idx'], inplace=True)
    merged_df.reset_index(drop=True, inplace=True)
    merged_df['idx'] = merged_df.index + 1
    merged_df['id'] = mainid

    final_columns_order = ['id', 'idx', 'config_group', 'param', 'value']
    merged_df = merged_df[final_columns_order]

    return merged_df

def arrange_theta_to_df(mainid, init_num, syn_type, client_id, theta):
    # convert tensor to list
    theta_list = theta.numpy().tolist()

    df_theta = pd.DataFrame({
        'id': mainid,
        'init_num': init_num,
        'syn_type': syn_type,
        'client_id': client_id,
        'idx': range(1, len(theta_list) + 1), # start from 1
        'theta': theta_list
    })

    if client_id == 0:
        df_theta.drop(columns=['client_id'], inplace=True)
    else:
        df_theta.drop(columns=['syn_type'], inplace=True)
    
    return df_theta

def arrange_theta_to_df_fl(mainid, init_num, round_k, client_id, theta):
    # convert tensor to list
    theta_list = theta.numpy().tolist()

    df_theta = pd.DataFrame({
        'id': mainid,
        'init_num': init_num,
        'round_k': round_k,
        'client_id': client_id,
        'idx': range(1, len(theta_list) + 1), # start from 1
        'theta': theta_list
    })

    if client_id == 0:
        df_theta.drop(columns=['client_id'], inplace=True)
    
    return df_theta

def arrange_model_theta_to_df(mainid, init_num, model):
    # Extract model parameters: weights and bias
    for name, param in model.named_parameters():
        bias = None
        if name == 'linear.weight':
            weights = param.data.cpu().numpy()
        elif name == 'linear.bias':
            bias = param.data.cpu().numpy()
    
    # Convert weights to a 1D list for easy handling
    weights_list = weights.flatten().tolist()
    # Include bias in the list as well
    if bias is not None:
        theta_list = weights_list + [bias.item()]
        idx = list(range(1, len(weights_list) + 1)) + ['bias'] # index for weights and a special entry for bias
    else:
        theta_list = weights_list
        idx = list(range(1, len(weights_list) + 1))

    # Create a DataFrame to store the parameters
    df_theta = pd.DataFrame({
        'id': [mainid] * len(theta_list),
        'init_num': [init_num] * len(theta_list),
        'idx': idx,  
        'theta': theta_list
    })
    
    return df_theta

def arrange_df_train_pred_df(mainid, init_num, ds_training_type, df):
    """
    Arrange the input DataFrame to match the specified SQL table schema.
    
    Parameters:
    - mainid: The main identifier for the 'id' field.
    - init_num: Initial number for the 'init_num' field.
    - df: Original DataFrame containing the prediction results.
    
    Returns:
    - A processed DataFrame ready for SQL table insertion.
    """

    # Ensure the DataFrame index starts from 1
    df.reset_index(drop=True, inplace=True)
    df.index += 1
    
    # Add 'id', 'init_num', and 'ds_training_type' columns
    df['id'] = mainid
    df['init_num'] = init_num
    df['ds_training_type'] = ds_training_type
    
    # Rename 'index' to 'idx' to match the table schema
    df['idx'] = df.index
    
    # Reorder and select the columns to match the table schema
    df_final = df[['id', 'init_num', 'ds_training_type', 'idx', 'sensitive_attr', 'data_label', 'raw_prediction', 'pred_label']]
    
    return df_final

def arrange_df_train_pred_df_fl(mainid, init_num, round_k, df):
    # Ensure the DataFrame index starts from 1
    df.reset_index(drop=True, inplace=True)
    df.index += 1
    
    # Add 'id', 'init_num', and 'ds_training_type' columns
    df['id'] = mainid
    df['init_num'] = init_num
    df['round_k'] = round_k
    
    # Rename 'index' to 'idx' to match the table schema
    df['idx'] = df.index
    
    # Reorder and select the columns to match the table schema
    df_final = df[['id', 'init_num', 'round_k', 'idx', 'sensitive_attr', 'data_label', 'raw_prediction', 'pred_label']]
    
    return df_final

def arrange_df_test_pred_df(mainid, init_num, ds_training_type, client_id, df):
    """
    Arrange the input DataFrame to match the specified SQL table schema.
    
    Parameters:
    - mainid: The main identifier for the 'id' field.
    - init_num: Initial number for the 'init_num' field.
    - df: Original DataFrame containing the prediction results.
    
    Returns:
    - A processed DataFrame ready for SQL table insertion.
    """

    # Ensure the DataFrame index starts from 1
    df.reset_index(drop=True, inplace=True)
    df.index += 1
    
    # Add 'id', 'init_num', 'ds_training_type', 'client_id' columns
    df['id'] = mainid
    df['init_num'] = init_num
    df['ds_training_type'] = ds_training_type
    df['client_id'] = client_id
    
    # Rename 'index' to 'idx' to match the table schema
    df['idx'] = df.index
    
    # Reorder and select the columns to match the table schema
    df_final = df[['id', 'init_num', 'ds_training_type', 'client_id', 'idx', 'sensitive_attr', 'data_label', 'raw_prediction', 'pred_label']]
    
    return df_final

def arrange_pred_details(pred_results, df, cov_s_pred, corr_s_pred, lossFunc, loss):

    if lossFunc == 'LogisticLoss':
        positive_label = 1
        negative_label = -1
    # elif lossFunc == 'LogisticSigmoidBCE':
    #     positive_label = 1
    #     negative_label = 0
    else:
        raise ValueError('Invalid loss function. Choose either "LogisticLoss" or "LogisticSigmoidBCE".')

    loss = loss
    cov_s_pred = cov_s_pred
    corr_s_pred = corr_s_pred
    overall_acc = df[df['data_label'] == df['pred_label']].shape[0] / df.shape[0]
    overall_TP = df[(df['data_label'] == positive_label) & (df['pred_label'] == positive_label)].shape[0]
    overall_TN = df[(df['data_label'] == negative_label) & (df['pred_label'] == negative_label)].shape[0]
    overall_FP = df[(df['data_label'] == negative_label) & (df['pred_label'] == positive_label)].shape[0]
    overall_FN = df[(df['data_label'] == positive_label) & (df['pred_label'] == negative_label)].shape[0]
    overall_cnt = df.shape[0]
    priv_acc = df[(df['sensitive_attr'] == 1) & (df['data_label'] == df['pred_label'])].shape[0] / df[df['sensitive_attr'] == 1].shape[0]
    priv_TP = df[(df['sensitive_attr'] == 1) & (df['data_label'] == positive_label) & (df['pred_label'] == positive_label)].shape[0]
    priv_TN = df[(df['sensitive_attr'] == 1) & (df['data_label'] == negative_label) & (df['pred_label'] == negative_label)].shape[0]
    priv_FP = df[(df['sensitive_attr'] == 1) & (df['data_label'] == negative_label) & (df['pred_label'] == positive_label)].shape[0]
    priv_FN = df[(df['sensitive_attr'] == 1) & (df['data_label'] == positive_label) & (df['pred_label'] == negative_label)].shape[0]
    priv_cnt = df[df['sensitive_attr'] == 1].shape[0]
    upriv_acc = df[(df['sensitive_attr'] == 0) & (df['data_label'] == df['pred_label'])].shape[0] / df[df['sensitive_attr'] == 0].shape[0]
    upriv_TP = df[(df['sensitive_attr'] == 0) & (df['data_label'] == positive_label) & (df['pred_label'] == positive_label)].shape[0]
    upriv_TN = df[(df['sensitive_attr'] == 0) & (df['data_label'] == negative_label) & (df['pred_label'] == negative_label)].shape[0]
    upriv_FP = df[(df['sensitive_attr'] == 0) & (df['data_label'] == negative_label) & (df['pred_label'] == positive_label)].shape[0]
    upriv_FN = df[(df['sensitive_attr'] == 0) & (df['data_label'] == positive_label) & (df['pred_label'] == negative_label)].shape[0]
    upriv_cnt = df[df['sensitive_attr'] == 0].shape[0]

    pred_results.set_params(
        loss = loss,
        cov_s_pred = cov_s_pred,
        corr_s_pred = corr_s_pred,
        overall_acc = overall_acc,
        overall_TP = overall_TP,
        overall_TN = overall_TN,
        overall_FP = overall_FP,
        overall_FN = overall_FN,
        overall_cnt = overall_cnt,
        priv_acc = priv_acc,
        priv_TP = priv_TP,
        priv_TN = priv_TN,
        priv_FP = priv_FP,
        priv_FN = priv_FN,
        priv_cnt = priv_cnt,
        upriv_acc = upriv_acc,
        upriv_TP = upriv_TP,
        upriv_TN = upriv_TN,
        upriv_FP = upriv_FP,
        upriv_FN = upriv_FN,
        upriv_cnt = upriv_cnt)
    
    return pred_results