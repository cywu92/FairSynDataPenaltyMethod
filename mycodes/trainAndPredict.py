import pandas as pd
import numpy as np
import torch
import logging
logger = logging.getLogger(__name__)
###########
from utils import utils
from mycodes import sqlscript
from mycodes import dataArrange
from mycodes.myResults import PredictResults, InnerResults
from mycodes.solvePureLogisticLoss import min_pure_logistic_loss
from mycodes.myFLAlg import set_fl_details, get_sample_weights

def calculate_cov_corr_s_pred(y, sensitive_attr, predictions, alg_params):
    """
    Calculate the abs covariance and correlation between the sensitive attribute and the prediction.

    Parameters:
    - sensitive_attr: A numpy array of the sensitive attribute.
    - predictions: A numpy array of the predictions from a logistic regression model.

    Returns:
    - The covariance of the sensitive attribute and the prediction.
    - The correlation of the sensitive attribute and the prediction.
    """
    # Check if inputs are PyTorch tensors and convert them to NumPy arrays if necessary
    if isinstance(sensitive_attr, torch.Tensor):
        sensitive_attr = sensitive_attr.detach().cpu().numpy()
    if isinstance(predictions, torch.Tensor):
        predictions = predictions.detach().cpu().numpy()
    if isinstance(y, torch.Tensor):
        y = y.detach().cpu().numpy()

    # Mean of the sensitive attribute and predictions
    mean_s = np.mean(sensitive_attr)
    
    # Center the sensitive attribute and predictions by subtracting their means
    centered_s = sensitive_attr - mean_s
    
    # Calculate the covariance
    if alg_params.fair_constr == 'SP':
        cov_s_pred = np.mean(centered_s * predictions)
    elif alg_params.fair_constr == 'EO':
        # cov_s_pred = np.mean(centered_s * ((1+y)/2) * predictions)
        # Focus only on samples where y=1
        mask = (y == 1)
        if np.sum(mask) == 0:
            return 0.0, 0.0
        cov_s_pred = np.mean(centered_s[mask] * predictions[mask])

    # Calculate standard deviations
    if alg_params.fair_constr == 'SP':
        std_s = np.std(sensitive_attr)
        std_pred = np.std(predictions)
    elif alg_params.fair_constr == 'EO':
        std_s = np.std(sensitive_attr[mask])
        std_pred = np.std(predictions[mask])
    
    # Calculate correlation
    if std_s == 0 or std_pred == 0:
        corr_s_pred = 0.0
    else:
        corr_s_pred = cov_s_pred / (std_s * std_pred)

    return np.abs(cov_s_pred), corr_s_pred

def get_loss(X, y, model, loss_fn, weight_decay, sample_weights=None):
    with torch.no_grad():
        outputs = model(X)
        loss = loss_fn(outputs.squeeze(), y, model, weight_decay, sample_weights)
    return loss.item()

# Function to predict and create DataFrame
def predict_and_create_df(X, y, sensitive_attr, model, alg_params, t_p_params):
    with torch.no_grad():
        predictions = model(X).reshape(-1)
        cov_s_pred, corr_s_pred = calculate_cov_corr_s_pred(y, sensitive_attr, predictions, alg_params)
        if t_p_params.lossFunc == 'LogisticLoss':
            predictions_round = predictions.sign()
            # predictions_round = torch.where(predictions > 0, 1, -1)
        # elif t_p_params.lossFunc == 'LogisticSigmoidBCE':
        #     predictions_round = predictions.round()

    df_pred_results = pd.DataFrame({
                                    'sensitive_attr': sensitive_attr,
                                    'data_label': y.numpy(),
                                    'raw_prediction': predictions.numpy(),
                                    'pred_label': predictions_round.numpy()
                                })
    return df_pred_results, cov_s_pred, corr_s_pred

def train_model(mainid, init_num, syn_data_idx, train_data, alg_params, t_p_params, user_given_weights=None, fl_type=False, fl_client_params=None):

    if not fl_type:
        logger.info('(Server) Start training on synthetic ...')
        syn_type = f'syn_{syn_data_idx}'
    else:
        logger.info(f'Start training on FL client {fl_client_params.client_id} - Round: {fl_client_params.round_k} ...')
        syn_type = f'fl'

    # Sensitive attribute and labels for test data
    sensitive_attr_train = train_data.iloc[:, -2]  # Second last column is the sensitive attribute
    y_train = torch.tensor(train_data.iloc[:, -1].values, dtype=torch.float32)  # Original label in the last column for training data

    # 1. Remove labels from training and testing data for feature selection
    X_train = torch.tensor(train_data.iloc[:, :-1].values, dtype=torch.float32)  # Excludes labels

    # solve pure logistic loss
    if fl_type and fl_client_params.b_local_RW:
        model, loss_fn, init_loss, loss, norm_grad_2, norm_grad_infty, epoch, memo, b_init_loss_inf, b_hessian_nan = min_pure_logistic_loss(mainid, init_num, fl_client_params.client_id, fl_client_params.round_k, alg_params, t_p_params, X_train, y_train, user_given_weights, syn_type, fl_client_params.local_RW)
    elif fl_type and not fl_client_params.b_local_RW:
        model, loss_fn, init_loss, loss, norm_grad_2, norm_grad_infty, epoch, memo, b_init_loss_inf, b_hessian_nan = min_pure_logistic_loss(mainid, init_num, fl_client_params.client_id, fl_client_params.round_k, alg_params, t_p_params, X_train, y_train, user_given_weights, syn_type)
    else:
        model, loss_fn, init_loss, loss, norm_grad_2, norm_grad_infty, epoch, memo, b_init_loss_inf, b_hessian_nan = min_pure_logistic_loss(mainid, init_num, 0, 0, alg_params, t_p_params, X_train, y_train, user_given_weights, syn_type)

    # Return result
    theta_star = model.linear.weight.detach().clone().view(-1)

    # write details to db
    inner_results = InnerResults()
    inner_results.store_results(b_init_loss_inf='Y' if b_init_loss_inf else 'N',
                                b_hessian_nan = 'Y' if b_hessian_nan else 'N',
                                init_loss=init_loss,
                                loss=loss,
                                norm_grad_2=norm_grad_2,
                                norm_grad_infty=norm_grad_infty,
                                t=epoch+1,
                                memo=memo)
    if fl_type:
        sqlscript.write_to_inner_run_log(mainid, init_num, fl_client_params.client_id, fl_client_params.round_k, syn_type, inner_results)
    else:
        sqlscript.write_to_inner_run_log(mainid, init_num, 0, 0, syn_type, inner_results)

    # write model parameters (theta) to df_theta
    if not fl_type:
        df_theta = dataArrange.arrange_theta_to_df(mainid, init_num, syn_type, 0, theta_star) # 0 is the server
        sqlscript.write_to_server_theta(df_theta)
    else:
        df_theta = dataArrange.arrange_theta_to_df_fl(mainid, init_num, fl_client_params.round_k, fl_client_params.client_id, theta_star)
        sqlscript.write_to_inner_theta_fl(df_theta)

    # Prediction and DataFrame creation for both training and testing data
    sample_weights = None
    if fl_type and fl_client_params.b_local_RW:
        sample_weights = get_sample_weights(X_train, y_train, fl_client_params.local_RW)
    train_loss = get_loss(X_train, y_train, model, loss_fn, alg_params.lambda_i, sample_weights)
    df_train_pred_results, cov_s_pred_train, corr_s_pred_train = predict_and_create_df(X_train, y_train, sensitive_attr_train, model, alg_params, t_p_params)

    # write to pred_result_df
    if not fl_type:
        df_pred_df_train = dataArrange.arrange_df_train_pred_df(mainid, init_num, syn_type, df_train_pred_results)
        sqlscript.write_to_pred_df('train', df_pred_df_train)
        # write to pred_results_detail
        pred_train_results = PredictResults(mainid, init_num, 0, syn_type) # 0 is the server training data
        pred_train_results = dataArrange.arrange_pred_details(pred_train_results, df_train_pred_results, cov_s_pred_train, corr_s_pred_train, t_p_params.lossFunc, train_loss)
        sqlscript.write_to_pred_details('train', pred_train_results)
    else:
        # write to pred_results_detail
        pred_train_results = PredictResults(mainid, init_num, fl_client_params.client_id, f'fl_{fl_client_params.round_k}')
        pred_train_results = dataArrange.arrange_pred_details(pred_train_results, df_train_pred_results, cov_s_pred_train, corr_s_pred_train, t_p_params.lossFunc, train_loss)
        sqlscript.write_to_pred_details_fl('train', pred_train_results, fl_client_params.round_k)

        # set model parameters to fl_client_params
        if fl_client_params.fl_method == 'FairFed':
            fl_client_params = set_fl_details(fl_client_params, pred_train_results)

    logger.info(f'(Server) End training on synthetic {syn_data_idx} ...')

    return model, loss_fn, fl_client_params


def predict_client_test_data(mainid, init_num, client_id, model, loss_fn, alg_params, t_p_params, client_type, syn_data_idx=None, test_data=None, fl_type=False, round_k=None):

    if test_data is None:
        test_data = utils.load_data(alg_params.data_path, client_id, 'test')
    if syn_data_idx is not None:
        ds_training_type = f'syn_{syn_data_idx}'
    if fl_type:
        ds_training_type = f'fl'

    sensitive_attr_test = test_data.iloc[:, -2] # Second last column is the sensitive attribute
    y_test = torch.tensor(test_data.iloc[:, -1].values, dtype=torch.float32)  # Original label in the last column for testing data
    X_test = torch.tensor(test_data.iloc[:, :-1].values, dtype=torch.float32)  # Same as above for test data

    test_loss = get_loss(X_test, y_test, model, loss_fn, alg_params.lambda_i)
    df_test_pred_results, cov_s_pred_test, corr_s_pred_test = predict_and_create_df(X_test, y_test, sensitive_attr_test, model, alg_params, t_p_params)

    # write to pred_result_df (only write each clients)
    if client_type != 'sys' and ds_training_type != 'fl':
        df_pred_df_test = dataArrange.arrange_df_test_pred_df(mainid, init_num, ds_training_type, client_id, df_test_pred_results)
        sqlscript.write_to_pred_df('test', df_pred_df_test)
    
    # write to pred_results_detail
    if not fl_type:
        pred_test_results = PredictResults(mainid, init_num, client_id, ds_training_type)
        pred_test_results = dataArrange.arrange_pred_details(pred_test_results, df_test_pred_results, cov_s_pred_test, corr_s_pred_test, t_p_params.lossFunc, test_loss)
        sqlscript.write_to_pred_details('test', pred_test_results)
    else:
        pred_test_results = PredictResults(mainid, init_num, client_id, 'fl')
        pred_test_results = dataArrange.arrange_pred_details(pred_test_results, df_test_pred_results, cov_s_pred_test, corr_s_pred_test, t_p_params.lossFunc, test_loss)
        sqlscript.write_to_pred_details_fl('test', pred_test_results, round_k)

    return test_loss
