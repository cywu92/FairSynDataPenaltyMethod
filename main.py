import numpy as np
import pandas as pd
import gc
import os
import math
import time
import torch
import logging
import random
from datetime import datetime
import traceback
import multiprocessing as mp
from multiprocessing import Process, Queue
###########
from utils import loggingConfig, utils
from utils.parse_args import parse_arguments
from mycodes.solveNablaOuter import compute_Pcal_loss
from mycodes.myParams import AlgorithmParams
import mycodes.myInit as myInit
from mycodes.myResults import InnerResults, OuterResults
from mycodes.datasetsPreprocess import split_data_to_tensors
from mycodes.exactInnerMinOpt import solve_inner_problem
from mycodes.solveNablaOuter import solve_nabla_P
from mycodes import sqlscript
from mycodes import dataArrange
from mycodes.trainAndPredict import train_model, predict_client_test_data
from mycodes.myParams import TrainAndPredictParams
from mycodes.myParams import CTGANParams
from mycodes.myadam import Adam
from mycodes.genPrivacySynCTGan import gen_CTGAN_syn_data

# Set up logging
# logging.basicConfig(filename='algorithm.log', level=logging.INFO, format='%(asctime)s - %(message)s')
# loggingConfig.setup_logging()
# logger = logging.getLogger(__name__)

# # Write logs at different levels
# logger.debug("This is a debug-level log")
# logger.info("This is an info-level log")
# logger.warning("This is a warning-level log")
# logger.error("This is an error-level log")
# logger.critical("This is a critical-level log")

# Function to ensure reproducibility
def set_seed(seed=42):
    """Set seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed()  # Set the random seed

torch.set_printoptions(precision=17)  # Set the precision for printing
np.set_printoptions(precision=17)

# Function to save synthetic data
def save_synthetic_data(client_id, xhat, shat, yhat, column_names, file_path, logger):
    """
    Save the synthetic dataset (xhat, shat, yhat) as a CSV file.

    Parameters:
    xhat (Tensor): The synthetic features.
    shat (Tensor): The synthetic sensitive attribute.
    yhat (Tensor): The synthetic labels.
    column_names (list): List of column names for the synthetic dataset.
    file_path (str): Path where the synthetic dataset will be saved.
    """
    # Convert tensors to pandas DataFrame
    xhat_df = pd.DataFrame(xhat.numpy(), columns=column_names[:-2])
    shat_df = pd.DataFrame(shat.numpy(), columns=[column_names[-2]])
    yhat_df = pd.DataFrame(yhat.numpy(), columns=[column_names[-1]])

    # Concatenate the dataframes
    synthetic_train_data = pd.concat([xhat_df, shat_df, yhat_df], axis=1)

    # Save the synthetic data to a CSV file
    synthetic_train_data.to_csv(file_path, index=False)

    logger.info(f'client {client_id}: Synthetic dataset saved to {file_path}')

    return file_path, synthetic_train_data


def single_client_training(mainid, init_num, client_id, alg_params, t_p_params, ctgan_params, result_queue):
    try:
        logger = loggingConfig.setup_client_logger(mainid) 

        if torch.cuda.is_available():
            if torch.cuda.device_count() > 1:
                torch.cuda.set_device(1)
                # _ = torch.cuda.current_device()  # Proactively initialize CUDA context to avoid cuBLAS warning
                logger.info(f"[GPU] Client {client_id} using: {torch.cuda.get_device_name(1)}")
            else:
                torch.cuda.set_device(0)
                # _ = torch.cuda.current_device()  # Proactively initialize CUDA context to avoid cuBLAS warning
                logger.info(f"[GPU] Client {client_id} using: {torch.cuda.get_device_name(0)}")
        else:
            logger.warning(f"[GPU] Client {client_id}: CUDA not available, fallback to CPU.")


        train_data = utils.load_data(alg_params.data_path, client_id, 'train')
        client_start_time = datetime.now()
        sqlscript.write_to_client_record(mainid, init_num, client_id, alg_params.constr_imposed_orig, alg_params.constr_imposed_syn, alg_params.rho_o, alg_params.rho_s)

        logger.info(f'(Clients) Start client {client_id} training synthetic dataset ...')
        memo = ''
        bNaN_norm_grad_xhat = False
        outer_start_time = datetime.now() # Record outer loop start time

        if not alg_params.syn_1_skip:
            # split training data into x, y, s
            x, s, y = split_data_to_tensors(train_data, alg_params.dataset_name)

            # Set N_s
            if alg_params.N_s_same_as_train:
                alg_params.set_params(N_s=train_data.shape[0])
            elif alg_params.N_s_ratio > 0:
                alg_params.set_params(N_s=int(train_data.shape[0]*alg_params.N_s_ratio))
                logger.info(f'(Clients) client {client_id} N_s = {alg_params.N_s} (ratio: {alg_params.N_s_ratio}) ...')

            # Initialize xhat
            if alg_params.init_xhat == 'orig_x' and alg_params.N_s_same_as_train:
                xhat = x.clone().detach()
            else:
                xhat = myInit.initialize_xhat(train_data, alg_params.N_s, method=alg_params.init_xhat)

            # Initialize shat and yhat
            if alg_params.init_shat_yhat == 'as_Orig' and alg_params.N_s_same_as_train:
                shat, yhat = s.clone().detach(), y.clone().detach()  # {0, 1}, {-1, 1}
            else:
                shat, yhat = myInit.initialize_shat_yhat(train_data, alg_params, method=alg_params.init_shat_yhat)

            if alg_params.init_theta_method == 'user_given':
                theta = myInit.initialize_theta(xhat.shape[1] + 1, method=alg_params.init_theta)
            else:
                theta = None

            # Main algorithm loop
            k = 1
            if alg_params.main_verbose_logger:
                logger.info(f'client {client_id}: Total iter setting K = {alg_params.K} ...')

            rho_o = alg_params.rho_o
            rho_s = alg_params.rho_s

            # init optimizer for xhat auto adaptive update
            if alg_params.is_alpha_xhat_adaptive:
                # optimizer = torch.optim.Adam([xhat], lr=alg_params.alpha_xhat)
                optimizer = Adam([xhat], lr=alg_params.alpha_xhat)

            while k <= alg_params.K:

                # if client_id == 1 and k == 481:
                #     pass

                inner_results = InnerResults()
                if alg_params.main_verbose_logger:
                    # Log the progress
                    logger.info(f'client {client_id}: Outer loop iteration k = {k} ...')
                    # Start inner loop
                    logger.info(f'client {client_id}: Solving exact inner optimization problem ...')

                # Record inner loop start time
                inner_start_time = datetime.now()
                if alg_params.main_verbose_logger:
                    logger.info(f'client {client_id}: Running inner problem ...')
                theta_star, inner_results = solve_inner_problem(mainid, init_num, client_id, k, xhat, shat, yhat, alg_params, t_p_params, theta)
                theta = theta_star

                # Record inner loop end time
                inner_end_time  = datetime.now()
                # In milliseconds
                inner_runtime = (inner_end_time - inner_start_time).total_seconds() * 1000
                inner_results.store_results(inner_runtime=inner_runtime)

                # continue outer iteration process
                if alg_params.theta_setting == "prev_theta":
                    theta = theta_star

                # compute final P loss
                obj_val_P, loss_real, penalty1, penalty2, reg_term_o, reg_term_xhat = compute_Pcal_loss(x, s, y, xhat, shat, yhat, theta, alg_params)
                if k == alg_params.K:
                    logger.info(f'client {client_id} at outer iter {k}: obj_val_P = loss_real + penalty1 + penalty2 + reg_term_o + reg_term_xhat')
                    logger.info(f'client {client_id} at outer iter {k}: {obj_val_P} = {loss_real} + {penalty1} + {penalty2} + {reg_term_o} + {reg_term_xhat}')
                if math.isinf(obj_val_P):
                    obj_val_P = None
                    memo = 'obj_val_P is inf or -inf; \n'
                else:
                    obj_val_P = obj_val_P.item()

                # Solve L' and obtain nabla L
                sqlscript.write_to_outer_run_log(mainid, init_num, client_id, k, inner_results) 
                if alg_params.main_verbose_logger:
                    logger.info(f'client {client_id}: Computing nabla P ...')
                grad_xhat, constr_val_orig, constr_val_syn = solve_nabla_P(mainid, init_num, client_id, k, x, s, y, xhat, shat, yhat, theta, alg_params)

                # Calculate norm
                norm_grad_2_xhat = torch.norm(grad_xhat.view(-1))
                norm_grad_inf_xhat = torch.norm(grad_xhat.view(-1), p=float('inf'))
                if math.isnan(norm_grad_2_xhat):
                    memo += 'norm_grad_2_xhat is nan; \n'
                    bNaN_norm_grad_xhat = True

                if alg_params.main_verbose_logger:
                    logger.info(f'client {client_id}: K = {k}: obj_val_P = {obj_val_P}, norm_grad_2_xhat = {norm_grad_2_xhat:.20e}, norm_grad_inf_xhat = {norm_grad_inf_xhat:.20e}' )

                if k == 1:
                    norm_grad_inf_xhat_0 = norm_grad_inf_xhat.item()

                # infty norm of grad_xhat as stop criteria
                tol = alg_params.outer_tol_xhat * max(1, norm_grad_inf_xhat_0)

                # update xhat by optimizer
                if (norm_grad_inf_xhat > tol):
                    if alg_params.is_alpha_xhat_adaptive:
                        optimizer.zero_grad()
                        xhat.grad = grad_xhat
                        optimizer.step()
                    else:         
                        # Update synthetic dataset
                        xhat = xhat - alg_params.alpha_xhat * grad_xhat

                # Compare the difference between x and xhat
                if xhat.shape[0] == x.shape[0]:
                    maxabs_x_xhat_diff = torch.norm(x - xhat, p=float('inf'))
                    minabs_x_xhat_diff = torch.min(torch.abs(x - xhat))
                else:
                    maxabs_x_xhat_diff = torch.tensor(np.nan)
                    minabs_x_xhat_diff = torch.tensor(np.nan)
                
                # write details to db
                outer_results = OuterResults(mainid, init_num, client_id, k, obj_val_P,
                                                norm_grad_2_xhat.item(),norm_grad_inf_xhat.item(), maxabs_x_xhat_diff.item(), minabs_x_xhat_diff.item(),
                                                rho_o, rho_s, constr_val_orig.item(), constr_val_syn.item(),
                                                alg_params.alpha_xhat)
                
                sqlscript.update_outer_run_log(outer_results) 

                # Check stopping criteria
                if (norm_grad_inf_xhat <= tol):
                    if alg_params.main_verbose_logger:
                        logger.info(f'client {client_id}: infty_norm (grad_xhat) reach tol stop criteria ...')
                    # update final run info and flag
                    status = 'Successful'
                    memo += f'reach tol stop criteria ({tol})'
                    break

                if k == alg_params.K:
                    status = 'Fail'
                    memo +='reach max iter setting'
                    break

                # if bNaN_norm_grad_xhat or bNaN_norm_grad_yhat:
                if bNaN_norm_grad_xhat:
                    status = 'Fail'
                    break

                k += 1

            # Record outer loop end time
            outer_end_time  = datetime.now()
            # In milliseconds
            outer_runtime = (outer_end_time - outer_start_time).total_seconds() * 1000

            outer_results.set_params(final_run_k_flag='Y', status=status, memo=memo, runtime=outer_runtime)
            sqlscript.update_outer_run_status(outer_results)
            logger.info(f'client {client_id}: terminate at {k} iteration: [{status}] - {memo} ...')

        # Save synthetic dataset (only when grad is not nan)
        if (not bNaN_norm_grad_xhat):
            set_seed()
            if not alg_params.syn_1_skip:
                # write theta to db
                df_theta = dataArrange.arrange_theta_to_df(mainid, init_num, 'No', client_id, theta)
                sqlscript.write_to_inner_theta(df_theta)

                column_names = train_data.columns.tolist()
                dir_name = f'syn_data_1/synthetic_mainid_{mainid}_num_{init_num}'
                utils.mkdir(dir_name)
                file_name = f"syn_id_{mainid}_num_{init_num}_c_{client_id}.csv"
                file_path_syn_1 = f'{dir_name}/{file_name}'
                file_path_syn_1, fair_synthetic_data = save_synthetic_data(client_id, xhat, shat, yhat, column_names, file_path_syn_1, logger)
            else:
                mainid_list = ', '.join(map(str, alg_params.syn_1_mainid))
                file_path_syn_1 = sqlscript.get_syn_1_path(mainid_list, client_id, alg_params.rho_o)
                fair_synthetic_data = pd.read_csv(file_path_syn_1)

            if not alg_params.syn_2_skip:
                # CTGan to generate privacy synthetic data
                set_seed()
                if ctgan_params.num_rows_as_real:
                    ctgan_params.set_params(num_rows=fair_synthetic_data.shape[0])
                else:
                    ctgan_params.set_params(num_rows=int(fair_synthetic_data.shape[0]*ctgan_params.N_s_ratio))
                    logger.info(f'(Clients) client {client_id} N_s = {ctgan_params.num_rows} (ratio: {ctgan_params.N_s_ratio}) ...')
                dir_name = f'syn_data_2/synthetic_mainid_{mainid}_num_{init_num}'
                utils.mkdir(dir_name)
                file_name = f"syn_id_{mainid}_num_{init_num}_c_{client_id}.csv"
                file_path_syn_2 = f'{dir_name}/{file_name}'
                logger.info(f'client {client_id}: (Start) using CTGAN generating Synthetic dataset saved to {file_path_syn_2}')
                ctgan_start_time = datetime.now()
                            
                torch.cuda.empty_cache()
                try:
                    fair_privacy_synthetic_data = gen_CTGAN_syn_data(mainid, init_num, client_id, train_data, fair_synthetic_data, alg_params, ctgan_params) # ctgan_path
                except Exception as e:
                    logger.info(f"[Client {client_id}] CTGAN failed: {e}")
                    return
                fair_privacy_synthetic_data.to_csv(file_path_syn_2, index=False)
                torch.cuda.empty_cache()
                ctgan_end_time = datetime.now()
                training_duration = (ctgan_end_time - ctgan_start_time).total_seconds()
                logger.info(f'client CTGAN Training time: {training_duration:.2f} seconds')
                logger.info(f'client {client_id}: (End) CTGAN Synthetic dataset saved to {file_path_syn_2}')
            else:
                file_path_syn_2 = file_path_syn_1

        result_queue.put((client_id, file_path_syn_1, file_path_syn_2))

        # Record client end time
        client_end_time  = datetime.now()
        # In milliseconds
        client_runtime = (client_end_time - client_start_time).total_seconds() * 1000

        sqlscript.update_client_record_status(mainid, init_num, client_id, 'Success', f"{file_path_syn_1}, {file_path_syn_2}", client_runtime) 
               
        logger.info(f'(Clients) End client {client_id} training synthetic dataset ...')
    except Exception as e:
        logger.info(f"[ERROR](client_training) client {client_id}: \n {str(e)}")
        full_traceback = traceback.format_exc()
        logger.error(full_traceback)
        result_queue.put((client_id, None, None))
        raise

def client_side_training(num_clients, mainid, init_num, client_id, alg_params, t_p_params, ctgan_params):
    MAX_CONCURRENT_CLIENTS = 2
    result_queue = Queue()
    running_processes = []

    logger.info(f'Start client training ...')

    for client_id in range(1, num_clients + 1):
        p = Process(target=single_client_training, args=(
            mainid, init_num, client_id, alg_params, t_p_params, ctgan_params, result_queue))
        p.start()
        running_processes.append((p, client_id))
        logger.info(f"(Start) Process PID: {p.pid} = client: {client_id}")

        # Check if the number of running processes exceeds the limit
        if alg_params.b_limit_process:
            if len(running_processes) >= MAX_CONCURRENT_CLIENTS:
                finished = False
                while not finished:
                    for proc, cid in running_processes:
                        if not proc.is_alive():
                            proc.join()
                            logger.info(f"(End) Process PID: {proc.pid} = client: {cid}")
                            running_processes.remove((proc, cid))
                            finished = True
                            break
                    time.sleep(10)

    # Wait for any remaining processes to finish
    for proc, cid in running_processes:
        proc.join()
        logger.info(f"(End) Process PID: {proc.pid} = client: {cid}")

    # Get results
    results = []
    for _ in range(num_clients):
        if not result_queue.empty():
            results.append(result_queue.get())
        else:
            logger.error("Queue was empty before getting all results")

    syn_file_paths_1 = [data[1] for data in results if data is not None]
    syn_file_paths_2 = [data[2] for data in results if data is not None]

    return syn_file_paths_1, syn_file_paths_2

def client_side_prediction(num_clients, mainid, init_num, client_id, syn_data_idx, model, loss_fn, alg_params, t_p_params):
    processes = []
    result_queue = Queue()
    for client_id in range(1, num_clients + 1):
        logger.info(f'(Clients) Start prediction on cleint {client_id}, syn_data {syn_data_idx} ...')
        p = Process(target=predict_client_test_data, args=(mainid, init_num, client_id, model, loss_fn, alg_params, t_p_params, 'clients', syn_data_idx))
        p.start()
        processes.append((p, client_id))
        logger.info(f"(Start) Process PID: {p.pid} = client: {client_id}, syn_data {syn_data_idx} ...")

    for p, client in processes:
        p.join()
        logger.info(f"(End) Process PID: {p.pid} = client: {client}, syn_data {syn_data_idx} ...")
    pass

# Main function
def main(args, mainid):
    alg_params = AlgorithmParams()
    t_p_params = TrainAndPredictParams()
    ctgan_params = CTGANParams()

    # update params if terminal input
    alg_params.update_terminal_params(args)
    ctgan_params.update_terminal_params(args)
    # print(f'rho_setting: {alg_params.rho_setting}')

    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger.info(f'=========== {current_time} - start main.py; mainid = {mainid} ===========')
    logger.error(f'=========== {current_time} - start main.py; mainid = {mainid} ===========') 
    df_param_record = dataArrange.arrange_df_param_record(mainid, alg_params, t_p_params)
    sqlscript.write_to_param_record(df_param_record)

    alg_params_filter = {key: value for key, value in alg_params.__dict__.items() if not key.startswith('init')}
    logger.info(f'alg_params: {alg_params_filter}')
    logger.info(f'train_and_predict_params: {t_p_params.__dict__}')
    logger.info(f'ctgan_params: {ctgan_params.__dict__}')

    # Load data
    logger.info(f'Loading training & testing datasets ...')
    train_data, test_data = utils.load_multi_data(alg_params.data_path)
    for client_id in train_data:
        logging.info(f'client {client_id}, train_data shape: {train_data[client_id].shape} ...')
        logging.info(f'client {client_id}, test_data shape: {test_data[client_id].shape} ...')

    num_clients = len(train_data)

    # test_data for overall system evaluation used (not for individual client)
    test_data = pd.concat([test_data[client_id] for client_id in range(1, num_clients + 1)], ignore_index=True)

    # Scenario cnt
    init_num = 0

    # arrange experiment scenarios: (init_xhat, init_shat_yhat, init_theta, constr_imposed_orig, constr_imposed_syn)
    if alg_params.N_s_same_as_train:
        custom_scenarios = [('orig_x', 'as_Orig', 'all_0', 'Y', 'Y')]
    else:
        custom_scenarios = [('normal_tr', 'as_Setting', 'all_0', 'Y', 'Y')]
        
    all_scenarios = custom_scenarios # + list(product(alg_params.init_xhat_options, alg_params.init_shat_yhat_options, alg_params.init_theta_options, ['Y']))

    for init_xhat, init_shat_yhat, init_theta, constr_imposed_orig, constr_imposed_syn in all_scenarios:
        
        if constr_imposed_orig == 'N' and constr_imposed_syn == 'N':
            alg_params.rho_setting = [(0, 0)]
        
        if constr_imposed_orig == 'Y' and constr_imposed_syn == 'N':
            alg_params.rho_setting = [(ro, 0) for ro, rs in alg_params.rho_setting]

        for rho_o, rho_s in alg_params.rho_setting:
            try:
                set_seed()  # Set the random seed

                scenario_start_time = datetime.now()

                # correct constr_imposed
                constr_imposed_orig = 'Y' if rho_o > 0 else 'N'
                constr_imposed_syn = 'Y' if rho_s > 0 else 'N'

                alg_params.set_params(
                    init_xhat=init_xhat,
                    init_shat_yhat=init_shat_yhat,
                    init_theta=init_theta,
                    rho_o = rho_o,
                    rho_s = rho_s,
                    constr_imposed_orig=constr_imposed_orig,
                    constr_imposed_syn=constr_imposed_syn
                )

                logger.info('='*80)
                logger.info(f'num_clients: {num_clients}')
                logger.info(f'Init_num: {init_num}, Initialization: init_xhat={init_xhat}, init_shat_yhat={init_shat_yhat}, init_theta={init_theta} ...')
                logger.info(f'Init_num: {init_num}, Initialization: constr_imposed_orig={constr_imposed_orig}, constr_imposed_syn={constr_imposed_syn} ...')
                logger.info(f'Init_num: {init_num}, rho_o={rho_o}, rho_s={rho_s}')

                # Initialize parameters
                logger.info(f'Reading params ...')

                sqlscript.write_to_sub_record(mainid, init_num, num_clients, init_xhat, init_shat_yhat, init_theta, constr_imposed_orig, constr_imposed_syn, rho_o, rho_s)

                # Client side training
                syn_file_paths_1, syn_file_paths_2 = client_side_training(num_clients, mainid, init_num, client_id, alg_params, t_p_params, ctgan_params)
                # syn_file_paths = ['datasets/syn_data/synthetic_mainid_36_num_2/syn_id_36_num_2_c_2_co_Y_cs_Y.csv', 'datasets/syn_data/synthetic_mainid_36_num_2/syn_id_36_num_2_c_1_co_Y_cs_Y.csv']
                syn_file_paths_1.sort()
                syn_file_paths_2.sort()

                for syn_data_idx, syn_file_paths in enumerate([syn_file_paths_1, syn_file_paths_2], start=1):

                    # Pass data to server (client synthetic data combined)
                    logger.info(f"Concatenating synthetic data {syn_data_idx} ...")
                    dfs = [pd.read_csv(path) for path in syn_file_paths]
                    synthetic_train_data = pd.concat(dfs, ignore_index=True)

                    # Server side training
                    if alg_params.init_theta_method == 'user_given':
                        user_given_weights = myInit.initialize_theta(synthetic_train_data.shape[1] - 1, method=alg_params.init_theta)
                    logger.info('='*100)
                    model, loss_fn, _ = train_model(mainid, init_num, syn_data_idx, synthetic_train_data, alg_params, t_p_params, user_given_weights=user_given_weights)
                    logger.info('='*100)

                    # Client side prediction: using the model trained on synthetic data
                    client_side_prediction(num_clients, mainid, init_num, client_id, syn_data_idx, model, loss_fn, alg_params, t_p_params)

                    # Predict on the overall test data (among diff clients in the whole system) using the model trained on synthetic data
                    logger.info(f'(Clients) Start prediction on the whole systems for syn {syn_data_idx} ...')
                    predict_client_test_data(mainid, init_num, 0, model, loss_fn, alg_params, t_p_params, 'sys', syn_data_idx, test_data)
                    logger.info(f'(Clients) End prediction on the whole systems for syn {syn_data_idx} ...')

                # Record scenario end time
                scenario_end_time  = datetime.now()
                # In milliseconds
                scenario_runtime = (scenario_end_time - scenario_start_time).total_seconds() * 1000

                sqlscript.update_sub_record_status(mainid, init_num, 'Success', '', scenario_runtime)

                init_num += 1
                os.system('cls' if os.name == 'nt' else 'clear')

                # Release GPU memory
                torch.cuda.empty_cache()
                torch.cuda.ipc_collect()

            except Exception as e:
                logger.error(f'An error occurred: \n {e}')
                logger.error(f'mainid: {mainid}, init_num: {init_num}')
                print(f"An error occurred: \n {e}")
                full_traceback = traceback.format_exc()
                logger.error(full_traceback)
                orig_memo = str(e) + '\n' + full_traceback
                memo = orig_memo[:2000]
                scenario_end_time  = datetime.now()
                scenario_runtime = (scenario_end_time - scenario_start_time).total_seconds() * 1000
                sqlscript.update_sub_record_status(mainid, init_num, 'Error', memo, scenario_runtime)
                init_num += 1
                os.system('cls' if os.name == 'nt' else 'clear')              
                # raise e

    
    logger.info(f'=========== {current_time} - end main.py; mainid = {mainid} ===========')
    # Release GPU memory
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()


if __name__ == '__main__':
    try:
        mp.set_start_method('spawn', force=True)

        mainid = sqlscript.get_main_id()

        # Set up logging
        os.environ['MAIN_PID'] = str(os.getpid())
        loggingConfig.setup_logging(mainid=mainid)
        logger = logging.getLogger(__name__)

        args = parse_arguments()
        
        sqlscript.write_to_main_record(mainid, args.dataset_name)
        main(args, mainid)
        sqlscript.update_main_record_status(mainid, 'Success')
    except Exception as e:
        print(f"An error occurred: \n {e}")
        logger.error(traceback.format_exc())
        sqlscript.update_main_record_status(mainid, 'Error')
    finally:
        # rename logger file with mainid
        if mainid is not None:
            logging.shutdown()
            # utils.rename_log_files(mainid)
        else:
            print("Main ID is not available for renaming log files.")


