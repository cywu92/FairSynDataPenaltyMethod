import os
import gc
import torch
import numpy as np
import pandas as pd
import random
import logging
import traceback
from datetime import datetime
import multiprocessing as mp
from multiprocessing import Queue, Process
from collections import deque

from utils import loggingConfig, utils
from utils.parse_args import parse_arguments
from mycodes.myParams import AlgorithmParams, TrainAndPredictParams, FLParams, FLClientParams
from mycodes import sqlscript, dataArrange
from mycodes.trainAndPredict import train_model, predict_client_test_data
import mycodes.myInit as myInit
from mycodes.lossFunction import create_logistic_loss_model
from mycodes import myFLAlg
from mycodes.myFLAlg import calculate_clients_RWs

# Set global seed for reproducibility
def set_seed(seed=42):
    """Set seed for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

set_seed()
torch.set_printoptions(precision=17) # Set the precision for printing
np.set_printoptions(precision=17)


def single_client_training(mainid, init_num, train_data, global_model, alg_params, t_p_params, fl_params, fl_client_params, result_queue):
    try:
        model, loss_fn, fl_client_params = train_model(mainid, init_num, 0, train_data, alg_params, t_p_params, global_model, True, fl_client_params)
        with torch.no_grad():
            theta = model.linear.weight.view(-1).clone().detach()
        # result_queue.put((fl_client_params.client_id, theta.cpu().tolist(), fl_client_params))
        result_queue.put({
                            "client_id": fl_client_params.client_id,
                            "theta": theta.cpu().tolist(),
                            "fl_client_params": fl_client_params
                        })
        
    except Exception as e:
        logger.info(f"[ERROR](client_training) client {fl_client_params.client_id} at round {fl_client_params.round_k}: \n {str(e)}")
        full_traceback = traceback.format_exc()
        logger.error(full_traceback)
        result_queue.put((fl_client_params.client_id, None))
        raise

def client_side_prediction(num_clients, mainid, init_num, round_k, model, loss_fn, alg_params, t_p_params, test_data):
    processes = []
    result_queue = Queue()
    for client_id in range(1, num_clients + 1):
        logger.info(f'(Clients) Start prediction on cleint {client_id} - test data ...')
        p = Process(target=predict_client_test_data, args=(mainid, init_num, client_id, model, loss_fn, alg_params, t_p_params, 'clients', None, test_data[client_id], True, round_k))
        p.start()
        processes.append((p, client_id))
        logger.info(f"(Start) Process PID: {p.pid} = client: {client_id} - test data ...")

    for p, client in processes:
        p.join()
        logger.info(f"(End) Process PID: {p.pid} = client: {client_id} - test data ...")
    pass

def aggregate_global_model(clients_results, fl_params):
    raw_weights = None
    if fl_params.fl_method == 'FedAvg':
        weighted_sum = myFLAlg.FedAvg(clients_results, fl_params)
    elif fl_params.fl_method == 'FairFed':
        weighted_sum, raw_weights = myFLAlg.FairFed(clients_results, fl_params)
    else:
        raise NotImplementedError(f"FL method '{fl_params.fl_method}' is not supported yet.")
    
    return weighted_sum, raw_weights

# Main training entry point for FedAvg
def main(args, mainid):
    alg_params = AlgorithmParams()
    t_p_params = TrainAndPredictParams()
    fl_params = FLParams()

    memo = ''
    # moving loss average for convergence check
    loss_converged = False
    loss_buffer = deque(maxlen=5)
    prev_moving_avg = None

    scenario_start_time = datetime.now()

    # update params if terminal input
    alg_params.update_terminal_params(args)
    fl_params.update_terminal_params(args)

    current_time = datetime.now().strftime("%Y%m%d_%H%M%S")
    logger.info(f'=========== {current_time} - start main_FL.py; mainid = {mainid} ===========')
    logger.error(f'=========== {current_time} - start main_FL.py; mainid = {mainid} ===========') 

    # Load dataset
    logger.info(f'Loading training & testing datasets ...')
    train_data, test_data = utils.load_multi_data(alg_params.data_path)
    num_clients = len(train_data)

    client_train_data_sizes = [len(train_data[cid]) for cid in range(1, num_clients+1)]
    if fl_params.b_local_RW:
        local_RWs = calculate_clients_RWs(train_data)
        fl_params.set_params(local_RWs=local_RWs)
    fl_params.set_params(fair_metric=alg_params.fair_constr,
                         num_clients=num_clients,
                         client_train_data_sizes=client_train_data_sizes)

    alg_params_filter = {key: value for key, value in alg_params.__dict__.items() if not key.startswith('init')}
    logger.info(f'alg_params: {alg_params_filter}')
    logger.info(f't_p_params: {t_p_params.__dict__}')
    logger.info(f'fl_params: {fl_params.__dict__}')

    # test_data for overall system evaluation used (not for individual client)
    test_data_all = pd.concat([test_data[cid] for cid in range(1, num_clients + 1)], ignore_index=True)

    # Scenario cnt
    init_num = 0
    # Initialize parameters
    logger.info(f'Reading params ...')
    sqlscript.write_to_sub_record_fl(mainid, init_num, fl_params.fl_method, num_clients, fl_params.init_theta)

    # Initial global model: zeros
    num_features = train_data[1].shape[1] - 1  # remove label column
    global_model = myInit.initialize_theta(num_features, method=fl_params.init_theta)
    prev_global_model = global_model.clone().detach()
    raw_weights = None

    for round_k in range(1, fl_params.max_iterations + 1):
        logger.info(f'============== mainid: {mainid}, Communication Round: {round_k} ==============')

        # Run client-side logistic regression via multiprocessing
        result_queue = Queue()
        processes = []
        for client_id in range(1, num_clients + 1):
            
            fl_client_params = FLClientParams(fl_params.fl_method, alg_params.fair_constr, client_id, round_k)
            
            if fl_params.fl_method == 'FairFed':
                if raw_weights is None:
                    total_size = sum(fl_params.client_train_data_sizes)
                    fl_client_params.set_params(prev_raw_weight=fl_params.client_train_data_sizes[client_id - 1] / total_size)
                else:
                    fl_client_params.set_params(prev_raw_weight=raw_weights[client_id - 1])

            if fl_params.b_local_RW:
                fl_client_params.set_params(b_local_RW=fl_params.b_local_RW ,local_RW=fl_params.local_RWs[client_id - 1])

            p = Process(target=single_client_training,
                        args=(mainid, init_num, train_data[client_id], global_model, alg_params, t_p_params, fl_params, fl_client_params, result_queue))
            p.start()
            processes.append((p, client_id))
            logger.info(f"(Start) Round: {round_k}, Process PID: {p.pid}, client_id: {client_id}")

        for p, client in processes:
            p.join()
            if p.is_alive():
                logger.error(f"Round: {round_k}, Process {p.pid} for client {client_id} did not terminate after join.")
            else:
                logger.info(f"(End) Round: {round_k}, Process PID: {p.pid}, client_id: {client_id}")

        # Collect client results
        logger.info(f"Round: {round_k}, Get results from single_client_training ...")
        clients_results = [] # [client_id, [client_param]]
        for _ in processes:
            if not result_queue.empty():
                clients_results.append(result_queue.get())
            else:
                logger.error("Queue was empty before getting all results")

        # Sort clients results by client_id
        clients_results.sort(key=lambda x: x["client_id"])

        # Aggregate into new global model
        global_model, raw_weights = aggregate_global_model(clients_results, fl_params)

        # Save server model to DB
        df_theta = dataArrange.arrange_theta_to_df_fl(mainid, init_num, round_k, 0, global_model)
        sqlscript.write_to_server_theta_fl(df_theta)

        # Client side prediction: using the server model to evaluate on each client's testing data
        model, _, loss_fn = create_logistic_loss_model(input_dim=len(global_model), init_method=alg_params.init_theta_method, user_given_weights=global_model)
        client_side_prediction(num_clients, mainid, init_num, round_k, model, loss_fn, alg_params, t_p_params, test_data)

        # # Evaluate on whole test data
        # loss, acc, sp, eo = evaluate_global_model(global_model, test_data_all, alg_params)
        # fl_server_result = FLServerResults(mainid, round_k, global_model.numpy().tolist(), loss, acc, sp, eo)
        # sqlscript.write_to_fedavg_server_results(fl_server_result)

        # Predict on the overall test data (among diff clients in the whole system) using the model trained on synthetic data
        logger.info(f'(Clients) Start prediction on the whole systems for client test data ...')
        test_loss_all = predict_client_test_data(mainid, init_num, 0, model, loss_fn, alg_params, t_p_params, 'sys', None, test_data_all, True, round_k)
        logger.info(f'(Clients) End prediction on the whole systems for client test data ...')


        # Convergence check
        model_diff = torch.norm(global_model - prev_global_model, p=float('inf'))
        logger.info(f'Global model infty-norm between round {round_k} and {round_k-1}: {model_diff:.6e}')
        if round_k == fl_params.max_iterations:
            memo += f'Max iterations {fl_params.max_iterations} reached without convergence.'
            logger.info(memo)
        if model_diff <= fl_params.theta_convergence_tol:
            memo += f'Convergence reached at round {round_k} with model diff {model_diff:.6e} <= tol {fl_params.theta_convergence_tol}.'
            logger.info(memo)
            break

        loss_buffer.append(test_loss_all)
        if len(loss_buffer) == loss_buffer.maxlen:
            moving_avg = sum(loss_buffer) / len(loss_buffer)

            if prev_moving_avg is not None:
                diff = abs(moving_avg - prev_moving_avg)
                if diff < fl_params.tol_moving_loss_avg:
                    loss_converged = True
            prev_moving_avg = moving_avg

        if loss_converged:
            memo += f'Convergence reached at round {round_k} with moving average loss diff {diff:.6e} < tol {fl_params.tol_moving_loss_avg}.'
            logger.info(memo)
            break
    
        prev_global_model = global_model.clone().detach()

    # Record scenario end time
    scenario_end_time  = datetime.now()
    # In milliseconds
    scenario_runtime = (scenario_end_time - scenario_start_time).total_seconds() * 1000

    sqlscript.update_sub_record_status_fl(mainid, init_num, 'Success', memo, scenario_runtime)

    logger.info(f'=========== {current_time} - end main_FL.py; mainid = {mainid} ===========')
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
