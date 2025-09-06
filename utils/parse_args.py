import argparse
import json
from mycodes.myParams import AlgorithmParams, CTGANParams, FLParams

params = AlgorithmParams()
ctgan_params = CTGANParams()
fl_params = FLParams()

def str2bool(v):
    return v.lower() in ('true', '1', 'yes', 'y')

def parse_arguments():
    parser = argparse.ArgumentParser(description="Run algorithm with specified parameters.")

    # Algorithm parameters
    parser.add_argument('--dataset_name', type=str, default=params.dataset_name, help='Training dataset name')
    parser.add_argument('--fair_constr', type=str, default=params.fair_constr, help='Fairness constraint type')
    parser.add_argument('--rho_o_list', type=json.loads, default=params.rho_o_list, help='List of penalized parameter rho for original constraint')
    parser.add_argument('--rho_s_list', type=json.loads, default=params.rho_s_list, help='List of penalized parameter rho for synthetic constraint')
    parser.add_argument('--lambda_o', type=float, default=params.lambda_o, help='Regularization parameter lambda for original constraint')
    parser.add_argument('--lambda_i', type=float, default=params.lambda_i, help='Regularization parameter lambda for inner constraint')
    parser.add_argument('--lambda_xhat', type=float, default=params.lambda_xhat, help='Regularization parameter lambda for outer problem (synthetic data features)')
    parser.add_argument('--N_s', type=int, default=params.N_s, help='Number of samples in synthetic data')
    parser.add_argument('--syn_1_skip', type=bool, default=params.syn_1_skip, help='Skip the first synthetic data generation')
    parser.add_argument('--syn_1_mainid', type=json.loads, default=params.syn_1_mainid, help='Main ID for the first synthetic data generation')
    parser.add_argument('--syn_2_skip', type=bool, default=params.syn_2_skip, help='Skip the second synthetic data generation')
    
    # DP-CTGAN parameters
    parser.add_argument('--ctgan_epochs', type=int, default=ctgan_params.epochs, help='Number of epochs for CTGAN')
    parser.add_argument('--ctgan_batch_size', type=int, default=ctgan_params.batch_size, help='Batch size for CTGAN')
    parser.add_argument('--ctgan_pac', type=int, default=ctgan_params.pac, help='Number of PAC samples for CTGAN')
    parser.add_argument('--ctgan_G_lr', type=float, default=ctgan_params.generator_lr, help='Learning rate for generator in CTGAN')
    parser.add_argument('--ctgan_D_lr', type=float, default=ctgan_params.discriminator_lr, help='Learning rate for discriminator in CTGAN')
    parser.add_argument('--dpctgan_sigma', type=float, default=ctgan_params.sigma, help='Noise scale for DP-CTGAN')

    # Federated Learning parameters
    parser.add_argument('--fl_method', type=str, default=fl_params.fl_method, help='Federated learning method')
    parser.add_argument('--FairFed_beta', type=float, default=fl_params.FairFed_beta, help='FairFed beta parameter')
    parser.add_argument('--b_local_RW', type=str2bool, default=fl_params.b_local_RW, help='Use local debias RWs in FL')
    

    return parser.parse_args()