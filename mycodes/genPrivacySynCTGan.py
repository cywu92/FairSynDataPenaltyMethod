import pandas as pd
import numpy as np
import torch
import os
import gc
import time
import random
# import matplotlib
# matplotlib.use('Agg')
import plotly.io as pio
from PIL import Image
import io

import sys
current_dir = os.path.dirname(os.path.abspath(__file__))
parent_dir = os.path.dirname(current_dir)
sys.path.append(parent_dir)
from utils import loggingConfig, utils
from mycodes.myParams import AlgorithmParams, CTGANParams
from mycodes.plotSynColumns import plot_column_figs

import sdv
# from sdv.single_table import CTGANSynthesizer
# ctgan_sdv.save('ctgan_sdv_model.pkl')
# loaded_ctgan_sdv = CTGANSynthesizer.load('ctgan_sdv_model.pkl')
from mycodes.ctgan.myctgan import CTGAN
# from ctgan import CTGAN
from mycodes.ctgan.mydpctgan import DPCTGANSynthesizer
from sdv.metadata import SingleTableMetadata
from sdv.evaluation.single_table import run_diagnostic, evaluate_quality
# from sdv.evaluation.single_table import get_column_plot, get_column_pair_plot

def set_all_seeds(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False
    torch.cuda.manual_seed_all(seed)
    os.environ['PYTHONHASHSEED'] = str(seed)

# real => fair => privacy
def update_metadata(metadata, dataset_name):
    if dataset_name == 'law':
        metadata.update_column(
            column_name='pass_bar',
            sdtype='categorical'
        )
        metadata.update_column(
            column_name='race',
            sdtype='categorical'
        )
        metadata.update_column(
            column_name='fulltime',
            sdtype='numerical'
        )
    
    elif dataset_name == 'dutch':
        metadata.update_column(
            column_name='sex',
            sdtype='categorical'
        )
        metadata.update_column(
            column_name='occupation',
            sdtype='categorical'
        )

    return metadata


# real => fair => privacy
def get_discrete_columns(dataset_name):
    if dataset_name == 'law':
        discrete_columns = ['race',
                            'pass_bar'
                        ]
        
    elif dataset_name == 'dutch':
        discrete_columns = ['sex',
                            'occupation'
                        ]

    return discrete_columns

def show_diagnostic(synthetic_data_1, synthetic_data_2, metadata, ctgan_params):
    diagnostic = run_diagnostic(
        real_data=synthetic_data_1,
        synthetic_data=synthetic_data_2,
        metadata=metadata,
        verbose=ctgan_params.verbose
    )

    print(diagnostic.get_details(property_name='Data Validity'))
    print(diagnostic.get_details(property_name='Data Structure'))

def show_quality_report(synthetic_data_1, synthetic_data_2, metadata, ctgan_params):
    quality_report = evaluate_quality(
        real_data=synthetic_data_1,
        synthetic_data=synthetic_data_2,
        metadata=metadata,
        verbose=ctgan_params.verbose
    )

    print(quality_report.get_details(property_name='Column Shapes'))
    print(quality_report.get_details(property_name='Column Pair Trends'))


def gen_CTGAN_syn_data(mainid, init_num, client_id, real_data, synthetic_data_1, alg_params, ctgan_params, ctgan_path=None):

    # Update metadata
    metadata = SingleTableMetadata()
    metadata.detect_from_dataframe(synthetic_data_1)
    metadata.validate()
    metadata = update_metadata(metadata, alg_params.dataset_name)

    discrete_columns = get_discrete_columns(alg_params.dataset_name)

    syn_alg = ctgan_params.synthesizer_alg
    synthesizer = CTGAN if syn_alg == 'ctgan' else DPCTGANSynthesizer

    # Fit CTGAN
    if ctgan_path is None:
        try:
            set_all_seeds(ctgan_params.seed)
            # ctgan = CTGAN(log_frequency=False, epochs=ctgan_params.epochs, verbose=ctgan_params.verbose, batch_size=ctgan_params.batch_size, pac=ctgan_params.pac) # epochs=10, 
            
            if syn_alg == 'ctgan':
                ctgan = synthesizer(log_frequency=False, epochs=ctgan_params.epochs, verbose=ctgan_params.verbose,
                                    batch_size=ctgan_params.batch_size, pac=ctgan_params.pac,
                                    generator_lr=ctgan_params.generator_lr, discriminator_lr=ctgan_params.discriminator_lr) # epochs=10, 
            else: # dpctgan
                ctgan = synthesizer(log_frequency=False, epochs=ctgan_params.epochs, verbose=ctgan_params.verbose,
                                    batch_size=ctgan_params.batch_size, pac=ctgan_params.pac,
                                    generator_lr=ctgan_params.generator_lr, discriminator_lr=ctgan_params.discriminator_lr, # epochs=10,
                                    clip_coeff=ctgan_params.clip_coeff, sigma=ctgan_params.sigma, target_epsilon=ctgan_params.target_epsilon, target_delta=ctgan_params.target_delta
                                    )  
            ctgan.set_random_state(ctgan_params.seed)
            start_time = time.time()
            # train the CTGAN model
            ctgan.fit(synthetic_data_1, discrete_columns)
            end_time = time.time()
            print(f"Training time: {end_time - start_time:.2f} seconds")
            if syn_alg != 'ctgan':
                print(ctgan.get_config())

            # Save CTGAN model
            dir_name = f'{syn_alg}_model/{syn_alg}_id_{mainid}_num_{init_num}'
            utils.mkdir(dir_name)
            ctgan.save(f'{dir_name}/ct_syn_id_{mainid}_num_{init_num}_c_{client_id}.pkl')

            # Save CTGAN loss
            loss_df = ctgan.loss_values
            dir_name = f'{syn_alg}_loss/{syn_alg}_id_{mainid}_num_{init_num}'
            utils.mkdir(dir_name)
            loss_df.to_csv(f'{dir_name}/ct_syn_id_{mainid}_num_{init_num}_c_{client_id}_loss.csv', index=False)
        except Exception as e:
            print(f"An error occurred (gen_CTGAN_syn_data): \n {e}")
    else:
        # ctgan = CTGAN.load(ctgan_path)
        ctgan = synthesizer.load(ctgan_path)

    # Generate synthetic data
    set_all_seeds(ctgan_params.seed) 
    ctgan.set_random_state(ctgan_params.seed)
    synthetic_data_2 = ctgan.sample(n=ctgan_params.num_rows)

    if ctgan_params.show_diagnostic:
        show_diagnostic(synthetic_data_1, synthetic_data_2, metadata, ctgan_params)

    if ctgan_params.show_quality_report:
        show_quality_report(synthetic_data_1, synthetic_data_2, metadata, ctgan_params)

    if ctgan_params.plot_column_figs:
        plot_column_figs(mainid, init_num, client_id, real_data, synthetic_data_1, synthetic_data_2, metadata, alg_params)

    # Release memory
    del ctgan
    gc.collect()
    torch.cuda.empty_cache()
    torch.cuda.ipc_collect()

    return synthetic_data_2


if __name__ == '__main__':
    alg_params = AlgorithmParams()
    ctgan_params = CTGANParams()

    mainid = 178
    init_num = 0
    client_id = 1
    synthetic_data_1_path = 'syn_data_1/synthetic_mainid_178_num_0/syn_id_178_num_0_c_1.csv'
    synthetic_data_1 = pd.read_csv(synthetic_data_1_path)
    real_data_path = 'datasets/20240615_021000_2/law_20240615_train_1.csv'
    real_data = pd.read_csv(real_data_path)
    ctgan_path = 'CTGAN_model/ctgan_id_178_num_0/ct_syn_id_178_num_0_c_1.pkl'

    synthetic_data_2 = gen_CTGAN_syn_data(mainid, init_num, client_id, real_data, synthetic_data_1, alg_params, ctgan_params, ctgan_path)
    pass