from utils.db import get_db_connection
import logging
import traceback
import math
import numpy as np

logger = logging.getLogger(__name__)

def nan_to_none(value): # value must be a float, can't be None
    return None if math.isnan(value) else value

def inf_val(val, default=1e8):
    return default if np.isinf(val) or np.isnan(val) else val

######################## (Select from db) ############################

def get_main_id():
    query = "SELECT max(id)+1 as id FROM fairsyn.p1_syndata_main_record;"
    db = get_db_connection()
    result = db.execute_read_query(query)
    db.close()

    if result[0][0] == None:
        return 1
    else:
        return result[0][0]
    
def get_syn_1_path(mainid_list, client_id, rho_o):
    query = f"""
            select SUBSTRING_INDEX(syn_file_path, ',', 1) AS syn_file_path
            from fairsyn.p1_syndata_client_record
            where id in ({mainid_list})
                and client_id = {client_id} 
                and rho_o = {rho_o}
            ;
            """
    db = get_db_connection()
    result = db.execute_read_query(query)
    db.close()

    if result[0][0] == None:
        return 1
    else:
        return result[0][0]
    
def select_write_params_record():
    query = """
            SELECT config_group, idx, param1 as param
            FROM fairsyn.p1_syndata_config
            WHERE param2 = 'W'
            ORDER BY config_group, idx;
            """
    db = get_db_connection()
    results = db.execute_read_query_to_df(query)
    db.close()
    return results
    
def select_testing_data_path(mainid):
    query = f"""SELECT value as ds_path FROM fairsyn.p1_syndata_param_record
                where id = '{mainid}'
                    and config_group = 'AlgorithmParams'
                    and param = 'test_file_name';"""
    db = get_db_connection()
    results = db.execute_read_query(query)
    db.close()

    if results[0][0] == None:
        return 1
    else:
        return results[0][0]
    
def select_sub_record(mainid):
    query = f"SELECT * FROM fairsyn.p1_syndata_sub_record WHERE id = {mainid} and init_num > 0;"
    db = get_db_connection()
    results = db.execute_read_query(query)
    db.close()
    return results

def select_inner_theta(mainid, init_num):
    query = f"SELECT theta FROM fairsyn.p1_syndata_inner_theta WHERE id = {mainid} and init_num = {init_num};"
    db = get_db_connection()
    results = db.execute_read_query(query)
    db.close()
    return results

######################## (Update db) ############################
def update_main_record_status(mainid, status):
    query = f"UPDATE fairsyn.p1_syndata_main_record SET status = '{status}' WHERE id = {mainid};"
    try:
        db = get_db_connection()
        db.execute_write_query(query)
    except Exception as e:
        print(f"An error occurred: \n {e}")
        logger.error(traceback.format_exc())
        raise
    finally:
        db.close()

def update_main_record_memo(mainid, memo):
    query = f"UPDATE fairsyn.p1_syndata_main_record SET memo = '{memo}' WHERE id = {mainid};"
    try:
        db = get_db_connection()
        db.execute_write_query(query)
    except Exception as e:
        print(f"An error occurred: \n {e}")
        logger.error(traceback.format_exc())
        raise
    finally:
        db.close()

def update_sub_record_status(mainid, init_num, status, memo, runtime):
    formatted_runtime = "{:.3f}".format(runtime / 1000)
    query = "UPDATE fairsyn.p1_syndata_sub_record SET status = %s, memo = %s, runtime = SEC_TO_TIME(%s) WHERE id = %s AND init_num = %s;"
    params = (status, memo, formatted_runtime, mainid, init_num)
    # query = f"UPDATE fairsyn.syndata_sub_record SET status = '{status}', memo = '{memo}' WHERE id = {mainid} AND init_num = {init_num};"
    try:
        db = get_db_connection()
        db.execute_write_query(query, params)
    except Exception as e:
        print(f"An error occurred: \n {e}")
        logger.error(traceback.format_exc())
        raise
    finally:
        db.close()

def update_sub_record_status_fl(mainid, init_num, status, memo, runtime):
    formatted_runtime = "{:.3f}".format(runtime / 1000)
    query = "UPDATE fairsyn.p1_syndata_sub_record_fl SET status = %s, memo = %s, runtime = SEC_TO_TIME(%s) WHERE id = %s AND init_num = %s;"
    params = (status, memo, formatted_runtime, mainid, init_num)
    # query = f"UPDATE fairsyn.syndata_sub_record SET status = '{status}', memo = '{memo}' WHERE id = {mainid} AND init_num = {init_num};"
    try:
        db = get_db_connection()
        db.execute_write_query(query, params)
    except Exception as e:
        print(f"An error occurred: \n {e}")
        logger.error(traceback.format_exc())
        raise
    finally:
        db.close()

def update_client_record_status(mainid, init_num, client_id, status, file_path, runtime):
    formatted_runtime = "{:.3f}".format(runtime / 1000)
    query = "UPDATE fairsyn.p1_syndata_client_record SET status = %s, syn_file_path = %s, runtime = SEC_TO_TIME(%s) WHERE id = %s AND init_num = %s AND client_id = %s;"
    params = (status, file_path, formatted_runtime, mainid, init_num, client_id)
    # query = f"UPDATE fairsyn.syndata_sub_record SET status = '{status}', memo = '{memo}' WHERE id = {mainid} AND init_num = {init_num};"
    try:
        db = get_db_connection()
        db.execute_write_query(query, params)
    except Exception as e:
        print(f"An error occurred: \n {e}")
        logger.error(traceback.format_exc())
        raise
    finally:
        db.close()


def update_outer_run_log(outer_results):
    # linear_system_flag, final_run_k_flag, runtime, status, memo
    # {outer_results.linear_system_flag}, {outer_results.final_run_k_flag}, {outer_results.runtime}, {outer_results.status}, {outer_results.memo}
    query = """UPDATE fairsyn.p1_syndata_outer_run_log_detail
            SET obj_val = %s,
            norm_grad_2_P_xhat = %s, norm_grad_infty_P_xhat = %s, maxabs_x_xhat_diff = %s, minabs_x_xhat_diff = %s,
            rho_o = %s, rho_s = %s,
            constr_val_orig = %s, constr_val_syn = %s,
            alpha_xhat=%s
            WHERE
            id = %s AND init_num = %s AND outer_iter = %s AND client_id  = %s;"""
    params = (
                outer_results.obj_val,
                nan_to_none(outer_results.norm_grad_2_xhat),
                nan_to_none(outer_results.norm_grad_infty_xhat),
                nan_to_none(outer_results.maxabs_x_xhat_diff),
                nan_to_none(outer_results.minabs_x_xhat_diff),
                outer_results.rho_o,
                outer_results.rho_s,
                outer_results.constr_val_orig,
                outer_results.constr_val_syn,
                nan_to_none(outer_results.alpha_xhat),
                outer_results.mainid,
                outer_results.init_num,
                outer_results.k,
                outer_results.client_id
            )
    try:
        db = get_db_connection()
        db.execute_write_query(query, params)
    except Exception as e:
        print(f"An error occurred: \n {e}")
        logger.error(traceback.format_exc())
        raise
    finally:
        db.close()

def update_outer_run_status(outer_results):
    query = f"""UPDATE fairsyn.p1_syndata_outer_run_log_detail 
            SET final_run_k_flag = '{outer_results.final_run_k_flag}', status = '{outer_results.status}', memo = '{outer_results.memo}', runtime = SEC_TO_TIME({outer_results.runtime/1000:.3f}) 
            WHERE id = {outer_results.mainid} AND init_num = {outer_results.init_num} AND client_id = {outer_results.client_id} AND outer_iter = {outer_results.k};"""
    try:
        db = get_db_connection()
        db.execute_write_query(query)
    except Exception as e:
        print(f"An error occurred: \n {e}")
        logger.error(traceback.format_exc())
        raise
    finally:
        db.close()

def update_outer_LS_flag(mainid, init_num, client_id, k, flag):
    query = f"""UPDATE fairsyn.p1_syndata_outer_run_log_detail 
            SET linear_system_flag = '{flag}'
            WHERE id = {mainid} AND init_num = {init_num} AND client_id = {client_id} AND outer_iter = {k};"""
    try:
        db = get_db_connection()
        db.execute_write_query(query)
    except Exception as e:
        print(f"An error occurred: \n {e}")
        logger.error(traceback.format_exc())
        raise
    finally:
        db.close()

def update_to_LBFGS_log(state_n_iter, after_t, after_gtd, after_d_abmax):
    query = f"""UPDATE fairsyn.p1_syndata_LBFGS_run_log 
            SET after_t = {after_t}, after_gtd = {after_gtd}, after_d_abmax = {after_d_abmax}
            WHERE state_n_iter = {state_n_iter};"""

    try:
        db = get_db_connection()
        db.execute_write_query(query)
    except Exception as e:
        print(f"An error occurred: \n {e}")
        logger.error(traceback.format_exc())
        raise
    finally:
        db.close()

def update_to_LBFGS_LS_log(state_n_iter, ls_t, ls_loss, ls_flat_grad_abmax, ls_x_max, ls_x_min, ls_memo):
    query = f"""UPDATE fairsyn.p1_syndata_LBFGS_run_log
            SET ls_t = {ls_t}, ls_loss = {inf_val(ls_loss)}, ls_grad_abmax = {ls_flat_grad_abmax}, ls_x_max = {ls_x_max}, ls_x_min = {ls_x_min}, ls_memo = '{ls_memo}'
            WHERE state_n_iter = {state_n_iter};"""

    try:
        db = get_db_connection()
        db.execute_write_query(query)
    except Exception as e:
        print(f"An error occurred: \n {e}")
        logger.error(traceback.format_exc())
        raise
    finally:
        db.close()

######################## (Write to db) ############################

def write_to_main_record(mainid, dataset_name):
    query = f"INSERT INTO fairsyn.p1_syndata_main_record (id, dataset, status) VALUES ({mainid}, '{dataset_name}', 'Running');"
    try:
        db = get_db_connection()
        db.execute_write_query(query)
    except Exception as e:
        print(f"An error occurred: \n {e}")
        logger.error(traceback.format_exc())
        raise
    finally:
        db.close()

def write_to_sub_record(mainid, init_num, num_clients, init_xhat, init_shat_yhat, init_theta, constr_imposed_orig, constr_imposed_syn, rho_o, rho_s):
    query = """INSERT INTO fairsyn.p1_syndata_sub_record 
            SET id=%s, init_num=%s, client_cnt=%s, init_xhat=%s, init_shat_yhat=%s, init_theta=%s, constr_imposed_orig=%s, constr_imposed_syn=%s, rho_o=%s, rho_s=%s, status = 'Running';"""
    params = (mainid, init_num, num_clients, init_xhat, init_shat_yhat, init_theta, constr_imposed_orig, constr_imposed_syn, rho_o, rho_s)  

    try:
        db = get_db_connection()
        db.execute_write_query(query, params)
    except Exception as e:
        print(f"An error occurred: \n {e}")
        logger.error(traceback.format_exc())
        raise
    finally:
        db.close()

def write_to_sub_record_fl(mainid, init_num, fl_method, num_clients, init_theta):
    query = """INSERT INTO fairsyn.p1_syndata_sub_record_fl
            SET id=%s, init_num=%s, fl_method=%s, client_cnt=%s, init_theta=%s, status = 'Running';"""
    params = (mainid, init_num, fl_method, num_clients, init_theta)  

    try:
        db = get_db_connection()
        db.execute_write_query(query, params)
    except Exception as e:
        print(f"An error occurred: \n {e}")
        logger.error(traceback.format_exc())
        raise
    finally:
        db.close()

def write_to_client_record(mainid, init_num, client_id, constr_imposed_orig, constr_imposed_syn, rho_o, rho_s):
    query = """INSERT INTO fairsyn.p1_syndata_client_record 
            SET id=%s, init_num=%s, client_id=%s, constr_imposed_orig=%s, constr_imposed_syn=%s, rho_o=%s, rho_s=%s, status = 'Running';"""
    params = (mainid, init_num, client_id, constr_imposed_orig, constr_imposed_syn, rho_o, rho_s)  

    try:
        db = get_db_connection()
        db.execute_write_query(query, params)
    except Exception as e:
        print(f"An error occurred: \n {e}")
        logger.error(traceback.format_exc())
        raise
    finally:
        db.close()


def write_to_param_record(df):
    db = get_db_connection()
    db.df_to_db(df, 'p1_syndata_param_record')
    db.close()

def write_to_inner_theta(df):
    db = get_db_connection()
    db.df_to_db(df, 'p1_syndata_inner_theta')
    db.close()

def write_to_inner_theta_fl(df):
    db = get_db_connection()
    db.df_to_db(df, 'p1_syndata_inner_theta_fl')
    db.close()

def write_to_server_theta(df):
    db = get_db_connection()
    db.df_to_db(df, 'p1_syndata_server_theta')
    db.close()

def write_to_server_theta_fl(df):
    db = get_db_connection()
    db.df_to_db(df, 'p1_syndata_server_theta_fl')
    db.close()

def write_to_LBFGS_log_df(df):
    db = get_db_connection()
    db.df_to_db(df, 'p1_syndata_lbfgs_run_log')
    db.close()

def write_to_inner_run_log(mainid, init_num, client_id, k, syn_type, inner_results):
    query = f"""INSERT INTO fairsyn.p1_syndata_inner_run_log 
            (id, init_num, client_id, outer_iter, syn_type, init_loss_inf_flag, init_obj_val, obj_val, norm_grad_2, norm_grad_infty, total_iter, hessian_nan_flag, memo) 
            VALUES ({mainid}, {init_num}, {client_id}, {k}, '{syn_type}', '{inner_results.b_init_loss_inf}', {inf_val(inner_results.init_loss)}, {inf_val(inner_results.loss)}, {inner_results.norm_grad_2}, {inner_results.norm_grad_infty}, {inner_results.t}, '{inner_results.b_hessian_nan}', '{inner_results.memo}');"""
    try:
        db = get_db_connection()
        db.execute_write_query(query)
    except Exception as e:
        print(f"An error occurred: \n {e}")
        logger.error(traceback.format_exc())
        raise
    finally:
        db.close()

def write_to_outer_run_log(mainid, init_num, client_id, k, inner_results) :
    query = f"""INSERT INTO fairsyn.p1_syndata_outer_run_log_detail 
            (id, init_num, client_id, outer_iter,
            sub_final_obj, sub_norm_grad_2, sub_norm_grad_infty, sub_total_update, sub_runtime, sub_memo) 
            VALUES 
            ({mainid}, {init_num}, {client_id}, {k},
            {inf_val(inner_results.loss)}, {inner_results.norm_grad_2}, {inner_results.norm_grad_infty}, {inner_results.t}, SEC_TO_TIME({inner_results.inner_runtime/1000:.3f}), '{inner_results.memo}');"""            
    try:
        db = get_db_connection()
        db.execute_write_query(query)
    except Exception as e:
        print(f"An error occurred: \n {e}")
        logger.error(traceback.format_exc())
        raise
    finally:
        db.close()

def write_to_pred_details(ds_type, pred_results):
    if ds_type == 'train':
        table_name = 'p1_syndata_train_ds_pred_result_detail'
    elif ds_type == 'test':
        table_name = 'p1_syndata_test_ds_pred_result_detail'

    query = f"""INSERT INTO fairsyn.{table_name} 
            (id, init_num, client_id, ds_training_type, loss, cov_s_pred, corr_s_pred,
             overall_acc, overall_TP, overall_TN, overall_FP, overall_FN, overall_cnt,
             priv_acc, priv_TP, priv_TN, priv_FP, priv_FN, priv_cnt,
             upriv_acc, upriv_TP, upriv_TN, upriv_FP, upriv_FN, upriv_cnt) 
            VALUES 
            ({pred_results.mainid}, {pred_results.init_num}, {pred_results.client_id}, '{pred_results.ds_training_type}', {inf_val(pred_results.loss)}, {pred_results.cov_s_pred}, {pred_results.corr_s_pred},
            {pred_results.overall_acc}, {pred_results.overall_TP}, {pred_results.overall_TN}, {pred_results.overall_FP}, {pred_results.overall_FN}, {pred_results.overall_cnt},
             {pred_results.priv_acc}, {pred_results.priv_TP}, {pred_results.priv_TN}, {pred_results.priv_FP}, {pred_results.priv_FN}, {pred_results.priv_cnt},
             {pred_results.upriv_acc}, {pred_results.upriv_TP}, {pred_results.upriv_TN}, {pred_results.upriv_FP}, {pred_results.upriv_FN}, {pred_results.upriv_cnt});"""
    try:
        db = get_db_connection()
        db.execute_write_query(query)
    except Exception as e:
        print(f"An error occurred: \n {e}")
        logger.error(traceback.format_exc())
        raise
    finally:
        db.close()

def write_to_pred_details_fl(ds_type, pred_results, round_k):
    if ds_type == 'train':
        table_name = 'p1_syndata_train_ds_pred_result_detail_fl'
    elif ds_type == 'test':
        table_name = 'p1_syndata_test_ds_pred_result_detail_fl'

    query = f"""INSERT INTO fairsyn.{table_name} 
            (id, init_num, client_id, round_k, loss, cov_s_pred, corr_s_pred,
             overall_acc, overall_TP, overall_TN, overall_FP, overall_FN, overall_cnt,
             priv_acc, priv_TP, priv_TN, priv_FP, priv_FN, priv_cnt,
             upriv_acc, upriv_TP, upriv_TN, upriv_FP, upriv_FN, upriv_cnt) 
            VALUES 
            ({pred_results.mainid}, {pred_results.init_num}, {pred_results.client_id}, {round_k}, {inf_val(pred_results.loss)}, {pred_results.cov_s_pred}, {pred_results.corr_s_pred},
            {pred_results.overall_acc}, {pred_results.overall_TP}, {pred_results.overall_TN}, {pred_results.overall_FP}, {pred_results.overall_FN}, {pred_results.overall_cnt},
             {pred_results.priv_acc}, {pred_results.priv_TP}, {pred_results.priv_TN}, {pred_results.priv_FP}, {pred_results.priv_FN}, {pred_results.priv_cnt},
             {pred_results.upriv_acc}, {pred_results.upriv_TP}, {pred_results.upriv_TN}, {pred_results.upriv_FP}, {pred_results.upriv_FN}, {pred_results.upriv_cnt});"""
    try:
        db = get_db_connection()
        db.execute_write_query(query)
    except Exception as e:
        print(f"An error occurred: \n {e}")
        logger.error(traceback.format_exc())
        raise
    finally:
        db.close()

def write_to_pred_df(ds_type, df):
    if ds_type == 'train':
        table_name = 'p1_syndata_train_ds_pred_result_df'
    elif ds_type == 'test':
        table_name = 'p1_syndata_test_ds_pred_result_df'

    try:
        db = get_db_connection()
        db.df_to_db(df, table_name)
    except Exception as e:
        print(f"An error occurred: \n {e}")
        logger.error(traceback.format_exc())
        raise
    finally:
        db.close()


def write_to_LBFGS_iter1_log(state_n_iter, loss, H_diag):
    query = f"""INSERT INTO fairsyn.p1_syndata_LBFGS_run_log 
            (state_n_iter, loss, H_diag)
            VALUES
            ({state_n_iter}, {inf_val(loss)}, {H_diag});"""

    try:
        db = get_db_connection()
        db.execute_write_query(query)
    except Exception as e:
        print(f"An error occurred: \n {e}")
        logger.error(traceback.format_exc())
        raise
    finally:
        db.close()

def write_to_LBFGS_log(state_n_iter, num_old, loss, t, H_diag, ys, yy, ro, y_abmax, s_abmax, d_abmax, flat_grad_abmax, prev_flat_grad_abmax):
    ro = 999999999999 if math.isinf(ro) else ro # ro could be inf due to ys=0 from t=0 and then s=0
    
    query = f"""INSERT INTO fairsyn.p1_syndata_LBFGS_run_log 
            (state_n_iter, num_old, loss, t, H_diag, ys, yy, ro, y_abmax, s_abmax, d_abmax, grad_abmax, prev_grad_abmax)
            VALUES
            ({state_n_iter}, {num_old}, {inf_val(loss)}, {t}, {H_diag}, {ys}, {yy}, {ro}, {y_abmax}, {s_abmax}, {d_abmax}, {flat_grad_abmax}, {prev_flat_grad_abmax});"""

    try:
        db = get_db_connection()
        db.execute_write_query(query)
    except Exception as e:
        print(f"An error occurred: \n {e}")
        logger.error(traceback.format_exc())
        raise
    finally:
        db.close()


###########################################

def select_all(table_name):
    query = f"SELECT * FROM {table_name};"
    db = get_db_connection()
    results = db.execute_read_query(query)
    db.close()
    return results

def insert_into(table_name, columns, values):
    placeholders = ", ".join(["%s"] * len(values))
    return (f"INSERT INTO {table_name} ({', '.join(columns)}) VALUES ({placeholders});", values)

def update_set(table_name, set_statement, condition):
    return f"UPDATE {table_name} SET {set_statement} WHERE {condition};"

def delete_from(table_name, condition):
    return f"DELETE FROM {table_name} WHERE {condition};"