from utils.db import get_db_connection
import logging
import traceback
import math

def select_tradeoff_constr_equal():
    query = """
            select s.rho_o, s.rho_s, r.*
            from fairsyn.p1_syndata_sub_record s, fairsyn.v_p1_syndata_pred_fair_result r
            where s.id = r.id
                and s.init_num = r.init_num
                and s.id in (23, 24, 25)
                and r.id in (23, 24, 25)
                and r.client_id = 0;
            """
    db = get_db_connection()
    results = db.execute_read_query_to_df(query)
    db.close()
    return results

def select_tradeoff_constr_equal_syn_test():
    query = """            
            select s.rho_o, s.rho_s, r.*
            from fairsyn.p1_syndata_sub_record s, fairsyn.v_p1_syndata_pred_fair_result r
            where s.id = r.id
                and s.init_num = r.init_num
                and ((s.id between 40 and 44) or (s.id, s.init_num) in ((23, 0), (25, 0), (25, 1), (25, 2)))
                and ((r.id between 40 and 44) or (r.id, r.init_num) in ((23, 0), (25, 0), (25, 1), (25, 2)))
                and r.client_id = 0
            order by CAST(s.rho_o AS UNSIGNED), CAST(s.rho_s AS UNSIGNED);
            """
    db = get_db_connection()
    results = db.execute_read_query_to_df(query)
    db.close()
    return results

def select_tradeoff_lambda_i_syn_test():
    query = """            
            select s.rho_o, s.rho_s, i.lambda_i, r.*
            from fairsyn.p1_syndata_sub_record s, fairsyn.v_p1_syndata_pred_fair_result r,
            (select 54 as id, 1e-5 as lambda_i union 
                select 63, 1e-3 union
                select 64, 1e-4 union
                select 65, 1e-6 union
                select 66, 1e-8
            ) i
            where s.id = r.id
                and s.id = i.id
                and s.init_num = r.init_num
                and (s.id between 63 and 66 or (s.id, s.init_num) = (54, 2))
                and (r.id between 63 and 66 or (r.id, r.init_num) = (54, 2))
                and r.client_id = 0
            order by i.lambda_i desc, CAST(s.rho_o AS UNSIGNED), CAST(s.rho_s AS UNSIGNED);
            """
    db = get_db_connection()
    results = db.execute_read_query_to_df(query)
    db.close()
    return results

def select_tradeoff_constr_comb():
    query = """
            select s.rho_o, s.rho_s, r.*
            from fairsyn.p1_syndata_sub_record s, fairsyn.v_p1_syndata_pred_fair_result r
            where s.id = r.id
                and s.init_num = r.init_num
                and s.id between 23 and 27
                and r.id between 23 and 27
                and r.client_id = 0
            order by s.rho_o, s.rho_s;
            """
    db = get_db_connection()
    results = db.execute_read_query_to_df(query)
    db.close()
    return results


                # --and s.id between 154 and 156
                # --and r.id between 154 and 156

def select_tradeoff_constr_comb_full():
    query = """
            select s.rho_o, s.rho_s, r.*
            from fairsyn.p1_syndata_sub_record s, fairsyn.v_p1_syndata_pred_fair_result r
            where s.id = r.id
                and s.init_num = r.init_num
                and s.id between 175 and 177
                and r.id between 175 and 177
                and s.rho_o < 100000
                and s.rho_s < 100000
                and r.client_id = 0
            order by CAST(s.rho_o AS UNSIGNED), CAST(s.rho_s AS UNSIGNED);
            """

    db = get_db_connection()
    results = db.execute_read_query_to_df(query)
    db.close()
    return results

def select_max_min_gap_comb_full():
    query = """
            SELECT rho_o, rho_s, client_id, maxabs_x_xhat_diff as max_diff, minabs_x_xhat_diff as min_diff FROM fairsyn.p1_syndata_outer_run_log_detail t
            where id between 84 and 93
                and final_run_k_flag = 'Y'
            order by client_id, CAST(rho_o AS UNSIGNED), CAST(rho_s AS UNSIGNED);
            """
    db = get_db_connection()
    results = db.execute_read_query_to_df(query)
    db.close()
    return results

def select_dataset_comb_Ns():
    query = """            
            WITH temp AS (
            --     SELECT 88 AS id, 0 AS init_num, 'Law(race)' AS dataset, '100%' AS N_s -- 1e-4
            --     UNION ALL
            --     SELECT 91, 0, 'Law(race)', '100%' -- 1e-4
            --     UNION ALL
            --     SELECT 86, null, 'Law(race)', '100%' -- 1e-4
            --     UNION ALL
                SELECT 142 AS id, null AS init_num, 'Law(race)' AS dataset, '100%' AS N_s # 1e-3
                UNION ALL
                SELECT 143, null, 'Law(race)', '100%' -- 1e-3
            --     UNION ALL
            --     SELECT 121, null, 'Law(race)', '10%' -- 1e-4
            --     UNION ALL
            --     SELECT 123, null, 'Law(race)', '10%' -- 1e-4
                UNION ALL
                SELECT 144, null, 'Law(race)', '10%' -- 1e-3
                UNION ALL
                SELECT 145, null, 'Law(race)', '10%' -- 1e-3
            --     UNION ALL
            --     SELECT 114, 0, 'Dutch', '100%' -- 1e-4
            --     UNION ALL
            --     SELECT 115, 0, 'Dutch', '100%' -- 1e-4
            --     UNION ALL
            --     SELECT 116, 0, 'Dutch', '100%' -- 1e-4
            --     UNION ALL
            --     SELECT 117, 0, 'Dutch', '100%' -- 1e-4
            --     UNION ALL
            --     SELECT 118, 0, 'Dutch', '100%' -- 1e-4
            --     UNION ALL
            --     SELECT 119, 0, 'Dutch', '100%' -- 1e-4
                UNION ALL
                SELECT 148, null, 'Dutch', '100%' -- 1e-3
                UNION ALL
                SELECT 149, null, 'Dutch', '100%' -- 1e-3
            --     UNION ALL
            --     SELECT 126, null, 'Dutch', '10%' -- 1e-4
            --     UNION ALL
            --     SELECT 127, null, 'Dutch', '10%' -- 1e-4
                UNION ALL
                SELECT 146, null, 'Dutch', '10%' -- 1e-3
                UNION ALL
                SELECT 147, null, 'Dutch', '10%' -- 1e-3
            --     UNION ALL
            --     SELECT 128, null, 'Adult', '100%' -- 1e-4
            --     UNION ALL
            --     SELECT 129, null, 'Adult', '100%' -- 1e-4
            --     UNION ALL
            --     SELECT 134, null, 'Adult', '10%' -- 1e-4
            --     UNION ALL
            --     SELECT 135, null, 'Adult', '10%' -- 1e-4
            --     UNION ALL
            --     SELECT 130, null, 'Law(gender)', '100%' -- lambda_i = 1e-4
            --     UNION ALL
            --     SELECT 131, null, 'Law(gender)', '100%' -- lambda_i = 1e-4
            --     UNION ALL
            --     SELECT 138, null, 'Law(gender)', '100%' -- lambda_i = 1e-3, seed = 42
            --     UNION ALL
            --     SELECT 139, null, 'Law(gender)', '100%' -- lambda_i = 1e-3, seed = 42
                UNION ALL
                SELECT 150, null, 'Law(gender)', '100%' -- lambda_i = 1e-3, seed = 48
                UNION ALL
                SELECT 151, null, 'Law(gender)', '100%' -- lambda_i = 1e-3, seed = 48
            --     UNION ALL
            --     SELECT 132, null, 'Law(gender)', '10%' -- lambda_i = 1e-4
            --     UNION ALL
            --     SELECT 133, null, 'Law(gender)', '10%' -- lambda_i = 1e-4
            --     UNION ALL
            --     SELECT 136, null, 'Law(gender)', '10%' -- lambda_i = 1e-3, seed = 42
            --     UNION ALL
            --     SELECT 137, null, 'Law(gender)', '10%' -- lambda_i = 1e-3, seed = 42
                UNION ALL
                SELECT 152, null, 'Law(gender)', '10%' -- lambda_i = 1e-3, seed = 48
                UNION ALL
                SELECT 153, null, 'Law(gender)', '10%' -- lambda_i = 1e-3, seed = 48
            )

            SELECT t.N_s, t.dataset, s.rho_o, s.rho_s, r.id, r.init_num, r.te_loss, r.te_overall_acc, r.te_cov, r.te_SP
            FROM temp t
            JOIN fairsyn.p1_syndata_sub_record s ON t.id = s.id AND (t.init_num IS NULL OR t.init_num = s.init_num)
            JOIN fairsyn.v_p1_syndata_pred_fair_result r ON s.id = r.id AND s.init_num = r.init_num
            WHERE r.client_id = 0
            AND s.rho_o < 100000
            ORDER BY t.dataset, t.N_s DESC, CAST(s.rho_o AS UNSIGNED), CAST(s.rho_s AS UNSIGNED);
            """
    db = get_db_connection()
    results = db.execute_read_query_to_df(query)
    db.close()
    return results

def select_linechart_client_hetero():
    query = """
            WITH temp AS (
                SELECT 157 AS id, 'two_biased_homo' AS dataset, 1 AS ds_no
                UNION ALL
                SELECT 161, 'one_fair_train/test_one_biased', 2
                UNION ALL
                SELECT 164, 'one_fair_train_biased_test_one_biased', 3
                UNION ALL
                SELECT 165, 'one_fair_train_biased_test_one_biased', 3
                UNION ALL
                SELECT 166, 'one_fair_train_biased_test_one_biased', 3
                UNION ALL
                SELECT 173, 'diff_bias_level_clients_same_N', 4
                UNION ALL
                SELECT 174, 'diff_bias_level_clients_diff_N', 5
            )

            SELECT t.ds_no, t.dataset, s.rho_o, s.rho_s, r.id, r.init_num, r.te_loss, r.te_overall_acc, r.te_cov, r.te_SP
            FROM temp t
            JOIN fairsyn.p1_syndata_sub_record s ON t.id = s.id
            JOIN fairsyn.v_p1_syndata_pred_fair_result r ON s.id = r.id AND s.init_num = r.init_num
            WHERE r.client_id = 0
            AND s.rho_s = 0
            ORDER BY CAST(s.rho_o AS UNSIGNED), CAST(s.rho_s AS UNSIGNED), t.ds_no;
            """
    db = get_db_connection()
    results = db.execute_read_query_to_df(query)
    db.close()
    return results

def select_linechart_var_rho_o():
    query = """
            select m.dataset, s.rho_o, s.rho_s, r.*
            from fairsyn.p1_syndata_main_record m, fairsyn.p1_syndata_sub_record s, fairsyn.v_p1_syndata_pred_fair_result r
            where s.id = r.id
                and m.id = s.id
                and s.init_num = r.init_num
                and s.id in (186, 187)
                and r.id in (186, 187)
            -- 	and s.id in (178, 179, 182, 183)
            -- 	and r.id in (178, 179, 182, 183)
                and r.client_id = 0
                and ds_training_type = 'syn_1'
            order by dataset, CAST(s.rho_o AS UNSIGNED), CAST(s.rho_s AS UNSIGNED);
            """
    db = get_db_connection()
    results = db.execute_read_query_to_df(query)
    db.close()
    return results

def select_linechart_var_rho_o_comp_real_syn1_syn2():
    query = """
with base as
(SELECT s.rho_o, r.* FROM fairsyn.v_p1_syndata_pred_fair_result r
left join fairsyn.p1_syndata_sub_record s
on r.id = s.id
 and r.init_num = s.init_num
where r.id = 432
	and rho_o = 0 
    and ds_training_type = 'syn_1'
	and client_id = 0
),
syn_1 as
(SELECT s.rho_o, r.* FROM fairsyn.v_p1_syndata_pred_fair_result r
left join fairsyn.p1_syndata_sub_record s
on r.id = s.id
 and r.init_num = s.init_num
where r.id = 432
	#and rho_o = 0 
    and ds_training_type = 'syn_1'
	and client_id = 0
),
temp_100 as 
(SELECT s.rho_o, r.* FROM fairsyn.v_p1_syndata_pred_fair_result r
left join fairsyn.p1_syndata_sub_record s
on r.id = s.id
	and r.init_num = s.init_num
where (r.id, r.init_num) in ((470, 0), (470, 1), (471, 2), (471, 3), (474, 4))
	and ds_training_type = 'syn_2'
	and client_id = 0),
temp_10 as 
(SELECT s.rho_o, r.* FROM fairsyn.v_p1_syndata_pred_fair_result r
left join fairsyn.p1_syndata_sub_record s
on r.id = s.id
	and r.init_num = s.init_num
where r.id = 482
	and client_id = 0
    and ds_training_type = 'syn_2'),
label as
(select 432 as id, '100%' as ptg
union select 470, '100%'
union select 471, '100%'
union select 474, '100%'
union select 482, '10%'),
    
cnt as
(select distinct rho_o from temp_100)

select l.ptg, c.rho_o, t.id, t.init_num, t.client_id, 'real' as ds_training_type, t.te_loss, t.tr_loss, t.te_overall_acc, t.tr_overall_acc, te_cov, t.tr_cov, te_corr, t.tr_corr, t.te_SP, t.tr_SP, t.te_EO, t.tr_EO from base t
join cnt c
join label l on t.id = l.id
where t.rho_o = 0 and t.ds_training_type = 'syn_1' and t.client_id = 0

union all
select l.ptg, m1.* from syn_1 m1
join label l on m1.id = l.id

union all
select l.ptg, m1.* from temp_100 m1
join label l on m1.id = l.id

union all
select l.ptg, m2.* from temp_10 m2
join label l on m2.id = l.id

order by ptg, ds_training_type, rho_o, id, init_num;
            """

    db = get_db_connection()
    results = db.execute_read_query_to_df(query)
    db.close()
    return results


def select_linechart_var_rho_o_comp_real_syn1_syn2_corr():
    query = """
with base as
(SELECT s.rho_o, r.* FROM fairsyn.v_p1_syndata_pred_fair_result r
left join fairsyn.p1_syndata_sub_record s
on r.id = s.id
 and r.init_num = s.init_num
where r.id = 237
	and rho_o = 0 
    and ds_training_type = 'syn_1'
	and client_id = 0
),
temp_100 as 
(SELECT s.rho_o, r.* FROM fairsyn.v_p1_syndata_pred_fair_result r
left join fairsyn.p1_syndata_sub_record s
on r.id = s.id
	and r.init_num = s.init_num
where r.id = 237
	and client_id = 0),
temp_10 as 
(SELECT s.rho_o, r.* FROM fairsyn.v_p1_syndata_pred_fair_result r
left join fairsyn.p1_syndata_sub_record s
on r.id = s.id
	and r.init_num = s.init_num
where r.id = 241
	and client_id = 0
    and ds_training_type = 'syn_2'),
label as
(select 237 as id, '100%' as ptg
union select 241, '10%'),
    
cnt as
(select distinct rho_o from temp_100)

select l.ptg, c.rho_o, t.id, t.init_num, t.client_id, 'real' as ds_training_type, t.te_loss, t.tr_loss, t.te_overall_acc, t.tr_overall_acc, te_cov, t.tr_cov, te_corr, t.tr_corr, t.te_SP, t.tr_SP, t.te_EO, t.tr_EO from base t
join cnt c
join label l on t.id = l.id
where t.rho_o = 0 and t.ds_training_type = 'syn_1' and t.client_id = 0

union all
select l.ptg, m1.* from temp_100 m1
join label l on m1.id = l.id

union all
select l.ptg, m2.* from temp_10 m2
join label l on m2.id = l.id

order by id, ds_training_type, rho_o, init_num;
            """
    db = get_db_connection()
    results = db.execute_read_query_to_df(query)
    db.close()
    return results


def select_linechart_var_rho_o_comp_real_syn1_syn2_corr_10():
    query = """
with base as
(SELECT s.rho_o, r.* FROM fairsyn.v_p1_syndata_pred_fair_result r
left join fairsyn.p1_syndata_sub_record s
on r.id = s.id
 and r.init_num = s.init_num
where r.id = 237
	and rho_o = 0 
    and ds_training_type = 'syn_1'
	and client_id = 0
),
temp_100 as 
(SELECT s.rho_o, r.* FROM fairsyn.v_p1_syndata_pred_fair_result r
left join fairsyn.p1_syndata_sub_record s
on r.id = s.id
	and r.init_num = s.init_num
where r.id = 237
	and client_id = 0
    and ds_training_type = 'syn_1'),
temp_10 as 
(SELECT s.rho_o, r.* FROM fairsyn.v_p1_syndata_pred_fair_result r
left join fairsyn.p1_syndata_sub_record s
on r.id = s.id
	and r.init_num = s.init_num
where r.id = 242
	and client_id = 0
    -- and ds_training_type = 'syn_1'
    ),
label as
(select 237 as id, '100%' as ptg
union select 242, '10%'),
    
cnt as
(select distinct rho_o from temp_10)

select l.ptg, c.rho_o, t.id, t.init_num, t.client_id, 'real' as ds_training_type, t.te_loss, t.tr_loss, t.te_overall_acc, t.tr_overall_acc, te_cov, t.tr_cov, te_corr, t.tr_corr, t.te_SP, t.tr_SP, t.te_EO, t.tr_EO from base t
join cnt c
join label l on t.id = l.id
where t.rho_o = 0 and t.ds_training_type = 'syn_1' and t.client_id = 0

union all
select l.ptg, m1.* from temp_100 m1
join label l on m1.id = l.id

union all
select l.ptg, m2.* from temp_10 m2
join label l on m2.id = l.id

order by id, ds_training_type, rho_o, init_num;
            """
    db = get_db_connection()
    results = db.execute_read_query_to_df(query)
    db.close()
    return results



def select_linechart_var_rho_o_comp_real_syn1():
    query = """
            with temp as
            (SELECT s.rho_o, r.* FROM fairsyn.v_p1_syndata_pred_fair_result r
            left join fairsyn.p1_syndata_sub_record s
            on r.id = s.id
                and r.init_num = s.init_num
            where r.id = 222
                and client_id = 0
                and ds_training_type != 'syn_2'),
            cnt as
            (select distinct rho_o from temp)

            select c.rho_o, t.id, t.init_num, t.client_id, 'real' as ds_training_type, t.te_loss, t.tr_loss, t.te_overall_acc, t.tr_overall_acc, te_cov, t.tr_cov, t.te_SP, t.tr_SP, t.te_EO, t.tr_EO from temp t
            join cnt c
            where t.rho_o = 0 and t.ds_training_type = 'syn_1' and t.client_id = 0

            union all
            select * from temp

            order by ds_training_type, rho_o, id, init_num;
            """
    db = get_db_connection()
    results = db.execute_read_query_to_df(query)
    db.close()
    return results

def select_linechart_var_rho_o_comp_syn_2():
    query = """
            with temp as
            ( select 201 as id, 100 as epoch
            union select 203, 200
            union select 206, 300
            union select 205, 400
            union select 204, 500
            union select 202, 600
            )

            SELECT t.epoch, s.rho_o, r.* FROM fairsyn.v_p1_syndata_pred_fair_result r
            left join temp t
            on r.id = t.id
            left join fairsyn.p1_syndata_sub_record s
            on r.id = s.id
                and r.init_num = s.init_num
            where r.id >= 201
                and r.id <= 206
                and client_id = 0
                and case when ds_training_type = 'syn_1' then r.id = 201 else r.id >= 201 end
            order by ds_training_type, t.epoch, rho_o, r.id, r.init_num;
            """
    db = get_db_connection()
    results = db.execute_read_query_to_df(query)
    db.close()
    return results