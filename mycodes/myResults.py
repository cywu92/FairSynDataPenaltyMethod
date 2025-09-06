class InnerResults:
    def __init__(self, b_init_loss_inf=None, b_hessian_nan=None, init_loss=None, loss=None, norm_grad_2=None, norm_grad_infty=None, t=None, memo=None, inner_runtime=None):
        self.b_init_loss_inf = b_init_loss_inf
        self.b_hessian_nan = b_hessian_nan
        self.init_loss = init_loss
        self.loss = loss
        self.norm_grad_2 = norm_grad_2
        self.norm_grad_infty = norm_grad_infty
        self.t = t
        self.memo = memo
        self.inner_runtime = inner_runtime

    def store_results(self, b_init_loss_inf=None, b_hessian_nan=None, init_loss=None, loss=None, norm_grad_2=None, norm_grad_infty=None, t=None,
                      memo=None, inner_runtime=None):
        if b_init_loss_inf is not None:
            self.b_init_loss_inf = b_init_loss_inf
        if b_hessian_nan is not None:
            self.b_hessian_nan = b_hessian_nan   
        if init_loss is not None:
            self.init_loss = init_loss
        if loss is not None:
            self.loss = loss
        if norm_grad_2 is not None:
            self.norm_grad_2 = norm_grad_2
        if norm_grad_infty is not None:
            self.norm_grad_infty = norm_grad_infty
        if t is not None:
            self.t = t
        if memo is not None:
            self.memo = memo
        if inner_runtime is not None:
            self.inner_runtime = inner_runtime

class OuterResults:
    def __init__(self, mainid, init_num, client_id, k, obj_val, norm_grad_2_xhat, norm_grad_infty_xhat, maxabs_x_xhat_diff, minabs_x_xhat_diff, rho_o, rho_s, constr_val_orig, constr_val_syn, alpha_xhat, linear_system_flag=None, final_run_k_flag=None, runtime=None, status=None, memo=None):
        self.mainid = mainid
        self.init_num = init_num
        self.client_id = client_id
        self.k = k
        self.obj_val = obj_val
        self.norm_grad_2_xhat = norm_grad_2_xhat
        self.norm_grad_infty_xhat = norm_grad_infty_xhat
        self.maxabs_x_xhat_diff = maxabs_x_xhat_diff
        self.minabs_x_xhat_diff = minabs_x_xhat_diff
        self.rho_o = rho_o
        self.rho_s = rho_s
        self.constr_val_orig = constr_val_orig
        self.constr_val_syn = constr_val_syn
        self.alpha_xhat = alpha_xhat
        self.linear_system_flag = linear_system_flag
        self.final_run_k_flag = final_run_k_flag
        self.runtime = runtime
        self.status = status
        self.memo = memo

    def set_params(self, final_run_k_flag=None, status=None, memo=None, runtime=None):
        if final_run_k_flag is not None:
            self.final_run_k_flag = final_run_k_flag
        if status is not None:
            self.status = status
        if memo is not None:
            self.memo = memo
        if runtime is not None:
            self.runtime = runtime

class PredictResults:
    def __init__(self, mainid, init_num, client_id, ds_training_type, loss=None,
                 cov_s_pred=None, corr_s_pred=None, overall_acc=None, overall_TP=None, overall_TN=None, overall_FP=None, overall_FN=None, overall_cnt=None,
                 priv_acc=None, priv_TP=None, priv_TN=None, priv_FP=None, priv_FN=None, priv_cnt=None,
                 upriv_acc=None, upriv_TP=None, upriv_TN=None, upriv_FP=None, upriv_FN=None, upriv_cnt=None):
        self.mainid = mainid
        self.init_num = init_num
        self.client_id = client_id
        self.ds_training_type = ds_training_type
        self.loss = loss
        self.cov_s_pred = cov_s_pred
        self.corr_s_pred = corr_s_pred
        self.overall_acc = overall_acc
        self.overall_TP = overall_TP
        self.overall_TN = overall_TN
        self.overall_FP = overall_FP
        self.overall_FN = overall_FN
        self.overall_cnt = overall_cnt
        self.priv_acc = priv_acc
        self.priv_TP = priv_TP
        self.priv_TN = priv_TN
        self.priv_FP = priv_FP
        self.priv_FN = priv_FN
        self.priv_cnt = priv_cnt
        self.upriv_acc = upriv_acc
        self.upriv_TP = upriv_TP
        self.upriv_TN = upriv_TN
        self.upriv_FP = upriv_FP
        self.upriv_FN = upriv_FN
        self.upriv_cnt = upriv_cnt

    def set_params(self, loss=None, cov_s_pred=None, corr_s_pred=None, overall_acc=None, overall_TP=None, overall_TN=None, overall_FP=None, overall_FN=None, overall_cnt=None,
                   priv_acc=None, priv_TP=None, priv_TN=None, priv_FP=None, priv_FN=None, priv_cnt=None,
                   upriv_acc=None, upriv_TP=None, upriv_TN=None, upriv_FP=None, upriv_FN=None, upriv_cnt=None):
        if loss is not None:
            self.loss = loss
        if cov_s_pred is not None:
            self.cov_s_pred = cov_s_pred  
        if corr_s_pred is not None:
            self.corr_s_pred = corr_s_pred      
        if overall_acc is not None:
            self.overall_acc = overall_acc
        if overall_TP is not None:
            self.overall_TP = overall_TP
        if overall_TN is not None:
            self.overall_TN = overall_TN
        if overall_FP is not None:
            self.overall_FP = overall_FP
        if overall_FN is not None:
            self.overall_FN = overall_FN
        if overall_cnt is not None:
            self.overall_cnt = overall_cnt
        if priv_acc is not None:
            self.priv_acc = priv_acc
        if priv_TP is not None:
            self.priv_TP = priv_TP
        if priv_TN is not None:
            self.priv_TN = priv_TN
        if priv_FP is not None:
            self.priv_FP = priv_FP
        if priv_FN is not None:
            self.priv_FN = priv_FN
        if priv_cnt is not None:
            self.priv_cnt = priv_cnt
        if upriv_acc is not None:
            self.upriv_acc = upriv_acc
        if upriv_TP is not None:
            self.upriv_TP = upriv_TP
        if upriv_TN is not None:
            self.upriv_TN = upriv_TN
        if upriv_FP is not None:
            self.upriv_FP = upriv_FP
        if upriv_FN is not None:
            self.upriv_FN = upriv_FN
        if upriv_cnt is not None:
            self.upriv_cnt = upriv_cnt

class FLClientResults:
    def __init__(self, mainid, client_id, iteration, dataset_type,
                 loss=None, acc=None, sp=None, eo=None,
                 norm_2=None, norm_inf=None, model_param=None, runtime=None):
        self.mainid = mainid
        self.client_id = client_id
        self.iteration = iteration
        self.dataset_type = dataset_type  # 'train' or 'test'
        self.loss = loss
        self.acc = acc
        self.sp = sp
        self.eo = eo
        self.norm_2 = norm_2
        self.norm_inf = norm_inf
        self.model_param = model_param
        self.runtime = runtime

    def set_metrics(self, loss=None, acc=None, sp=None, eo=None, norm_2=None, norm_inf=None):
        if loss is not None:
            self.loss = loss
        if acc is not None:
            self.acc = acc
        if sp is not None:
            self.sp = sp
        if eo is not None:
            self.eo = eo
        if norm_2 is not None:
            self.norm_2 = norm_2
        if norm_inf is not None:
            self.norm_inf = norm_inf


class FLServerResults:
    def __init__(self, mainid, iteration, model_param=None, loss=None, acc=None, sp=None, eo=None, runtime=None):
        self.mainid = mainid
        self.iteration = iteration
        self.model_param = model_param  # Global model weights after aggregation
        self.loss = loss
        self.acc = acc
        self.sp = sp
        self.eo = eo
        self.runtime = runtime

    def set_metrics(self, loss=None, acc=None, sp=None, eo=None):
        if loss is not None:
            self.loss = loss
        if acc is not None:
            self.acc = acc
        if sp is not None:
            self.sp = sp
        if eo is not None:
            self.eo = eo