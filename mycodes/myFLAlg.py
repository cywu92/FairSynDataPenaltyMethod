import torch
import pandas as pd

def set_fl_details(fl_client_params, pred_train_results):

    def safe_div(numerator, denominator):
        return numerator / denominator if denominator != 0 else 0.0

    prob_Yhat1_S1Y1 = safe_div(pred_train_results.priv_TP, pred_train_results.priv_TP + pred_train_results.priv_FN)
    prob_Yhat1_S0Y1 = safe_div(pred_train_results.upriv_TP, pred_train_results.upriv_TP + pred_train_results.upriv_FN)
    
    prob_Yhat1_S1 = safe_div(pred_train_results.priv_TP + pred_train_results.priv_FP, pred_train_results.priv_cnt)
    prob_Yhat1_S0 = safe_div(pred_train_results.upriv_TP + pred_train_results.upriv_FP, pred_train_results.upriv_cnt)

    if fl_client_params.fair_metric == "EO":
        fair_metric_val = prob_Yhat1_S0Y1 - prob_Yhat1_S1Y1
    elif fl_client_params.fair_metric == "SP":
        fair_metric_val = prob_Yhat1_S0 - prob_Yhat1_S1

    fl_client_params.set_params(
        train_data_size=pred_train_results.overall_cnt,
        cnt_S1 = pred_train_results.priv_cnt,
        cnt_S0 = pred_train_results.upriv_cnt,
        cnt_S1Y1 = pred_train_results.priv_TP + pred_train_results.priv_FN,
        cnt_S0Y1 = pred_train_results.upriv_TP + pred_train_results.upriv_FN,
        cnt_Yhat1_S1Y1 = pred_train_results.priv_TP,
        cnt_Yhat1_S0Y1 = pred_train_results.upriv_TP,
        prob_Yhat1_S1Y1=prob_Yhat1_S1Y1,
        prob_Yhat1_S0Y1=prob_Yhat1_S0Y1,
        prob_Yhat1_S1=prob_Yhat1_S1,
        prob_Yhat1_S0=prob_Yhat1_S0,
        acc=pred_train_results.overall_acc,
        fair_metric_val=fair_metric_val
    )

    return fl_client_params


def calculate_clients_RWs(train_data):
    # ref: Kamiran & Calders (2012)
    local_RWs = []

    for client_id, df in train_data.items():
        # Sensitive attribute and label
        S = df.iloc[:, -2].values  # second last column: sensitive attr
        Y = df.iloc[:, -1].values  # last column: label

        data = pd.DataFrame({'S': S, 'Y': Y})
        total = len(data)

        # P(S)
        p_s = data['S'].value_counts(normalize=True).to_dict()
        # P(Y)
        p_y = data['Y'].value_counts(normalize=True).to_dict()
        # P(S,Y)
        p_sy = data.groupby(['S', 'Y']).size().div(total).to_dict()

        # Compute expected prob: P_exp(S,Y) = P(S) * P(Y)
        # Weight: P_exp / P_obs = P(S)*P(Y) / P(S,Y)
        weights = {}
        for s in [0, 1]:
            for y in [-1, 1]:
                p_s_val = p_s.get(s, 0)
                p_y_val = p_y.get(y, 0)
                p_sy_val = p_sy.get((s, y), 1e-8)  # avoid divide-by-zero
                w = (p_s_val * p_y_val) / p_sy_val
                weights[(s, y)] = w

        local_RWs.append(weights)

    return local_RWs

def get_sample_weights(X_train, y_train, local_RW):
    S = X_train[:, -1]  # last column: sensitive attribute
    Y = y_train
    sample_weights = torch.tensor([
        local_RW[(int(s.item()), int(y.item()))] for s, y in zip(S, Y)
    ], dtype=torch.float32)
    
    return sample_weights

def FedAvg(clients_results, fl_params):
    total_size = sum(fl_params.client_train_data_sizes)
    weighted_sum = None

    for entry in clients_results:
        client_id, theta = entry["client_id"], entry["theta"]
        if not isinstance(theta, torch.Tensor):
            theta = torch.tensor(theta, dtype=torch.float32)
        # Get dataset size
        client_size = fl_params.client_train_data_sizes[client_id - 1]
        weight = client_size / total_size

        if weighted_sum is None:
            weighted_sum = weight * theta
        else:
            weighted_sum += weight * theta

    return weighted_sum

def compute_global_fairness(clients_results, fl_params):
    total_size = sum(fl_params.client_train_data_sizes)
    fair_metric = fl_params.fair_metric
    global_fair = 0.0

    if fair_metric == "EO":
        # Equal Opportunity: Pr(Y_hat=1 | S=0, Y=1) - Pr(Y_hat=1 | S=1, Y=1)
        total_cnt_S0Y1 = sum([entry["fl_client_params"].cnt_S0Y1 for entry in clients_results])
        total_cnt_S1Y1 = sum([entry["fl_client_params"].cnt_S1Y1 for entry in clients_results])
        pr_S0Y1 = total_cnt_S0Y1 / total_size
        pr_S1Y1 = total_cnt_S1Y1 / total_size

        for entry in clients_results:
            p = entry["fl_client_params"]
            weight = p.train_data_size / total_size
            term_0 = (p.prob_Yhat1_S0Y1 * p.cnt_S0Y1 / p.train_data_size) / pr_S0Y1
            term_1 = (p.prob_Yhat1_S1Y1 * p.cnt_S1Y1 / p.train_data_size) / pr_S1Y1
            global_fair += weight * (term_0 - term_1)

    elif fair_metric == "SP":
        # Statistical Parity: Pr(Y_hat=1 | S=0) - Pr(Y_hat=1 | S=1)
        total_cnt_S0 = sum([entry["fl_client_params"].cnt_S0 for entry in clients_results])
        total_cnt_S1 = sum([entry["fl_client_params"].cnt_S1 for entry in clients_results])
        pr_S0 = total_cnt_S0 / total_size
        pr_S1 = total_cnt_S1 / total_size

        for entry in clients_results:
            p = entry["fl_client_params"]
            weight = p.train_data_size / total_size
            term_0 = (p.prob_Yhat1_S0 * p.cnt_S0 / p.train_data_size) / pr_S0
            term_1 = (p.prob_Yhat1_S1 * p.cnt_S1 / p.train_data_size) / pr_S1
            global_fair += weight * (term_0 - term_1)

    else:
        raise ValueError(f"Unsupported fairness metric: {fair_metric}")

    return global_fair

def FairFed(clients_results, fl_params):
    beta = fl_params.FairFed_beta
    total_size = sum(fl_params.client_train_data_sizes)
    weighted_sum = None

    # Step 1: compute global acc (\bar{Acc_k^t}) & global fairness (F_global^t)
    global_acc = 0.0
    global_fair = compute_global_fairness(clients_results, fl_params)

    for entry in clients_results:
        fl_client_params = entry["fl_client_params"]
        weight = fl_client_params.train_data_size / total_size
        global_acc += weight * fl_client_params.acc

    # Step 2: compute ∆k^t for each client
    deltas = []
    for entry in clients_results:
        fl_client_params = entry["fl_client_params"]
        if fl_client_params.fair_metric_val is None:
            delta_k = abs(fl_client_params.acc - global_acc)
        else:
            delta_k = abs(global_fair - fl_client_params.fair_metric_val)
        deltas.append(delta_k)
    avg_delta = sum(deltas) / len(deltas)

    # Step 3: compute raw weight：w̄_k^t = w̄_k^{t-1} - β (∆k - avg∆)
    raw_weights = []
    for i, entry in enumerate(clients_results):
        fl_client_params = entry["fl_client_params"]
        adjusted_weight = fl_client_params.prev_raw_weight - beta * (deltas[i] - avg_delta)
        raw_weights.append(adjusted_weight)

    # Step 4: normalize weights
    total_weight = sum(raw_weights)
    final_weights = [w / total_weight for w in raw_weights]

    # Step 5: compute weighted sum
    for i, entry in enumerate(clients_results):
        theta = entry["theta"]
        theta = torch.tensor(theta, dtype=torch.float32) if not isinstance(theta, torch.Tensor) else theta
        if weighted_sum is None:
            weighted_sum = final_weights[i] * theta
        else:
            weighted_sum += final_weights[i] * theta

    return weighted_sum, raw_weights
