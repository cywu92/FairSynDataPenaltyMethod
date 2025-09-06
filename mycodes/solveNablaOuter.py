import torch
import numpy as np
import logging
from mycodes import sqlscript

logger = logging.getLogger(__name__)

def compute_Pcal_loss(x, s, y, xhat, shat, yhat, theta, alg_params):
    """
    Compute the Pcal loss function, which includes logistic loss, penalty term, and regularization term.
    """
    # Number of samples in the real and synthetic datasets
    N = x.shape[0]
    N_s = xhat.shape[0]

    # Calculate means of s and shat
    s_bar = torch.mean(s.float())
    shat_bar = torch.mean(shat.float())

    # Prepare real and synthetic data
    a = torch.cat((x, s.unsqueeze(1)), dim=1)
    ahat = torch.cat((xhat, shat.unsqueeze(1)), dim=1)
    n = a.shape[1]

    # Calculate the logistic loss for real data
    y_pred_real = torch.matmul(a, theta)
    loss_real = torch.mean(torch.log(1 + torch.exp(-y * y_pred_real)))

    # Calculate the first penalty term
    term1 = torch.sum((s - s_bar) * torch.matmul(a, theta)) / N
    penalty1 = (alg_params.rho_o / 2) * (term1 ** 2)

    # Calculate the second penalty term
    term2 = torch.sum((shat - shat_bar) * torch.matmul(ahat, theta)) / N_s
    penalty2 = (alg_params.rho_s / 2) * (term2 ** 2)

    # Calculate the regularization term
    reg_term_o = (alg_params.lambda_o / (2 * n ** 2)) * torch.norm(theta) ** 2
    reg_term_xhat = (alg_params.lambda_xhat / (2 * (N_s * n) ** 2)) * torch.sum(xhat ** 2)

    # Combine all terms to compute the objective value
    obj_val_P = loss_real + penalty1 + penalty2 + reg_term_o + reg_term_xhat

    return obj_val_P, loss_real, penalty1, penalty2, reg_term_o, reg_term_xhat


def compute_second_order_derivative_ell_dtheta(xhat, shat, yhat, theta, alg_params):
    ahat = torch.cat((xhat, shat.unsqueeze(1)), dim=1) # [N_s, n]
    n = ahat.shape[1]

    logits = torch.matmul(ahat, theta).squeeze(-1) # [N_s]

    exp_term = torch.exp(-yhat * logits) # [N_s]
    weights = (yhat**2 * exp_term) / (1 + exp_term)**2 # [N_s]

    # use einsum for efficient computation
    logistic_second_order = torch.einsum('bi,bj,b->ij', ahat, ahat, weights) / ahat.shape[0] # [n, n]

    # add regularization
    second_order_derivative = logistic_second_order + (alg_params.lambda_i / n**2) * torch.eye(n, device=ahat.device) # [n, n]

    return second_order_derivative

# used to verify above function
def compute_second_order_derivative_autograd(xhat, shat, yhat, theta, alg_params):
    ahat = torch.cat((xhat, shat.unsqueeze(1)), dim=1)
    yhat = yhat.view(-1, 1)
    
    # Ensure theta requires gradient
    theta.requires_grad_(True)
    
    # Compute logits
    logits = torch.matmul(ahat, theta) 

    # Logistic loss derivative part(some issues here)
    exp_term = torch.exp(-yhat * logits)
    denominator = 1 + exp_term
    logistic_term = (-yhat.view(-1, 1) * ahat * exp_term.view(-1, 1)) / denominator.view(-1, 1)

    # Final expression
    final_expr = logistic_term.mean(dim=0) + alg_params.lambda_i * theta
    
    # Compute the second derivative
    second_order_derivative = []
    for i in range(final_expr.shape[0]):
        if theta.grad is not None:
            theta.grad.zero_()
        final_expr[i].backward(retain_graph=True)
        second_order_derivative.append(theta.grad.clone())
    
    second_order_derivative = torch.stack(second_order_derivative)
    
    return second_order_derivative

# auto_grad: big O(n_features)
def compute_mixed_derivative_ell2_dtheta_dxhat(xhat, shat, yhat, theta):

    xhat = xhat.detach().requires_grad_(True)
    ahat = torch.cat((xhat, shat.unsqueeze(1)), dim=1) # [N_s, n_feature]
    
    # Compute logits: xhat_i^T theta
    logits = torch.matmul(ahat, theta)  # [N_s] (theta = [n_feature]) # [N_s, 1]

    # Compute sigmoid
    sigmoid = 1 / (1 + torch.exp(-yhat *logits)) # [N_s] (theta = [n_feature]) # [N_s, 1]
    sigmoid = sigmoid.squeeze(-1) # [N_s]

    # Compute the gradient more efficiently using einsum
    grad = torch.einsum('b,bi->bi', -yhat * (1 - sigmoid), ahat) # [N_s, n_feature]

    # Final expression
    final_expr = grad.mean(dim=0) # [n_feature]

    # auto compute grad
    # Initialize gradient lists
    xhat_grads = []

    # Compute and collect gradients
    for i in range(final_expr.shape[0]):
        # Reset gradients
        if xhat.grad is not None:
            xhat.grad.zero_()
            
        # Use retain_graph=True to keep the computation graph for the next iteration
        final_expr[i].backward(retain_graph=True)
        
        # Collect gradients using .clone() to avoid overwriting after grad reset
        xhat_grads.append(xhat.grad.clone())

        # test
        if torch.isnan(xhat.grad).any():
            pass

    # Convert gradient lists to tensors and stack them 
    d_ell2_d_theta_d_xhat = torch.stack(xhat_grads, dim=0) # be [n_feature, ns, n_feature-1]

    # Now, xhat_grads_tensor and yhat_grads_tensor contain the gradients in the expected shape
    # print("xhat_grads_tensor shape:", d_ell2_d_theta_d_xhat.shape)

    return d_ell2_d_theta_d_xhat

def compute_derivative_Pcal_dtheta(x, s, y, xhat, shat, yhat, theta, alg_params):

    a = torch.cat((x, s.unsqueeze(1)), dim=1)
    ahat = torch.cat((xhat, shat.unsqueeze(1)), dim=1)
    n = ahat.shape[1]
    s_bar = torch.mean(s)
    shat_bar = torch.mean(shat)

    logits_a = torch.matmul(a, theta)  # Compute logits: x_i^T theta # Size: [N]
    exp_term_a = torch.exp(-y * logits_a)
    logits_ahat = torch.matmul(ahat, theta)

    # logistic loss
    logistic_term = torch.mean(-y[:, None] * exp_term_a.unsqueeze(1) * a  \
                          / (1 + exp_term_a).unsqueeze(1), dim=0)

    # fairness term - orig
    fairness_term_orig_sum = torch.sum((s - s_bar)[:, None] * a, dim=0)
    if alg_params.fair_constr == 'SP':
        penalty_term_orig = (alg_params.rho_o / (x.size(0)**2)) * torch.sum((s - s_bar) * logits_a) * fairness_term_orig_sum
        constr_val_orig = torch.abs(torch.mean((s - s_bar) * logits_a))
    elif alg_params.fair_constr == 'EO':
        penalty_term_orig = (alg_params.rho_o / (x.size(0)**2)) * torch.sum((s - s_bar) * logits_a * (1+y)/2) * fairness_term_orig_sum
        constr_val_orig = torch.abs(torch.mean((s - s_bar) * logits_a * (1+y)/2))

    # fairness term - synthetic
    fairness_term_syn_sum = torch.sum((shat - shat_bar)[:, None] * ahat, dim=0)
    penalty_term_syn = (alg_params.rho_s / (xhat.size(0)**2)) * torch.sum((shat - shat_bar) * logits_ahat) * fairness_term_syn_sum
    constr_val_syn = torch.abs(torch.mean((shat - shat_bar) * logits_ahat))

    # regularization
    regularization = (alg_params.lambda_o / n ** 2) * theta
    
    d_Pcal_d_theta = logistic_term + penalty_term_orig + penalty_term_syn + regularization

    return d_Pcal_d_theta, constr_val_orig, constr_val_syn


def solve_for_dtheta_dxhat(d_ell2_d_theta2, d_ell2_d_theta_d_xhat):
    n_feature = d_ell2_d_theta2.shape[0]
    # Combine the derivatives w.r.t xhat
    d_P2_d_theta_d_xhat_reshaped = d_ell2_d_theta_d_xhat.reshape(n_feature, -1) # be [n_feature, (ns * (n_feature-1))]

    # Use torch.linalg.solve for solving linear equations (AX = B) with decomposition
    # In our case, A = d_ell2_d_theta2, and B = -d_P2_d_theta_d_xhat_reshaped
    dtheta_dxhat = torch.linalg.solve(d_ell2_d_theta2, -d_P2_d_theta_d_xhat_reshaped) # be [n_feature, (ns * (n_feature-1))]

    return dtheta_dxhat

def compute_grad_xhat(d_Pcal_d_theta, d_theta_d_xhat, xhat, alg_params):
    ns, x_features = xhat.shape
    n = x_features + 1 # Add 1 to account for the sensitive feature
    # Compute P': d_Pcal_d_theta.shape = (1, n_features), d_theta_d_xhat.shape = (n_features, ns * (n_features-1))
    P_prime_xhat = torch.matmul(d_Pcal_d_theta, d_theta_d_xhat) # P_prime_xhat.shape = (ns * (n_features-1))

    # Obtain \nabla P
    grad_xhat = P_prime_xhat.view(xhat.shape) # + regularization # grad_xhat.shape = (ns, n_features-1)

    return grad_xhat

def solve_nabla_P(mainid, init_num, client_id, k, x, s, y, xhat, shat, yhat, theta, alg_params):

    # Solve P'
    # 1.1 Compute d(theta)/d({xhat_i}) in solving P' : d^2(ell)/d^2(theta)
    logger.info(f'(1/5) compute_second_order_derivative_ell_dtheta')
    d_ell2_d_theta2 = compute_second_order_derivative_ell_dtheta(xhat, shat, yhat, theta, alg_params)

    # 1.2 Compute d(theta)/d({xhat_i}) in solving L': d^2(ell)/d(theta)d(xhat)
    logger.info(f'(2/5) compute_mixed_derivative_ell2_dtheta_dxhat')
    d_ell2_d_theta_d_xhat = compute_mixed_derivative_ell2_dtheta_dxhat(xhat, shat, yhat, theta)
 
    # 1. Solve P': d(theta)/d({xhat_i})
    try:
        logger.info(f'(3/5) solve_for_dtheta_dxhat')
        d_theta_d_xhat = solve_for_dtheta_dxhat(d_ell2_d_theta2, d_ell2_d_theta_d_xhat)
    except Exception as e:
        print(f"An error occurred (solving linear system): \n {e}")
        sqlscript.update_outer_LS_flag(mainid, init_num, client_id, k, 'E')
        raise

    # 2. Solve P': d(Pcal)/d(theta)
    logger.info(f'(4/5) compute_derivative_Pcal_dtheta')
    d_Pcal_d_theta, constr_val_orig, constr_val_syn = compute_derivative_Pcal_dtheta(x, s, y, xhat, shat, yhat, theta, alg_params)
    
    two_norm = torch.norm(d_Pcal_d_theta.view(-1))
    logger.info(f'd_Pcal_d_theta 2-norm: {two_norm}')
    infty_norm = torch.norm(d_Pcal_d_theta.view(-1), p=float('inf'))
    logger.info(f'd_Pcal_d_theta infty-norm: {infty_norm}')

    # 3. Compute P', and obtain \nabla P; P' = d(Pcal)/d(theta) * d(theta)/d({xhat_i})
    # logger.info(f'(5/5) compute_grad_xhat')
    logger.info(f'(5/5) compute_grad_xhat')
    grad_xhat = compute_grad_xhat(d_Pcal_d_theta, d_theta_d_xhat, xhat, alg_params)

    logger.info(f'Done computing nabla P ...')
    return grad_xhat, constr_val_orig, constr_val_syn