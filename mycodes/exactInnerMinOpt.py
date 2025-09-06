import torch
import torch.nn as nn
import logging
from mycodes import sqlscript
from mycodes.myResults import InnerResults
from mycodes.solvePureLogisticLoss import min_pure_logistic_loss

logger = logging.getLogger(__name__)
bCheckGrad = False

# Define logistic loss function
class LogisticLoss(nn.Module):
    """Logistic loss function for binary classification with numerical stability."""
    def forward(self, y_pred, y_true):
        loss = torch.log(1 + torch.exp(-y_true * y_pred)) 
        return torch.mean(loss)
    
def compute_constraint_abs_val(xhat, shat, theta):
    """
    Compute the absolute value of penalty term in Pcal loss function.
    """
    shat_bar = torch.mean(shat)

    logits = torch.matmul(xhat, theta)  # compute logits(prediction): xhat_i^T theta
    penalty_term = torch.mean((shat - shat_bar) * logits)

    return torch.abs(penalty_term)

def solve_inner_problem(mainid, init_num, client_id, k, xhat, shat, yhat, alg_params, t_p_params, user_given_weights=None):
    
    X_train = torch.cat((xhat, shat.unsqueeze(1)), dim=1)
    y_train = yhat
    
    # solve pure logistic loss
    model, loss_fn, init_loss, loss, norm_grad_2, norm_grad_infty, epoch, memo, b_init_loss_inf, b_hessian_nan = min_pure_logistic_loss(mainid, init_num, client_id, k, alg_params, t_p_params, X_train, y_train, user_given_weights, 'orig')
    
    # Return result
    theta_star = model.linear.weight.detach().clone().view(-1)

    # write details to db
    inner_results = InnerResults()
    inner_results.store_results(b_init_loss_inf = 'Y' if b_init_loss_inf else 'N',
                                b_hessian_nan = 'Y' if b_hessian_nan else 'N',
                                init_loss=init_loss,
                                loss=loss,
                                norm_grad_2=norm_grad_2,
                                norm_grad_infty= norm_grad_infty,
                                t=epoch+1,
                                memo=memo)
    # debug
    loss_tensor = loss if isinstance(loss, torch.Tensor) else torch.tensor(loss)
    if not torch.isfinite(loss_tensor):
        pass
    if torch.isnan(norm_grad_2):
        pass

    sqlscript.write_to_inner_run_log(mainid, init_num, client_id, k, 'No', inner_results)

    return theta_star, inner_results


def compute_Pcal_gradient(xhat, shat, yhat, theta, alg_params):
    """
    Compute the gradient of Pcal with respect to theta.
    """
    ns = xhat.shape[0]
    shat_bar = torch.mean(shat)
    
    # Compute logistic loss part of gradient
    logits = torch.matmul(xhat, theta)  # compute logits(prediction): xhat_i^T theta
    exp_neg_y_logits = torch.exp(-yhat * logits) # compute e^{-yhat_i xhat_i^T theta}
    logistic_grad = torch.mean(-yhat[:, None] * exp_neg_y_logits[:, None] * xhat / (1 + exp_neg_y_logits)[:, None], dim=0)
    
    # Compute penalty and regularization part of gradient
    penalty_term = alg_params.rho / ns**2 * torch.sum((shat - shat_bar) * logits) * torch.matmul(xhat.T, (shat - shat_bar))
    regularization_term = alg_params.lambda_ * theta
    
    return logistic_grad + penalty_term + regularization_term

def compute_Pcal_loss(xhat, yhat, theta, shat, alg_params):
    """
    Compute the Pcal loss function, which includes logistic loss, penalty term, and regularization term.
    """
    ns = xhat.shape[0]
    shat_bar = torch.mean(shat)
    
    # Compute logistic loss
    logits = torch.matmul(xhat, theta) # compute logits(prediction): xhat_i^T theta
    logistic_loss = LogisticLoss()(logits, yhat)

    # Compute penalty term
    penalty_term = alg_params.rho / (2 * ns**2) * torch.sum((shat - shat_bar) * logits) ** 2

    # Compute regularization term
    regularization_term = alg_params.lambda_ / 2 * torch.sum(theta**2)

    return logistic_loss + penalty_term + regularization_term


def check_grad_computation(grad, xhat, yhat, theta, shat, alg_params):
    # apply finite difference approximation(FDA) for grad validation
    h = 1e-4
    logger.info(f'FDA: h = {h:.1e}')
    num_grad_central = torch.zeros_like(theta)
    num_grad_forward = torch.zeros_like(theta)
    num_grad_backward = torch.zeros_like(theta)
    
    loss = compute_Pcal_loss(xhat, yhat, theta, shat, alg_params)
    for i in range(theta.size(0)):
        
        theta_plus_h = theta.clone()
        theta_minus_h = theta.clone()
        
        theta_plus_h[i] += h
        theta_minus_h[i] -= h
        
        loss_plus_h = compute_Pcal_loss(xhat, yhat, theta_plus_h, shat, alg_params)
        loss_minus_h = compute_Pcal_loss(xhat, yhat, theta_minus_h, shat, alg_params)
        
        # Central Difference Approximation
        num_grad_central[i] = (loss_plus_h - loss_minus_h) / (2 * h)

        # Forward Difference Approximation        
        num_grad_forward[i] = (loss_plus_h - loss) / h
        
        # Backward Difference Approximation        
        num_grad_backward[i] = (loss - loss_minus_h) / h

        # print each computed grad element and its FRA result
        # print(f"Index: {i}, grad: {grad[i].item()}, central grad: {num_grad_central[i].item()}, forward grad: {num_grad_forward[i].item()}, backward grad: {num_grad_backward[i].item()}")
        print(f"Index: {i}, grad: {grad[i].item()}, central grad: {num_grad_central[i].item()}, forward grad: {num_grad_forward[i].item()}, backward grad: {num_grad_backward[i].item()}")
    
    grad_diff_central = torch.norm(num_grad_central - grad) / (torch.norm(num_grad_central) + torch.norm(grad))
    grad_diff_forward = torch.norm(num_grad_forward - grad) / (torch.norm(num_grad_forward) + torch.norm(grad))
    grad_diff_backward = torch.norm(num_grad_backward - grad) / (torch.norm(num_grad_backward) + torch.norm(grad))

    print(f"Overall grad check: The diff between grad and analytical num_grad_central is: {grad_diff_central.item()}")
    print(f"Overall grad check: The diff between grad and analytical num_grad_forward is: {grad_diff_forward.item()}")
    print(f"Overall grad check: The diff between grad and analytical num_grad_backward is: {grad_diff_backward.item()}")

    # logger.info(f"Overall grad check: The diff between grad and analytical num_grad_central is: {grad_diff_central.item()}")
    # logger.info(f"Overall grad check: The diff between grad and analytical num_grad_forward is: {grad_diff_forward.item()}")
    # logger.info(f"Overall grad check: The diff between grad and analytical num_grad_backward is: {grad_diff_backward.item()}")
    pass