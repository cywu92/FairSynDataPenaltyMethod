import torch
import logging
import os
from torch.utils.data import DataLoader, TensorDataset
from torch.optim.lr_scheduler import ReduceLROnPlateau
from torch.nn.utils import parameters_to_vector
# import matplotlib
# matplotlib.use('Agg')
import matplotlib.pyplot as plt
from mycodes.lossFunction import create_logistic_loss_model
from mycodes.myFLAlg import get_sample_weights

logger = logging.getLogger(__name__)
bPlotHistory = False
step_sizes = []

def compute_norms(tensor):
    return torch.norm(tensor, p=2).item(), torch.norm(tensor, p=float('inf')).item()

def closure(model, optimizer, loss_fn, batch_X, batch_y, alg_params, sample_weights=None, verbose=True, iter_add=True):
    optimizer.zero_grad()
    outputs = model(batch_X)
    # outputs = outputs.clamp(min=-88, max=88) # , max=50
    loss = loss_fn(outputs.squeeze(), batch_y, model, alg_params.lambda_i, sample_weights)
    loss.backward()

    if not torch.all(torch.isfinite(outputs)):
        pass
    if not torch.isfinite(loss):
        pass

    return loss

closure.iterate = 0

def min_pure_logistic_loss(mainid, init_num, client_id, k, alg_params, t_p_params, X_train, y_train, user_given_weights, data_type, local_RW=None):

   # Set the early stopping parameters
    previous_loss = float('inf')
    early_stopping_counter = 0
    b_break = False
    # memo = 'reach max epoch'
    grad_norm_history = []
    loss_history = []
    b_init_loss_inf = False  # Flag for checking if initial loss infinite
    b_hessian_nan = False
    memo = ""

    if t_p_params.batch_mode == 'full-batch':
        t_p_params.set_params(batch_size = len(X_train))
    train_dataset = TensorDataset(X_train, y_train)
    train_loader = DataLoader(dataset=train_dataset, batch_size=t_p_params.batch_size, shuffle=False, num_workers=0) #, num_workers=0

    # Choose the loss function
    if t_p_params.lossFunc == 'LogisticLoss':
        model, optimizer, loss_fn = create_logistic_loss_model(input_dim=X_train.shape[1], optimizer=t_p_params.optimSet, learning_rate=t_p_params.learning_rate, weight_decay=0, init_method=alg_params.init_theta_method, user_given_weights=user_given_weights)

    # Adaptive learning rate scheduler
    if t_p_params.optimSet != 'L-BFGS' and t_p_params.b_decaying_stepsize:
        scheduler = ReduceLROnPlateau(optimizer, 'min', factor=t_p_params.decaying_factor, patience=t_p_params.decaying_patience, min_lr=t_p_params.min_lr) #, verbose=True

    sample_weights = None
    if local_RW is not None:
        sample_weights = get_sample_weights(X_train, y_train, local_RW)

    # calculate norm_grad_0
    optimizer.zero_grad()
    outputs = model(X_train)
    loss = loss_fn(outputs.squeeze(), y_train, model, alg_params.lambda_i, sample_weights)

    if torch.isinf(loss):
        b_init_loss_inf = True
        memo += 'initial loss is infinite\n'
        user_given_weights = torch.zeros_like(user_given_weights)  # Reset weights
        # Re-create the model with zero-initialized weights
        if t_p_params.lossFunc == 'LogisticLoss':
            model, optimizer, loss_fn = create_logistic_loss_model(input_dim=X_train.shape[1], optimizer=t_p_params.optimSet, learning_rate=t_p_params.learning_rate, weight_decay=0, init_method=alg_params.init_theta_method, user_given_weights=user_given_weights)
        else:
            raise ValueError('Invalid loss function. Choose either "LogisticLoss" or "LogisticSigmoidBCE".')
    
        if t_p_params.optimSet != 'L-BFGS' and t_p_params.b_decaying_stepsize:
            scheduler = ReduceLROnPlateau(optimizer, 'min', factor=t_p_params.decaying_factor, patience=t_p_params.decaying_patience, min_lr=t_p_params.min_lr) #, verbose=True
        # calculate norm_grad_0
        optimizer.zero_grad()
        outputs = model(X_train)
        loss = loss_fn(outputs.squeeze(), y_train, model, alg_params.lambda_i, sample_weights)

    loss.backward()
    norm_grad_0 = torch.norm(torch.cat([param.grad.view(-1) for param in model.parameters()])).item()
    init_loss = loss.item() # meaningful only when full-batch mode
    tolerance = alg_params.inner_tol * max(1, norm_grad_0)
    logger.info(f'init_loss for the whole dataset X_train: {init_loss}')

    # Model training
    prev_LS_iter = 0
    i_epoch = 0
    for epoch in range(t_p_params.epochs):
        i_batch = 1
        i_epoch += 1
        for batch_X, batch_y in train_loader:
            if t_p_params.verbose_logger:
                logger.info('-'*70)
                logger.info(f'init_num: {init_num}, client_id: {client_id}, k: {k}, epoch: {i_epoch}, batch: {i_batch}')
                logger.info('-'*70)
            else:
                print(f'init_num: {init_num}, client_id: {client_id}, k: {k}, epoch: {i_epoch}, batch: {i_batch}')

            if t_p_params.optimSet == 'L-BFGS':
                def batch_closure():
                    return closure(model, optimizer, loss_fn, batch_X, batch_y, alg_params, sample_weights)
                
                # records before step
                prev_loss = closure(model, optimizer, loss_fn, batch_X, batch_y, alg_params, sample_weights, verbose=False, iter_add=False).item()
                prev_grad_2_norm, prev_grad_inf_norm = compute_norms(parameters_to_vector([param.grad for param in model.parameters()]))
                prev_param_vector = parameters_to_vector(model.parameters())
                prev_param_max, prev_param_min = prev_param_vector.max().item(), prev_param_vector.min().item()

                # L-BFGS step
                xhat, shat, yhat = batch_X[:, :-1], batch_X[:, -1], batch_y
                optimizer.step(batch_closure, mainid, init_num, client_id, k, i_epoch, i_batch, data_type, xhat, shat, yhat, alg_params)

                # get the global state
                state = optimizer.state[model.parameters().__iter__().__next__()]

                # records after step
                loss = closure(model, optimizer, loss_fn, batch_X, batch_y, alg_params, sample_weights, verbose=False, iter_add=False).item()
                # updated_gradients = parameters_to_vector([param.grad for param in model.parameters()])
                updated_grad_2_norm, updated_grad_inf_norm = compute_norms(parameters_to_vector([param.grad for param in model.parameters()]))
                param_vector = parameters_to_vector(model.parameters())
                param_max, param_min = param_vector.max().item(), param_vector.min().item()

                if t_p_params.verbose_logger:
                    logger.info(f'========== (client_id: {client_id}) L-BFGS results at epoch: {i_epoch}, batch: {i_batch} ==========')
                    logger.info(f'LS iter cnt: {state["n_iter"]-prev_LS_iter}')
                    logger.info(f'Prev Loss: {prev_loss}')
                    logger.info(f'Prev Grad norm (2, infty): {prev_grad_2_norm}, {prev_grad_inf_norm}')
                    logger.info(f'Prev Params (max, min): {prev_param_max}, {prev_param_min}')
                    logger.info(f'Updated Loss: {loss}')
                    logger.info(f'Updated Grad norm (2, infty): {updated_grad_2_norm}, {updated_grad_inf_norm}')
                    logger.info(f'Updated Params (max, min): {param_max}, {param_min}')          

                prev_LS_iter = state["n_iter"]
                # debug
                # theta_temp = model.linear.weight.detach().clone().view(-1)
                # print(f'i: {i},Epoch {epoch+1}, Loss: {loss.item()}, norm_grad: {norm_grad_0}, theta: {theta_temp}')
                with torch.no_grad():
                    outputs = model(X_train)
                    loss = loss_fn(outputs.squeeze(), y_train, model, alg_params.lambda_i, sample_weights) # loss on the whole dataset
            else:
                optimizer.zero_grad()
                outputs = model(batch_X)
                loss = loss_fn(outputs.squeeze(), batch_y, model, alg_params.lambda_i, sample_weights)
                loss.backward()
                optimizer.step()
                
            norm_grad_2 = torch.norm(torch.cat([param.grad.view(-1) for param in model.parameters()]))
            norm_grad_infty = torch.norm(torch.cat([param.grad.view(-1) for param in model.parameters()]), p=float('inf'))

            if t_p_params.optimSet == 'L-BFGS':
                if state['b_hessian_nan']:
                    b_hessian_nan = True

            # Early stopping based on L-BFGS no improvement
            if t_p_params.optimSet == 'L-BFGS':
                if state['early_stop'] and t_p_params.batch_mode == 'full-batch':
                    logger.info("="*100)
                    logger.info(f'Early stopping (L-BFGS) at epoch {epoch+1} with gtd no improvement ...')
                    memo += 'early stop: no gtd improvement in L-BFGS (full-batch)'
                    b_break = True
                    break

            # Early stopping based on gradient norm
            if t_p_params.batch_mode == 'full-batch':
                if norm_grad_2 < tolerance:
                    logger.info("="*100)
                    logger.info(f'Early stopping (grad norm) at epoch {epoch+1} with gradient norm {norm_grad_2:.6f} ...')
                    memo += 'early stop: gradient norm less than criteria'
                    b_break = True
                    break

            # Early stopping based on loss improvement
            if t_p_params.b_early_stop:
                if abs(loss - prev_loss) < t_p_params.early_stop_threshold:
                    early_stopping_counter += 1
                    if early_stopping_counter >= t_p_params.early_stop_patience:
                        logger.info("="*100)
                        print(f"Early stopping (loss) at epoch {epoch+1} with loss: {loss}")
                        logger.info(f"Early stopping (loss) at epoch {epoch+1} with loss: {loss} ...")
                        memo += 'early stop: loss improvement less than threshold'
                        b_break = True
                        break
                else:
                    early_stopping_counter = 0

            if torch.is_tensor(loss):
                loss = loss.item()

            if bPlotHistory:
                grad_norm_history.append(norm_grad_2)
                loss_history.append(loss)

            i_batch += 1

        # if epoch % 10 == 0:
        #     print(f"Epoch {epoch+1}, Loss: {loss}, norm_grad_2: {norm_grad_2}")

        if b_break:
            break
        
        if t_p_params.optimSet != 'L-BFGS' and t_p_params.b_decaying_stepsize:
            scheduler.step(loss)
    if i_epoch == t_p_params.epochs:
        if memo == "":
            memo = 'reach max epoch'
        else:
            memo += '\nreach max epoch'

    # For debug: see if works fine
    if bPlotHistory:
        plot_loss_and_gradient(loss_history, grad_norm_history, alg_params)

    # print(torch.cat([param.grad.view(-1) for param in model.parameters()]))

    return model, loss_fn, init_loss, loss, norm_grad_2, norm_grad_infty, i_epoch, memo, b_init_loss_inf, b_hessian_nan
    

def plot_loss_and_gradient(loss_history, grad_norm_history, alg_params):
    plt.figure(figsize=(12, 6))

    plt.subplot(1, 2, 1)
    plt.plot(loss_history, label='Loss')
    plt.xlabel('Iteration')
    plt.ylabel('Loss')
    plt.title('Loss over Iterations')
    plt.legend()

    plt.subplot(1, 2, 2)
    plt.plot(grad_norm_history, label='Gradient Norm')
    plt.xlabel('Iteration')
    plt.ylabel('Gradient Norm')
    # plt.title('Gradient Norm over Iterations')
    plt.title('Gradient Norm over Iterations (Log Scale)')
    plt.yscale('log')
    plt.legend()

    # plot title
    plt.suptitle(f'Initialization: xhat={alg_params.init_xhat}, shat_yhat={alg_params.init_shat_yhat}, theta={alg_params.init_theta}')

    if not os.path.exists('plots'):
        os.makedirs('plots')
    filename = f'plots/xhat_{alg_params.init_xhat}_syhat_{alg_params.init_shat_yhat}_theta_{alg_params.init_theta}.jpg'
    plt.savefig(filename)

    plt.show()
    plt.close()
    pass
