import torch
import torch.nn as nn
import torch.nn.init as init
import torch.optim as optim
# from torch.optim import LBFGS
from mycodes.mylbfgs import LBFGS

# Model: using logistic loss
class LogisticRegressionModel(nn.Module):
    def __init__(self, input_dim, init_method=None, user_given_weights=None):
        super().__init__()
        self.linear = nn.Linear(input_dim, 1, bias=False)
        if init_method:
            self.apply_init(init_method, user_given_weights)
        # else:
        #     # Default initialization: kaiming_uniform
        #     init.kaiming_uniform_(self.linear.weight, a=0, mode='fan_in', nonlinearity='relu')

    def apply_init(self, init_method, user_given_weights):
        if init_method == 'user_given':
            if user_given_weights is not None:
                with torch.no_grad(): # Disable gradient tracking
                    self.linear.weight.copy_(user_given_weights)
            else:
                raise ValueError("user_given_weights must be provided when init_method is 'user_given'")

        elif init_method == 'xavier_uniform':
            init.xavier_uniform_(self.linear.weight)
        elif init_method == 'xavier_normal':
            init.xavier_normal_(self.linear.weight)
        elif init_method == 'kaiming_uniform':
            init.kaiming_uniform_(self.linear.weight, nonlinearity='relu')
        elif init_method == 'kaiming_normal':
            init.kaiming_normal_(self.linear.weight, nonlinearity='relu')
        elif init_method == 'normal':
            init.normal_(self.linear.weight, mean=0, std=0.01)
        elif init_method == 'uniform':
            init.uniform_(self.linear.weight, a=-0.1, b=0.1)
        else:
            raise ValueError(f"Unknown initialization method: {init_method}")

    def forward(self, x):
        return self.linear(x) # torch.sigmoid(self.linear(x))

# Logistic loss function
def logistic_loss(y_pred, y_true, model, weight_decay, RW_weights=None):
    """
    Computes the logistic loss.
    y_true: True labels.
    y_pred: Raw model outputs.
    model: Model to compute the L2 regularization term.
    weight_decay: L2 regularization parameter.
    RW_weights: de-biasing weights for each sample in the loss computation.
    """
    base_loss = torch.log(1 + torch.exp(-y_true * y_pred))

    if RW_weights is not None:
        # Apply the weights to the loss
        RW_weights = RW_weights.detach()
        base_loss = base_loss * RW_weights

    logistic_loss = torch.mean(base_loss)
    # Add L2 regularization
    n = sum(p.numel() for p in model.parameters() if p.requires_grad)
    l2_reg = (weight_decay / (2 * n ** 2)) * torch.norm(torch.cat([param.view(-1) for param in model.parameters()])) ** 2
    return logistic_loss + l2_reg


# Function of choice for loss function
def create_logistic_loss_model(input_dim, optimizer='SGD', learning_rate=0.001, weight_decay=0, init_method=None, user_given_weights=None):
    model = LogisticRegressionModel(input_dim, init_method=init_method, user_given_weights=user_given_weights)
    # print(model.linear.weight)
    if optimizer == 'Adam':
        optimizer = optim.Adam(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    elif optimizer == 'SGD':
        optimizer = optim.SGD(model.parameters(), lr=learning_rate, weight_decay=weight_decay)
    elif optimizer == 'GD':
        optimizer = optim.SGD(model.parameters(), lr=learning_rate)
    elif optimizer == 'L-BFGS':
        optimizer = LBFGS(model.parameters(), lr=learning_rate, line_search_fn='strong_wolfe') # default lr=1; lr=learning_rate  , max_iter=1000, max_eval=3000
    return model, optimizer, logistic_loss
