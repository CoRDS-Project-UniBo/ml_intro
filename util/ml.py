from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, GradientBoostingRegressor
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import r2_score, mean_absolute_error, mean_absolute_percentage_error
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import KFold, GridSearchCV

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import numpy as np

from tqdm import trange

# ─────────────────────────────────────────────────────────────────────────────────
# 1. CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────────

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────────────────────────────────────────────────────────────
# Utility functions
# ─────────────────────────────────────────────────────────────────────────────────

class PointEstimatorWrapper:

    def __init__(self, mdl, Xscaler=None, yscaler=None,
                 use_predict_proba=False):
        self.mdl = mdl
        self.Xscaler = Xscaler
        self.yscaler = yscaler
        self.use_predict_proba = use_predict_proba

    def __call__(self, X):
        assert(2 <= len(X.shape) <= 3)

        if len(X.shape) == 2:
            if self.Xscaler is not None:
                X = self.Xscaler.transform(X)
            try:
                if self.use_predict_proba:
                    yhat = self.mdl.predict_proba(X)[:,1]
                else:
                    yhat = self.mdl.predict(X)
            except AttributeError:
                with torch.no_grad():
                    self.mdl.eval()
                    yhat = self.mdl(torch.Tensor(X))
            # yhat = self.mdl.predict(X)
        else:
            Xr = X.reshape(-1, 2)
            if self.Xscaler is not None:
                Xr = self.Xscaler.transform(Xr)
            try:
                if self.use_predict_proba:
                    yhat = self.mdl.predict_proba(Xr)[:,1]
                else:
                    yhat = self.mdl.predict(Xr)
                # yhat = self.mdl.predict(Xr)
            except AttributeError:
                with torch.no_grad():
                    self.mdl.eval()
                    yhat = self.mdl(torch.Tensor(Xr))
            yhat = yhat.reshape(X.shape[:2])

        if len(yhat.shape) == 1:
            yhat = yhat.reshape(-1, 1)

        if self.yscaler is not None:
            yhat = self.yscaler.inverse_transform(yhat)

        return yhat


def standardize(X, *args):
    # Calibrate the scaler
    scaler = StandardScaler()

    # Standardize the training data
    Xs = scaler.fit_transform(X)
    
    # Start preparing the results
    res = [scaler, Xs]

    # Standardize all hold-out datasets
    for Xh in args:
        Xhs = scaler.transform(Xh)
        res += [Xhs]

    return res


def evaluate_regressor(f, X, y):
    # Obtain the predictions
    yhat = f(X)
    # Compute the metrics
    res = {}
    res['r2'] = r2_score(y, yhat)
    res['mae'] = mean_absolute_error(y, yhat)
    # res['mape'] = mean_absolute_percentage_error(y, yhat)
    return res


def evaluate_binary_classifier(f, X, y):
    # Obtain the predictions
    phat = f(X)
    yhat = np.round(phat)
    # Compute the metrics
    res = {}
    res['acc'] = accuracy_score(y, yhat)
    # res['prec'] = precision_score(y, yhat)
    # res['rec'] = recall_score(y, yhat)
    res['f1'] = f1_score(y, yhat)
    return res

# ─────────────────────────────────────────────────────────────────────────────────
# Linear model training
# ─────────────────────────────────────────────────────────────────────────────────

def train_linear_model(X, y):
    # Convert the input data to arrays
    X = np.array(X)
    y = np.array(y)

    # Train the model
    mdl = LinearRegression()
    mdl.fit(X, y)

    # Return the trained model
    return mdl

# ─────────────────────────────────────────────────────────────────────────────────
# Decision tree learning
# ─────────────────────────────────────────────────────────────────────────────────

def train_dt_model(X, y, max_depth=None):
    # Convert the input data to arrays
    X = np.array(X)
    y = np.array(y)

    # Train the model
    mdl = DecisionTreeRegressor(max_depth=max_depth)
    mdl.fit(X, y)

    # Return the trained model
    return mdl


def train_rf_regressors(X, y, n_estimators=100, max_depth=None):
    # Convert the input data to arrays
    X = np.array(X)
    y = np.array(y)

    # Train the model
    mdl = RandomForestRegressor(n_estimators=n_estimators, max_depth=max_depth)
    mdl.fit(X, y)

    # Return the trained model
    return mdl


def train_rf_regressor_gridsearch_cv(X, y, estimator_range, max_depth_range):
    # Convert the input data to arrays
    X = np.array(X)
    y = np.array(y)

    # Train the model
    param_grid = {'n_estimators': estimator_range,
                  'max_depth': max_depth_range}
    mdl = GridSearchCV(RandomForestRegressor(), param_grid)
    mdl.fit(X, y)

    # Return the trained model
    return mdl, mdl.best_params_


def train_gb_regressor(X, y, n_estimators=100, max_depth=None):
    # Convert the input data to arrays
    X = np.array(X)
    y = np.array(y)

    # Train the model
    mdl = GradientBoostingRegressor(n_estimators=n_estimators, max_depth=max_depth)
    mdl.fit(X, y)

    # Return the trained model
    return mdl


def train_gb_regressor_gridsearch_cv(X, y, estimator_range, max_depth_range):
    # Convert the input data to arrays
    X = np.array(X)
    y = np.array(y)

    # Train the model
    param_grid = {'n_estimators': estimator_range,
                  'max_depth': max_depth_range}
    mdl = GridSearchCV(GradientBoostingRegressor(), param_grid)
    mdl.fit(X, y)

    # Return the trained model
    return mdl, mdl.best_params_


def train_rf_classifier(X, y, n_estimators=100, max_depth=None):
    # Convert the input data to arrays
    X = np.array(X)
    y = np.array(y)

    # Train the model
    mdl = RandomForestClassifier(n_estimators=n_estimators, max_depth=max_depth)
    mdl.fit(X, y)

    # Return the trained model
    return mdl


def train_rf_classifier_gridsearch_cv(X, y, estimator_range, max_depth_range):
    # Convert the input data to arrays
    X = np.array(X)
    y = np.array(y)

    # Train the model
    param_grid = {'n_estimators': estimator_range,
                  'max_depth': max_depth_range}
    mdl = GridSearchCV(RandomForestClassifier(), param_grid)
    mdl.fit(X, y)

    # Return the trained model
    return mdl, mdl.best_params_

# ─────────────────────────────────────────────────────────────────────────────────
# Basic MLP construction function
# ─────────────────────────────────────────────────────────────────────────────────


def build_mlp_layers_(input_dim, output_dim, hidden, dropout_p):
    # Build the hidden layers
    layers = []
    layer_in_size = input_dim
    for h in hidden:
        layers.append(nn.Linear(layer_in_size, h))
        layers.append(nn.ReLU())
        if dropout_p > 0:
            layers.append(nn.Dropout(dropout_p))
        layer_in_size = h

    # Build the output layer
    layers.append(nn.Linear(layer_in_size, output_dim))

    return layers

class SimpleMLPRegressor(nn.Module):

    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 hidden: list[int] = [],
                 dropout_p: float = 0.0
                 ):
        super().__init__()

        # Store the parameters
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden = hidden
        self.dropout_p = dropout_p

        layers = build_mlp_layers_(input_dim, output_dim, hidden, dropout_p)
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SimpleMLPClassifier(nn.Module):

    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 hidden: list[int] = [],
                 dropout_p: float = 0.0
                 ):
        super().__init__()

        # Store the parameters
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden = hidden
        self.dropout_p = dropout_p

        layers = build_mlp_layers_(input_dim, output_dim, hidden, dropout_p)
        layers.append(nn.Sigmoid())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


class SimpleMLPRateEstimator(nn.Module):

    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 hidden: list[int] = [],
                 dropout_p: float = 0.0
                 ):
        super().__init__()

        # Store the parameters
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden = hidden
        self.dropout_p = dropout_p

        layers = build_mlp_layers_(input_dim, output_dim, hidden, dropout_p)
        layers.append(nn.Softplus())
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

# ─────────────────────────────────────────────────────────────────────────────────
# Basic NN training function
# ─────────────────────────────────────────────────────────────────────────────────

def train_torch_model(mdl,
                      X, y,
                      loss,
                      batch_size=None,
                      epochs=None,
                      X_v=None,
                      y_v=None,
                      verbose=0,
                      l2_lambda=0,
                      cst_lambda=0,
                      cst_reg=None):
    # Determine the batch size and number of epochs
    if batch_size is None:
        batch_size = len(X)
    if epochs is None:
        epochs = int(np.ceil(len(X) / batch_size) * 1000)

    # Prepare the training datasets and dataloaders
    X = torch.Tensor(X)
    y = torch.Tensor(y)
    train_ds = TensorDataset(X, y)
    train_ld = DataLoader(train_ds, batch_size=batch_size, shuffle=True)
    
    # Prepare the validation datasets and dataloaders
    use_validation = X_v is not None and y_v is not None
    if use_validation:
        X_v = torch.Tensor(X_v)
        y_v = torch.Tensor(y_v)
        val_ds = TensorDataset(X_v, y_v)
        val_ld = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    # Build the SGD optimizer
    optimizer = optim.AdamW(mdl.parameters(), lr=1e-3, weight_decay=l2_lambda)

    # Prepare a history object
    history = {'train_loss': []}
    if use_validation:
        history['val_loss'] = []

    # Start the training loop
    epoch_range = trange(epochs) if verbose > 0 else range(epochs)
    for epoch in epoch_range:
        # TRAINING
        # Enables Dropout, BatchNorm updates, etc.
        mdl.train()
        running_loss = 0.0

        # Loop over all mini-batches
        for batch_X, batch_y in train_ld:
            batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)

            # Clear previous gradients
            optimizer.zero_grad()
            # Forward pass (mainly, model evaluation)
            out = mdl(batch_X)
            # Compute the loss
            loss_eval = loss(out, batch_y)
            if cst_reg is not None and cst_lambda > 0:
                loss_eval += cst_lambda * cst_reg(batch_X, mdl)
            # Backward pass (mainly, gradient computation)
            loss_eval.backward()
            # Gradient Descent step
            optimizer.step()
            # Update the running loss value
            running_loss += loss_eval.item()

        # Log the average loss values
        avg_train_loss = running_loss / len(train_ld)
        history['train_loss'].append(avg_train_loss)

        # VALIDATION
        if use_validation:
            mdl.eval()  # Disables Dropout, uses running BatchNorm stats
            val_loss = 0.0

            # Disable gradient computation
            with torch.no_grad():
                for val_X, val_y in val_ld:
                    val_X, val_y = val_X.to(DEVICE), val_y.to(DEVICE)
                    val_out = mdl(val_X)
                    val_loss += loss(val_out, val_y).item()
                    if cst_reg is not None and cst_lambda > 0:
                        val_loss += cst_lambda * cst_reg(val_X, mdl).item()

                    # Log the average loss values
                    avg_val_loss   = val_loss / len(val_ld)
                history['val_loss'].append(avg_val_loss)

    return history


# ─────────────────────────────────────────────────────────────────────────────────
# Functions for specific experiments
# ─────────────────────────────────────────────────────────────────────────────────

def train_manydepths_mlp_regressors(X, y, X_scaler, y_scaler, depths, size=16, epochs=750, batch_size=None):
    # Rescale the data
    X_s = X_scaler.transform(X)
    y_s = y_scaler.transform(y)
    # Train models for each depth
    models = {}
    metrics = {}
    histories = {}
    for dval in depths:
        mdl = SimpleMLPRegressor(input_dim=2, output_dim=1, hidden=[size] * dval)
        history = train_torch_model(mdl, X_s, y_s,
                                    loss=nn.MSELoss(), epochs=epochs, batch_size=batch_size)
        models[dval] = mdl
        metrics[dval] = evaluate_regressor(PointEstimatorWrapper(mdl, X_scaler, y_scaler), X, y)
        histories[dval] = history
    return models, metrics, histories


def train_manydepths_dt_regressors(X, y, X_scaler, y_scaler, depths):
    # Rescale the data
    # NOTE: technically, this should be done separately for each fold. Still, even with
    # rescaling done once and for all there's no true information leakage, since the actual
    # test data is separate (does not even appear in this function)
    X_s = X_scaler.transform(X)
    y_s = y_scaler.transform(y)
    # Train models for each depth
    models = {d: [] for d in depths}
    metrics = {d: [] for d in depths}
    for dval in depths:
            mdl = train_dt_model(X_s, y_s, max_depth=dval)
            metrics[dval] = evaluate_regressor(PointEstimatorWrapper(mdl, X_scaler, y_scaler), X, y)
            models[dval] = mdl
    return models, metrics

def train_manydepths_dt_regressors_kfold(X, y, X_scaler, y_scaler, depths, cv=5, random_state=None):
    # Rescale the data
    # NOTE: technically, this should be done separately for each fold. Still, even with
    # rescaling done once and for all there's no true information leakage, since the actual
    # test data is separate (does not even appear in this function)
    X_s = X_scaler.transform(X)
    y_s = y_scaler.transform(y)
    # Train models for each depth
    models = {d: [] for d in depths}
    metrics_tr = {d: [] for d in depths}
    metrics_ts = {d: [] for d in depths}
    for dval in depths:
        splitter = KFold(n_splits=cv, random_state=random_state, shuffle=True)
        for idx_tr, idx_ts in splitter.split(X):
            mdl = train_dt_model(X_s[idx_tr], y_s[idx_tr], max_depth=dval)
            mdl_w = PointEstimatorWrapper(mdl, X_scaler, y_scaler)
            metrics_tr[dval].append(evaluate_regressor(mdl_w, X[idx_tr], y[idx_tr]))
            metrics_ts[dval].append(evaluate_regressor(mdl_w, X[idx_ts], y[idx_ts]))
            models[dval].append(mdl)
    return models, metrics_tr, metrics_ts

# # ─────────────────────────────────────────────────────────────────────────────────
# # 5. INFERENCE & MODEL PERSISTENCE
# # ─────────────────────────────────────────────────────────────────────────────────
# # Save model
# torch.save(model.state_dict(), "model.pth")

# Example: Load & predict on new data
# model.load_state_dict(torch.load("model.pth", weights_only=True))
# model.eval()
# with torch.no_grad():
#     test_input = torch.randn(1, 10).to(DEVICE)
#     print("Prediction:", model(test_input).item())
