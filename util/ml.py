from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_absolute_error, mean_absolute_percentage_error
from sklearn.preprocessing import StandardScaler

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset

import numpy as np

# ─────────────────────────────────────────────────────────────────────────────────
# 1. CONFIGURATION
# ─────────────────────────────────────────────────────────────────────────────────

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# ─────────────────────────────────────────────────────────────────────────────────
# Utility functions
# ─────────────────────────────────────────────────────────────────────────────────

class PointEstimatorWrapper:

    def __init__(self, mdl, Xscaler, yscaler):
        self.mdl = mdl
        self.Xscaler = Xscaler
        self.yscaler = yscaler

    def __call__(self, X):
        assert(2 <= len(X.shape) <= 3)

        if len(X.shape) == 2:
            if self.Xscaler is not None:
                X = self.Xscaler.transform(X)
            yhat = self.mdl.predict(X)
        else:
            Xr = X.reshape(-1, 2)
            if self.Xscaler is not None:
                Xr = self.Xscaler.transform(Xr)
            yhat = self.mdl.predict(Xr)
            yhat = yhat.reshape(X.shape[:2])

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
    for Xh in list(*args):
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
    res['mape'] = mean_absolute_percentage_error(y, yhat)
    return res

# ─────────────────────────────────────────────────────────────────────────────────
# Linear model training via scikit-learn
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
# Basic MLP construction function
# ─────────────────────────────────────────────────────────────────────────────────

class SimpleMLPRegressor(nn.Module):

    def __init__(self,
                 input_dim: int,
                 output_dim: int,
                 hidden: list[int] = []):
        super().__init__()

        # Store the parameters
        self.input_dim = input_dim
        self.output_dim = output_dim
        self.hidden = hidden

        # Build the hidden layers
        layers = []
        layer_in_size = input_dim
        for h in hidden:
            layers.append(nn.Linear(layer_in_size, h))
            layers.append(nn.ReLU())
            layer_in_size = h

        # Build the output layer
        layers.append(nn.Linear(layer_in_size, output_dim))

        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)

# EPOCHS = 10
# BATCH_SIZE = 32
# LEARNING_RATE = 1e-3

# # ─────────────────────────────────────────────────────────────────────────────────
# # 2. DATA PREPARATION (Replace with your own Dataset/DataLoader)
# # ─────────────────────────────────────────────────────────────────────────────────
#
# train_dataset = TensorDataset(X_train, y_train)
# val_dataset   = TensorDataset(X_val, y_val)
#
# train_loader = DataLoader(train_dataset, batch_size=BATCH_SIZE, shuffle=True)
# val_loader   = DataLoader(val_dataset, batch_size=BATCH_SIZE, shuffle=False)
#
# # ─────────────────────────────────────────────────────────────────────────────────
# # 3. MODEL, LOSS, OPTIMIZER
# # ─────────────────────────────────────────────────────────────────────────────────
# class SimpleClassifier(nn.Module):
#     def __init__(self, input_dim: int):
#         super().__init__()
#         self.net = nn.Sequential(
#             nn.Linear(input_dim, 32),
#             nn.ReLU(),
#             nn.Linear(32, 1)  # Raw logits (no activation)
#         )
#     def forward(self, x: torch.Tensor) -> torch.Tensor:
#         return self.net(x)
#
# model = SimpleClassifier(input_dim=10).to(DEVICE)
#
# # Loss & Optimizer
# criterion = nn.BCEWithLogitsLoss()  # Combines Sigmoid + BCE; stable for logits
# optimizer = optim.Adam(model.parameters(), lr=LEARNING_RATE)
#
# # ─────────────────────────────────────────────────────────────────────────────────
# # 4. TRAINING & VALIDATION LOOP
# # ─────────────────────────────────────────────────────────────────────────────────
# for epoch in range(EPOCHS):
#     # ── Training Phase ──
#     model.train()  # Enables Dropout, BatchNorm updates, etc.
#     running_loss = 0.0
#
#     for batch_X, batch_y in train_loader:
#         batch_X, batch_y = batch_X.to(DEVICE), batch_y.to(DEVICE)
#
#         optimizer.zero_grad()          # Clear previous gradients
#         logits = model(batch_X)        # Forward pass
#         loss = criterion(logits, batch_y)  # Compute loss
#         loss.backward()                # Backward pass
#         optimizer.step()               # Update weights
#
#         running_loss += loss.item()
#
#     # ── Validation Phase ──
#     model.eval()  # Disables Dropout, uses running BatchNorm stats
#     val_loss = 0.0
#     correct, total = 0, 0
#
#     with torch.no_grad():  # Skip gradient computation & storage
#         for val_X, val_y in val_loader:
#             val_X, val_y = val_X.to(DEVICE), val_y.to(DEVICE)
#             val_logits = model(val_X)
#             val_loss += criterion(val_logits, val_y).item()
#
#             # Binary classification accuracy (threshold at 0 for logits)
#             preds = (val_logits >= 0.0).float()
#             correct += (preds == val_y).sum().item()
#             total += val_y.size(0)
#
#     avg_train_loss = running_loss / len(train_loader)
#     avg_val_loss   = val_loss / len(val_loader)
#     val_acc        = correct / total
#
#     print(f"Epoch {epoch+1}/{EPOCHS} | "
#           f"Train Loss: {avg_train_loss:.4f} | "
#           f"Val Loss: {avg_val_loss:.4f} | "
#           f"Val Acc: {val_acc:.4f}")
#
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
