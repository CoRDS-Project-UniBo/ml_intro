import numpy as np
import torch

# ─────────────────────────────────────────────────────────────────────────────────
# Main Benchmark
# ─────────────────────────────────────────────────────────────────────────────────

class GroundTruthFunction:

    def __init__(
            self,
            a1 : float, # linear coefficient for x1
            a2 : float, # lienar coefficient for x2
            o : float, # offset
            e_sigma : float, # standard deviation for the additive noise
            ):
        self.a1 = a1
        self.a2 = a2
        self.o = o
        self.e_sigma = e_sigma

    def denoised(self):
        return GroundTruthFunction(a1=self.a1,
                                   a2=self.a2,
                                   o=self.o,
                                   e_sigma=0)

    def __call__(self, X):
        x1, x2 = X[..., 0], X[..., 1]

        y_base = self.a1 * x1 + self.a2 * x2 + self.o
        y = y_base + self.e_sigma * torch.randn_like(y_base)

        return y


def gen_2d_data(
        gt_function : GroundTruthFunction, # ground truth function
        m : int = 128, # number of examples
    ):
    # Ranges
    xmin, xmax = -1, 1

    # Generate the input
    X = xmin + (xmax - xmin) * torch.rand(m, 2)

    # Generate the output
    y = gt_function(X)
    y = y.reshape(-1, 1)

    return X, y


