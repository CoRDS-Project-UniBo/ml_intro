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
            a12 : float = 0, # quadratic term
            sp : float = 0, # sine term period
            sa : float = 0, # sine term amplitude
            ):
        self.a1 = a1
        self.a2 = a2
        self.o = o
        self.e_sigma = e_sigma
        self.a12 = a12
        self.sp = sp
        self.sa = sa

    def denoised(self):
        return GroundTruthFunction(a1=self.a1,
                                   a2=self.a2,
                                   o=self.o,
                                   e_sigma=0,
                                   a12=self.a12,
                                   sp=self.sp,
                                   sa=self.sa)

    def __call__(self, X):
        x1, x2 = X[..., 0], X[..., 1]

        # Build the linear term
        y_det = self.a1 * x1 + self.a2 * x2 + self.o
        # Add the quadratic term
        y_det += self.a12 * x1 * x2
        # Add the sine term
        y_det += self.sa * np.sin(2*np.pi/self.sp * (x1))
        y = y_det + self.e_sigma * torch.randn_like(y_det)

        return y


class GroundTruthBinary:

    def __init__(
            self,
            a1 : float, # linear coefficient for x1
            a2 : float, # linear coefficient for x2
            o : float, # offset
            a12 : float = 0, # quadratic term
            sp : float = 0, # sine term period
            sa : float = 0, # sine term amplitude
            sample : bool = True
            ):
        self.logit = GroundTruthFunction(a1=a1,
                                         a2=a2,
                                         o=o,
                                         e_sigma=0,
                                         a12=a12,
                                         sp=sp,
                                         sa=sa)
        self.sample = sample

    def denoised(self):
        return GroundTruthBinary(a1=self.logit.a1,
                                 a2=self.logit.a2,
                                 o=self.logit.o,
                                 a12=self.logit.a12,
                                 sp=self.logit.sp,
                                 sa=self.logit.sa,
                                 sample=False)

    def __call__(self, X):
        logits = self.logit(X)
        p = torch.nn.Sigmoid()(logits)
        if not self.sample:
            return p
        else:
            dist = torch.distributions.bernoulli.Bernoulli(probs=p)
            y = dist.sample()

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


