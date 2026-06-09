import numpy as np

from matplotlib import pyplot as plt
from mpl_toolkits.axes_grid1 import make_axes_locatable
import matplotlib.colors as mcolors
from sklearn.metrics import ConfusionMatrixDisplay
from scipy.stats import poisson, norm

import torch

from . import ml

# ─────────────────────────────────────────────────────────────────────────────────
# Auxiliary functions
# ─────────────────────────────────────────────────────────────────────────────────

def build_evaluation_mesh_(
        xmin : float = -1,
        xmax : float = +1,
        npoints : int = 100,
        ):
    xrange = np.linspace(xmin, xmax, npoints)
    x1_coords, x2_coords = np.meshgrid(xrange, xrange)
    # Create a tensor with size: npoints x npoints x 2
    res = np.stack((x1_coords, x2_coords), axis=2)
    return res

# ─────────────────────────────────────────────────────────────────────────────────
# Function to draw plot components
# ─────────────────────────────────────────────────────────────────────────────────

def draw_scatter_(
        ax,
        X,
        y = None,
        xmin : float = -1,
        xmax : float = +1,
        ymin : float | None = None,
        ymax : float | None = None,
        ):
    assert(X.shape[1] == 2)
    assert(y is None or y.shape[1] == 1)

    # Covert the data to arrays
    X = np.array(X)
    y = np.array(y)
    # Axis and decorations
    ax.set_xlabel(r'$x_1$')
    ax.set_ylabel(r'$x_2$')
    ax.grid(':')

    # Build a normalizer for the color scale
    cnorm = mcolors.Normalize(vmin=ymin, vmax=ymax)

    # Datapoints
    sc = ax.scatter(X[:, 0], X[:, 1], c=y, marker='x', cmap='coolwarm', norm=cnorm)
    # Draw a colorbar
    if y is not None:
        divider = make_axes_locatable(ax)
        cax = divider.append_axes("right", size="5%", pad=0.1)
        plt.colorbar(sc, cax=cax)

    ax.set_xlim((xmin, xmax))
    ax.set_ylim((xmin, xmax))


def draw_surface_(
        ax,
        f,
        xmin : float = -1,
        xmax : float = +1,
        ymin : float | None = None,
        ymax : float | None = None,
        npoints : int = 100,
        contour : bool = False
        ):

    # Build an evaluation mesh
    X = build_evaluation_mesh_(xmin=xmin, xmax=xmax, npoints=npoints)

    # Evaluate the function
    y = f(torch.Tensor(X))
    
    # Axis and decorations
    ax.set_xlabel(r'$x_1$')
    ax.set_ylabel(r'$x_2$')
    ax.grid(':')

    # Build a normalizer for the color scale
    cnorm = mcolors.Normalize(vmin=ymin, vmax=ymax)

    # Contour or surface plot
    xrange = np.linspace(xmin, xmax, npoints)
    if contour:
        drw = ax.contour(xrange, xrange, y, cmap='coolwarm', norm=cnorm)
    else:
        drw = ax.pcolor(xrange, xrange, y, cmap='coolwarm', norm=cnorm)

    # Draw a colorbar
    divider = make_axes_locatable(ax)
    cax = divider.append_axes("right", size="5%", pad=0.1)
    plt.colorbar(drw, cax=cax)


    ax.set_xlim((xmin, xmax))
    ax.set_ylim((xmin, xmax))


def draw_cartesian_(
        ax,
        f,
        dim : int = 2,
        val : float = 0,
        xmin : float = -1,
        xmax : float = +1,
        npoints : int = 100,
        label : str | None = None
        ):
    assert(dim in (1, 2))

    # Build an evaluation table
    xrange = np.linspace(xmin, xmax, npoints)
    prange = np.repeat(val, npoints)
    if dim == 1:
        X = np.vstack((xrange, prange)).T
    else:
        X = np.vstack((prange, xrange)).T

    # Evaluate the function
    y = f(torch.Tensor(X))

    # Axis and decorations
    ax.set_xlabel(rf'$x_{1}$')
    ax.set_ylabel(r'$y$')
    ax.grid(':')

    # Cartesian plot
    ax.plot(xrange, y, label=label)

    ax.set_xlim((xmin, xmax))


def draw_prediction_scatter_(
        ax,
        f,
        X,
        y = None,
        alpha = 0.3,
        ):
    # Convert the data to arrays
    X = np.array(X)
    y = np.array(y)

    # Obtain the predictions
    yhat = f(X)

    # Compute the boundaries
    ymin = min(np.min(y), np.min(yhat))
    ymax = max(np.max(y), np.max(yhat))

    # Axis and decorations
    ax.set_xlabel(r'$y$')
    ax.set_ylabel(r'$\hat{y}$')
    ax.grid(':')

    ax.scatter(y, yhat, marker='x', alpha=alpha)
    ax.plot((ymin, ymax), (ymin, ymax), linestyle=':', color='tab:orange')

    ax.set_xlim((ymin, ymax))
    ax.set_ylim((ymin, ymax))
    

# ─────────────────────────────────────────────────────────────────────────────────
# Main drawing functions
# ─────────────────────────────────────────────────────────────────────────────────

def draw_sample(
        X,
        y,
        title=None,
        figsize : tuple[float, float] | None = None,
        **args):
    fig = plt.figure(figsize=figsize)
    ax = fig.gca()
    draw_scatter_(fig.gca(), X, y, **args)
    ax.set_title(title)
    plt.tight_layout()
    plt.show()


def draw_sample_and_sample(
        X1,
        y1,
        X2,
        y2,
        title1=None,
        title2=None,
        figsize : tuple[float, float] | None = None,
        **args):
    plt.figure(figsize=figsize)
    ax1 = plt.subplot(1, 2, 1)
    draw_scatter_(ax1, X1, y1, **args)
    ax1.set_title(title1)
    ax2 = plt.subplot(1, 2, 2)
    draw_scatter_(ax2, X2, y2, **args)
    ax2.set_title(title2)
    plt.tight_layout()
    plt.show()


def draw_function(
        f,
        title=None,
        figsize : tuple[float, float] | None = None,
        **args):
    fig = plt.figure(figsize=figsize)
    ax = fig.gca()
    draw_surface_(fig.gca(), f, **args)
    ax.set_title(title)
    plt.tight_layout()
    plt.show()


def draw_sample_and_function(
        X,
        y,
        f,
        title1 = None,
        title2 = None,
        figsize : tuple[float, float] | None = None,
        **args):
    plt.figure(figsize=figsize)

    ax1 = plt.subplot(1, 2, 1)
    draw_scatter_(ax1, X, y, **args)
    ax1.set_title(title1)

    ax2 = plt.subplot(1, 2, 2)
    draw_surface_(ax2, f, **args)
    ax2.set_title(title2)

    plt.tight_layout()
    plt.show()


def draw_function_and_function(
        f1,
        f2,
        title1 = None,
        title2 = None,
        figsize : tuple[float, float] | None = None,
        **args):
    plt.figure(figsize=figsize)

    ax1 = plt.subplot(1, 2, 1)
    draw_surface_(ax1, f1, **args)
    ax1.set_title(title1)

    ax2 = plt.subplot(1, 2, 2)
    draw_surface_(ax2, f2, **args)
    ax2.set_title(title2)


    plt.tight_layout()
    plt.show()


def draw_slice(
        f,
        dim : int = 1,
        val : float = 0,
        title=None,
        figsize : tuple[float, float] | None = None,
        **args):
    fig = plt.figure(figsize=figsize)
    ax = fig.gca()
    draw_cartesian_(fig.gca(), f, dim, val, **args)
    ax.set_title(title)
    plt.tight_layout()
    plt.show()


def draw_overlapped_slices(
        f1,
        f2,
        dim : int = 1,
        val : float = 0,
        title : str = None,
        label1 : str = None,
        label2 : str = None,
        figsize : tuple[float, float] | None = None,
        **args):
    fig = plt.figure(figsize=figsize)
    ax = fig.gca()
    draw_cartesian_(ax, f1, dim, val, label=label1, **args)
    draw_cartesian_(ax, f2, dim, val, label=label2, **args)
    ax.set_title(title)
    if label1 is not None or label2 is not None:
        plt.legend()
    plt.tight_layout()
    plt.show()


def draw_prediction_scatter(
        f,
        X,
        y = None,
        title : str = None,
        figsize : tuple[float, float] | None = None,
        alpha = 0.3,
        ):
    fig = plt.figure(figsize=figsize)
    ax = fig.gca()
    draw_prediction_scatter_(fig.gca(), f, X, y, alpha)
    ax.set_title(title)
    plt.tight_layout()
    plt.show()


def draw_training_history(
        history,
        figsize : tuple[float, float] | None = None,
        ):
    fig = plt.figure(figsize=figsize)
    emax = 0
    for metric in history:
        vals = history[metric]
        plt.plot(np.arange(1, len(vals)+1), vals, label=metric)
        emax = max(0, len(vals))
    plt.xlabel('epochs')
    plt.legend()
    plt.grid()
    plt.xlim(0, emax)
    plt.tight_layout()
    plt.show()


def draw_parameter_impact_plot(
        series,
        stds = None,
        figsize : tuple[float, float] | None = None,
        xlabel : str = None,
        ):
    # Evaluate
    plt.figure(figsize=figsize)
    pmin, pmax = [], []
    for metric, mdata in series.items():
        pvals = list(sorted(mdata.keys()))
        mvals = np.array([mdata[p] for p in pvals])
        if stds is not None and metric in stds:
            avals = np.array([stds[metric][p] for p in pvals])
            plt.fill_between(pvals, mvals - avals, mvals + avals, label=r'$\pm 1 \sigma$', alpha=0.3)
        plt.plot(pvals, mvals, label=metric)
        pmin.append(min(pvals))
        pmax.append(max(pvals))
    plt.legend()
    plt.grid(':')
    plt.xlabel(xlabel)
    plt.xlim(min(pmin), max(pmax))
    plt.tight_layout()
    plt.show()


def draw_confusion_matrix(f, X, y,
        figsize : tuple[float, float] | None = None,
                          ):
    # Obtain the predictions
    phat = f(X)
    if len(phat.shape) == 1 or phat.shape[1] == 1:
        yhat = np.round(phat)
    else:
        yhat = np.argmax(phat, axis=1)

    plt.figure(figsize=figsize)
    ConfusionMatrixDisplay.from_predictions(y, yhat, cmap='Blues', normalize='all', ax=plt.gca())
    plt.show()


def draw_pmf(p, krange, figsize):
    plt.figure(figsize=figsize)
    plt.scatter(krange, p(krange), marker='o')
    plt.xlabel('k')
    plt.ylabel('p')
    plt.tight_layout()
    plt.grid(':')
    plt.show()


def draw_poisson_calibration_curve(y, pred_rates,
                           confidence_vals=np.linspace(0.5, 1, 11),
                           figsize=None):
    # Compute the points on the
    th_frac, emp_frac = [], []
    for confidence in confidence_vals:
        lcb, ucb = poisson.interval(confidence, pred_rates)
        mask = (y >= lcb) & (y <= ucb)
        th_frac.append(confidence)
        emp_frac.append(mask.sum() / len(mask))
    # Plot the figure
    plt.figure(figsize=figsize)
    plt.plot(th_frac, emp_frac)
    plt.plot(th_frac, th_frac, linestyle=':', color='tab:orange')
    plt.xlim(min(th_frac), max(th_frac))
    plt.ylim(min(th_frac), max(th_frac))
    plt.xlabel('theoretical')
    plt.ylabel('empirical')
    plt.grid(':')
    plt.tight_layout()
    plt.show()


def draw_normal_calibration_curve(y, pred_mu, pred_sigma,
                           confidence_vals=np.linspace(0, 1, 11),
                           figsize=None):
    # Compute the points on the
    th_frac, emp_frac = [], []
    for confidence in confidence_vals:
        lcb, ucb = norm.interval(confidence, loc=pred_mu, scale=pred_sigma)
        mask = (y >= lcb) & (y <= ucb)
        th_frac.append(confidence)
        emp_frac.append(mask.sum() / len(mask))
    # Plot the figure
    plt.figure(figsize=figsize)
    plt.plot(th_frac, emp_frac)
    plt.plot(th_frac, th_frac, linestyle=':', color='tab:orange')
    plt.xlim(min(th_frac), max(th_frac))
    plt.ylim(min(th_frac), max(th_frac))
    plt.xlabel('theoretical')
    plt.ylabel('empirical')
    plt.grid(':')
    plt.tight_layout()
    plt.show()

# ─────────────────────────────────────────────────────────────────────────────────
# Functions to print evaluation results
# ─────────────────────────────────────────────────────────────────────────────────

def print_regression_evaluation_aux_(res) -> str:
    # return f'r2: {res['r2']:.3f}, mae: {res['mae']:.3f}, mape: {res['mape']:.3f}'
    return f'r2: {res['r2']:.3f}, mae: {res['mae']:.3f}'


def print_regression_evaluation(f, Xtr, ytr, Xts=None, yts=None):
    res = ''
    if Xts is not None and yts is not None:
        res += '(training)'
    res += ' ' + print_regression_evaluation_aux_(ml.evaluate_regressor(f, Xtr, ytr))
    if Xts is not None and yts is not None:
        res += ', (hold-out) ' + print_regression_evaluation_aux_(ml.evaluate_regressor(f, Xts, yts))
    print(res)


def print_binclass_evaluation_aux_(res) -> str:
    # return f'acc: {res['acc']:.3f}, prec: {res['prec']:.3f}, rec: {res['rec']:.3f}, f1: {res['f1']:.3f}'
    return f'acc: {res['acc']:.3f}, f1: {res['f1']:.3f}'


def print_binary_classification_evaluation(f, Xtr, ytr, Xts=None, yts=None):
    res = ''
    if Xts is not None and yts is not None:
        res += '(training)'
    res += ' ' + print_binclass_evaluation_aux_(ml.evaluate_binary_classifier(f, Xtr, ytr))
    if Xts is not None and yts is not None:
        res += ', (hold-out) ' + print_binclass_evaluation_aux_(ml.evaluate_binary_classifier(f, Xts, yts))
    print(res)
