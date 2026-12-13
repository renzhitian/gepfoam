"""Offline execution and fitness functions for GEP individuals."""

import warnings
import numpy as np
from scipy.optimize import curve_fit
from sklearn.metrics import r2_score 




def _execute(TENSOR, individual, toolbox, X):
    """Execute an individual's compiled program on a single input matrix.

    Parameters
    ----------
    TENSOR : object
        Retained for compatibility with existing evaluator registrations.
    individual : individual
        GEP individual to compile and evaluate.
    toolbox : Toolbox
        Toolbox with a registered ``compile`` function.
    X : array-like, shape (n_samples, n_features)
        Case input matrix.

    Returns
    -------
    yp : array-like or scalar
        Raw predictions returned by the compiled expression.
    """
    func = toolbox.compile(individual)

    # X is (n_samples, n_features); compiled func expects one arg per feature
    X_T = getattr(X, "T", None)
    if X_T is None:
        raise TypeError("X array-like with a .T attribute (NumPy array).")
    yp = func(*X_T)   # predictions with the GEP model

    return yp


def _execute_nsga2(individual, toolbox, X):
    """Execute one individual's compiled program on one multi-case input.

    Parameters
    ----------
    X : array-like, shape (n_samples, n_features)
        Input feature matrix for a single case. The compiled function is called
        as ``func(*X.T)``, so one 1D array per feature is passed.

    Returns
    -------
    yp : np.ndarray
        Predicted values with shape ``(n_samples,)``.

    This helper is used by NSGA-II pathways where case iteration happens in
    the evaluator.
    """
    func = toolbox.compile(individual)
    X_T = getattr(X, "T", None)
    if X_T is None:
        raise TypeError("X array-like with a .T attribute (NumPy array).")
    yp = func(*X_T)   # predictions with the GEP model
    return yp


class _Evaluation(object):
    """Callable wrapper used by the public metric registry."""
    def __init__(self, function):
        self.function = function
        
    def __call__(self, *args, **kargs):
        return self.function(*args, **kargs)
    

def _normalized_mean_square_error(y, y_pred, w=None):
    """Calculate mean squared error normalized by target variance."""
    if np.iscomplex(y_pred).any():
        return 1e30
    if np.isinf(y_pred).any() or np.isnan(y_pred).any():
        return 1e30
    try:
        numerator = np.average((y_pred - y) ** 2, weights=w)
        y_mean = np.average(y, weights=w)
        denominator = np.average((y - y_mean) ** 2, weights=w)
        if denominator <= 0 or np.isnan(denominator):
            return 0.0 if numerator <= 0 else 1e30
        score = numerator / denominator
        if np.isinf(score) or np.isnan(score):
            return 1e30
        return float(score)
    except Exception:
        return 1e30


def _normalized_mean_absolute_error(y, y_pred, w=None):
    """Return weighted MAE divided by the weighted mean absolute target.

    An undefined normalization or invalid prediction receives the same
    minimization penalty as an invalid NMSE or R2 evaluation.
    """
    y = np.asarray(y)
    y_pred = np.asarray(y_pred)
    if np.iscomplex(y_pred).any() or not np.isfinite(y_pred).all():
        return 1e30
    try:
        with np.errstate(over="ignore", invalid="ignore"):
            numerator = np.average(np.abs(y_pred - y), weights=w)
            denominator = np.average(np.abs(y), weights=w)
            if not np.isfinite(denominator) or denominator <= np.finfo(float).eps:
                return 1e30
            score = numerator / denominator
            return float(score) if np.isfinite(score) else 1e30
    except (TypeError, ValueError, ZeroDivisionError, FloatingPointError):
        return 1e30


def _coefficient_of_determination(y, y_pred, w=None):
    """Calculate the minimized ``-R2`` fitness value."""
    if np.iscomplex(y_pred).any():
        return 1e30
    if np.isinf(y_pred).any() or np.isnan(y_pred).any():
        return 1e30
    try:
        # DEAP minimizes this fitness, so R2 is negated.
        score = r2_score(y, y_pred, sample_weight=w)
        if np.isinf(score) or np.isnan(score):
            return 1e30
        return -score
    except Exception:
        return 1e30





normalized_mean_square_error = _Evaluation(function=_normalized_mean_square_error)
normalized_mean_absolute_error = _Evaluation(function=_normalized_mean_absolute_error)
coefficient_of_determination = _Evaluation(function=_coefficient_of_determination)


_evaluation_map = {
    'nmse': normalized_mean_square_error,
    'nmae': normalized_mean_absolute_error,
    'r2': coefficient_of_determination,
}

def _plain_evaluate(individual, toolbox, X, y, metric, *, sample_weight=None):
    """Evaluate an individual with the selected public fitness metric.

    ``X`` is a two-dimensional feature matrix and ``y`` is the aligned target
    vector. Tensor-basis regressors pass concatenated scalar-feature and
    tensor-basis columns through the same evaluator.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            func = toolbox.compile(individual)
            X_T = getattr(X, "T", None)
            if X_T is None:
                raise TypeError("X array-like with a .T attribute (NumPy array).")
            yp = func(*X_T)   # predictions with the GEP model
            return metric(y, yp, w=sample_weight),
                
    except Exception:
        return 1e30,

def _plain_evaluate_nsga2(individual, toolbox, Xs, ys, metric):
    """Evaluate one individual on multiple offline cases.

    Parameters
    ----------
    Xs : Sequence[array-like]
        Case-wise inputs. Each element is a 2D array shaped (n_samples, n_features).
        The compiled function is called as func(*X_case_T), so we pass X_case.T.
    ys : Sequence[array-like]
        Case-wise targets. Each element is a 1D array shaped (n_samples,).
    metric : callable
        Callable with signature ``metric(y_true, y_pred) -> float``.
        
    Returns
    -------
        Fitness values per case, suitable for NSGA-II multi-objective fitness.
        This is suitable for NSGA-II multi-objective fitness.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
    
            func = toolbox.compile(individual)
    
            fits = []
            for X_case, y_case in zip(Xs, ys):
                X_case_T = getattr(X_case, "T", None)
                if X_case_T is None:
                    raise TypeError("Each X_case must be array-like with a .T attribute (NumPy array).")
    
                yp = func(*X_case_T)
                fits.append(metric(y_case, yp))
    
            return tuple(fits)

    except Exception:
        # Return a large penalty for all objectives if evaluation fails.
        n_cases = len(ys)
        return (1e30,) * n_cases




def _evaluate_linear_scaling(individual, toolbox, X, y, metric, TENSOR, sample_weight=None):
    """
    Evaluate an individual after fitting an affine correction to its prediction.

    The correction coefficients are estimated by least squares, then the
    selected public metric evaluates the corrected prediction.
    """
    try:
        with warnings.catch_warnings():
            warnings.simplefilter("ignore", category=RuntimeWarning)
            func = toolbox.compile(individual)
            X_T = getattr(X, "T", None)
            if X_T is None:
                raise TypeError("X array-like with a .T attribute (NumPy array).")
            yp = func(*X_T)   # predictions with the GEP model
        
        def lina(y, a):
            return a * y 
        def linb(y, a, b):
            return a * y + b
        
        # Constant predictions cannot support a stable least-squares fit.
    
        if isinstance(yp, np.ndarray) and yp.size > 1:
            if TENSOR:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=Warning)
                    individual.a, pcov = curve_fit(lina, yp, y, sigma=sample_weight) 
                y_scaled = lina(yp, individual.a)
                return metric(y, y_scaled, w=sample_weight), (individual.a[0], 0)
            
            else:
                with warnings.catch_warnings():
                    warnings.simplefilter("ignore", category=Warning)
                    (individual.a, individual.b), pcov = curve_fit(linb, yp, y, sigma=sample_weight) 
                y_scaled = linb(yp, individual.a, individual.b)
                return metric(y, y_scaled, w=sample_weight), (individual.a, individual.b)
            
        # For scalar constant predictions, the best affine model is the target mean.
        if TENSOR:
            individual.a = 1
            individual.b = 0
            return 1e30, (individual.a, individual.b)
            
        else:
            individual.a = 0
            individual.b = np.mean(y)
            return metric(y, np.mean(y) * np.ones(len(y)), w=sample_weight), (individual.a, individual.b)
    except Exception:
        return 1e30, (1, 0)
    
    
