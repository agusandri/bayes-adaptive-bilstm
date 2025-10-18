# utils.py
import numpy as np

def print_confusion_matrix_details(cm):
    """
    cm: confusion_matrix returned by sklearn.metrics.confusion_matrix
    Returns tn, fp, fn, tp
    """
    # sklearn returns [[tn, fp], [fn, tp]]
    tn, fp = cm[0]
    fn, tp = cm[1]
    return tn, fp, fn, tp

def calculate_bayesian_adaptive_weights(confusion_matrix, y_train, beta=1.5, verbose=False):
    """
    Hitung Bayesian adaptive class weights berdasarkan confusion matrix dari fold sebelumnya.
    Args:
        confusion_matrix: 2x2 confusion matrix (np.array)
        y_train: 1D array label untuk fold saat ini (digunakan untuk prior saat ini)
        beta: penguatan pengaruh posterior
    Returns:
        class_weights: dict {0: w_neg, 1: w_pos}
        probs: dict of intermediate probabilities for reporting
    """
    tn, fp, fn, tp = print_confusion_matrix_details(confusion_matrix)

    total_prev = tn + fp + fn + tp
    total_actual_negative = tn + fp
    total_actual_positive = fn + tp

    # Likelihoods: P(Misclassified | Class)
    if total_actual_negative == 0:
        likelihood_error_given_negative = 0.0
    else:
        likelihood_error_given_negative = fp / total_actual_negative

    if total_actual_positive == 0:
        likelihood_error_given_positive = 0.0
    else:
        likelihood_error_given_positive = fn / total_actual_positive

    # Prior from previous fold
    prior_negative_prev = total_actual_negative / total_prev if total_prev > 0 else 0.5
    prior_positive_prev = total_actual_positive / total_prev if total_prev > 0 else 0.5

    # Marginal P(Misclassified)
    marginal_error = (likelihood_error_given_negative * prior_negative_prev +
                      likelihood_error_given_positive * prior_positive_prev)

    if marginal_error == 0:
        posterior_negative_given_error = 0.5
        posterior_positive_given_error = 0.5
    else:
        posterior_negative_given_error = (likelihood_error_given_negative * prior_negative_prev) / marginal_error
        posterior_positive_given_error = (likelihood_error_given_positive * prior_positive_prev) / marginal_error

    # Current fold priors
    n_negative_current = np.sum(y_train == 0)
    n_positive_current = np.sum(y_train == 1)
    total_current = len(y_train)

    prior_negative_current = n_negative_current / total_current if total_current > 0 else 0.5
    prior_positive_current = n_positive_current / total_current if total_current > 0 else 0.5

    # Base weights (inverse frequency)
    num_classes = 2
    # guard against zero division
    if n_negative_current == 0:
        base_weight_negative = 1.0
    else:
        base_weight_negative = total_current / (num_classes * n_negative_current)

    if n_positive_current == 0:
        base_weight_positive = 1.0
    else:
        base_weight_positive = total_current / (num_classes * n_positive_current)

    # Adjustment based on posterior
    adjustment_negative = 1.0 + beta * posterior_negative_given_error
    adjustment_positive = 1.0 + beta * posterior_positive_given_error

    weight_negative = base_weight_negative * adjustment_negative
    weight_positive = base_weight_positive * adjustment_positive

    class_weights = {0: float(weight_negative), 1: float(weight_positive)}

    probs = {
        'likelihood_error_given_negative': float(likelihood_error_given_negative),
        'likelihood_error_given_positive': float(likelihood_error_given_positive),
        'prior_negative_prev': float(prior_negative_prev),
        'prior_positive_prev': float(prior_positive_prev),
        'marginal_error': float(marginal_error),
        'posterior_negative_given_error': float(posterior_negative_given_error),
        'posterior_positive_given_error': float(posterior_positive_given_error),
        'prior_negative_current': float(prior_negative_current),
        'prior_positive_current': float(prior_positive_current),
        'base_weight_negative': float(base_weight_negative),
        'base_weight_positive': float(base_weight_positive),
        'adjustment_negative': float(adjustment_negative),
        'adjustment_positive': float(adjustment_positive),
        'total_previous_samples': int(total_prev),
        'total_errors': int(fp + fn)
    }

    if verbose:
        print("Calculated Bayesian adaptive weights:", class_weights)
        print("Probs:", probs)

    return class_weights, probs
