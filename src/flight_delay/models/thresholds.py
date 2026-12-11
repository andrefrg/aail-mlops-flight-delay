"""Post-hoc class multiplier tuning for Macro-F1 on temporal validation probabilities."""

import numpy as np


def tune_macro_f1_multipliers(probabilities, y_true, classes):
    """Find class probability multipliers (with on_time=1.0) maximizing Macro-F1."""
    probs = np.asarray(probabilities, dtype=np.float64)
    class_list = list(classes)
    lookup = {label: index for index, label in enumerate(class_list)}
    y_idx = np.array([lookup[str(label)] for label in y_true], dtype=np.intp)
    n_classes = len(class_list)
    mod_idx = lookup["moderate_delay"]
    sev_idx = lookup["severe_delay"]

    def evaluate_pair(w_mod, w_sev):
        weights = np.ones(n_classes, dtype=np.float64)
        weights[mod_idx] = w_mod
        weights[sev_idx] = w_sev
        pred = (probs * weights).argmax(axis=1)
        matrix = np.bincount(y_idx * n_classes + pred, minlength=n_classes * n_classes).reshape(
            n_classes, n_classes
        )
        denom = matrix.sum(axis=0) + matrix.sum(axis=1)
        f1 = np.divide(2 * matrix.diagonal(), denom, out=np.zeros(n_classes), where=denom != 0)
        return float(f1.mean()), weights

    best_score, best_weights = -1.0, np.ones(n_classes, dtype=np.float64)
    best_pair = (1.0, 1.0)
    for w_mod in (1.0, 1.4, 1.8, 2.2, 2.8, 3.5, 4.5, 6.0):
        for w_sev in (1.0, 1.5, 2.2, 3.0, 4.0, 5.5, 7.5, 10.0, 13.0):
            score, weights = evaluate_pair(w_mod, w_sev)
            if score > best_score:
                best_score, best_weights, best_pair = score, weights, (w_mod, w_sev)

    base_mod, base_sev = best_pair
    for w_mod in np.linspace(max(0.8, base_mod * 0.75), base_mod * 1.25, 7):
        for w_sev in np.linspace(max(0.8, base_sev * 0.75), base_sev * 1.25, 7):
            score, weights = evaluate_pair(float(w_mod), float(w_sev))
            if score > best_score:
                best_score, best_weights = score, weights

    return best_weights, best_score
