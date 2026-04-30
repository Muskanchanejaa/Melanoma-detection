import numpy as np
from sklearn.metrics import roc_auc_score, confusion_matrix

def calculate_clinical_metrics(y_true, y_probs, threshold=0.10):
    """Calculates Sensitivity, Specificity, and AUC-ROC."""
    y_pred = (y_probs >= threshold).astype(int)
    
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    sensitivity = tp / (tp + fn) if (tp + fn) > 0 else 0
    specificity = tn / (tn + fp) if (tn + fp) > 0 else 0
    auc = roc_auc_score(y_true, y_probs)
    
    return {
        "Sensitivity": round(sensitivity, 4),
        "Specificity": round(specificity, 4),
        "AUC-ROC": round(auc, 4)
    }

def calculate_net_benefit(y_true, y_probs, pt_threshold):
    """
    Calculates Net Benefit for Decision Curve Analysis (DCA).
    Net Benefit = (True Positives / N) - (False Positives / N) * (pt / (1 - pt))
    where pt is the threshold probability.
    """
    N = len(y_true)
    y_pred = (y_probs >= pt_threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred).ravel()
    
    # Formula from your paper's clinical utility section
    weight = pt_threshold / (1 - pt_threshold)
    net_benefit = (tp / N) - (fp / N) * weight
    
    return net_benefit

def run_decision_curve_analysis(y_true, y_probs):
    """Generates Net Benefit values across the 5%-25% risk thresholds mentioned in the paper."""
    thresholds = np.linspace(0.05, 0.25, 21)
    dca_results = {}
    
    for pt in thresholds:
        nb = calculate_net_benefit(y_true, y_probs, pt)
        dca_results[f"{int(pt*100)}%"] = round(nb, 4)
        
    return dca_results