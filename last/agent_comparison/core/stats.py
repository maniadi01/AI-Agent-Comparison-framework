import numpy as np
import scipy.stats as stats
import pandas as pd

def calculate_roi(success_rate, latency_ms, cost_per_1k_tokens=0.0):
    """
    Calculate Return on Intelligence (ROI)
    High success rate and low latency/cost = High ROI
    """
    if latency_ms == 0:
        latency_ms = 1 # prevent division by zero
    roi = (success_rate * 100) / (np.log1p(latency_ms) + cost_per_1k_tokens * 100)
    return roi

def perform_anova(results_dict):
    """
    results_dict: { 'AgentName': [metric_value_1, metric_value_2, ...] }
    Returns ANOVA F-value and p-value
    """
    groups = [v for v in results_dict.values() if len(v) > 0]
    if len(groups) < 2:
        return None
        
    f_val, p_val = stats.f_oneway(*groups)
    return {'f_value': float(f_val), 'p_value': float(p_val)}

def calculate_cohens_d(group1, group2):
    """ Calculate Cohen's d effect size """
    n1, n2 = len(group1), len(group2)
    var1, var2 = np.var(group1, ddof=1), np.var(group2, ddof=1)
    
    pooled_var = ((n1 - 1) * var1 + (n2 - 1) * var2) / (n1 + n2 - 2)
    d = (np.mean(group1) - np.mean(group2)) / np.sqrt(pooled_var)
    return float(d)
