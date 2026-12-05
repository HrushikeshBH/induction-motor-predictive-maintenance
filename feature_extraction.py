import numpy as np
from scipy.stats import kurtosis, skew


def extract_features(signal):
    signal = np.array(signal, dtype=float)

    mean = np.mean(signal)
    std = np.std(signal)
    maximum = np.max(signal)
    minimum = np.min(signal)
    rms = np.sqrt(np.mean(signal ** 2))
    peak_to_peak = np.ptp(signal)

    k = kurtosis(signal, bias=False)
    s = skew(signal, bias=False)

    if np.isnan(k):
        k = 0

    if np.isnan(s):
        s = 0

    return {
        "Mean": mean,
        "Std": std,
        "Max": maximum,
        "Min": minimum,
        "RMS": rms,
        "Peak_to_Peak": peak_to_peak,
        "Kurtosis": k,
        "Skewness": s
    }