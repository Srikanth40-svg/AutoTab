from __future__ import annotations

import logging
from typing import Tuple, List, Optional
import numpy as np
import matplotlib.pyplot as plt
from sklearn.isotonic import IsotonicRegression
from sklearn.metrics import brier_score_loss

logger = logging.getLogger(__name__)

class ConfidenceCalibrator:
    """Calibrates model confidences and calculates calibration metrics."""
    
    def __init__(self):
        self.calibrator = IsotonicRegression(out_of_bounds='clip')
        self.is_fitted = False
        
    def fit(self, predictions: np.ndarray, actuals: np.ndarray) -> ConfidenceCalibrator:
        """Fit the isotonic regression calibrator."""
        self.calibrator.fit(predictions, actuals)
        self.is_fitted = True
        return self
        
    def calibrate(self, predictions: np.ndarray) -> np.ndarray:
        """Calibrate predictions."""
        if not self.is_fitted:
            logger.warning("Calibrator is not fitted. Returning uncalibrated predictions.")
            return predictions
        return self.calibrator.transform(predictions)
        
    def calculate_ece(self, y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
        """Calculate Expected Calibration Error (ECE)."""
        bins = np.linspace(0., 1., n_bins + 1)
        binids = np.digitize(y_prob, bins) - 1
        
        ece = 0.0
        for i in range(n_bins):
            bin_mask = (binids == i)
            if np.any(bin_mask):
                bin_prob = np.mean(y_prob[bin_mask])
                bin_true = np.mean(y_true[bin_mask])
                bin_weight = np.sum(bin_mask) / len(y_prob)
                ece += bin_weight * np.abs(bin_prob - bin_true)
                
        return float(ece)
        
    def calculate_mce(self, y_true: np.ndarray, y_prob: np.ndarray, n_bins: int = 10) -> float:
        """Calculate Maximum Calibration Error (MCE)."""
        bins = np.linspace(0., 1., n_bins + 1)
        binids = np.digitize(y_prob, bins) - 1
        
        mce = 0.0
        for i in range(n_bins):
            bin_mask = (binids == i)
            if np.any(bin_mask):
                bin_prob = np.mean(y_prob[bin_mask])
                bin_true = np.mean(y_true[bin_mask])
                error = np.abs(bin_prob - bin_true)
                if error > mce:
                    mce = error
                    
        return float(mce)
        
    def calculate_brier_score(self, y_true: np.ndarray, y_prob: np.ndarray) -> float:
        """Calculate Brier Score."""
        return float(brier_score_loss(y_true, y_prob))
        
    def generate_reliability_diagram(self, y_true: np.ndarray, y_prob: np.ndarray, 
                                     n_bins: int = 10, output_path: str = "reliability_diagram.png") -> None:
        """Generate and save a reliability diagram (calibration curve)."""
        bins = np.linspace(0., 1., n_bins + 1)
        binids = np.digitize(y_prob, bins) - 1
        
        bin_probs = []
        bin_trues = []
        
        for i in range(n_bins):
            bin_mask = (binids == i)
            if np.any(bin_mask):
                bin_probs.append(np.mean(y_prob[bin_mask]))
                bin_trues.append(np.mean(y_true[bin_mask]))
                
        plt.figure(figsize=(8, 8))
        plt.plot(bin_probs, bin_trues, marker='o', linewidth=2, label='Model')
        plt.plot([0, 1], [0, 1], linestyle='--', color='gray', label='Perfectly Calibrated')
        plt.xlabel('Mean Predicted Probability')
        plt.ylabel('Fraction of Positives')
        plt.title('Reliability Diagram (Calibration Curve)')
        plt.legend()
        plt.grid(True)
        plt.savefig(output_path)
        plt.close()
