"""
calibration.py - Calibration Metrics and Temperature Scaling

Implements:
1. Expected Calibration Error (ECE) using configurable number of bins
2. Brier Score (mean squared error of probabilities)
3. Reliability Diagram plotting
4. Temperature Scaling optimization using LBFGS
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import matplotlib.pyplot as plt
import config


# =============================================================================
# CALIBRATION METRICS
# =============================================================================

def compute_ece(confidences, correctness, num_bins=config.ECE_NUM_BINS):
    """
    Compute Expected Calibration Error (ECE).

    ECE measures the difference between predicted confidence and actual accuracy
    across confidence bins. A perfectly calibrated model has ECE = 0.

    Formula: ECE = Σ (|B_m| / N) * |acc(B_m) - conf(B_m)|

    Args:
        confidences: np.array of max softmax probabilities
        correctness: np.array of 1/0 (correct/incorrect)
        num_bins: number of equal-width bins (default: 10)

    Returns:
        ece: float, Expected Calibration Error
        bin_data: dict with per-bin statistics for reliability diagram
    """
    bin_boundaries = np.linspace(0, 1, num_bins + 1)
    bin_accuracies = []
    bin_confidences = []
    bin_counts = []

    for i in range(num_bins):
        # Find samples in this bin
        bin_lower = bin_boundaries[i]
        bin_upper = bin_boundaries[i + 1]

        if i == num_bins - 1:
            # Include the upper boundary for the last bin
            in_bin = (confidences >= bin_lower) & (confidences <= bin_upper)
        else:
            in_bin = (confidences >= bin_lower) & (confidences < bin_upper)

        count = np.sum(in_bin)
        bin_counts.append(count)

        if count > 0:
            bin_acc = np.mean(correctness[in_bin])
            bin_conf = np.mean(confidences[in_bin])
        else:
            bin_acc = 0.0
            bin_conf = 0.0

        bin_accuracies.append(bin_acc)
        bin_confidences.append(bin_conf)

    # Compute weighted ECE
    bin_counts = np.array(bin_counts)
    bin_accuracies = np.array(bin_accuracies)
    bin_confidences = np.array(bin_confidences)

    total_samples = np.sum(bin_counts)
    if total_samples == 0:
        return 0.0, {}

    weights = bin_counts / total_samples
    ece = np.sum(weights * np.abs(bin_accuracies - bin_confidences))

    bin_data = {
        "bin_boundaries": bin_boundaries,
        "bin_accuracies": bin_accuracies,
        "bin_confidences": bin_confidences,
        "bin_counts": bin_counts,
    }

    return ece, bin_data


def compute_brier_score(all_probs, true_labels, num_classes=config.NUM_CLASSES):
    """
    Compute Brier Score (multi-class).

    Brier Score = (1/N) * Σ ||p_i - y_i||²
    where p_i is the predicted probability vector and y_i is the one-hot label.
    Lower is better. Range: [0, 2].

    Args:
        all_probs: np.array of shape (N, C) with softmax probabilities
        true_labels: np.array of shape (N,) with ground truth class indices
        num_classes: number of classes

    Returns:
        brier_score: float
    """
    # Create one-hot encoding
    one_hot = np.zeros_like(all_probs)
    one_hot[np.arange(len(true_labels)), true_labels.astype(int)] = 1.0

    # Brier score = mean squared difference
    brier = np.mean(np.sum((all_probs - one_hot) ** 2, axis=1))
    return brier


# =============================================================================
# RELIABILITY DIAGRAM
# =============================================================================

def plot_reliability_diagram(bin_data, title="Reliability Diagram",
                             save_path=None, ece_value=None):
    """
    Plot a reliability diagram showing confidence vs accuracy per bin.

    A perfectly calibrated model would have all bars on the diagonal.
    The gap between bars and the diagonal indicates miscalibration.

    Args:
        bin_data: dict from compute_ece() with bin statistics
        title: plot title
        save_path: if provided, save figure to this path
        ece_value: if provided, display ECE on the plot
    """
    bin_boundaries = bin_data["bin_boundaries"]
    bin_accuracies = bin_data["bin_accuracies"]
    bin_confidences = bin_data["bin_confidences"]
    bin_counts = bin_data["bin_counts"]
    num_bins = len(bin_accuracies)

    fig, (ax1, ax2) = plt.subplots(2, 1, figsize=(8, 8),
                                     gridspec_kw={"height_ratios": [3, 1]})

    # --- Top: Reliability Diagram ---
    bin_centers = (bin_boundaries[:-1] + bin_boundaries[1:]) / 2
    bin_width = 1.0 / num_bins

    # Plot bars (accuracy)
    ax1.bar(bin_centers, bin_accuracies, width=bin_width * 0.8,
            color="#4FC3F7", edgecolor="#0288D1", alpha=0.85, label="Accuracy")

    # Gap bars (overconfidence)
    gaps = bin_confidences - bin_accuracies
    positive_gaps = np.maximum(gaps, 0)
    ax1.bar(bin_centers, positive_gaps, bottom=bin_accuracies,
            width=bin_width * 0.8, color="#EF5350", alpha=0.4, label="Gap (overconfidence)")

    # Perfect calibration line
    ax1.plot([0, 1], [0, 1], "k--", linewidth=2, label="Perfect calibration")

    ax1.set_xlim(0, 1)
    ax1.set_ylim(0, 1)
    ax1.set_ylabel("Accuracy", fontsize=12)
    ax1.set_title(title, fontsize=14, fontweight="bold")
    ax1.legend(loc="upper left", fontsize=10)

    if ece_value is not None:
        ax1.text(0.95, 0.05, f"ECE = {ece_value:.4f}",
                 transform=ax1.transAxes, fontsize=12,
                 verticalalignment="bottom", horizontalalignment="right",
                 bbox=dict(boxstyle="round,pad=0.3", facecolor="wheat", alpha=0.8))

    # --- Bottom: Sample count per bin ---
    ax2.bar(bin_centers, bin_counts, width=bin_width * 0.8,
            color="#66BB6A", edgecolor="#388E3C", alpha=0.85)
    ax2.set_xlim(0, 1)
    ax2.set_xlabel("Confidence", fontsize=12)
    ax2.set_ylabel("Count", fontsize=12)
    ax2.set_title("Samples per Bin", fontsize=11)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved reliability diagram: {save_path}")

    plt.close(fig)
    return fig


def plot_comparative_reliability(all_bin_data, all_ece_values, method_names,
                                  save_path=None, suptitle="Reliability Diagrams"):
    """
    Plot reliability diagrams for multiple methods side by side.

    Args:
        all_bin_data: list of bin_data dicts
        all_ece_values: list of ECE values
        method_names: list of method name strings
        save_path: if provided, save figure
        suptitle: overall figure title
    """
    n_methods = len(all_bin_data)
    fig, axes = plt.subplots(1, n_methods, figsize=(6 * n_methods, 5))

    if n_methods == 1:
        axes = [axes]

    for idx, (bin_data, ece, name) in enumerate(zip(all_bin_data, all_ece_values, method_names)):
        ax = axes[idx]
        bin_boundaries = bin_data["bin_boundaries"]
        bin_accuracies = bin_data["bin_accuracies"]
        bin_confidences = bin_data["bin_confidences"]
        num_bins = len(bin_accuracies)
        bin_centers = (bin_boundaries[:-1] + bin_boundaries[1:]) / 2
        bin_width = 1.0 / num_bins

        ax.bar(bin_centers, bin_accuracies, width=bin_width * 0.8,
               color="#4FC3F7", edgecolor="#0288D1", alpha=0.85)

        gaps = bin_confidences - bin_accuracies
        positive_gaps = np.maximum(gaps, 0)
        ax.bar(bin_centers, positive_gaps, bottom=bin_accuracies,
               width=bin_width * 0.8, color="#EF5350", alpha=0.4)

        ax.plot([0, 1], [0, 1], "k--", linewidth=2)
        ax.set_xlim(0, 1)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Confidence", fontsize=11)
        ax.set_ylabel("Accuracy", fontsize=11)
        ax.set_title(f"{name}\nECE = {ece:.4f}", fontsize=12, fontweight="bold")

    fig.suptitle(suptitle, fontsize=14, fontweight="bold", y=1.02)
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved comparative reliability diagram: {save_path}")

    plt.close(fig)
    return fig


# =============================================================================
# TEMPERATURE SCALING
# =============================================================================

class TemperatureScaler(nn.Module):
    """
    Temperature Scaling module.

    Learns a single scalar temperature parameter T that is applied to logits:
        calibrated_logits = logits / T

    When T > 1: softens probability distributions (reduces overconfidence)
    When T < 1: sharpens probability distributions
    When T = 1: no change (identity)

    Optimized on the validation set using NLL loss and LBFGS.
    """

    def __init__(self):
        super(TemperatureScaler, self).__init__()
        # Initialize temperature as a learnable parameter
        self.temperature = nn.Parameter(torch.ones(1) * config.TEMP_INIT)

    def forward(self, logits):
        """Scale logits by the learned temperature."""
        return logits / self.temperature

    def fit(self, model, val_loader, device=config.DEVICE):
        """
        Learn the optimal temperature on the validation set.

        Args:
            model: Trained model (in eval mode)
            val_loader: DataLoader for validation data
            device: torch device

        Returns:
            optimal_temperature: float
        """
        print("\n  Learning optimal temperature on validation set...")
        model.eval()

        # Collect all validation logits and labels
        all_logits = []
        all_labels = []

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(device)
                logits = model(images)
                all_logits.append(logits.cpu())
                all_labels.append(labels)

        all_logits = torch.cat(all_logits, dim=0).to(device)
        all_labels = torch.cat(all_labels, dim=0).to(device)

        # Optimize temperature using LBFGS
        self.to(device)
        criterion = nn.CrossEntropyLoss()
        optimizer = torch.optim.LBFGS([self.temperature], lr=config.TEMP_LR,
                                       max_iter=config.TEMP_MAX_ITER)

        def closure():
            optimizer.zero_grad()
            scaled_logits = self.forward(all_logits)
            loss = criterion(scaled_logits, all_labels)
            loss.backward()
            return loss

        optimizer.step(closure)

        optimal_temp = self.temperature.item()
        print(f"  Optimal Temperature: {optimal_temp:.4f}")
        return optimal_temp


if __name__ == "__main__":
    # Quick test with dummy data
    confidences = np.random.uniform(0.5, 1.0, 100)
    correctness = (np.random.random(100) > 0.3).astype(float)

    ece, bin_data = compute_ece(confidences, correctness)
    print(f"ECE: {ece:.4f}")

    plot_reliability_diagram(bin_data, title="Test Diagram", ece_value=ece)
