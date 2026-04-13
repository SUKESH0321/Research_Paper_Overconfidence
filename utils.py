"""
utils.py - Shared Utility Functions

Provides plotting and table generation helpers:
- Comparison tables (accuracy, ECE, confidence)
- Example prediction visualization
- Uncertainty histogram for MC Dropout
- Training history plots
"""

import numpy as np
import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import os
import config


def plot_training_history(history, save_path=None):
    """
    Plot training and validation loss/accuracy curves.

    Args:
        history: dict with 'train_loss', 'val_loss', 'train_acc', 'val_acc'
        save_path: file path to save the figure
    """
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(14, 5))

    epochs = range(1, len(history["train_loss"]) + 1)

    # --- Loss ---
    ax1.plot(epochs, history["train_loss"], "b-o", markersize=4, label="Train Loss")
    ax1.plot(epochs, history["val_loss"], "r-o", markersize=4, label="Val Loss")
    ax1.set_xlabel("Epoch", fontsize=12)
    ax1.set_ylabel("Loss", fontsize=12)
    ax1.set_title("Training & Validation Loss", fontsize=13, fontweight="bold")
    ax1.legend(fontsize=10)
    ax1.grid(True, alpha=0.3)

    # --- Accuracy ---
    ax2.plot(epochs, history["train_acc"], "b-o", markersize=4, label="Train Acc")
    ax2.plot(epochs, history["val_acc"], "r-o", markersize=4, label="Val Acc")
    ax2.set_xlabel("Epoch", fontsize=12)
    ax2.set_ylabel("Accuracy (%)", fontsize=12)
    ax2.set_title("Training & Validation Accuracy", fontsize=13, fontweight="bold")
    ax2.legend(fontsize=10)
    ax2.grid(True, alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved training history: {save_path}")

    plt.close(fig)


def create_comparison_table(results_dict, save_path=None):
    """
    Create and print a formatted comparison table across methods and conditions.

    Args:
        results_dict: nested dict like:
            {
                "Clean": {"Baseline": {...}, "Temp Scaling": {...}, "MC Dropout": {...}},
                "Noisy": {"Baseline": {...}, "Temp Scaling": {...}, "MC Dropout": {...}},
            }
        save_path: file path to save the table as text

    Returns:
        table_str: formatted table string
    """
    header = f"{'Method':<20} {'Condition':<10} {'Accuracy':>10} {'Avg Conf':>10} {'ECE':>10} {'Brier':>10}"
    separator = "-" * len(header)

    lines = [separator, header, separator]

    for condition, methods in results_dict.items():
        for method_name, metrics in methods.items():
            acc = f"{metrics.get('accuracy', 0):.2f}%"
            conf = f"{metrics.get('avg_confidence', 0):.4f}"
            ece = f"{metrics.get('ece', 0):.4f}"
            brier = f"{metrics.get('brier', 0):.4f}"

            line = f"{method_name:<20} {condition:<10} {acc:>10} {conf:>10} {ece:>10} {brier:>10}"
            lines.append(line)

        lines.append(separator)

    table_str = "\n".join(lines)
    print("\n" + table_str)

    if save_path:
        with open(save_path, "w") as f:
            f.write(table_str)
        print(f"  Saved comparison table: {save_path}")

    return table_str


def plot_comparison_bar_chart(results_dict, metric="ece", save_path=None):
    """
    Plot a grouped bar chart comparing a metric across methods and conditions.

    Args:
        results_dict: nested dict (same format as create_comparison_table)
        metric: which metric to plot ('accuracy', 'ece', 'avg_confidence')
        save_path: file path to save the figure
    """
    conditions = list(results_dict.keys())
    methods = list(results_dict[conditions[0]].keys())

    x = np.arange(len(conditions))
    width = 0.25

    fig, ax = plt.subplots(figsize=(10, 6))
    colors = ["#EF5350", "#4FC3F7", "#66BB6A"]

    for i, method in enumerate(methods):
        values = [results_dict[cond][method].get(metric, 0) for cond in conditions]
        offset = (i - 1) * width
        bars = ax.bar(x + offset, values, width, label=method, color=colors[i],
                      edgecolor="white", linewidth=0.8)

        # Add value labels on bars
        for bar, val in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, bar.get_height() + 0.005,
                    f"{val:.3f}", ha="center", va="bottom", fontsize=9)

    metric_labels = {
        "accuracy": "Accuracy (%)",
        "ece": "Expected Calibration Error (ECE)",
        "avg_confidence": "Average Confidence",
    }

    ax.set_xlabel("Condition", fontsize=12)
    ax.set_ylabel(metric_labels.get(metric, metric), fontsize=12)
    ax.set_title(f"Comparison: {metric_labels.get(metric, metric)}",
                 fontsize=14, fontweight="bold")
    ax.set_xticks(x)
    ax.set_xticklabels(conditions, fontsize=11)
    ax.legend(fontsize=10)
    ax.grid(True, axis="y", alpha=0.3)

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved bar chart: {save_path}")

    plt.close(fig)


def plot_uncertainty_histogram(uncertainties, correctness, save_path=None):
    """
    Plot uncertainty distribution for correct vs incorrect predictions.
    Useful for visualizing MC Dropout uncertainty quality.

    Args:
        uncertainties: np.array of uncertainty values
        correctness: np.array of 1/0
        save_path: file path to save the figure
    """
    fig, ax = plt.subplots(figsize=(10, 6))

    correct_unc = uncertainties[correctness == 1]
    incorrect_unc = uncertainties[correctness == 0]

    bins = np.linspace(0, max(uncertainties.max(), 0.01), 30)

    ax.hist(correct_unc, bins=bins, alpha=0.7, label="Correct predictions",
            color="#66BB6A", edgecolor="white")
    ax.hist(incorrect_unc, bins=bins, alpha=0.7, label="Incorrect predictions",
            color="#EF5350", edgecolor="white")

    ax.set_xlabel("Prediction Uncertainty (Variance)", fontsize=12)
    ax.set_ylabel("Count", fontsize=12)
    ax.set_title("MC Dropout: Uncertainty Distribution", fontsize=14, fontweight="bold")
    ax.legend(fontsize=11)
    ax.grid(True, alpha=0.3)

    # Add summary statistics
    stats_text = (f"Correct: μ={correct_unc.mean():.5f}\n"
                  f"Incorrect: μ={incorrect_unc.mean():.5f}" if len(incorrect_unc) > 0
                  else f"Correct: μ={correct_unc.mean():.5f}\nNo incorrect predictions")
    ax.text(0.95, 0.95, stats_text, transform=ax.transAxes, fontsize=10,
            verticalalignment="top", horizontalalignment="right",
            bbox=dict(boxstyle="round,pad=0.4", facecolor="lightyellow", alpha=0.9))

    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved uncertainty histogram: {save_path}")

    plt.close(fig)


def plot_example_predictions(images_pil, true_labels, predictions,
                              confidences, uncertainties=None,
                              num_examples=8, save_path=None):
    """
    Plot a grid of example images with their predictions and confidence values.

    Args:
        images_pil: list of PIL images (unnormalized)
        true_labels: np.array of true class indices
        predictions: np.array of predicted class indices
        confidences: np.array of confidence values
        uncertainties: np.array of uncertainty values (optional, for MC Dropout)
        num_examples: number of examples to display
        save_path: file path to save the figure
    """
    num_examples = min(num_examples, len(images_pil))
    cols = 4
    rows = (num_examples + cols - 1) // cols

    fig, axes = plt.subplots(rows, cols, figsize=(4 * cols, 4.5 * rows))
    if rows == 1:
        axes = axes.reshape(1, -1)

    for idx in range(num_examples):
        row, col = divmod(idx, cols)
        ax = axes[row, col]

        ax.imshow(images_pil[idx])
        ax.axis("off")

        true_name = config.CLASS_NAMES[true_labels[idx]]
        pred_name = config.CLASS_NAMES[predictions[idx]]
        conf = confidences[idx]
        correct = true_labels[idx] == predictions[idx]

        title_color = "#2E7D32" if correct else "#C62828"
        title = f"True: {true_name}\nPred: {pred_name}\nConf: {conf:.3f}"
        if uncertainties is not None:
            title += f"\nUnc: {uncertainties[idx]:.5f}"

        ax.set_title(title, fontsize=8, color=title_color, fontweight="bold")

    # Hide empty subplots
    for idx in range(num_examples, rows * cols):
        row, col = divmod(idx, cols)
        axes[row, col].axis("off")

    plt.suptitle("Example Predictions", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved example predictions: {save_path}")

    plt.close(fig)


def plot_confidence_distribution(results_dict, save_path=None):
    """
    Plot confidence score distributions for all methods.

    Args:
        results_dict: dict mapping method names to result dicts
        save_path: file path to save the figure
    """
    fig, axes = plt.subplots(1, len(results_dict), figsize=(6 * len(results_dict), 5))

    if len(results_dict) == 1:
        axes = [axes]

    colors = ["#EF5350", "#4FC3F7", "#66BB6A"]

    for idx, (name, results) in enumerate(results_dict.items()):
        ax = axes[idx]
        confs = results["confidences"]

        ax.hist(confs, bins=20, color=colors[idx % len(colors)],
                edgecolor="white", alpha=0.85)
        ax.axvline(x=np.mean(confs), color="black", linestyle="--",
                   linewidth=2, label=f"Mean: {np.mean(confs):.3f}")
        ax.set_xlabel("Confidence", fontsize=11)
        ax.set_ylabel("Count", fontsize=11)
        ax.set_title(f"{name}", fontsize=12, fontweight="bold")
        ax.legend(fontsize=10)
        ax.set_xlim(0, 1)
        ax.grid(True, alpha=0.3)

    plt.suptitle("Confidence Distributions", fontsize=14, fontweight="bold")
    plt.tight_layout()

    if save_path:
        fig.savefig(save_path, dpi=150, bbox_inches="tight")
        print(f"  Saved confidence distributions: {save_path}")

    plt.close(fig)
