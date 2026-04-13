"""
mc_dropout.py - Monte Carlo Dropout Inference

Implements MC Dropout for uncertainty estimation:
- Enables dropout at inference time (model in train mode, BN layers frozen)
- Performs multiple stochastic forward passes
- Computes mean predictions and predictive uncertainty (variance)

MC Dropout approximates Bayesian inference by treating dropout as a
variational approximation to a Gaussian process.
"""

import torch
import torch.nn.functional as F
import numpy as np
import config


def enable_mc_dropout(model):
    """
    Enable dropout layers while keeping BatchNorm in eval mode.

    This is critical for MC Dropout: we want stochastic dropout masks
    during inference, but BatchNorm should use running statistics (not
    batch statistics) for stable predictions.

    Args:
        model: PyTorch model with Dropout layers
    """
    for module in model.modules():
        if isinstance(module, torch.nn.Dropout):
            module.train()  # Enable dropout
        elif isinstance(module, (torch.nn.BatchNorm2d, torch.nn.BatchNorm1d)):
            module.eval()   # Keep BN in eval mode


def mc_dropout_inference(model, test_loader, num_passes=config.MC_NUM_FORWARD_PASSES,
                          device=config.DEVICE):
    """
    Perform Monte Carlo Dropout inference.

    For each test sample, runs `num_passes` stochastic forward passes with
    dropout enabled. The final prediction is the average of all passes.

    Args:
        model: Trained model with dropout layers
        test_loader: DataLoader for test data
        num_passes: Number of stochastic forward passes (default: 30)
        device: torch device

    Returns:
        results: dict containing:
            - 'accuracy': overall accuracy (%)
            - 'predictions': predicted class indices
            - 'confidences': mean max softmax probabilities
            - 'correctness': 1/0 array
            - 'true_labels': ground truth labels
            - 'all_probs': mean probability vectors (N, C)
            - 'uncertainties': predictive uncertainty per sample
            - 'all_pass_probs': all stochastic predictions (num_passes, N, C)
    """
    print(f"\n  Running MC Dropout with {num_passes} forward passes...")

    model.eval()           # Start from eval mode
    enable_mc_dropout(model)  # Re-enable dropout only

    all_true_labels = []
    # We'll store per-pass predictions for each batch, then concatenate
    all_pass_probs_list = []  # List of (num_passes, batch_size, num_classes) arrays

    with torch.no_grad():
        for batch_idx, (images, labels) in enumerate(test_loader):
            images = images.to(device)
            batch_pass_probs = []

            # Perform multiple stochastic forward passes
            for pass_idx in range(num_passes):
                logits = model(images)
                probs = F.softmax(logits, dim=1)
                batch_pass_probs.append(probs.cpu().numpy())

            # Stack: (num_passes, batch_size, num_classes)
            batch_pass_probs = np.stack(batch_pass_probs, axis=0)
            all_pass_probs_list.append(batch_pass_probs)
            all_true_labels.append(labels.numpy())

    # Concatenate across batches → (num_passes, total_samples, num_classes)
    all_pass_probs = np.concatenate(all_pass_probs_list, axis=1)
    true_labels = np.concatenate(all_true_labels)

    # ---- Compute Mean Predictions ----
    # Average across forward passes → (total_samples, num_classes)
    mean_probs = np.mean(all_pass_probs, axis=0)

    # Predicted class from mean probabilities
    predictions = np.argmax(mean_probs, axis=1)

    # Confidence = max of mean probability vector
    confidences = np.max(mean_probs, axis=1)

    # Correctness
    correctness = (predictions == true_labels).astype(float)

    # ---- Compute Uncertainty ----
    # Predictive uncertainty = mean variance across forward passes
    # For each sample, compute variance of each class probability across passes,
    # then take the mean variance across classes
    variance_per_class = np.var(all_pass_probs, axis=0)  # (N, C)
    uncertainties = np.mean(variance_per_class, axis=1)   # (N,)

    accuracy = 100.0 * np.mean(correctness)
    avg_confidence = np.mean(confidences)
    avg_uncertainty = np.mean(uncertainties)

    print(f"  MC Dropout Accuracy: {accuracy:.2f}%")
    print(f"  Avg Confidence:      {avg_confidence:.4f}")
    print(f"  Avg Uncertainty:     {avg_uncertainty:.6f}")

    results = {
        "accuracy": accuracy,
        "avg_confidence": avg_confidence,
        "avg_uncertainty": avg_uncertainty,
        "predictions": predictions,
        "confidences": confidences,
        "correctness": correctness,
        "true_labels": true_labels,
        "all_probs": mean_probs,
        "uncertainties": uncertainties,
        "all_pass_probs": all_pass_probs,
    }

    # Restore model to full eval mode
    model.eval()

    return results
