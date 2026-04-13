"""
evaluate.py - Baseline Model Evaluation Module

Evaluates the trained model on test data and collects:
- Predicted class for each sample
- Confidence (max softmax probability)
- Correctness (1 if correct, 0 otherwise)
- Overall accuracy
"""

import torch
import torch.nn.functional as F
import numpy as np
import config


def evaluate_model(model, test_loader, device=config.DEVICE):
    """
    Run baseline (uncalibrated) evaluation on the test set.

    Args:
        model: Trained PyTorch model
        test_loader: DataLoader for test data
        device: torch device

    Returns:
        results: dict containing:
            - 'accuracy': overall test accuracy (%)
            - 'predictions': np.array of predicted class indices
            - 'confidences': np.array of max softmax probabilities
            - 'correctness': np.array of 1/0 (correct/incorrect)
            - 'true_labels': np.array of ground truth labels
            - 'all_probs': np.array of full softmax probability vectors
            - 'all_logits': np.array of raw logits
    """
    model.eval()

    all_predictions = []
    all_confidences = []
    all_correctness = []
    all_true_labels = []
    all_probs = []
    all_logits = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            # Forward pass → raw logits
            logits = model(images)

            # Softmax probabilities
            probs = F.softmax(logits, dim=1)

            # Max probability and predicted class
            max_probs, predicted = torch.max(probs, dim=1)

            # Correctness: 1 if predicted == true label, else 0
            correct = (predicted == labels).float()

            # Collect results
            all_predictions.append(predicted.cpu().numpy())
            all_confidences.append(max_probs.cpu().numpy())
            all_correctness.append(correct.cpu().numpy())
            all_true_labels.append(labels.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            all_logits.append(logits.cpu().numpy())

    # Concatenate all batches
    predictions = np.concatenate(all_predictions)
    confidences = np.concatenate(all_confidences)
    correctness = np.concatenate(all_correctness)
    true_labels = np.concatenate(all_true_labels)
    all_probs = np.concatenate(all_probs)
    all_logits = np.concatenate(all_logits)

    accuracy = 100.0 * np.mean(correctness)
    avg_confidence = np.mean(confidences)

    results = {
        "accuracy": accuracy,
        "avg_confidence": avg_confidence,
        "predictions": predictions,
        "confidences": confidences,
        "correctness": correctness,
        "true_labels": true_labels,
        "all_probs": all_probs,
        "all_logits": all_logits,
    }

    return results


def evaluate_with_temperature(model, test_loader, temperature, device=config.DEVICE):
    """
    Evaluate the model with temperature scaling applied to logits.
    Logits are divided by the temperature before applying softmax.

    Args:
        model: Trained PyTorch model
        test_loader: DataLoader for test data
        temperature: Learned temperature parameter (float)
        device: torch device

    Returns:
        results: Same format as evaluate_model()
    """
    model.eval()

    all_predictions = []
    all_confidences = []
    all_correctness = []
    all_true_labels = []
    all_probs = []
    all_logits = []

    with torch.no_grad():
        for images, labels in test_loader:
            images = images.to(device)
            labels = labels.to(device)

            # Forward pass → raw logits
            logits = model(images)

            # Apply temperature scaling: logits / T
            scaled_logits = logits / temperature

            # Softmax on scaled logits
            probs = F.softmax(scaled_logits, dim=1)

            max_probs, predicted = torch.max(probs, dim=1)
            correct = (predicted == labels).float()

            all_predictions.append(predicted.cpu().numpy())
            all_confidences.append(max_probs.cpu().numpy())
            all_correctness.append(correct.cpu().numpy())
            all_true_labels.append(labels.cpu().numpy())
            all_probs.append(probs.cpu().numpy())
            all_logits.append(scaled_logits.cpu().numpy())

    predictions = np.concatenate(all_predictions)
    confidences = np.concatenate(all_confidences)
    correctness = np.concatenate(all_correctness)
    true_labels = np.concatenate(all_true_labels)
    all_probs = np.concatenate(all_probs)
    all_logits = np.concatenate(all_logits)

    accuracy = 100.0 * np.mean(correctness)
    avg_confidence = np.mean(confidences)

    results = {
        "accuracy": accuracy,
        "avg_confidence": avg_confidence,
        "predictions": predictions,
        "confidences": confidences,
        "correctness": correctness,
        "true_labels": true_labels,
        "all_probs": all_probs,
        "all_logits": all_logits,
    }

    return results


def print_evaluation_summary(results, method_name="Baseline"):
    """Print a formatted summary of evaluation results."""
    print(f"\n{'-' * 40}")
    print(f"  {method_name} Evaluation Results")
    print(f"{'-' * 40}")
    print(f"  Accuracy:           {results['accuracy']:.2f}%")
    print(f"  Avg Confidence:     {results['avg_confidence']:.4f}")
    print(f"  Samples Evaluated:  {len(results['predictions'])}")
    print(f"{'-' * 40}")
