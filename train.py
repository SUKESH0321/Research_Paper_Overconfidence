"""
train.py - Model Training Module

Trains a modified ResNet18 for plant disease classification.
- Uses pretrained weights from ImageNet
- Replaces the final FC layer with a Dropout + Linear layer
- The Dropout layer enables Monte Carlo Dropout at inference time
- Saves the best model based on validation accuracy
"""

import torch
import torch.nn as nn
import torch.optim as optim
from torchvision import models
import time
import config


class PlantDiseaseModel(nn.Module):
    """
    Modified ResNet18 with an explicit Dropout layer before the classifier.
    This allows us to enable dropout at inference time for MC Dropout.
    """

    def __init__(self, num_classes=config.NUM_CLASSES, dropout_rate=config.MC_DROPOUT_RATE):
        super(PlantDiseaseModel, self).__init__()

        # Load pretrained ResNet18
        self.base_model = models.resnet18(weights=models.ResNet18_Weights.IMAGENET1K_V1)

        # Get the number of features from ResNet18's final layer
        num_features = self.base_model.fc.in_features

        # Replace the final FC layer with Dropout + Linear
        self.base_model.fc = nn.Identity()  # Remove original FC
        self.dropout = nn.Dropout(p=dropout_rate)
        self.classifier = nn.Linear(num_features, num_classes)

    def forward(self, x):
        """Forward pass: features → dropout → classifier (returns logits)."""
        features = self.base_model(x)
        features = self.dropout(features)
        logits = self.classifier(features)
        return logits

    def get_features(self, x):
        """Extract features before the classifier (useful for analysis)."""
        return self.base_model(x)


def train_model(train_loader, val_loader, resume_from=None):
    """
    Train the PlantDiseaseModel.

    Args:
        train_loader: DataLoader for training data
        val_loader: DataLoader for validation data
        resume_from: Path to a saved model to resume training from (optional)

    Returns:
        model: Trained model
        history: dict with 'train_loss', 'val_loss', 'train_acc', 'val_acc' lists
    """
    print("=" * 60)
    print("TRAINING PLANT DISEASE CLASSIFIER")
    print(f"Device: {config.DEVICE}")
    print(f"Epochs: {config.NUM_EPOCHS} | Batch Size: {config.BATCH_SIZE}")
    print(f"Learning Rate: {config.LEARNING_RATE}")
    print("=" * 60)

    # Initialize model
    model = PlantDiseaseModel().to(config.DEVICE)

    if resume_from:
        model.load_state_dict(torch.load(resume_from, map_location=config.DEVICE))
        print(f"  Resumed from: {resume_from}")

    # Loss function and optimizer
    criterion = nn.CrossEntropyLoss()
    optimizer = optim.Adam(model.parameters(), lr=config.LEARNING_RATE,
                           weight_decay=config.WEIGHT_DECAY)

    # Learning rate scheduler
    scheduler = optim.lr_scheduler.StepLR(optimizer, step_size=7, gamma=0.1)

    # Training history
    history = {
        "train_loss": [], "val_loss": [],
        "train_acc": [], "val_acc": []
    }

    best_val_acc = 0.0
    start_time = time.time()

    for epoch in range(config.NUM_EPOCHS):
        # ===================== TRAINING PHASE =====================
        model.train()
        running_loss = 0.0
        correct = 0
        total = 0

        for batch_idx, (images, labels) in enumerate(train_loader):
            images = images.to(config.DEVICE)
            labels = labels.to(config.DEVICE)

            # Forward pass
            logits = model(images)
            loss = criterion(logits, labels)

            # Backward pass
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()

            # Track metrics
            running_loss += loss.item() * images.size(0)
            _, predicted = torch.max(logits, 1)
            total += labels.size(0)
            correct += (predicted == labels).sum().item()

        train_loss = running_loss / total
        train_acc = 100.0 * correct / total

        # =================== VALIDATION PHASE ====================
        model.eval()
        val_loss = 0.0
        val_correct = 0
        val_total = 0

        with torch.no_grad():
            for images, labels in val_loader:
                images = images.to(config.DEVICE)
                labels = labels.to(config.DEVICE)

                logits = model(images)
                loss = criterion(logits, labels)

                val_loss += loss.item() * images.size(0)
                _, predicted = torch.max(logits, 1)
                val_total += labels.size(0)
                val_correct += (predicted == labels).sum().item()

        val_loss = val_loss / val_total
        val_acc = 100.0 * val_correct / val_total

        # Update scheduler
        scheduler.step()

        # Save history
        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)

        # Save best model
        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), config.MODEL_SAVE_PATH)

        # Print epoch summary
        elapsed = time.time() - start_time
        print(f"  Epoch [{epoch+1:2d}/{config.NUM_EPOCHS}] | "
              f"Train Loss: {train_loss:.4f} | Train Acc: {train_acc:.1f}% | "
              f"Val Loss: {val_loss:.4f} | Val Acc: {val_acc:.1f}% | "
              f"Time: {elapsed:.0f}s")

    print("-" * 60)
    print(f"  Best Validation Accuracy: {best_val_acc:.2f}%")
    print(f"  Model saved to: {config.MODEL_SAVE_PATH}")
    print("=" * 60)

    # Load best model weights before returning
    model.load_state_dict(torch.load(config.MODEL_SAVE_PATH, map_location=config.DEVICE))
    return model, history


def load_trained_model():
    """Load a previously trained model from disk."""
    model = PlantDiseaseModel().to(config.DEVICE)
    model.load_state_dict(torch.load(config.MODEL_SAVE_PATH, map_location=config.DEVICE,
                                     weights_only=True))
    model.eval()
    print(f"  Loaded model from: {config.MODEL_SAVE_PATH}")
    return model


if __name__ == "__main__":
    from dataset import generate_dataset
    train_loader, val_loader, _, _ = generate_dataset()
    model, history = train_model(train_loader, val_loader)
