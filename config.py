"""
config.py - Central configuration for the Plant Disease Overconfidence Analysis project.

Contains all hyperparameters, class definitions, paths, and experiment settings.
"""

import os
import torch

# =============================================================================
# DEVICE CONFIGURATION
# =============================================================================
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")

# =============================================================================
# DATASET CONFIGURATION
# =============================================================================
# We generate synthetic plant disease images to keep the project self-contained.
# 4 classes simulating Tomato diseases from PlantVillage.
CLASS_NAMES = [
    "Tomato_Bacterial_Spot",
    "Tomato_Early_Blight",
    "Tomato_Late_Blight",
    "Tomato_Healthy",
]
NUM_CLASSES = len(CLASS_NAMES)

# Number of synthetic images per class
IMAGES_PER_CLASS = 500  # Total: 2000 images

# Image dimensions (ResNet18 expects 224x224)
IMAGE_SIZE = 224

# Data split ratios
TRAIN_RATIO = 0.70
VAL_RATIO = 0.15
TEST_RATIO = 0.15

# =============================================================================
# TRAINING HYPERPARAMETERS
# =============================================================================
BATCH_SIZE = 32
LEARNING_RATE = 1e-4
NUM_EPOCHS = 15
WEIGHT_DECAY = 1e-4

# =============================================================================
# TEMPERATURE SCALING
# =============================================================================
TEMP_INIT = 1.5          # Initial temperature value
TEMP_LR = 0.01           # Learning rate for temperature optimization
TEMP_MAX_ITER = 50       # Max iterations for LBFGS optimizer

# =============================================================================
# MONTE CARLO DROPOUT
# =============================================================================
MC_DROPOUT_RATE = 0.5    # Dropout probability
MC_NUM_FORWARD_PASSES = 30  # Number of stochastic forward passes

# =============================================================================
# CALIBRATION
# =============================================================================
ECE_NUM_BINS = 10        # Number of bins for ECE computation

# =============================================================================
# NOISE EXPERIMENT
# =============================================================================
GAUSSIAN_NOISE_STD = 0.15    # Standard deviation for Gaussian noise
GAUSSIAN_BLUR_KERNEL = 7      # Kernel size for Gaussian blur
GAUSSIAN_BLUR_SIGMA = 3.0     # Sigma for Gaussian blur
BRIGHTNESS_FACTOR_RANGE = (0.4, 1.6)  # Range for brightness variation

# =============================================================================
# PATHS
# =============================================================================
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
DATA_DIR = os.path.join(BASE_DIR, "data")
OUTPUT_DIR = os.path.join(BASE_DIR, "outputs")
FIGURES_DIR = os.path.join(OUTPUT_DIR, "figures")
TABLES_DIR = os.path.join(OUTPUT_DIR, "tables")
MODEL_SAVE_PATH = os.path.join(OUTPUT_DIR, "best_model.pth")

# Create directories
for d in [DATA_DIR, OUTPUT_DIR, FIGURES_DIR, TABLES_DIR]:
    os.makedirs(d, exist_ok=True)

# =============================================================================
# RANDOM SEED (for reproducibility)
# =============================================================================
SEED = 42
