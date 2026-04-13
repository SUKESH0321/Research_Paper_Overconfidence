"""
dataset.py - Synthetic Plant Disease Dataset Generator

Generates synthetic leaf images with visual patterns simulating 4 tomato disease classes:
  - Tomato_Bacterial_Spot: Green leaf with small dark spots
  - Tomato_Early_Blight: Green leaf with brown concentric ring patterns
  - Tomato_Late_Blight: Green leaf with large dark irregular patches
  - Tomato_Healthy: Clean green leaf with no disease markers

Each class has a distinct visual pattern so the model can learn meaningful features.
"""

import numpy as np
import torch
from torch.utils.data import Dataset, DataLoader, Subset
from torchvision import transforms
from PIL import Image, ImageDraw, ImageFilter
import random
import config


def set_seed(seed=config.SEED):
    """Set random seeds for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def generate_base_leaf(size=config.IMAGE_SIZE):
    """
    Generate a base leaf-like image with a green background and subtle texture.
    Returns a PIL Image.
    """
    # Random green shade for variety
    base_green = (
        random.randint(30, 80),     # R
        random.randint(120, 200),   # G
        random.randint(20, 70),     # B
    )
    img = Image.new("RGB", (size, size), base_green)
    draw = ImageDraw.Draw(img)

    # Add leaf vein-like lines for realism
    mid_x, mid_y = size // 2, size // 2
    # Main vein
    draw.line([(mid_x, 10), (mid_x, size - 10)], fill=(30, 100, 20), width=2)
    # Side veins
    for i in range(5):
        y_pos = 30 + i * (size // 6)
        draw.line([(mid_x, y_pos), (mid_x - 60 - random.randint(0, 20), y_pos + 20)],
                  fill=(30, 100, 20), width=1)
        draw.line([(mid_x, y_pos), (mid_x + 60 + random.randint(0, 20), y_pos + 20)],
                  fill=(30, 100, 20), width=1)

    # Add slight texture noise
    pixels = np.array(img)
    noise = np.random.randint(-10, 10, pixels.shape, dtype=np.int16)
    pixels = np.clip(pixels.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(pixels)


def generate_bacterial_spot(size=config.IMAGE_SIZE):
    """
    Tomato Bacterial Spot: Small dark spots scattered across the leaf.
    """
    img = generate_base_leaf(size)
    draw = ImageDraw.Draw(img)

    # Add 15-30 small dark spots
    num_spots = random.randint(15, 30)
    for _ in range(num_spots):
        x = random.randint(10, size - 10)
        y = random.randint(10, size - 10)
        r = random.randint(3, 8)
        spot_color = (
            random.randint(30, 60),
            random.randint(20, 50),
            random.randint(10, 30),
        )
        draw.ellipse([x - r, y - r, x + r, y + r], fill=spot_color)

    return img


def generate_early_blight(size=config.IMAGE_SIZE):
    """
    Tomato Early Blight: Brown concentric ring patterns (target spots).
    """
    img = generate_base_leaf(size)
    draw = ImageDraw.Draw(img)

    # Add 3-6 concentric ring lesions
    num_lesions = random.randint(3, 6)
    for _ in range(num_lesions):
        cx = random.randint(30, size - 30)
        cy = random.randint(30, size - 30)

        # Concentric rings from outer to inner
        for ring in range(4, 0, -1):
            r = ring * random.randint(6, 10)
            if ring % 2 == 0:
                color = (random.randint(100, 140), random.randint(60, 80), random.randint(20, 40))
            else:
                color = (random.randint(140, 180), random.randint(100, 130), random.randint(30, 50))
            draw.ellipse([cx - r, cy - r, cx + r, cy + r], fill=color)

    return img


def generate_late_blight(size=config.IMAGE_SIZE):
    """
    Tomato Late Blight: Large dark irregular patches with water-soaked appearance.
    """
    img = generate_base_leaf(size)
    draw = ImageDraw.Draw(img)

    # Add 2-4 large irregular dark patches
    num_patches = random.randint(2, 4)
    for _ in range(num_patches):
        cx = random.randint(40, size - 40)
        cy = random.randint(40, size - 40)

        # Create irregular shape using multiple overlapping ellipses
        for _ in range(random.randint(3, 6)):
            ox = cx + random.randint(-15, 15)
            oy = cy + random.randint(-15, 15)
            rx = random.randint(15, 35)
            ry = random.randint(15, 35)
            patch_color = (
                random.randint(20, 50),
                random.randint(30, 60),
                random.randint(20, 40),
            )
            draw.ellipse([ox - rx, oy - ry, ox + rx, oy + ry], fill=patch_color)

    # Apply slight blur to make patches look more natural
    img = img.filter(ImageFilter.GaussianBlur(radius=1))
    return img


def generate_healthy(size=config.IMAGE_SIZE):
    """
    Tomato Healthy: Clean green leaf with no disease markers.
    A slightly brighter green with no spots or lesions.
    """
    # Brighter, more uniform green
    base_green = (
        random.randint(40, 70),
        random.randint(160, 220),
        random.randint(30, 80),
    )
    img = Image.new("RGB", (size, size), base_green)
    draw = ImageDraw.Draw(img)

    # Add prominent leaf veins
    mid_x, mid_y = size // 2, size // 2
    draw.line([(mid_x, 5), (mid_x, size - 5)], fill=(35, 130, 25), width=3)
    for i in range(6):
        y_pos = 20 + i * (size // 7)
        draw.line([(mid_x, y_pos), (mid_x - 70 - random.randint(0, 20), y_pos + 25)],
                  fill=(35, 130, 25), width=2)
        draw.line([(mid_x, y_pos), (mid_x + 70 + random.randint(0, 20), y_pos + 25)],
                  fill=(35, 130, 25), width=2)

    # Subtle texture
    pixels = np.array(img)
    noise = np.random.randint(-5, 5, pixels.shape, dtype=np.int16)
    pixels = np.clip(pixels.astype(np.int16) + noise, 0, 255).astype(np.uint8)
    return Image.fromarray(pixels)


# Mapping from class index to generator function
CLASS_GENERATORS = {
    0: generate_bacterial_spot,   # Tomato_Bacterial_Spot
    1: generate_early_blight,     # Tomato_Early_Blight
    2: generate_late_blight,      # Tomato_Late_Blight
    3: generate_healthy,          # Tomato_Healthy
}


class SyntheticPlantDiseaseDataset(Dataset):
    """
    A synthetic dataset of plant disease images.
    Generates images on-the-fly or from a cached set.
    """

    def __init__(self, images, labels, transform=None):
        """
        Args:
            images: list of PIL Images
            labels: list of integer labels
            transform: torchvision transforms to apply
        """
        self.images = images
        self.labels = labels
        self.transform = transform

    def __len__(self):
        return len(self.images)

    def __getitem__(self, idx):
        image = self.images[idx]
        label = self.labels[idx]

        if self.transform:
            image = self.transform(image)

        return image, label


def get_transforms():
    """
    Returns train and test/val transforms.
    Uses ImageNet mean/std for compatibility with pretrained ResNet18.
    """
    train_transform = transforms.Compose([
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.2, contrast=0.2),
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    test_transform = transforms.Compose([
        transforms.ToTensor(),
        transforms.Normalize(mean=[0.485, 0.456, 0.406],
                             std=[0.229, 0.224, 0.225]),
    ])

    return train_transform, test_transform


def generate_dataset():
    """
    Generate the full synthetic dataset and split into train/val/test.

    Returns:
        train_loader, val_loader, test_loader, test_dataset (for noise experiments)
    """
    set_seed()
    print("=" * 60)
    print("GENERATING SYNTHETIC PLANT DISEASE DATASET")
    print("=" * 60)

    all_images = []
    all_labels = []

    for class_idx in range(config.NUM_CLASSES):
        generator = CLASS_GENERATORS[class_idx]
        class_name = config.CLASS_NAMES[class_idx]
        print(f"  Generating {config.IMAGES_PER_CLASS} images for class '{class_name}'...")

        for _ in range(config.IMAGES_PER_CLASS):
            img = generator()
            all_images.append(img)
            all_labels.append(class_idx)

    print(f"  Total images generated: {len(all_images)}")

    # --- Stratified Split ---
    train_transform, test_transform = get_transforms()

    # Shuffle indices per class for stratified split
    train_imgs, train_lbls = [], []
    val_imgs, val_lbls = [], []
    test_imgs, test_lbls = [], []

    for class_idx in range(config.NUM_CLASSES):
        # Get all indices for this class
        class_indices = [i for i, l in enumerate(all_labels) if l == class_idx]
        random.shuffle(class_indices)

        n = len(class_indices)
        n_train = int(n * config.TRAIN_RATIO)
        n_val = int(n * config.VAL_RATIO)

        train_idx = class_indices[:n_train]
        val_idx = class_indices[n_train:n_train + n_val]
        test_idx = class_indices[n_train + n_val:]

        for i in train_idx:
            train_imgs.append(all_images[i])
            train_lbls.append(all_labels[i])
        for i in val_idx:
            val_imgs.append(all_images[i])
            val_lbls.append(all_labels[i])
        for i in test_idx:
            test_imgs.append(all_images[i])
            test_lbls.append(all_labels[i])

    print(f"  Train: {len(train_imgs)} | Val: {len(val_imgs)} | Test: {len(test_imgs)}")
    print("=" * 60)

    # Create datasets
    train_dataset = SyntheticPlantDiseaseDataset(train_imgs, train_lbls, train_transform)
    val_dataset = SyntheticPlantDiseaseDataset(val_imgs, val_lbls, test_transform)
    test_dataset = SyntheticPlantDiseaseDataset(test_imgs, test_lbls, test_transform)

    # Create dataloaders
    train_loader = DataLoader(train_dataset, batch_size=config.BATCH_SIZE,
                              shuffle=True, num_workers=0, pin_memory=True)
    val_loader = DataLoader(val_dataset, batch_size=config.BATCH_SIZE,
                            shuffle=False, num_workers=0, pin_memory=True)
    test_loader = DataLoader(test_dataset, batch_size=config.BATCH_SIZE,
                             shuffle=False, num_workers=0, pin_memory=True)

    return train_loader, val_loader, test_loader, test_dataset


if __name__ == "__main__":
    # Quick test
    train_loader, val_loader, test_loader, _ = generate_dataset()
    print(f"\nTrain batches: {len(train_loader)}")
    print(f"Val batches:   {len(val_loader)}")
    print(f"Test batches:  {len(test_loader)}")

    # Check a batch
    images, labels = next(iter(train_loader))
    print(f"\nBatch shape: {images.shape}")
    print(f"Labels: {labels}")
