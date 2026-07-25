"""
Dataset-agnostic data loading pipeline.

Expects the dataset to be laid out as:

    dataset/
    ├── train/
    │   ├── No_DR/
    │   ├── Mild/
    │   ├── Moderate/
    │   ├── Severe/
    │   └── Proliferative_DR/
    └── validation/
        ├── No_DR/
        ├── Mild/
        ├── Moderate/
        ├── Severe/
        └── Proliferative_DR/

Any dataset conforming to this structure works without code changes —
class names are discovered from the folder names at runtime rather than
hardcoded, so this is not tied to any specific DR dataset (APTOS, EyePACS,
Messidor, or a custom collection all work identically).
"""

from dataclasses import dataclass

from tensorflow.keras.applications.efficientnet import preprocess_input
from tensorflow.keras.preprocessing.image import ImageDataGenerator, DirectoryIterator


@dataclass
class DataConfig:
    """Configuration for the training/validation data pipeline."""

    dataset_dir: str          # Path to the root "dataset/" folder
    image_size: int = 224
    batch_size: int = 32
    seed: int = 42


def build_train_generator(config: DataConfig) -> DirectoryIterator:
    """Build the augmented training data generator.

    Augmentation is intentionally moderate: fundus images are captured
    under fairly consistent clinical conditions, so aggressive distortion
    (e.g. large shears, extreme color jitter) risks producing images that
    don't resemble real fundus photographs. Horizontal/vertical flips are
    safe here since the retina has no canonical "up" orientation the way
    natural photos do.

    Preprocessing uses EfficientNet's own `preprocess_input`, which
    matches the normalization the ImageNet-pretrained weights expect —
    this MUST also be used at inference time for predictions to be valid.
    """
    train_datagen = ImageDataGenerator(
        preprocessing_function=preprocess_input,
        rotation_range=25,
        width_shift_range=0.1,
        height_shift_range=0.1,
        shear_range=0.1,
        zoom_range=0.15,
        horizontal_flip=True,
        vertical_flip=True,
        brightness_range=(0.85, 1.15),
        fill_mode="nearest",
    )

    return train_datagen.flow_from_directory(
        directory=f"{config.dataset_dir}/train",
        target_size=(config.image_size, config.image_size),
        batch_size=config.batch_size,
        class_mode="categorical",
        shuffle=True,
        seed=config.seed,
    )


def build_validation_generator(config: DataConfig) -> DirectoryIterator:
    """Build the validation data generator.

    No augmentation is applied — validation must reflect real-world input
    distribution so metrics are a trustworthy estimate of generalization.
    Only the same preprocessing used in training (and later at inference)
    is applied, for a fair comparison.
    """
    val_datagen = ImageDataGenerator(preprocessing_function=preprocess_input)

    return val_datagen.flow_from_directory(
        directory=f"{config.dataset_dir}/validation",
        target_size=(config.image_size, config.image_size),
        batch_size=config.batch_size,
        class_mode="categorical",
        shuffle=False,  # deterministic order for reproducible evaluation
        seed=config.seed,
    )


def compute_class_weights(train_generator: DirectoryIterator) -> dict[int, float]:
    """Compute class weights to counteract dataset class imbalance.

    DR datasets are typically dominated by "No_DR" samples. Class weights
    (inversely proportional to class frequency) let the loss function
    penalize mistakes on minority classes (e.g. Proliferative_DR) more
    heavily, which matters clinically — missing a severe case is far
    costlier than a false positive on a mild one.
    """
    import numpy as np

    class_indices = train_generator.classes
    classes = np.unique(class_indices)
    counts = np.bincount(class_indices)
    total = len(class_indices)

    weights = {}
    for cls in classes:
        weights[int(cls)] = total / (len(classes) * counts[cls])

    return weights
