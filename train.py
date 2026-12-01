
import json
import random
from datetime import datetime
from pathlib import Path

import numpy as np
import torch

from model import InspectIQModel


BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset" / "bottle" / "train" / "good"
MODEL_DIR = BASE_DIR / "models"
RESULTS_DIR = BASE_DIR / "results"

MODEL_PATH = MODEL_DIR / "bottle_model.pth"
CONFIG_PATH = MODEL_DIR / "bottle_config.json"

MAX_PATCHES = 10000
RANDOM_SEED = 42


def main():

    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)

    MODEL_DIR.mkdir(parents=True, exist_ok=True)
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    print("\n" + "=" * 55)
    print("             INSPECTIQ MODEL TRAINING")
    print("=" * 55)

    if not DATASET_DIR.exists():
        raise FileNotFoundError(
            f"Training folder not found: {DATASET_DIR}"
        )

    extensions = {".png", ".jpg", ".jpeg", ".bmp"}

    image_paths = sorted([
        path for path in DATASET_DIR.iterdir()
        if path.is_file() and path.suffix.lower() in extensions
    ])

    if len(image_paths) < 10:
        raise ValueError("Insufficient normal training images.")

    print(f"\nTotal normal images: {len(image_paths)}")

    # Hold out 20% of normal images for threshold calibration.
    rng = np.random.default_rng(RANDOM_SEED)
    shuffled = rng.permutation(len(image_paths))

    split_index = int(len(image_paths) * 0.8)

    training_paths = [
        image_paths[i] for i in shuffled[:split_index]
    ]

    calibration_paths = [
        image_paths[i] for i in shuffled[split_index:]
    ]

    print(f"Model fitting images: {len(training_paths)}")
    print(f"Threshold calibration images: {len(calibration_paths)}")

    print("\nLoading pretrained ResNet18...")
    model = InspectIQModel()

    print("\nBuilding normal feature memory bank...")

    model.fit(
        training_paths,
        max_patches=MAX_PATCHES
    )

    print("\nCalibrating anomaly threshold using normal images...")

    calibration_scores = []

    for index, image_path in enumerate(calibration_paths, start=1):

        result = model.predict(image_path)

        calibration_scores.append(
            result["anomaly_score"]
        )

        print(
            f"Calibration {index}/{len(calibration_paths)} "
            f"| Score: {result['anomaly_score']:.6f}"
        )

    # 95th percentile of held-out normal image scores.
    model.threshold = float(
        np.percentile(calibration_scores, 95)
    )

    print("\nSaving trained model...")

    model.save(MODEL_PATH)

    configuration = {
        "project": "InspectIQ",
        "category": "bottle",
        "algorithm": "PatchCore-inspired nearest-neighbour anomaly detection",
        "feature_extractor": "ResNet18",
        "training_type": "Normal-only",
        "total_normal_images": len(image_paths),
        "model_fitting_images": len(training_paths),
        "threshold_calibration_images": len(calibration_paths),
        "memory_bank_patches": int(model.memory_bank.shape[0]),
        "feature_dimension": int(model.memory_bank.shape[1]),
        "threshold": model.threshold,
        "threshold_method": "95th percentile of held-out normal image scores",
        "random_seed": RANDOM_SEED,
        "training_date": datetime.now().isoformat(),
        "device": str(model.device)
    }

    with open(CONFIG_PATH, "w", encoding="utf-8") as file:
        json.dump(configuration, file, indent=4)

    print("\n" + "=" * 55)
    print("             TRAINING COMPLETED")
    print("=" * 55)

    print(f"\nModel: {MODEL_PATH}")
    print(f"Configuration: {CONFIG_PATH}")
    print(f"Memory bank: {model.memory_bank.shape[0]} patches")
    print(f"Feature dimension: {model.memory_bank.shape[1]}")
    print(f"Decision threshold: {model.threshold:.6f}")
    print(f"Device: {model.device}")

    print("\nThe trained model is ready for evaluation.")
    print("=" * 55)


if __name__ == "__main__":
    main()
