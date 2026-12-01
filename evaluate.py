
import csv
from pathlib import Path

import cv2
import matplotlib.pyplot as plt
import numpy as np

from sklearn.metrics import (
    roc_auc_score,
    roc_curve,
    precision_score,
    recall_score,
    f1_score,
    confusion_matrix,
    ConfusionMatrixDisplay,
    classification_report
)

from model import InspectIQModel


BASE_DIR = Path(__file__).resolve().parent

DATASET_DIR = BASE_DIR / "dataset" / "bottle"
TEST_DIR = DATASET_DIR / "test"
MASK_DIR = DATASET_DIR / "ground_truth"

MODEL_PATH = BASE_DIR / "models" / "bottle_model.pth"
RESULTS_DIR = BASE_DIR / "results"

IMAGE_EXTENSIONS = {".png", ".jpg", ".jpeg", ".bmp"}


def find_images(folder):
    return sorted([
        p for p in folder.iterdir()
        if p.is_file() and p.suffix.lower() in IMAGE_EXTENSIONS
    ])


def load_ground_truth(image_path, category):

    if category == "good":
        return np.zeros((256, 256), dtype=np.uint8)

    mask_path = MASK_DIR / category / f"{image_path.stem}_mask.png"

    if not mask_path.exists():
        raise FileNotFoundError(
            f"Ground-truth mask missing: {mask_path}"
        )

    mask = cv2.imread(str(mask_path), cv2.IMREAD_GRAYSCALE)

    if mask is None:
        raise ValueError(f"Could not read mask: {mask_path}")

    mask = cv2.resize(
        mask,
        (256, 256),
        interpolation=cv2.INTER_NEAREST
    )

    return (mask > 0).astype(np.uint8)


def main():

    print("\n" + "=" * 60)
    print("                 INSPECTIQ EVALUATION")
    print("=" * 60)

    RESULTS_DIR.mkdir(parents=True, exist_ok=True)

    if not MODEL_PATH.exists():
        raise FileNotFoundError(
            "Trained model not found. Run python train.py first."
        )

    if not TEST_DIR.exists():
        raise FileNotFoundError(
            f"Test dataset not found: {TEST_DIR}"
        )

    print("\nLoading trained model...")

    model = InspectIQModel()
    model.load(MODEL_PATH)

    print(f"Decision threshold: {model.threshold:.6f}")

    image_labels = []
    image_scores = []
    pixel_labels = []
    pixel_scores = []
    records = []

    categories = [
        "good",
        "broken_large",
        "broken_small",
        "contamination"
    ]

    # --------------------------------
    # TEST EACH CATEGORY
    # --------------------------------

    for category in categories:

        category_dir = TEST_DIR / category

        if not category_dir.exists():
            raise FileNotFoundError(
                f"Test category missing: {category_dir}"
            )

        images = find_images(category_dir)

        print(f"\nEvaluating {category}: {len(images)} images")

        true_label = 0 if category == "good" else 1

        for index, image_path in enumerate(images, start=1):

            result = model.predict(image_path)

            score = result["anomaly_score"]
            prediction = int(score > model.threshold)

            mask = load_ground_truth(image_path, category)

            anomaly_map = result["raw_anomaly_map"]

            image_labels.append(true_label)
            image_scores.append(score)

            pixel_labels.extend(mask.flatten())
            pixel_scores.extend(anomaly_map.flatten())

            records.append({
                "image": image_path.name,
                "category": category,
                "actual": "Anomalous" if true_label else "Normal",
                "predicted": "Anomalous" if prediction else "Normal",
                "anomaly_score": score,
                "threshold": model.threshold,
                "correct": prediction == true_label
            })

            print(
                f"  {index}/{len(images)} | "
                f"{image_path.name} | "
                f"Score: {score:.4f} | "
                f"Prediction: {'Anomalous' if prediction else 'Normal'}"
            )

    # --------------------------------
    # IMAGE-LEVEL METRICS
    # --------------------------------

    image_labels = np.asarray(image_labels)
    image_scores = np.asarray(image_scores)

    predictions = (
        image_scores > model.threshold
    ).astype(int)

    image_auc = roc_auc_score(
        image_labels,
        image_scores
    )

    precision = precision_score(
        image_labels,
        predictions,
        zero_division=0
    )

    recall = recall_score(
        image_labels,
        predictions,
        zero_division=0
    )

    f1 = f1_score(
        image_labels,
        predictions,
        zero_division=0
    )

    cm = confusion_matrix(
        image_labels,
        predictions,
        labels=[0, 1]
    )

    # --------------------------------
    # PIXEL-LEVEL METRICS
    # --------------------------------

    pixel_labels = np.asarray(pixel_labels)
    pixel_scores = np.asarray(pixel_scores)

    pixel_auc = roc_auc_score(
        pixel_labels,
        pixel_scores
    )

    # --------------------------------
    # PRINT RESULTS
    # --------------------------------

    print("\n" + "=" * 60)
    print("                 EVALUATION RESULTS")
    print("=" * 60)

    print(f"\nTotal test images: {len(image_labels)}")
    print(f"Image-level AUROC: {image_auc:.4f}")
    print(f"Pixel-level AUROC: {pixel_auc:.4f}")
    print(f"Precision:         {precision:.4f}")
    print(f"Recall:            {recall:.4f}")
    print(f"F1-score:          {f1:.4f}")

    print("\nConfusion Matrix:")
    print(cm)

    print("\nClassification Report:")

    print(
        classification_report(
            image_labels,
            predictions,
            labels=[0, 1],
            target_names=["Normal", "Anomalous"],
            zero_division=0
        )
    )

    # --------------------------------
    # SAVE IMAGE RESULTS
    # --------------------------------

    csv_path = RESULTS_DIR / "evaluation_results.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=records[0].keys()
        )

        writer.writeheader()
        writer.writerows(records)

    # --------------------------------
    # SAVE CONFUSION MATRIX
    # --------------------------------

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["Normal", "Anomalous"]
    )

    display.plot(cmap="Blues", values_format="d")

    plt.title("InspectIQ - Confusion Matrix")
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "confusion_matrix.png",
        dpi=200
    )

    plt.close()

    # --------------------------------
    # SAVE ROC CURVE
    # --------------------------------

    fpr, tpr, _ = roc_curve(
        image_labels,
        image_scores
    )

    plt.figure(figsize=(7, 5))

    plt.plot(
        fpr,
        tpr,
        label=f"Image AUROC = {image_auc:.4f}"
    )

    plt.plot(
        [0, 1],
        [0, 1],
        linestyle="--",
        label="Random classifier"
    )

    plt.xlabel("False Positive Rate")
    plt.ylabel("True Positive Rate")
    plt.title("InspectIQ - Image-level ROC Curve")
    plt.legend()
    plt.grid(alpha=0.3)
    plt.tight_layout()

    plt.savefig(
        RESULTS_DIR / "roc_curve.png",
        dpi=200
    )

    plt.close()

    # --------------------------------
    # SAVE METRICS
    # --------------------------------

    metrics = {
        "test_images": int(len(image_labels)),
        "image_level_auroc": float(image_auc),
        "pixel_level_auroc": float(pixel_auc),
        "precision": float(precision),
        "recall": float(recall),
        "f1_score": float(f1),
        "decision_threshold": float(model.threshold),
        "confusion_matrix": cm.tolist()
    }

    import json

    with open(
        RESULTS_DIR / "metrics.json",
        "w",
        encoding="utf-8"
    ) as file:

        json.dump(metrics, file, indent=4)

    print("\nResults saved in:", RESULTS_DIR)
    print("  - evaluation_results.csv")
    print("  - metrics.json")
    print("  - confusion_matrix.png")
    print("  - roc_curve.png")

    print("\nEvaluation completed.")
    print("=" * 60)


if __name__ == "__main__":
    main()
