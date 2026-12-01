
import os
import numpy as np
import torch
import torch.nn as nn
import torchvision.models as models
import torchvision.transforms as transforms
import cv2

from PIL import Image
from sklearn.neighbors import NearestNeighbors


class FeatureExtractor:

    def __init__(self):
        self.device = torch.device("cpu")

        weights = models.ResNet18_Weights.DEFAULT
        resnet = models.resnet18(weights=weights)

        self.features = nn.Sequential(
            resnet.conv1,
            resnet.bn1,
            resnet.relu,
            resnet.maxpool,
            resnet.layer1,
            resnet.layer2
        )

        self.features.to(self.device)
        self.features.eval()

        for parameter in self.features.parameters():
            parameter.requires_grad = False

        self.transform = transforms.Compose([
            transforms.Resize((256, 256)),
            transforms.ToTensor(),
            transforms.Normalize(
                mean=[0.485, 0.456, 0.406],
                std=[0.229, 0.224, 0.225]
            )
        ])

    def extract(self, image):

        if isinstance(image, (str, os.PathLike)):
            image = Image.open(image).convert("RGB")

        elif isinstance(image, np.ndarray):
            image = Image.fromarray(
                cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
            )

        elif isinstance(image, Image.Image):
            image = image.convert("RGB")

        else:
            raise TypeError(
                f"Unsupported image format: {type(image)}"
            )

        image = self.transform(image).unsqueeze(0)
        image = image.to(self.device)

        with torch.no_grad():
            features = self.features(image)

        features = features.squeeze(0)
        features = features.permute(1, 2, 0)

        return features.cpu().numpy().astype(np.float32)


class InspectIQModel:

    def __init__(self, max_memory_bank=10000):
        self.extractor = FeatureExtractor()
        self.max_memory_bank = max_memory_bank
        self.memory_bank = None
        self.neighbors = None
        self.threshold = None

    def fit(self, image_paths):

        if not image_paths:
            raise ValueError("No training images were provided.")

        print("Extracting features from normal images...")

        all_features = []

        for index, image_path in enumerate(image_paths):

            feature_map = self.extractor.extract(image_path)

            patch_features = feature_map.reshape(
                -1,
                feature_map.shape[-1]
            )

            all_features.append(patch_features)

            if (index + 1) % 20 == 0:
                print(
                    f"Processed {index + 1}/{len(image_paths)} images"
                )

        all_features = np.concatenate(
            all_features,
            axis=0
        )

        print("Total extracted patches:", len(all_features))

        if len(all_features) > self.max_memory_bank:

            rng = np.random.default_rng(42)

            selected_indices = rng.choice(
                len(all_features),
                size=self.max_memory_bank,
                replace=False
            )

            all_features = all_features[selected_indices]

        self.memory_bank = all_features.astype(np.float32)

        self.neighbors = NearestNeighbors(
            n_neighbors=1,
            algorithm="auto",
            n_jobs=-1
        )

        self.neighbors.fit(self.memory_bank)

        print("Memory bank created successfully.")

    def predict(self, image):

        if self.neighbors is None:
            raise RuntimeError(
                "Model is not loaded or trained."
            )

        # Accept a file path, PIL image, or NumPy image.
        feature_map = self.extractor.extract(image)

        height, width, channels = feature_map.shape

        patch_features = feature_map.reshape(
            -1,
            channels
        )

        distances, _ = self.neighbors.kneighbors(
            patch_features
        )

        anomaly_map = distances.reshape(
            height,
            width
        )

        anomaly_score = float(np.max(anomaly_map))

        anomaly_map = cv2.resize(
            anomaly_map,
            (256, 256),
            interpolation=cv2.INTER_CUBIC
        )

        anomaly_map = cv2.GaussianBlur(
            anomaly_map,
            (21, 21),
            0
        )

        min_value = float(anomaly_map.min())
        max_value = float(anomaly_map.max())

        if max_value > min_value:
            normalized_map = (
                (anomaly_map - min_value)
                / (max_value - min_value)
            )
        else:
            normalized_map = np.zeros_like(
                anomaly_map,
                dtype=np.float32
            )

        normalized_map = normalized_map.astype(np.float32)

        prediction = None

        if self.threshold is not None:
            prediction = (
                "Anomalous"
                if anomaly_score > self.threshold
                else "Normal"
            )

        return {
            "anomaly_score": anomaly_score,
            "anomaly_map": normalized_map,
            "raw_anomaly_map": anomaly_map,
            "prediction": prediction
        }

    def save(self, path):

        if self.memory_bank is None:
            raise RuntimeError(
                "There is no trained memory bank to save."
            )

        os.makedirs(
            os.path.dirname(path) or ".",
            exist_ok=True
        )

        checkpoint = {
            "memory_bank": self.memory_bank,
            "threshold": self.threshold
        }

        torch.save(checkpoint, path)

        print("Model saved successfully:", path)

    def load(self, path):

        if not os.path.exists(path):
            raise FileNotFoundError(
                f"Model checkpoint not found: {path}"
            )

        # This checkpoint was generated by our own training script.
        checkpoint = torch.load(
            path,
            map_location="cpu",
            weights_only=False
        )

        self.memory_bank = np.asarray(
            checkpoint["memory_bank"],
            dtype=np.float32
        )

        self.threshold = checkpoint.get("threshold")

        self.neighbors = NearestNeighbors(
            n_neighbors=1,
            algorithm="auto",
            n_jobs=-1
        )

        self.neighbors.fit(self.memory_bank)

        print("InspectIQ model loaded successfully.")
        print("Memory bank size:", len(self.memory_bank))
        print("Decision threshold:", self.threshold)
