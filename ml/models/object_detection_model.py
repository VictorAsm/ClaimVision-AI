import json
from datetime import datetime
from pathlib import Path

import torch
import torchvision
from torch.optim import SGD
from torch.utils.data import DataLoader
from torchvision import transforms
from torchvision.models.detection.faster_rcnn import FastRCNNPredictor
import matplotlib.pyplot as plt
import matplotlib.patches as patches

from ml.preprocessing.cocoDataloader import COCODataset


class ObjectDetector:
    TARGET_SIZE = (1024, 1024)

    def __init__(self, model_path, labels_path, model_checkpoints_path, batch_size, save_path, threshold):
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self.model = None
        self.classes = {}
        self.optimizer = None
        self.threshold = float(threshold)
        self.save_path = Path(save_path)
        self.batch_size = int(batch_size)
        self.model_path = Path(model_path)
        self.labels_path = Path(labels_path)
        self.model_checkpoints_path = Path(model_checkpoints_path)
        self.transform = transforms.Compose([transforms.ToTensor()])

        if self.labels_path.exists():
            self._load_labels()
        else:
            print(f"[ObjectDetector] No se encontraron labels en: {self.labels_path}")

        if self.model_path.exists():
            self._load_model()
        else:
            print(f"[ObjectDetector] No se encontró modelo en: {self.model_path}. Entrene uno primero.")

    def _load_labels(self):
        try:
            with open(self.labels_path, "r", encoding="utf-8") as f:
                json_data = json.load(f)
            self.classes = {item["id"]: item["name"] for item in json_data["classes"]}
            print("Labels cargadas exitosamente - Torch")
        except Exception as e:
            print(f"[ObjectDetector] Error cargando labels: {e}")

    def _load_model(self):
        try:
            self._create_model()
            state_dict = torch.load(self.model_path, map_location=self.device, weights_only=True)
            self.model.load_state_dict(state_dict)
            self.model.to(self.device)
            self.model.eval()
            print(f"Modelo cargado con éxito - Torch ({self.device})")
        except Exception as e:
            print(f"[ObjectDetector] Error cargando modelo: {e}")

    def _create_model(self):
        model = torchvision.models.detection.fasterrcnn_resnet50_fpn(weights="DEFAULT")
        num_classes = len(self.classes) + 1
        in_features = model.roi_heads.box_predictor.cls_score.in_features
        model.roi_heads.box_predictor = FastRCNNPredictor(in_features, num_classes)
        model.to(self.device)

        self.model = model
        self.optimizer = SGD(model.parameters(), lr=0.005, momentum=0.9, weight_decay=0.0005)

    def _create_loader(self, path_json, path_root, shuffle=True):
        dataset = COCODataset(
            json_file=str(path_json),
            root_dir=str(path_root),
            transforms=self.transform,
        )
        return DataLoader(
            dataset,
            batch_size=self.batch_size,
            shuffle=shuffle,
            collate_fn=lambda batch: tuple(zip(*batch)),
        )

    def _preprocess_image(self, image):
        resized = image.convert("RGB").resize(self.TARGET_SIZE)
        return self.transform(resized).unsqueeze(0)

    def _extract_detections(self, raw_output: dict) -> list[dict]:
        """Filtra las predicciones por threshold en un único lugar."""
        detections = []
        scores = raw_output["scores"].detach().cpu().tolist()
        boxes = raw_output["boxes"].detach().cpu().tolist()
        labels = raw_output["labels"].detach().cpu().tolist()

        for score, box, label_id in zip(scores, boxes, labels):
            if score > self.threshold:
                detections.append({
                    "label": self.classes.get(label_id, str(label_id)),
                    "score": float(score),
                    "box": [float(coord) for coord in box],
                })
        return detections

    def plot_detections(self, image_tensor, detections: list[dict], image_name: str = None):
        if image_name is None:
            image_name = datetime.now().strftime("%Y%m%d_%H%M%S")

        image_np = image_tensor.permute(1, 2, 0).detach().cpu().numpy()
        fig, ax = plt.subplots(figsize=(10, 10))
        ax.imshow(image_np)

        for det in detections:
            xmin, ymin, xmax, ymax = det["box"]
            rect = patches.Rectangle(
                (xmin, ymin),
                xmax - xmin,
                ymax - ymin,
                linewidth=2,
                edgecolor="r",
                facecolor="none",
            )
            ax.add_patch(rect)
            ax.text(
                xmin,
                ymin,
                f"{det['label']} {det['score']:.2f}",
                fontsize=12,
                color="white",
                bbox=dict(facecolor="red", alpha=0.5),
            )

        ax.axis("off")
        out_dir = self.save_path / "detected"
        out_dir.mkdir(parents=True, exist_ok=True)
        fig.savefig(out_dir / f"{image_name}.jpg", dpi=300, bbox_inches="tight")
        plt.close(fig)

    def train(self, data_path, epochs=10):
        data_dir = Path(data_path)
        train_loader = self._create_loader(
            data_dir / "json" / "train.json",
            data_dir / "car-parts" / "train",
            shuffle=True,
        )

        if self.model is None:
            self._create_model()

        self.model_checkpoints_path.mkdir(parents=True, exist_ok=True)
        # ADVERTENCIA: se guarda un checkpoint (.pth) en cada época (~315 MB c/u).
        # Puede ocupar varios GB en disco según la cantidad de épocas.
        print(
            f"[ObjectDetector] [AVISO] Se guardarán checkpoints de todas las épocas en: "
            f"{self.model_checkpoints_path}"
        )
        self.model.train()
        for epoch in range(epochs):
            epoch_loss = 0.0
            for images, targets in train_loader:
                images = [img.to(self.device) for img in images]
                targets = [{k: v.to(self.device) for k, v in t.items()} for t in targets]

                loss_dict = self.model(images, targets)
                losses = sum(loss for loss in loss_dict.values())

                self.optimizer.zero_grad()
                losses.backward()
                self.optimizer.step()

                epoch_loss += losses.item()

            checkpoint_path = self.model_checkpoints_path / f"checkpoint-{epoch + 1}.pth"
            torch.save(
                {
                    "epoch": epoch + 1,
                    "model_state_dict": self.model.state_dict(),
                    "optimizer_state_dict": self.optimizer.state_dict(),
                    "loss": epoch_loss,
                },
                checkpoint_path,
            )
            print(f"Epoch {epoch + 1}/{epochs}, Loss: {epoch_loss:.4f} (guardado en {checkpoint_path})")

    def save_model(self, path=None):
        target_path = Path(path) if path else self.model_path
        target_path.parent.mkdir(parents=True, exist_ok=True)
        torch.save(self.model.state_dict(), target_path)

    def predict(self, image, image_name=None):
        if self.model is None:
            return "No hay un modelo cargado, por favor, cargue uno"

        self.model.eval()
        with torch.no_grad():
            input_tensor = self._preprocess_image(image).to(self.device)
            outputs = self.model(input_tensor)

        return self._extract_detections(outputs[0])
