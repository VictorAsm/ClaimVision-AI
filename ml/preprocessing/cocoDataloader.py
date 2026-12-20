from pathlib import Path
from PIL import Image
from pycocotools.coco import COCO
import torch
from torch.utils.data import Dataset


class COCODataset(Dataset):
    def __init__(self, json_file, root_dir, transforms=None):
        self.coco = COCO(str(json_file))
        self.root_dir = Path(root_dir)
        self.transforms = transforms
        self.ids = list(self.coco.imgs.keys())

    def __getitem__(self, index):
        image_id = self.ids[index]
        ann_ids = self.coco.getAnnIds(imgIds=image_id)
        annotations = self.coco.loadAnns(ann_ids)
        image_info = self.coco.loadImgs(image_id)[0]

        image_path = self.root_dir / image_info["file_name"]
        image = Image.open(image_path).convert("RGB")

        boxes = []
        labels = []
        for ann in annotations:
            xmin, ymin, width, height = ann["bbox"]
            if width > 0 and height > 0:
                boxes.append([xmin, ymin, xmin + width, ymin + height])
                labels.append(ann["category_id"])

        if boxes:
            boxes_tensor = torch.as_tensor(boxes, dtype=torch.float32)
            labels_tensor = torch.as_tensor(labels, dtype=torch.int64)
        else:
            boxes_tensor = torch.zeros((0, 4), dtype=torch.float32)
            labels_tensor = torch.zeros((0,), dtype=torch.int64)

        target = {
            "boxes": boxes_tensor,
            "labels": labels_tensor,
            "image_id": torch.tensor([image_id], dtype=torch.int64),
        }

        if self.transforms:
            image = self.transforms(image)

        return image, target

    def __len__(self):
        return len(self.ids)
