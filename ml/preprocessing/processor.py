import shutil
from pathlib import Path
from PIL import Image
import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split


class Preprocessor:
    VALID_EXTENSIONS = ('.png', '.jpg', '.jpeg')

    def __init__(self, original_raw_path, original_processed_path, retrain_raw_path, retrain_processed_path, no_classify_path):
        self.original_raw_path = Path(original_raw_path)
        self.original_processed_path = Path(original_processed_path)
        self.retrain_raw_path = Path(retrain_raw_path)
        self.retrain_processed_path = Path(retrain_processed_path)
        self.no_classify_path = Path(no_classify_path)

    @staticmethod
    def resize_with_aspect_ratio(image_path, size=512) -> Image.Image:
        """Redimensiona la imagen manteniendo aspect ratio y rellenando con el color promedio."""
        with Image.open(image_path) as raw_img:
            image = raw_img.convert('RGB')

        image_arr = np.array(image)
        avg_color = tuple(image_arr.mean(axis=(0, 1)).astype(int))
        width, height = image.size

        if width > height:
            new_width = size
            new_height = int(size * (height / width))
        else:
            new_height = size
            new_width = int(size * (width / height))

        resized_image = image.resize((new_width, new_height), Image.LANCZOS)
        square_image = Image.new('RGB', (size, size), avg_color)
        pos = ((size - new_width) // 2, (size - new_height) // 2)
        square_image.paste(resized_image, pos)
        return square_image

    def _copy_subset_files(self, df: pd.DataFrame, origin_dir: Path, target_dir: Path):
        target_dir.mkdir(parents=True, exist_ok=True)
        for image_name in df['image_path']:
            shutil.copy(origin_dir / image_name, target_dir / Path(image_name).name)

    def _split_val_data_and_move(self):
        origin_dir = self.no_classify_path / "images"
        csv_path = self.no_classify_path / "csv" / "no_classify.csv"

        df = pd.read_csv(csv_path).sample(frac=1, random_state=42).reset_index(drop=True)
        val_set, dev_set = train_test_split(df, test_size=0.8, random_state=42)

        self._copy_subset_files(val_set, origin_dir, self.retrain_raw_path / "car-images" / "val")
        self._copy_subset_files(dev_set, origin_dir, self.retrain_raw_path / "car-images" / "images")

        csv_out_dir = self.retrain_raw_path / "csv"
        csv_out_dir.mkdir(parents=True, exist_ok=True)
        val_set.to_csv(csv_out_dir / "val.csv", index=False)
        dev_set.to_csv(csv_out_dir / "dev.csv", index=False)

    def _order_retrain_images(self, name_folder: str):
        origin_dir = self.no_classify_path / "images"
        destiny_dir = self.retrain_raw_path / name_folder

        images = [f.name for f in origin_dir.iterdir() if f.suffix.lower() in self.VALID_EXTENSIONS]
        np.random.shuffle(images)

        total = len(images)
        val_count = int(total * 0.20)
        test_count = int((total - val_count) * (0.05 / 0.80))

        for idx, img_name in enumerate(images):
            if idx < val_count:
                subset = "val"
            elif idx < val_count + test_count:
                subset = "test"
            else:
                subset = "train"

            target_folder = destiny_dir / subset
            target_folder.mkdir(parents=True, exist_ok=True)
            shutil.move(str(origin_dir / img_name), str(target_folder / img_name))

    def _process_subset(self, raw_folder: Path, processed_folder: Path, csv_name: str, dataset: pd.DataFrame, csv_out_root: Path):
        target_img_dir = processed_folder / csv_name
        target_img_dir.mkdir(parents=True, exist_ok=True)

        updated_df = dataset.copy().reset_index(drop=True)
        new_paths = []

        for idx, img_rel_path in enumerate(updated_df['image_path']):
            source_path = raw_folder / img_rel_path
            dest_path = target_img_dir / f"{idx}.jpg"
            processed_img = self.resize_with_aspect_ratio(source_path, size=512)
            processed_img.save(dest_path)
            new_paths.append(dest_path.relative_to(csv_out_root).as_posix())

        updated_df['image_path'] = new_paths

        csv_dir = csv_out_root / "csv"
        csv_dir.mkdir(parents=True, exist_ok=True)
        updated_df.to_csv(csv_dir / f"{csv_name}.csv", index=False)

    def _process_images(self, use_raw: Path, use_process: Path, image_folder: str):
        raw_parent = use_raw / image_folder
        processed_parent = use_process / image_folder

        dev_df = pd.read_csv(use_raw / "csv" / "dev.csv")
        val_df = pd.read_csv(use_raw / "csv" / "val.csv")
        test_set, train_set = train_test_split(dev_df, test_size=0.8, random_state=42)

        self._process_subset(raw_parent / "val", processed_parent, "val", val_df, use_process)
        self._process_subset(raw_parent / "images", processed_parent, "test", test_set, use_process)
        self._process_subset(raw_parent / "images", processed_parent, "train", train_set, use_process)

    def process_data(self, method: str, name_folder: str):
        if method == 'scratch':
            use_raw = self.original_raw_path
            use_process = self.original_processed_path
        else:
            use_raw = self.retrain_raw_path
            use_process = self.retrain_processed_path
            self._split_val_data_and_move()

        self._process_images(use_raw, use_process, name_folder)


# Alias para mantener retrocompatibilidad con cualquier import existente
Preprocesor = Preprocessor
