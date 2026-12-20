import os
from pathlib import Path
from PIL import Image
import pandas as pd

os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'
os.environ['TF_CPP_MIN_LOG_LEVEL'] = '2'

import tensorflow as tf
import keras
from keras import layers


class ClassifierModel:
    IMAGE_SIZE = (180, 180)
    BATCH_SIZE = 32

    def __init__(self, model_path, labels_path, model_checkpoints_path):
        self.model = None
        self.classes = []
        self.model_path = Path(model_path)
        self.labels_path = Path(labels_path)
        self.model_checkpoints_path = str(model_checkpoints_path)

        if self.labels_path.exists():
            self._load_labels()
        else:
            print(f"[ClassifierModel] No se encontraron labels en: {self.labels_path}")

        if self.model_path.exists():
            self._load_model()
        else:
            print(f"[ClassifierModel] No se encontró modelo en: {self.model_path}. Entrene uno primero.")

    def _load_labels(self):
        try:
            labels_df = pd.read_csv(self.labels_path)
            self.classes = labels_df['description'].tolist()
            print("Labels cargadas exitosamente - Keras")
        except Exception as e:
            print(f"[ClassifierModel] Error cargando labels: {e}")

    def _load_model(self):
        try:
            self.model = keras.models.load_model(self.model_path)
            print("Modelo cargado con éxito - Keras")
        except Exception as e:
            print(f"[ClassifierModel] Error cargando modelo: {e}")

    def _build_model(self, num_classes=None):
        inputs = keras.Input(shape=(*self.IMAGE_SIZE, 3))
        x = layers.Rescaling(1.0 / 255)(inputs)
        x = layers.Conv2D(128, 3, strides=2, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)

        previous_block_activation = x

        for size in [256, 512, 728]:
            for _ in range(2):
                x = layers.Activation("relu")(x)
                x = layers.SeparableConv2D(size, 3, padding="same")(x)
                x = layers.BatchNormalization()(x)

            x = layers.MaxPooling2D(3, strides=2, padding="same")(x)

            residual = layers.Conv2D(size, 1, strides=2, padding="same")(previous_block_activation)
            x = layers.add([x, residual])
            previous_block_activation = x

        x = layers.SeparableConv2D(1024, 3, padding="same")(x)
        x = layers.BatchNormalization()(x)
        x = layers.Activation("relu")(x)
        x = layers.GlobalAveragePooling2D()(x)
        x = layers.Dropout(0.25)(x)

        output_classes = num_classes or (len(self.classes) if self.classes else 2)
        outputs = layers.Dense(output_classes, activation="softmax")(x)

        return keras.Model(inputs, outputs)

    def _compile(self):
        self.model.compile(
            optimizer=keras.optimizers.Adam(3e-4),
            loss=keras.losses.CategoricalCrossentropy(from_logits=False),
            metrics=[keras.metrics.BinaryAccuracy(name="acc")],
        )

    def _preprocess_image(self, image: Image.Image):
        image_resized = image.convert("RGB").resize(self.IMAGE_SIZE)
        img_array = keras.utils.img_to_array(image_resized)
        return keras.ops.expand_dims(img_array, 0)

    @staticmethod
    def _resolve_image_path(raw_path: str, base_dir: Path) -> Path:
        p = Path(raw_path)
        if p.is_absolute() and p.exists():
            return p
        return base_dir / raw_path

    def _load_subset_from_csv(self, csv_path: Path, num_classes: int):
        df = pd.read_csv(csv_path)
        base_dir = csv_path.parent.parent
        images = []
        for raw_img_path in df['image_path']:
            img_path = self._resolve_image_path(str(raw_img_path), base_dir)
            with Image.open(img_path) as img:
                img_rgb = img.convert("RGB").resize(self.IMAGE_SIZE)
                images.append(keras.utils.img_to_array(img_rgb))

        x_tensor = tf.convert_to_tensor(images, dtype=tf.float32)
        y_tensor = tf.convert_to_tensor(
            keras.utils.to_categorical(df['damaged'], num_classes=num_classes),
            dtype=tf.float32,
        )
        return tf.data.Dataset.from_tensor_slices((x_tensor, y_tensor)).batch(self.BATCH_SIZE)

    def _prepare_data(self, data_path):
        data_dir = Path(data_path)
        train_csv = data_dir / "train.csv" if (data_dir / "train.csv").exists() else data_dir / "dev.csv"
        val_csv = data_dir / "test.csv" if (data_dir / "test.csv").exists() else train_csv

        train_df = pd.read_csv(train_csv)
        num_classes = max(len(self.classes), int(train_df['damaged'].max()) + 1)

        train_ds = self._load_subset_from_csv(train_csv, num_classes)
        val_ds = self._load_subset_from_csv(val_csv, num_classes)
        return train_ds, val_ds, num_classes

    def train(self, path, epochs=10):
        train_data, val_data, num_classes = self._prepare_data(path)

        if self.model is None or self.model.output_shape[-1] != num_classes:
            if self.model is not None:
                print(
                    f"[ClassifierModel] El modelo cargado tiene {self.model.output_shape[-1]} clases "
                    f"pero el dataset tiene {num_classes}. Reconstruyendo arquitectura desde cero."
                )
            self.model = self._build_model(num_classes=num_classes)
            self._compile()

        Path(self.model_checkpoints_path).parent.mkdir(parents=True, exist_ok=True)
        callbacks = [keras.callbacks.ModelCheckpoint(self.model_checkpoints_path)]
        self.model.fit(train_data, epochs=epochs, callbacks=callbacks, validation_data=val_data)

    def save_model(self):
        if self.model is None:
            return
        try:
            self.model_path.parent.mkdir(parents=True, exist_ok=True)
            self.model.save(self.model_path)
            print(f"Modelo guardado en: {self.model_path}")
        except Exception as e:
            print(f"[ClassifierModel] Error guardando modelo: {e}")

    def predict(self, image: Image.Image):
        if self.model is None:
            return "No hay un modelo cargado, por favor, cargue uno"

        input_tensor = self._preprocess_image(image)
        predictions = self.model.predict(input_tensor, verbose=0).flatten()
        return {label: float(score) for label, score in zip(self.classes, predictions)}
