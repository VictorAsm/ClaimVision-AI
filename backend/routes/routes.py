import io
import base64
import os
import re
from datetime import datetime
from PIL import Image
import numpy as np
from flask import request
from flask_restx import Namespace, Resource

from backend import config
from ml.models.object_detection_model import ObjectDetector
from ml.models.classifier_model import ClassifierModel
from ml.models.nlp_transformer import NLPTransformer
from ml.preprocessing.processor import Preprocessor

# Inicialización de modelos y componentes de ML
modelClassifier = ClassifierModel(
    model_path=config.CLASSIFICATION_MODEL_PATH,
    labels_path=config.CLASSIFICATION_LABEL_PATH,
    model_checkpoints_path=config.CLASSIFICATION_CHECKPOINT_PATH,
)

modelDetector = ObjectDetector(
    model_path=config.OBJECT_DETECTION_MODEL_PATH,
    labels_path=config.OBJECT_DETECTION_LABEL_PATH,
    save_path=config.NO_CLASSIFY_PATH,
    model_checkpoints_path=config.OBJECT_DETECTION_CHECKPOINT_PATH,
    batch_size=4,
    threshold=0.5
)

modelNLP = NLPTransformer(
    api_key=config.GEMINI_API_KEY
)

modelPreprocessor = Preprocessor(
    no_classify_path=config.NO_CLASSIFY_PATH,
    retrain_raw_path=config.RAW_PATH_RETRAIN,
    original_raw_path=config.RAW_PATH_ORIGINAL,
    retrain_processed_path=config.PROCESSED_PATH_RETRAIN,
    original_processed_path=config.PROCESSED_PATH_ORIGINAL,
)

api = Namespace('api', description='Endpoints para inferencia, entrenamiento y procesamiento de siniestros')


def sanitize_numpy(data):
    """Convierte tipos de NumPy (ej. float32, int64) a tipos estándar de Python para serialización JSON."""
    if isinstance(data, dict):
        return {k: sanitize_numpy(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [sanitize_numpy(v) for v in data]
    elif isinstance(data, (np.generic, np.ndarray)):
        return data.tolist() if isinstance(data, np.ndarray) else data.item()
    return data


@api.route('/ping')
class PingResource(Resource):
    def get(self):
        return {"status": "ok", "message": "pong"}, 200

    def post(self):
        return {"status": "ok", "message": "pong"}, 200


@api.route('/process_data')
class ProcessDataResource(Resource):
    def post(self):
        try:
            data = request.json or {}
            process_method = data.get('method')
            modelPreprocessor.process_data(process_method, "car-images")
            return {"status": "ok", "message": "Datos procesados exitosamente"}, 200
        except Exception as e:
            return {"error": str(e)}, 500


@api.route('/train')
class TrainResource(Resource):
    def post(self):
        try:
            data = request.get_json(silent=True) or {}
            classifier_epochs = int(data.get('classifier_epochs', 15))
            detector_epochs = int(data.get('detector_epochs', 10))
            from_scratch = bool(data.get('from_scratch', True))

            if classifier_epochs < 0 or detector_epochs < 0:
                return {"error": "classifier_epochs y detector_epochs deben ser >= 0"}, 400
            if classifier_epochs == 0 and detector_epochs == 0:
                return {"error": "Al menos uno de classifier_epochs o detector_epochs debe ser >= 1"}, 400

            trained = []
            if classifier_epochs > 0:
                modelClassifier.train(
                    f"{config.PROCESSED_PATH_ORIGINAL}/csv",
                    epochs=classifier_epochs,
                    from_scratch=from_scratch,
                )
                modelClassifier.save_model()
                trained.append("classifier")

            if detector_epochs > 0:
                modelDetector.train(config.PROCESSED_PATH_ORIGINAL, detector_epochs)
                modelDetector.save_model()
                trained.append("detector")

            return {
                "status": "ok",
                "message": "Entrenamiento completado y modelos guardados exitosamente",
                "trained": trained,
                "epochs": {
                    "classifier": classifier_epochs,
                    "detector": detector_epochs,
                },
            }, 200
        except (TypeError, ValueError):
            return {"error": "classifier_epochs y detector_epochs deben ser enteros"}, 400
        except Exception as e:
            return {"error": str(e)}, 500


@api.route('/train/classifier')
class TrainClassifierResource(Resource):
    def post(self):
        try:
            data = request.get_json(silent=True) or {}
            epochs = int(data.get('epochs', 15))
            from_scratch = bool(data.get('from_scratch', True))
            if epochs < 1:
                return {"error": "epochs debe ser >= 1"}, 400

            modelClassifier.train(
                f"{config.PROCESSED_PATH_ORIGINAL}/csv",
                epochs=epochs,
                from_scratch=from_scratch,
            )
            modelClassifier.save_model()
            return {
                "status": "ok",
                "message": "Clasificador entrenado y guardado exitosamente",
                "epochs": epochs,
            }, 200
        except (TypeError, ValueError):
            return {"error": "epochs debe ser un entero"}, 400
        except Exception as e:
            return {"error": str(e)}, 500


@api.route('/train/detector')
class TrainDetectorResource(Resource):
    def post(self):
        try:
            data = request.get_json(silent=True) or {}
            epochs = int(data.get('epochs', 10))
            if epochs < 1:
                return {"error": "epochs debe ser >= 1"}, 400

            modelDetector.train(config.PROCESSED_PATH_ORIGINAL, epochs)
            modelDetector.save_model()
            return {
                "status": "ok",
                "message": "Detector entrenado y guardado exitosamente",
                "epochs": epochs,
            }, 200
        except (TypeError, ValueError):
            return {"error": "epochs debe ser un entero"}, 400
        except Exception as e:
            return {"error": str(e)}, 500


@api.route('/predict')
class PredictResource(Resource):
    def post(self):
        try:
            data = request.json or {}
            base64_image = data.get('image')
            siniestro = data.get('siniestro')

            if not base64_image:
                return {"error": "No image provided"}, 400

            # Limpiar prefijo data URI si viene de un frontend web (data:image/jpeg;base64,...)
            pattern = r'^data:image\/(jpeg|jpg|png);base64,'
            base64_image = re.sub(pattern, '', base64_image)
            image_bytes = base64.b64decode(base64_image)

            # Cargar imagen en memoria sin necesidad de I/O en disco
            image = Image.open(io.BytesIO(image_bytes)).convert("RGB")

            # Opcional: Persistir copia de auditoría si está configurado
            image_name = datetime.now().strftime("%Y%m%d_%H%M%S")
            audit_dir = os.path.join(config.NO_CLASSIFY_PATH, "images")
            if os.path.exists(audit_dir):
                audit_path = os.path.join(audit_dir, f"{image_name}.jpg")
                with open(audit_path, 'wb') as f:
                    f.write(image_bytes)

            # Ejecutar inferencias
            classifier_outputs = modelClassifier.predict(image)
            detector_outputs = modelDetector.predict(image, image_name)

            # Verificar si los modelos están disponibles
            models_unavailable = (
                isinstance(classifier_outputs, str) and "No hay un modelo cargado" in classifier_outputs
            ) or (
                isinstance(detector_outputs, str) and "No hay un modelo cargado" in detector_outputs
            )

            if models_unavailable:
                return {
                    'status': 'WARNING',
                    'msg': "Modelos no cargados o requieren entrenamiento previo",
                    'data': {
                        'damaged_scores': classifier_outputs,
                        'detected_objects': detector_outputs
                    }
                }, 200

            # Generación de informe pericial con Gemini LLM (o fallback determinístico si no hay API key)
            nlp_outputs = modelNLP.predict(siniestro, classifier_outputs, detector_outputs)

            response_data = {
                'status': 'OK',
                'msg': nlp_outputs,
                'data': {
                    'damaged_scores': sanitize_numpy(classifier_outputs),
                    'detected_objects': sanitize_numpy(detector_outputs)
                }
            }

            return response_data, 200

        except Exception as e:
            return {"error": str(e)}, 500
