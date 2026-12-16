"""Optional Intel GPU inference for the project's single-output YOLO ONNX files."""
from pathlib import Path

import openvino as ov
from ultralytics.models.yolo.detect import DetectionPredictor
from ultralytics.nn.autobackend import AutoBackend
from ultralytics.nn.backends.onnx import ONNXBackend

from core.logger import get_app_logger

logger = get_app_logger("IntelInference")


class IntelONNX(ONNXBackend):
    def load_model(self, weight):
        self.weight = weight
        self.compiled = None
        try:
            self.apply_metadata(self.read_metadata(weight))
            cache = Path(__file__).resolve().parents[1] / "logs" / "openvino_cache"
            cache.mkdir(parents=True, exist_ok=True)
            self.compiled = ov.Core().compile_model(str(weight), "GPU", {
                "CACHE_DIR": str(cache),
                "INFERENCE_PRECISION_HINT": "f32",
                "PERFORMANCE_HINT": "LATENCY",
            })
            logger.info("%s: OpenVINO GPU FP32", weight)
        except Exception as exc:
            logger.warning("OpenVINO unavailable for %s: %s", weight, exc)
            super().load_model(weight)

    def forward(self, im):
        if self.compiled is not None:
            try:
                return self.compiled(im.contiguous().numpy())[0]
            except Exception as exc:
                # Retry the same frame on CPU, retaining the current ByteTrack state.
                logger.warning("GPU inference failed, switching to CPU: %s", exc)
                self.compiled = None
                super().load_model(self.weight)
        return super().forward(im)


class IntelBackend(AutoBackend):
    _BACKEND_MAP = {**AutoBackend._BACKEND_MAP, "onnx": IntelONNX}


class IntelPredictor(DetectionPredictor):
    def setup_model(self, model, verbose=True):
        self.model = IntelBackend(model=model, device="cpu", verbose=verbose)
        self.device = self.model.device
        self.model.eval()
