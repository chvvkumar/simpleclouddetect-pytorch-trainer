import time


class Predictor:
    """Loads a run's exported ONNX and predicts, using the canonical preprocess.
    Because it runs the exported artifact, it doubles as a parity check."""

    def __init__(self, model_path, class_names, intra_op_threads=None):
        import onnxruntime as ort
        opts = ort.SessionOptions()
        if intra_op_threads:
            opts.intra_op_num_threads = int(intra_op_threads)
        self.session = ort.InferenceSession(
            model_path, sess_options=opts, providers=["CPUExecutionProvider"])
        self.class_names = list(class_names)

    def predict_image(self, image):
        import numpy as np
        from cloudtrainer.preprocess import preprocess_to_nchw

        x = preprocess_to_nchw(image)
        t0 = time.time()
        logits = self.session.run(None, {"input": x})[0][0]
        elapsed_ms = (time.time() - t0) * 1000.0

        exp = np.exp(logits - np.max(logits))
        probs = exp / np.sum(exp)
        idx = int(np.argmax(probs))
        return {
            "class_name": self.class_names[idx],
            "confidence": float(probs[idx]),
            "probabilities": {n: float(p) for n, p in zip(self.class_names, probs)},
            "inference_ms": round(elapsed_ms, 2),
        }

    @staticmethod
    def load_image_from_url(url, timeout=15):
        import io
        import httpx
        from PIL import Image
        resp = httpx.get(url, timeout=timeout, follow_redirects=True)
        resp.raise_for_status()
        return Image.open(io.BytesIO(resp.content)).convert("RGB")
