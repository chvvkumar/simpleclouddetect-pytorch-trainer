import os
import json


def export_run(model, class_names, out_dir, device="cpu", metadata=None):
    """Export ONNX (opset 18, input/output names, raw logits) + labels + metadata.
    Self-checks the contract and logit parity; raises on mismatch."""
    import torch
    import numpy as np
    import onnxruntime as ort

    os.makedirs(out_dir, exist_ok=True)
    model_path = os.path.join(out_dir, "model.onnx")
    labels_path = os.path.join(out_dir, "labels.txt")
    meta_path = os.path.join(out_dir, "metadata.json")

    # Always export and parity-check on CPU. The detection app runs ONNX on CPU,
    # so CPU-torch vs CPU-onnx is the meaningful comparison; comparing a
    # CUDA-computed reference against CPU onnxruntime diverges past tolerance.
    model = model.to("cpu").eval()
    dummy = torch.zeros(1, 3, 300, 300)
    torch.onnx.export(
        model, dummy, model_path,
        input_names=["input"], output_names=["output"], opset_version=18,
    )

    with open(labels_path, "w") as f:
        f.write("\n".join(class_names) + "\n")

    meta = dict(metadata or {})
    meta.update({"class_names": list(class_names), "input_shape": [1, 3, 300, 300],
                 "opset": 18, "normalization": "imagenet"})
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # Self-check: contract + parity
    sess = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    inp, out = sess.get_inputs()[0], sess.get_outputs()[0]
    shape = [d if isinstance(d, int) else None for d in inp.shape]
    if inp.name != "input" or shape != [1, 3, 300, 300] or out.name != "output":
        raise RuntimeError(f"ONNX contract mismatch: input={inp.name}{shape} output={out.name}")
    x = np.zeros((1, 3, 300, 300), dtype=np.float32)
    with torch.no_grad():
        torch_out = model(torch.from_numpy(x)).cpu().numpy()
    onnx_out = sess.run(None, {"input": x})[0]
    if not np.allclose(torch_out, onnx_out, atol=1e-3):
        raise RuntimeError("ONNX logit parity check failed")

    return {"model": model_path, "labels": labels_path, "metadata": meta_path}
