def pick_device():
    """Return ('cuda', name) or ('cpu', 'CPU'). Imports torch lazily."""
    import torch
    if torch.cuda.is_available():
        return "cuda", torch.cuda.get_device_name(0)
    return "cpu", "CPU"


def device_log_line() -> str:
    kind, name = pick_device()
    if kind == "cuda":
        return f"Training on CUDA: {name}"
    return "No GPU detected, using CPU"
