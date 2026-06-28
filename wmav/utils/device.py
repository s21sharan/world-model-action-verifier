import torch


def get_device(preferred: str | None = None) -> torch.device:
    """Pick cuda > mps > cpu unless a device is requested explicitly."""
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")
