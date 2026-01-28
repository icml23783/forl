import logging
import os
import sys
import numpy as np
import torch

class LoggerWriter:
    def __init__(self, logger, level=logging.INFO):
        self.logger = logger
        self.level = level
        self._buffer = ""
    def write(self, message):
        if message != "\n":
            self._buffer += message
        if "\n" in message:
            self.logger.log(self.level, self._buffer.strip())
            self._buffer = ""
    def flush(self):
        if self._buffer:
            self.logger.log(self.level, self._buffer.strip())
            self._buffer = ""

def setup_logging(experiment_dir: str) -> logging.Logger:
    """Set up logging to both file and console, safe for multi-process."""
    logger = logging.getLogger('training')
    logger.setLevel(logging.INFO)

    if not logger.handlers:   # <-- only add handlers once
        log_file = os.path.join(experiment_dir, 'training.log')
        file_handler = logging.FileHandler(log_file)
        file_handler.setLevel(logging.INFO)

        console_handler = logging.StreamHandler()
        console_handler.setLevel(logging.INFO)

        formatter = logging.Formatter('%(asctime)s - %(levelname)s - %(message)s')
        file_handler.setFormatter(formatter)
        console_handler.setFormatter(formatter)

        logger.addHandler(file_handler)
        logger.addHandler(console_handler)

        # Redirect only once
        sys.stdout = LoggerWriter(logger, logging.INFO)
        sys.stderr = LoggerWriter(logger, logging.ERROR)
        logger.info("Redirected stdout and stderr to training.log for SB3 output capture.")

    return logger

def flatten_with_meta(obs_dict: dict):
    flat_parts = []
    meta = {}  # stores start and end index for each key
    offset = 0

    for key, arr in obs_dict.items():
        arr = np.array(arr)
        flat_parts.append(arr)
        length = arr.size
        meta[key] = (offset, offset + length, arr.shape)
        offset += length

    flat = np.concatenate(flat_parts)
    return flat, meta


def reconstruct_from_meta(flat: np.ndarray, meta: dict, per_sample: bool = False):
    """
    Reconstruct original observation dict(s) from flattened array(s).

    Args:
        flat: np.ndarray
            - shape (D,) for single sample
            - shape (B, D) for batch of samples
        meta: dict[str, (int, int, tuple)]
            Mapping: key -> (start, end, original_shape)
            Note: If loaded from JSON, original_shape may be a list; we convert to tuple.
        per_sample: bool
            - If flat is batched and per_sample=True, return List[Dict[str, np.ndarray]].
            - Otherwise, return Dict[str, np.ndarray] with batch dimension first.

    Returns:
        Dict[str, np.ndarray] or List[Dict[str, np.ndarray]]
    """
    # ensure shapes are tuples (JSON may give lists)
    norm_meta = {}
    for k, (s, e, shp) in meta.items():
        norm_meta[k] = (int(s), int(e), shp[0])

    if flat.ndim == 1:
        # Single sample
        out = {}
        for k, (s, e, shp) in norm_meta.items():
            out[k] = flat[s:e].reshape(shp)
        return out

    if flat.ndim == 2:
        B, D = flat.shape
        if per_sample:
            # Return list of dicts (one per sample)
            results = []
            for b in range(B):
                sample = {}
                for k, (s, e, shp) in norm_meta.items():
                    sample[k] = flat[b, s:e].reshape(shp)
                results.append(sample)
            return results
        else:
            # Return dict of arrays with batch dimension first
            out = {}
            for k, (s, e, shp) in norm_meta.items():
                out[k] = flat[:, s:e]
            return out

    raise ValueError(f"`flat` must be 1D or 2D, got shape {flat.shape}")

def make_serializable(data):
    if isinstance(data, np.ndarray):
        return data.tolist()
    elif isinstance(data, torch.Tensor):
        return data.cpu().numpy().tolist()
    elif isinstance(data, (np.float32, np.float64)):
        return data.item()
    elif isinstance(data, (np.int32, np.int64)):
        return data.item()
    elif isinstance(data, dict):
        return {k: make_serializable(v) for k, v in data.items()}
    elif isinstance(data, list):
        return [make_serializable(item) for item in data]
    return data