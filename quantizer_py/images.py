"""Real-image preprocessing, Imagenette calibration reader, and top-1 accuracy.

Images are decoded with the system ``ffmpeg`` binary (no Python image
dependency); preprocessing matches torchvision's MobileNetV2 eval pipeline:
resize shorter side to 256 (bilinear), center crop 224, scale 1/255, normalize
with ImageNet mean/std, NCHW float32.
"""

from __future__ import annotations

import json
import math
import os
import shutil
import subprocess
from typing import Iterable, Optional

import numpy as np
import onnxruntime as ort
from onnxruntime.quantization.calibrate import CalibrationDataReader

IMAGE_SIZE = 224
RESIZE_SHORT = 256
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
Z_95 = 1.959963984540054

# Imagenette's 10 classes are ImageNet-1k synsets. Indices are the ImageNet-1k
# output positions of MobileNetV2 (verified empirically, see quantization.md).
IMAGENETTE_SYNSETS: dict[str, int] = {
    "n01440764": 0,      # tench
    "n02102040": 217,    # English springer
    "n02979186": 482,    # cassette player
    "n03000684": 491,    # chain saw
    "n03028079": 497,    # church
    "n03394916": 566,    # French horn
    "n03417042": 569,    # garbage truck
    "n03425413": 571,    # gas pump
    "n03445777": 574,    # golf ball
    "n03888257": 701,    # parachute
}

_FFMPEG_FILTER = (
    f"scale='if(lt(iw,ih),{RESIZE_SHORT},-2)':"
    f"'if(lt(iw,ih),-2,{RESIZE_SHORT})':flags=bilinear,"
    f"crop={IMAGE_SIZE}:{IMAGE_SIZE}"
)
_IMAGE_EXTS = (".jpeg", ".jpg", ".png")


def decode_image(path: str) -> np.ndarray:
    """Decode an image to uint8 RGB (224, 224, 3) using ffmpeg."""
    ffmpeg = shutil.which("ffmpeg")
    if not ffmpeg:
        raise RuntimeError(
            "ffmpeg not found on PATH; required to decode calibration/eval images."
        )
    result = subprocess.run(
        [
            ffmpeg, "-v", "error", "-i", path,
            "-vf", _FFMPEG_FILTER,
            "-f", "rawvideo", "-pix_fmt", "rgb24", "-",
        ],
        check=True,
        capture_output=True,
    )
    expected = IMAGE_SIZE * IMAGE_SIZE * 3
    if len(result.stdout) != expected:
        raise RuntimeError(
            f"ffmpeg returned {len(result.stdout)} bytes for {path}, expected {expected}."
        )
    return np.frombuffer(result.stdout, dtype=np.uint8).reshape(
        IMAGE_SIZE, IMAGE_SIZE, 3
    )


def preprocess_uint8(image: np.ndarray) -> np.ndarray:
    """(224, 224, 3) uint8 RGB -> (1, 3, 224, 224) float32 normalized."""
    x = image.astype(np.float32) / 255.0
    x = (x - IMAGENET_MEAN) / IMAGENET_STD
    return np.ascontiguousarray(x.transpose(2, 0, 1)[None])


def wilson_interval(successes: int, total: int, z: float = Z_95) -> tuple[float, float]:
    """Wilson score 95% confidence interval for a binomial proportion."""
    if total <= 0:
        raise ValueError("total must be positive")
    if not 0 <= successes <= total:
        raise ValueError("successes must be in [0, total]")
    p = successes / total
    denom = 1.0 + z * z / total
    center = (p + z * z / (2.0 * total)) / denom
    half = z * math.sqrt(p * (1.0 - p) / total + z * z / (4.0 * total * total)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def _class_files(images_dir: str, split: str) -> list[tuple[str, list[str]]]:
    base = os.path.join(images_dir, split)
    if not os.path.isdir(base):
        raise ValueError(f"Dataset split directory not found: {base}")
    classes = []
    for synset in sorted(os.listdir(base)):
        cdir = os.path.join(base, synset)
        if not os.path.isdir(cdir):
            continue
        files = sorted(
            os.path.join(cdir, f)
            for f in os.listdir(cdir)
            if f.lower().endswith(_IMAGE_EXTS)
        )
        if files:
            classes.append((synset, files))
    if not classes:
        raise ValueError(f"No images found under {base}")
    return classes


def select_image_paths(
    images_dir: str, split: str, sample_count: int
) -> list[tuple[str, int]]:
    """Deterministically pick `sample_count` images, round-robin over classes.

    Returns (path, ImageNet class index) pairs. Synsets must be in
    IMAGENETTE_SYNSETS so labels map to ImageNet-1k output indices.
    """
    if sample_count <= 0:
        raise ValueError("sample_count must be positive")
    classes = _class_files(images_dir, split)
    for synset, _ in classes:
        if synset not in IMAGENETTE_SYNSETS:
            raise ValueError(
                f"Unknown synset '{synset}' under {images_dir}/{split}; expected "
                f"Imagenette classes {sorted(IMAGENETTE_SYNSETS)}."
            )
    selected: list[tuple[str, int]] = []
    round_idx = 0
    while len(selected) < sample_count:
        added = False
        for synset, files in classes:
            if round_idx < len(files):
                selected.append((files[round_idx], IMAGENETTE_SYNSETS[synset]))
                added = True
                if len(selected) >= sample_count:
                    break
        if not added:
            break
        round_idx += 1
    if len(selected) < sample_count:
        raise ValueError(
            f"Requested {sample_count} images from {images_dir}/{split}, "
            f"only {len(selected)} available."
        )
    return selected


def load_image_array(
    images_dir: str,
    split: str,
    sample_count: int,
    cache: bool = True,
) -> tuple[np.ndarray, np.ndarray, list[str]]:
    """Load uint8 (N, 224, 224, 3) images and ImageNet labels for a split.

    Preprocessed images are cached as .npy under <images_dir>/_preprocessed/
    so repeated model evaluations do not re-run ffmpeg.
    """
    selection = select_image_paths(images_dir, split, sample_count)
    paths = [p for p, _ in selection]
    labels = np.array([label for _, label in selection], dtype=np.int32)
    cache_dir = os.path.join(images_dir, "_preprocessed")
    npy_path = os.path.join(cache_dir, f"{split}_{sample_count}.npy")
    meta_path = os.path.join(cache_dir, f"{split}_{sample_count}.json")

    if cache and os.path.isfile(npy_path) and os.path.isfile(meta_path):
        try:
            meta = json.loads(open(meta_path, "r", encoding="utf-8").read())
            if meta.get("paths") == paths:
                images = np.load(npy_path)
                if images.shape[0] == len(paths):
                    return images, labels, paths
        except (OSError, ValueError):
            pass  # shortcut: stale/corrupt cache is rebuilt below

    images = np.empty((len(paths), IMAGE_SIZE, IMAGE_SIZE, 3), dtype=np.uint8)
    for i, path in enumerate(paths):
        images[i] = decode_image(path)

    if cache:
        try:
            os.makedirs(cache_dir, exist_ok=True)
            np.save(npy_path, images)
            with open(meta_path, "w", encoding="utf-8") as fh:
                json.dump({"split": split, "paths": paths}, fh, indent=1)
        except OSError:
            pass  # shortcut: cache is an optimization only; keep in-memory array

    return images, labels, paths


def _model_input_name(model_path: str) -> str:
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    return session.get_inputs()[0].name


class ImageCalibrationReader(CalibrationDataReader):
    """Feeds preprocessed real images one at a time for quantization calibration."""

    def __init__(self, images: np.ndarray, input_name: str):
        self._images = images
        self._input_name = input_name
        self._index = 0

    def get_next(self) -> Optional[dict[str, np.ndarray]]:
        if self._index >= len(self._images):
            return None
        image = self._images[self._index]
        self._index += 1
        return {self._input_name: preprocess_uint8(image)}

    def rewind(self) -> None:
        self._index = 0


def make_image_calibration_reader(
    model_path: str, images_dir: str, split: str, sample_count: int
) -> ImageCalibrationReader:
    images, _, _ = load_image_array(images_dir, split, sample_count)
    return ImageCalibrationReader(images, _model_input_name(model_path))


def evaluate_accuracy(
    model_path: str,
    images: np.ndarray,
    labels: np.ndarray,
    model_input_name: Optional[str] = None,
    preprocess=preprocess_uint8,
) -> dict:
    """Top-1 accuracy over the dataset's classes, restricted to their indices.

    `labels` hold ImageNet-1k output indices; the 1000-way logits are restricted
    to the classes present in `labels` before argmax. Reports the Wilson 95%
    confidence interval. Pass `preprocess=None` when `images` are already
    model-ready batches (used by tests).
    """
    if len(images) == 0 or len(images) != len(labels):
        raise ValueError("images and labels must be non-empty and the same length")
    session = ort.InferenceSession(model_path, providers=["CPUExecutionProvider"])
    input_name = model_input_name or session.get_inputs()[0].name
    class_indices = sorted({int(v) for v in labels})
    correct = 0
    for image, label in zip(images, labels):
        batch = preprocess(image) if preprocess is not None else np.asarray(
            image, dtype=np.float32
        )
        logits = session.run(None, {input_name: batch})[0][0]
        if int(np.max(class_indices)) >= logits.shape[0]:
            raise ValueError(
                f"Model output has {logits.shape[0]} classes; cannot index "
                f"class {max(class_indices)}."
            )
        pred = class_indices[int(np.argmax(logits[class_indices]))]
        correct += int(pred == int(label))
    low, high = wilson_interval(correct, len(labels))
    return {
        "top1": correct / len(labels),
        "correct": correct,
        "samples": int(len(labels)),
        "ci95_wilson": [low, high],
        "class_indices": class_indices,
    }
