"""Shared model loading and inference settings."""

from pathlib import Path

from dataset import CLASSES, ROOT

RUNS = ROOT / "runs"
PRETRAINED = "yolo11n.pt"
IMAGE_SIZE = 640


def load_model(weights):
    from ultralytics import YOLO

    if weights != PRETRAINED and not Path(weights).is_file():
        raise ValueError(f"权重文件不存在 · {weights}")
    return YOLO(weights, task="detect")


def class_map(model):
    # The pretrained and fine-tuned heads number the same classes differently.
    # Resolve by name and map predictions to our four-class dataset IDs.
    id_by_name = {name: int(index) for index, name in model.names.items()}
    missing = [name for name in CLASSES if name not in id_by_name]
    if missing:
        raise ValueError(f"权重缺少类别 · {', '.join(missing)}")
    return {id_by_name[name]: index for index, name in enumerate(CLASSES)}


def select_device(requested):
    import torch

    if requested is not None:
        return requested
    return "0" if torch.cuda.is_available() else "cpu"


def predict(model, frame, mapping, *, confidence, device, imgsz, iou=0.7):
    return model.predict(
        source=frame, classes=list(mapping), conf=confidence, iou=iou,
        imgsz=imgsz, rect=False, device=device, max_det=300, verbose=False,
    )[0]
