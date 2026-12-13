"""Load and check the project's YOLO-format desktop dataset."""

from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DATASET = ROOT / "dataset"
SPLITS = ("train", "val", "test")
CLASSES = ("cup", "bottle", "mouse", "keyboard")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png"}


@dataclass(frozen=True)
class Label:
    category: int
    center_x: float
    center_y: float
    width: float
    height: float

    def xywh_pixels(self, image_width, image_height):
        return [
            (self.center_x - self.width / 2) * image_width,
            (self.center_y - self.height / 2) * image_height,
            self.width * image_width,
            self.height * image_height,
        ]


def read_labels(path):
    labels = []
    for number, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        if not line.strip():
            continue
        try:
            category, x, y, width, height = line.split()
            label = Label(int(category), float(x), float(y), float(width), float(height))
            if not 0 <= label.category < len(CLASSES):
                raise ValueError("类别编号必须在 0～3 之间")
            if not (0 < label.width <= 1 and 0 < label.height <= 1):
                raise ValueError("框宽高必须在 (0, 1] 范围内")
            # Permit a small rounding error at the image boundary.
            tolerance = 1e-5
            for center, size in ((label.center_x, label.width), (label.center_y, label.height)):
                if not (-tolerance <= center - size / 2 <= center + size / 2 <= 1 + tolerance):
                    raise ValueError("归一化坐标超出图像边界")
        except ValueError as error:
            raise ValueError(f"{path}:{number} · {error}") from error
        labels.append(label)
    return labels


def read_image(path):
    import cv2
    import numpy as np

    image = cv2.imdecode(np.frombuffer(path.read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if image is None:
        raise ValueError(f"无法读取图片 · {path}")
    return image


def read_split(split):
    images_dir = DATASET / "images" / split
    labels_dir = DATASET / "labels" / split
    paths = sorted(p for p in images_dir.iterdir() if p.is_file() and p.suffix.lower() in IMAGE_SUFFIXES)
    if not paths:
        raise ValueError(f"{images_dir} 没有 JPG、JPEG 或 PNG 图片")
    if len({path.stem for path in paths}) != len(paths):
        raise ValueError(f"{images_dir} 内有文件名相同但扩展名不同的图片")
    samples = []
    counts = dict.fromkeys(CLASSES, 0)
    for path in paths:
        label_path = labels_dir / f"{path.stem}.txt"
        if not label_path.is_file():
            raise ValueError(f"缺少标签 · {label_path}。纯背景图请添加同名空标签。")
        labels = read_labels(label_path)
        samples.append((path, labels))
        for label in labels:
            counts[CLASSES[label.category]] += 1
    missing = [name for name, count in counts.items() if count == 0]
    if missing:
        raise ValueError(f"{split} 缺少类别 · {', '.join(missing)}")
    print(f"{split} · {len(samples)} 张图片，目标数 {counts}")
    return samples
