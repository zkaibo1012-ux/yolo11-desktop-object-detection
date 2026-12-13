"""Compare the two YOLO checkpoints under the same COCO evaluation protocol."""

import csv

from pycocotools.coco import COCO
from pycocotools.cocoeval import COCOeval

from dataset import CLASSES, read_image, read_split
from modeling import class_map, load_model, predict, select_device

EVAL_CONFIDENCE = 0.001


def make_coco(images, annotations):
    result = COCO()
    result.dataset = {
        "info": {},
        "images": images,
        "categories": [{"id": index, "name": name} for index, name in enumerate(CLASSES, 1)],
        "annotations": annotations,
    }
    result.createIndex()
    return result


def collect_predictions(result, image_id, mapping, output):
    for coords, score, category in zip(
        result.boxes.xyxy.cpu().tolist(),
        result.boxes.conf.cpu().tolist(),
        result.boxes.cls.cpu().tolist(),
    ):
        left, top, right, bottom = coords
        if right > left and bottom > top:
            output.append({
                "image_id": image_id,
                "category_id": mapping[int(category)] + 1,
                "bbox": [left, top, right - left, bottom - top],
                "score": score,
            })


def score_predictions(ground_truth, predictions, model_name):
    print(f"\n{model_name}")
    detections = (
        ground_truth.loadRes(predictions)
        if predictions
        else make_coco(ground_truth.dataset["images"], [])
    )
    evaluator = COCOeval(ground_truth, detections, iouType="bbox")
    evaluator.evaluate()
    evaluator.accumulate()
    evaluator.summarize()
    yield model_name, "all", float(evaluator.stats[0]), float(evaluator.stats[1])

    # [IoU, recall, category, area, max detections]. Use all areas and maxDets=100.
    precision = evaluator.eval["precision"][:, :, :, 0, -1]
    for index, name in enumerate(CLASSES):
        values = precision[:, :, index]
        values_50 = values[0]
        yield model_name, name, float(values[values >= 0].mean()), float(values_50[values_50 >= 0].mean())


def compare(args):
    samples = read_split("test")
    device = select_device(args.device)
    models = {
        "pretrained": load_model(args.baseline),
        "finetuned": load_model(args.weights),
    }
    if set(models["finetuned"].names.values()) != set(CLASSES):
        raise ValueError("--weights 应指向用这四类桌面标签训练生成的 best.pt")
    mappings = {name: class_map(model) for name, model in models.items()}
    predictions = {name: [] for name in models}
    images, annotations = [], []

    for image_id, (path, labels) in enumerate(samples, 1):
        frame = read_image(path)
        height, width = frame.shape[:2]
        images.append({"id": image_id, "file_name": path.name, "width": width, "height": height})
        for label in labels:
            box = label.xywh_pixels(width, height)
            annotations.append({
                "id": len(annotations) + 1,
                "image_id": image_id,
                "category_id": label.category + 1,
                "bbox": box,
                "area": box[2] * box[3],
                "iscrowd": 0,
            })
        for name, model in models.items():
            result = predict(
                model, frame, mappings[name], confidence=EVAL_CONFIDENCE,
                device=device, imgsz=args.imgsz,
            )
            collect_predictions(result, image_id, mappings[name], predictions[name])
        if image_id % 25 == 0 or image_id == len(samples):
            print(f"测试图片 · {image_id}/{len(samples)}")

    ground_truth = make_coco(images, annotations)
    rows = [
        row
        for name, boxes in predictions.items()
        for row in score_predictions(ground_truth, boxes, name)
    ]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.writer(handle)
        writer.writerow(["model", "class", "AP50-95", "AP50"])
        for model, category, ap, ap50 in rows:
            writer.writerow([model, category, f"{ap:.6f}", f"{ap50:.6f}"])
    print(f"对比结果 · {args.output.resolve()}")
