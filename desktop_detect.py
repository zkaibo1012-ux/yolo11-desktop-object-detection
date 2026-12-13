"""YOLO11n desktop detection, training and evaluation CLI."""

import argparse
from pathlib import Path

from dataset import DATASET, SPLITS, read_image, read_split
from modeling import IMAGE_SIZE, PRETRAINED, RUNS, class_map, load_model, predict, select_device

def detect_image(model, mapping, args):
    import cv2

    output = args.output
    if output.resolve() == args.image.resolve():
        raise ValueError("输出图片路径必须与输入图片不同")
    frame = read_image(args.image)
    result = predict(model, frame, mapping, confidence=args.conf, device=args.device, imgsz=args.imgsz)
    output.parent.mkdir(parents=True, exist_ok=True)
    written, encoded = cv2.imencode(output.suffix, result.plot())
    if not written:
        raise ValueError(f"无法编码输出图片 · {output}")
    output.write_bytes(encoded.tobytes())
    print(f"检测到 {len(result.boxes)} 个目标，结果保存在 {output.resolve()}")


def detect_camera(model, mapping, args):
    import cv2

    camera = cv2.VideoCapture(args.camera)
    try:
        if not camera.isOpened():
            raise ValueError(f"打不开摄像头 {args.camera}，请检查设备编号和占用情况")
        print("点击预览窗口后，按 Q 或 Esc 退出。")
        while True:
            success, frame = camera.read()
            if not success:
                raise ValueError("无法从摄像头读取画面")
            result = predict(model, frame, mapping, confidence=args.conf, device=args.device, imgsz=args.imgsz)
            cv2.imshow("YOLO11n Desktop Detection", result.plot())
            if cv2.waitKey(1) & 0xFF in (ord("q"), 27):
                break
    finally:
        camera.release()
        cv2.destroyAllWindows()


def detect(args):
    model = load_model(args.weights)
    mapping = class_map(model)
    args.device = select_device(args.device)
    if args.image is not None:
        detect_image(model, mapping, args)
    else:
        detect_camera(model, mapping, args)


def check_dataset(args):
    for split in SPLITS:
        for path, _ in read_split(split):
            read_image(path)


def train(args):
    for split in ("train", "val"):
        read_split(split)
    device = select_device(args.device)
    print(f"训练设备 · {device}")
    model = load_model(PRETRAINED)
    # Ultralytics resolves relative dataset paths against its configured datasets
    # directory. Record an absolute root at runtime so a cloned checkout works.
    import yaml

    config = yaml.safe_load((DATASET / "desktop.yaml").read_text(encoding="utf-8"))
    config["path"] = str(DATASET.resolve())
    config_path = RUNS / "configs" / "desktop.yaml"
    config_path.parent.mkdir(parents=True, exist_ok=True)
    config_path.write_text(yaml.safe_dump(config, allow_unicode=True), encoding="utf-8")
    model.train(
        data=str(config_path), epochs=args.epochs, imgsz=args.imgsz,
        batch=args.batch, workers=args.workers, device=device, seed=42,
        project=str(RUNS / "train"), name=args.name, plots=True,
        optimizer=args.optimizer, lr0=args.lr0, freeze=args.freeze,
    )
    print(f"最佳权重 · {model.trainer.best}")


def evaluate(args):
    from evaluate import compare

    compare(args)


def inference_options(parser):
    parser.add_argument("--imgsz", type=int, default=IMAGE_SIZE)
    parser.add_argument("--device", help="默认自动选择，也可指定 0（GPU）或 cpu")


def parse_args():
    parser = argparse.ArgumentParser(description="基于 YOLO11n 的桌面物品检测")
    commands = parser.add_subparsers(dest="command", required=True)

    detect_cmd = commands.add_parser("detect", help="检测图片或摄像头")
    source = detect_cmd.add_mutually_exclusive_group(required=True)
    source.add_argument("--image", type=Path)
    source.add_argument("--camera", type=int)
    detect_cmd.add_argument("--weights", default=PRETRAINED)
    detect_cmd.add_argument("--conf", type=float, default=0.25)
    detect_cmd.add_argument("--output", type=Path, default=RUNS / "detect" / "result.jpg")
    inference_options(detect_cmd)
    detect_cmd.set_defaults(handler=detect)

    check_cmd = commands.add_parser("check-data", help="检查图片、标签和类别覆盖")
    check_cmd.set_defaults(handler=check_dataset)

    train_cmd = commands.add_parser("train", help="用自己的桌面数据微调")
    train_cmd.add_argument("--epochs", type=int, default=50)
    train_cmd.add_argument("--batch", type=int, default=8)
    train_cmd.add_argument("--workers", type=int, default=2)
    train_cmd.add_argument("--name", default="desktop", help="训练输出目录名")
    train_cmd.add_argument("--optimizer", default="auto", help="如 auto 或 AdamW")
    train_cmd.add_argument("--lr0", type=float, default=0.01, help="初始学习率；auto可自动调整")
    train_cmd.add_argument("--freeze", type=int, default=None, help="冻结前N个模块")
    inference_options(train_cmd)
    train_cmd.set_defaults(handler=train)

    eval_cmd = commands.add_parser("evaluate", help="用同一测试集对比两个模型")
    eval_cmd.add_argument("--weights", required=True, help="训练生成的 best.pt")
    eval_cmd.add_argument("--baseline", default=PRETRAINED)
    eval_cmd.add_argument("--output", type=Path, default=RUNS / "evaluate" / "comparison.csv")
    inference_options(eval_cmd)
    eval_cmd.set_defaults(handler=evaluate)
    return parser.parse_args()


def main():
    args = parse_args()
    try:
        args.handler(args)
    except (OSError, ValueError) as error:
        raise SystemExit(str(error)) from error


if __name__ == "__main__":
    main()
