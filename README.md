# YOLO11 桌面物品检测

基于 **Python、PyTorch 和 Ultralytics YOLO11n** 的课程设计，检测 `cup`（杯子）、`bottle`（瓶子）、`mouse`（鼠标）和 `keyboard`（键盘）四类物品。

支持图片检测与结果保存、摄像头连续检测、YOLO 标签检查、两组微调方案，以及同一测试集上的 COCO 指标对比。摄像头窗口获取焦点后，按 **Q / Esc** 退出。

> 这是小规模课程实验。方案B改善了方案A，但在当前自摄测试集上仍低于原始预训练模型；存在远处目标漏检、杯瓶混淆、重复框和定位不完整等问题。

## 检测效果

下图为同一张自摄测试图片在相同设置下的结果：输入尺寸640、置信度0.25、NMS IoU 0.7。

| 原始模型 | 方案A | 方案B |
| --- | --- | --- |
| ![原始模型](examples/desk02_pretrained.jpg) | ![方案A](examples/desk02_A.jpg) | ![方案B](examples/desk02_B.jpg) |

## 环境安装

建议使用Python 3.11，在项目根目录执行：

```bash
conda create -n desktop-yolo python=3.11 pip -y
conda activate desktop-yolo
```

实验使用的PyTorch GPU版本（CUDA运行时12.8）：

```bash
python -m pip install torch==2.9.0 torchvision==0.24.0 --index-url https://download.pytorch.org/whl/cu128
python -m pip install -r requirements.txt
```

只使用CPU时，将PyTorch安装命令的索引换为 `https://download.pytorch.org/whl/cpu`。GPU是否可用取决于设备及驱动；脚本未指定设备时自动选择GPU 0或CPU。

本次补充测试记录：Python 3.11.17、PyTorch 2.9.0+cu128、Torchvision 0.24.0+cu128、Ultralytics 8.3.228、OpenCV 5.0.0.93、NumPy 2.4.6、pycocotools 2.0.11；GPU为RTX 5060 Laptop GPU。`requirements.txt`固定Ultralytics版本，其他依赖有兼容范围，不是完整环境锁文件。

## 图片检测

准备自己的图片，下面以 `desk.jpg` 为例：

```bash
python desktop_detect.py detect --image desk.jpg --device 0
```

CPU用户将 `--device 0` 换为 `--device cpu`。首次使用原始模型时，Ultralytics尝试下载 `yolo11n.pt`，需要网络；也可提前从官方来源准备该文件。

默认保存到 `runs/detect/result.jpg`。示例图片只用于展示结果，仓库不含该图片的未标注原图。

使用自己的四类微调权重：

```bash
python desktop_detect.py detect \
  --image desk.jpg \
  --weights runs/train/desktop_freeze/weights/best.pt \
  --conf 0.25 --imgsz 640 --device 0 \
  --output runs/detect/desk_B.jpg
```

仓库不附微调权重，需要使用自己的数据训练生成。检测框数字是预测置信度，不是整体准确率。

## 摄像头检测

在具有摄像头和图形桌面的环境中运行：

```bash
python desktop_detect.py detect --camera 0 --device 0
python desktop_detect.py detect --camera 0 --weights runs/train/desktop_freeze/weights/best.pt --device 0
```

设备无法打开时检查摄像头编号、权限和是否被其他应用占用。摄像头窗口获取焦点后按Q或Esc退出。图片检测和评价可以在无图形桌面的环境运行；本项目摄像头预览依赖OpenCV GUI，不使用headless版OpenCV。

## 数据准备

仓库保留空的数据目录，不分发COCO原图、自摄数据集或模型权重。

```text
dataset/
├── desktop.yaml
├── classes.txt
├── images/
│   ├── train/
│   ├── val/
│   └── test/
└── labels/
    ├── train/
    ├── val/
    └── test/
```

类别编号：`0 cup`、`1 bottle`、`2 mouse`、`3 keyboard`。每张图片对应同名YOLO HBB标签，例如 `images/train/desk01.jpg` 与 `labels/train/desk01.txt`。

每行格式为 `class_id center_x center_y width height`，坐标相对图片宽高归一化。纯背景图使用同名空标签。图片支持JPG、JPEG、PNG。标注时覆盖所有任务内目标，并统一杯瓶边界、独立键盘与内置键盘的标注规则。

将拍摄批次、连续帧和近重复图片放在同一分组，避免数据泄漏。当前检查器要求各分组整体都覆盖四类；单张图片可只包含部分类别。

```bash
python desktop_detect.py check-data
```

训练只要求train和val数据；`check-data`和`evaluate`还要求完整test数据。训练时自动在 `runs/configs/desktop.yaml` 记录当前数据集绝对位置，克隆项目后无需沿用原电脑路径。

## 训练与评价

两组实验共同设置：YOLO11n预训练权重、50轮、batch 8、imgsz 640、seed 42、GPU 0。

方案A：自动选择优化器，不额外冻结模块。

```bash
python desktop_detect.py train --epochs 50 --batch 8 --imgsz 640 --device 0 --name desktop_a
```

方案B：AdamW、初始学习率0.001、freeze=10。

```bash
python desktop_detect.py train --epochs 50 --batch 8 --imgsz 640 --device 0 \
  --name desktop_freeze --optimizer AdamW --lr0 0.001 --freeze 10
```

`freeze=10`沿用Ultralytics模块索引语义，不代表只冻结10个参数张量。显存不足可降低batch，但这会改变实验条件。重复运行可能自动生成带数字后缀的目录，后续使用终端实际打印的权重路径。

下面分别将两组权重与原始模型对比（假设实际输出目录与命令一致）：

```bash
python desktop_detect.py evaluate --weights runs/train/desktop_a/weights/best.pt --device 0 --output runs/evaluate/comparison_a.csv
python desktop_detect.py evaluate --weights runs/train/desktop_freeze/weights/best.pt --device 0 --output runs/evaluate/comparison_b.csv
```

评价使用同一test分组；根据类别名将原始80类模型和微调4类模型统一映射。预测置信度为0.001，NMS IoU为0.7，输入尺寸640、rect=False，预测max_det=300；COCO汇总使用maxDets=100。CSV数值为0–1，`all`行为四类平均。

## 已完成实验

数据规模：从COCO 2017 val2017筛选并重新划分为train 62张、val 15张；另有自摄test 11张。此处train/val是本项目分组，不是COCO官方train2017分组。

| 分组 | 图片 | cup | bottle | mouse | keyboard | 目标合计 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| train | 62 | 68 | 69 | 30 | 33 | 200 |
| val | 15 | 23 | 16 | 10 | 12 | 61 |
| test | 11 | 1 | 2 | 44 | 39 | 86 |

### 验证集最佳轮次

按验证mAP@0.5:0.95选择最佳轮次：

| 模型 | 轮次 | Precision | Recall | mAP@0.5 | mAP@0.5:0.95 |
| --- | ---: | ---: | ---: | ---: | ---: |
| 方案A | 30 | 47.72% | 36.60% | 36.75% | 23.61% |
| 方案B | 38 | 54.24% | 44.81% | 46.56% | 30.73% |

| 方案A训练曲线 | 方案B训练曲线 |
| --- | --- |
| ![方案A](experiments/scheme_a/results.png) | ![方案B](experiments/scheme_b/results.png) |

### 自摄测试集评价

| 模型 | mAP@0.5 | mAP@0.5:0.95 |
| --- | ---: | ---: |
| 原始预训练模型 | 75.91% | 50.76% |
| 方案A | 24.89% | 12.73% |
| 方案B | 53.02% | 33.17% |

测试图片未参与梯度更新，但已用于观察问题并调整方案，因此这是探索性对比，不能作为完全未触碰的最终测试集。cup仅1个、bottle仅2个，类别指标稳定性有限。方案B同时改变冻结设置、优化器和学习率，不能单独归因于某一项改动。

两组最佳四类模型均有2,590,620个参数，权重约5.24 MiB；原始模型为2,624,080个参数，权重约5.35 MiB。训练日志累计时间分别为39.71 s和27.30 s，不包含环境配置和数据准备。

### 图片处理速度

GPU上单张FP32处理：预热10次，对11张图片重复5遍，共55次；计时前后CUDA同步。

| 模型 | 平均耗时（ms/张） | 对应处理吞吐率（张/秒） |
| --- | ---: | ---: |
| 原始模型 | 4.68 | 213.45 |
| 方案A | 4.43 | 225.73 |
| 方案B | 4.29 | 233.27 |

计时包含预处理、推理和后处理，不含读取、绘框、保存、摄像头采集及显示。这些数值不是摄像头FPS；未做多次独立重复测试，不能据此认定方案B有稳定速度优势。

### 功能测试与局限

已验证图片输出、三组权重加载、缺失图片和权重的错误提示、灰色无目标图片返回0目标并保存，以及摄像头预览与Q/Esc正常退出。

检测质量仍有不足：远处目标漏检；杯子误分类为瓶子；同一目标出现重复框；部分框覆盖不完整。固定阈值下的测试TP/FP/FN总数及摄像头实际FPS尚未统计。

## 文件说明

- `desktop_detect.py`：命令行入口、训练及图片/摄像头检测。
- `dataset.py`：标签读取、坐标检查、数据统计。
- `modeling.py`：权重加载、设备选择、类别映射、统一预测设置。
- `evaluate.py`：COCO评价及CSV输出。
- `experiments/`：历史训练日志、曲线、配置和评价CSV。配置中的原机器绝对路径已改为相对路径以便展示；它们是历史记录，当前训练以CLI生成的运行时配置为准。
- `examples/`：自摄样例的三模型结果。

公开发布时整理了文档，并为训练入口新增方案参数和运行时路径配置；没有重新训练。历史实验方案A的原输出目录为desktop2，方案B为desktop_freeze。

## 参考资料

- [Ultralytics YOLO11](https://docs.ultralytics.com/models/yolo11/)
- [COCO数据集](https://cocodataset.org/)
- [COCO评价实现](https://github.com/cocodataset/cocoapi/blob/master/PythonAPI/pycocotools/cocoeval.py)
- [PyTorch](https://pytorch.org/)

第三方代码、模型和数据应遵循各自的许可与使用条件。
