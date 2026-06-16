# Object Detection Pipeline - FCOS Anchor-Free Detector

Repository: [https://github.com/HgNam123456/xla_ck](https://github.com/HgNam123456/xla_ck)

README này mô tả pipeline huấn luyện và suy luận của mô hình object detection. Mục tiêu của pipeline là phát hiện 5 lớp đối tượng:

```text
person, car, dog, cat, chair
```

Hệ thống được viết bằng PyTorch/torchvision ở mức module thấp. Code không dùng sẵn một framework detection hoàn chỉnh như YOLO, Detectron2, MMDetection, torchvision Faster R-CNN hay torchvision SSD. Ý tưởng chính là tự xây một detector kiểu FCOS: mô hình không dùng anchor box, mà cho từng điểm trên feature map dự đoán trực tiếp lớp đối tượng, bounding box, và độ tin cậy centerness.

## Cài Đặt Môi Trường

```bash
git clone https://github.com/HgNam123456/xla_ck.git
cd xla_ck
pip install -r requirements.txt
```

Trọng số `models/best.pth` (~150 MB) **không bắt buộc tải thủ công**. Khi chạy `predict.py`, nếu chưa có checkpoint thì script sẽ tự tải từ GitHub.

Nếu muốn clone kèm weight bằng Git LFS:

```bash
git lfs install
git clone https://github.com/HgNam123456/xla_ck.git
cd xla_ck
git lfs pull
pip install -r requirements.txt
```

Đặt thư mục dữ liệu `public/` cạnh code (do hệ thống chấm cung cấp, không nộp trong repo):

```text
xla_ck/
├── public/
│   ├── annotations/
│   ├── train/images/
│   └── val/images/
├── models/
├── train.py
└── predict.py
```

## Tóm Tắt Pipeline

Luồng xử lý đầy đủ:

```text
Annotation JSON + Image Folder
        |
        v
DetectionDataset
        |
        v
Augmentation + Resize + Normalize
        |
        v
Backbone pretrained ImageNet
        |
        v
Feature Pyramid Network
        |
        v
FCOS Head: class logits + box distances + centerness
        |
        v
FCOS target assignment
        |
        v
Focal loss + GIoU loss + centerness loss
        |
        v
Validation mAP@0.5 after each epoch
        |
        v
Save best checkpoint
        |
        v
Tune confidence threshold + NMS IoU
        |
        v
Predict test images
        |
        v
Prediction JSON
        |
        v
Submission CSV
```

Pipeline này được thiết kế theo hướng thực dụng:

- dùng pretrained backbone để tận dụng feature thị giác có sẵn từ ImageNet,
- dùng FPN để xử lý vật thể nhỏ, vừa và lớn ở nhiều scale,
- dùng FCOS anchor-free để tránh phải thiết kế anchor ratio/anchor size thủ công,
- dùng focal loss để xử lý mất cân bằng foreground/background,
- dùng centerness để giảm điểm các box dự đoán từ vị trí lệch tâm,
- tune threshold cuối training để tối ưu trực tiếp theo validation mAP@0.5.

## Cấu Trúc Code

```text
my_submission/
|-- models/
|   |-- backbone.py
|   |-- fpn.py
|   |-- heads.py
|   |-- fcos.py
|   `-- best.pth
|-- utils/
|   |-- dataset.py
|   |-- transforms.py
|   |-- losses.py
|   |-- box_ops.py
|   |-- nms.py
|   |-- metrics.py
|   `-- misc.py
|-- train.py
|-- predict.py
|-- requirements.txt
`-- README.md
```

Vai trò từng phần:

- `train.py`: điều khiển toàn bộ quá trình train, validate, save checkpoint và tune threshold.
- `predict.py`: load checkpoint, chạy inference trên một thư mục ảnh, xuất prediction JSON.
- `models/backbone.py`: tạo ConvNeXt-Tiny hoặc ResNet50 pretrained backbone.
- `models/fpn.py`: gom feature nhiều tầng thành feature pyramid.
- `models/heads.py`: các nhánh dự đoán class, box và centerness.
- `models/fcos.py`: wrapper nối backbone, FPN và head.
- `utils/dataset.py`: đọc annotation JSON và ảnh.
- `utils/transforms.py`: augmentation, resize, normalize.
- `utils/losses.py`: tạo target FCOS và tính loss.
- `utils/nms.py`: non-maximum suppression theo từng class.
- `utils/metrics.py`: evaluator mAP@0.5 nội bộ nếu không có evaluator ngoài.
- `utils/misc.py`: danh sách class, JSON helper, EMA, seed, helper đánh giá.

## Dữ Liệu Đầu Vào

Dataset được đọc bởi `DetectionDataset` trong `utils/dataset.py`.

Annotation JSON cần có:

```json
{
  "classes": ["person", "car", "dog", "cat", "chair"],
  "images": [
    {
      "id": "img_001.jpg",
      "file_name": "img_001.jpg"
    }
  ],
  "annotations": [
    {
      "image_id": "img_001.jpg",
      "class": "person",
      "bbox": [50, 80, 200, 320]
    }
  ]
}
```

Bounding box dùng format:

```text
[x_min, y_min, x_max, y_max]
```

Khi load dữ liệu, pipeline làm các bước:

1. Đọc danh sách class từ JSON, nếu không có thì dùng class cố định trong `utils/misc.py`.
2. Tạo map `class_name -> class_id`.
3. Gom annotation theo `image_id`.
4. Mở ảnh tương ứng trong `image_dir`.
5. Đọc tất cả box của ảnh đó.
6. Bỏ annotation có class lạ hoặc bbox không hợp lệ.
7. Clip box vào biên ảnh.
8. Loại box quá nhỏ.
9. Trả về tensor ảnh và target gồm `boxes`, `labels`, `image_id`, `orig_size`.

Điểm quan trọng: ảnh không có object vẫn được giữ lại. Với object detection, các ảnh này vẫn hữu ích vì chúng cung cấp negative samples cho classification branch.

## Preprocessing Và Augmentation

Augmentation nằm trong `utils/transforms.py`.

Với training, pipeline áp dụng:

```text
PIL image + boxes
    |
    |-- random horizontal flip
    |-- color jitter: brightness, contrast, saturation
    |-- random scale 0.7 -> 1.3
    |-- safe random crop
    |-- random translation
    |-- occasional grayscale
    |-- occasional Gaussian blur
    |
    v
resize về hình vuông img_size x img_size
    |
    v
clip boxes + remove tiny boxes
    |
    v
to tensor + ImageNet normalization
```

Lý do dùng các augmentation này:

- horizontal flip giúp model không phụ thuộc hướng trái/phải của object,
- color jitter giúp model ổn định hơn với ánh sáng và màu sắc khác nhau,
- random scale giúp học tốt object ở nhiều kích thước,
- safe random crop mô phỏng trường hợp object bị crop một phần nhưng tránh làm mất toàn bộ object,
- random translation giúp model bớt nhạy với vị trí tuyệt đối trong ảnh,
- grayscale và blur nhẹ giúp tăng khả năng tổng quát khi ảnh bị nhiễu hoặc thiếu chi tiết.

Với validation và inference, pipeline không dùng augmentation ngẫu nhiên. Ảnh chỉ được resize về `img_size`, chuyển sang tensor và normalize bằng ImageNet mean/std:

```text
mean = [0.485, 0.456, 0.406]
std  = [0.229, 0.224, 0.225]
```

## Ý Tưởng Mô Hình

Mô hình là FCOS-style detector:

```text
Input image
    |
    v
Backbone pretrained
    |
    v
C3, C4, C5 feature maps
    |
    v
FPN
    |
    v
P3, P4, P5, P6
    |
    v
FCOS head trên từng pyramid level
```

### Backbone

`models/backbone.py` thử dùng ConvNeXt-Tiny pretrained trước. Nếu không dùng được, code fallback sang ResNet50 pretrained.

ConvNeXt-Tiny trả về ba feature map sâu dần:

```text
C3: 192 channels
C4: 384 channels
C5: 768 channels
```

ResNet50 fallback trả về:

```text
C3: 512 channels
C4: 1024 channels
C5: 2048 channels
```

Lý do dùng pretrained backbone: dataset detection thường không đủ lớn để học feature thị giác từ đầu. Backbone pretrained đã học edge, texture, shape và object-level patterns, nên training hội tụ nhanh hơn và ổn định hơn.

### Feature Pyramid Network

`models/fpn.py` chuyển các feature từ backbone về cùng 256 channels, rồi trộn thông tin top-down:

```text
C5 -> P5
C4 + upsample(P5) -> P4
C3 + upsample(P4) -> P3
P6 = stride-2 conv(P5)
```

FPN cần thiết vì object trong ảnh có scale khác nhau:

- object nhỏ cần feature map phân giải cao,
- object lớn cần feature map sâu hơn và receptive field lớn hơn.

Pipeline dùng 4 pyramid levels:

```text
P3: stride 8
P4: stride 16
P5: stride 32
P6: stride 64
```

### FCOS Head

`models/heads.py` có ba nhánh:

```text
classification tower -> class logits
box tower            -> l, t, r, b distances
centerness tower     -> centerness logit
```

Mỗi tower gồm nhiều block:

```text
Conv2d -> GroupNorm -> ReLU
```

Classification và centerness tower có Dropout2d nhẹ để giảm overfit. Classification bias được khởi tạo theo prior object probability thấp, giúp training đầu kỳ ổn định hơn vì phần lớn điểm trên feature map là background.

## FCOS Target Assignment

Đây là phần quan trọng nhất của pipeline.

Với mỗi điểm trên feature map, FCOS coi điểm đó là một vị trí ứng viên để dự đoán object. Nếu điểm đó phù hợp với một ground-truth box, nó trở thành positive sample. Nếu không, nó là background.

Với một điểm `(x, y)` và một box `[x1, y1, x2, y2]`, target regression là:

```text
l = x - x1
t = y - y1
r = x2 - x
b = y2 - y
```

Điểm được coi là nằm trong box nếu:

```text
min(l, t, r, b) > 0
```

Nhưng chỉ nằm trong box là chưa đủ. Pipeline còn dùng center sampling. Điểm positive phải nằm gần tâm object để tránh học từ các vị trí quá sát mép box.

Scale assignment:

```text
P3: 0   <= max(l,t,r,b) <= 96
P4: 96  <= max(l,t,r,b) <= 192
P5: 192 <= max(l,t,r,b) <= 384
P6: 384 <= max(l,t,r,b)
```

Nếu một điểm match nhiều object, pipeline chọn object có area nhỏ nhất. Cách này giúp object nhỏ không bị object lớn đè mất target.

## Centerness

Centerness là một score phụ để đánh giá điểm đó có nằm gần trung tâm object hay không.

Với target distances `(l, t, r, b)`, centerness được tính theo ý tưởng:

```text
sqrt(
  min(l, r) / max(l, r)
  *
  min(t, b) / max(t, b)
)
```

Nếu điểm nằm gần tâm box, các cặp trái/phải và trên/dưới cân bằng, centerness gần 1. Nếu điểm nằm sát mép box, centerness thấp. Khi inference, score cuối cùng là:

```text
final_score = sigmoid(class_logit) * sigmoid(centerness_logit)
```

Điều này giúp giảm false positive từ các box có classification score cao nhưng vị trí dự đoán không tốt.

## Loss Function

Loss tổng:

```text
total_loss = cls_loss + 2.0 * box_loss + centerness_loss
```

Trong đó:

- `cls_loss`: sigmoid focal loss,
- `box_loss`: GIoU loss,
- `centerness_loss`: binary cross entropy with logits.

### Classification Loss

Object detection có số background points lớn hơn rất nhiều so với positive points. Nếu dùng BCE thường, model dễ bị background chi phối. Vì vậy pipeline dùng focal loss:

```text
alpha = 0.25
gamma = 2.0
```

Focal loss giảm trọng số của các ví dụ dễ và tập trung hơn vào positive hoặc hard negative.

### Box Loss

Regression head dự đoán `l, t, r, b`. Code decode các distances này thành box rồi tính GIoU với ground-truth box.

GIoU tốt hơn L1 thuần vì nó trực tiếp tối ưu mức độ overlap giữa predicted box và ground-truth box.

### Centerness Loss

Centerness dùng BCEWithLogitsLoss. Nhánh này học score chất lượng vị trí. Khi inference, centerness nhân với class probability để tạo score cuối.

## Training Loop

Training nằm trong `train.py`.

Luồng một epoch:

```text
for images, targets in train_loader:
    move images/targets to device
    forward model
    assign FCOS targets
    compute classification, box, centerness loss
    backward with AMP if enabled
    gradient clipping
    optimizer step
    scheduler step
    update EMA model
```

Các lựa chọn chính:

```text
optimizer: AdamW
lr head/FPN: 1e-4
lr backbone: 1e-5
weight decay: 1e-4
scheduler: CosineAnnealingLR stepped per batch
gradient clipping: max norm 5.0
seed: 42
```

Backbone được freeze trong 3 epoch đầu:

```text
epoch 1-3: train FPN + detection head
epoch 4+: unfreeze backbone and fine-tune all modules
```

Lý do freeze ban đầu: detection head mới khởi tạo ngẫu nhiên, nếu cập nhật backbone quá sớm thì pretrained features có thể bị phá khi loss còn nhiễu. Sau vài epoch, head đã học tín hiệu cơ bản, lúc đó fine-tune backbone sẽ ổn định hơn.

EMA được bật mặc định:

```text
ema_decay = 0.999
```

EMA giữ một bản trung bình trượt của weights. Bản này thường ổn định hơn weights cuối batch, nên được dùng để validation và save best checkpoint.

## Validation Và Checkpoint

Sau mỗi epoch:

1. Tính validation loss.
2. Chạy inference trên validation set.
3. Lưu `val_predictions.json`.
4. Đánh giá mAP@0.5.
5. Nếu mAP tốt hơn best hiện tại, lưu `models/best.pth`.

Checkpoint chứa:

```python
{
    "model": state_dict,
    "classes": CLASSES,
    "img_size": args.img_size,
    "backbone": backbone_name
}
```

Metric chính là mAP@0.5. Nếu có evaluator ngoài ở `public/tools/evaluate_predictions.py`, code sẽ dùng evaluator đó. Nếu không có, code dùng evaluator nội bộ trong `utils/metrics.py`.

Evaluator nội bộ làm theo logic:

1. Gom ground truth theo từng class.
2. Gom prediction theo từng class.
3. Sort prediction theo confidence giảm dần.
4. Với từng prediction, match ground truth cùng ảnh bằng IoU.
5. IoU >= 0.5 và ground truth chưa match thì là true positive.
6. Ngược lại là false positive.
7. Tính precision/recall và AP từng class.
8. Lấy mean AP trên các class.

Early stopping dùng `patience=8` mặc định. Nếu validation mAP không cải thiện trong 8 epoch liên tiếp, training dừng.

## Threshold Tuning

Sau training, code reload `models/best.pth` và tìm bộ tham số inference tốt nhất trên validation set.

Search space:

```text
confidence threshold: 0.05, 0.10, 0.15, 0.20, 0.25, 0.30
NMS IoU threshold:    0.45, 0.50, 0.55, 0.60
```

Mỗi cặp `(conf, nms_iou)` được dùng để predict validation set và tính mAP@0.5. Cặp tốt nhất được lưu vào:

```text
models/best_config.json
```

Ví dụ:

```json
{
  "conf_threshold": 0.05,
  "nms_iou": 0.5,
  "map50": 0.829406
}
```

Điểm này quan trọng vì threshold ảnh hưởng trực tiếp đến precision/recall:

- threshold quá cao: bỏ sót object, recall thấp,
- threshold quá thấp: nhiều false positive, precision thấp,
- NMS IoU quá thấp: dễ xóa nhầm các object gần nhau,
- NMS IoU quá cao: dễ giữ nhiều box trùng nhau.

## Inference Pipeline

Inference nằm trong `predict.py`.

Luồng cho một ảnh:

```text
PIL image
    |
    v
resize to img_size x img_size
    |
    v
to tensor + normalize
    |
    v
model forward
    |
    v
flatten predictions from P3/P4/P5/P6
    |
    v
score = sigmoid(class) * sigmoid(centerness)
    |
    v
filter by confidence threshold
    |
    v
keep top-k candidates
    |
    v
decode l,t,r,b distances to boxes
    |
    v
clip boxes to resized image
    |
    v
remove tiny boxes
    |
    v
class-aware NMS
    |
    v
scale boxes back to original image size
```

Nếu dùng `--tta`, pipeline chạy thêm ảnh lật ngang:

```text
original image -> predictions A
flipped image  -> predictions B
unflip boxes B
merge A + B
class-aware NMS
```

TTA giúp tăng ổn định prediction, đặc biệt với object có hình dạng đối xứng hoặc khi model hơi nhạy với hướng ảnh. Đổi lại inference sẽ chậm hơn khoảng 2 lần.

## Class-Aware NMS

NMS nằm trong `utils/nms.py`.

Pipeline không chạy NMS chung cho tất cả class. Thay vào đó, NMS được chạy riêng theo từng class:

```text
for each class:
    sort boxes by confidence
    keep highest score box
    remove boxes with IoU > threshold
    repeat
merge kept boxes from all classes
sort by score
keep max detections
```

Cách này tránh trường hợp box của class này xóa nhầm box của class khác.

## Output Prediction JSON

`predict.py` ghi output dạng:

```json
[
  {
    "image_id": "img_001.jpg",
    "boxes": [
      {
        "class": "person",
        "confidence": 0.91,
        "bbox": [48.0, 72.0, 210.0, 356.0]
      }
    ]
  }
]
```

Mỗi ảnh trong `--image_dir` sẽ có đúng một entry trong JSON. Nếu ảnh không có detection:

```json
{
  "image_id": "img_empty.jpg",
  "boxes": []
}
```

Đây là điểm rất quan trọng khi tạo submission: số entry trong prediction phải bằng số ảnh test.

## Convert JSON Sang CSV

Một số hệ thống chấm yêu cầu CSV với format:

```text
image_id,bounding_boxes
```

Trong đó `bounding_boxes` là một JSON string:

```json
[
  {
    "x_min": 48.0,
    "y_min": 72.0,
    "x_max": 210.0,
    "y_max": 356.0,
    "class": "person",
    "confidence": 0.91
  }
]
```

Nếu có script convert do bộ dữ liệu cung cấp, dùng script đó để tránh sai format. Ví dụ:

```bash
python ./my_submission/datasets/tools/convert.py \
  --input ./test_predictions.json \
  --output ./test_predictions.csv \
  --classes ./my_submission/datasets/classes.json
```

Nếu script nằm ở đường dẫn khác, giữ nguyên ý tưởng tham số:

```text
--input: prediction JSON từ predict.py
--output: file CSV cần nộp
--classes: classes.json
```

## Lệnh Chạy Train

Chạy từ thư mục gốc repo:

```bash
python train.py \
  --train_data ./public/annotations/train.json \
  --val_data ./public/annotations/val.json \
  --image_dir ./public/train/images \
  --val_image_dir ./public/val/images \
  --checkpoint_dir ./models/ \
  --epochs 50 \
  --batch_size 2 \
  --img_size 512 \
  --amp
```

Nếu thiếu VRAM:

```bash
python train.py \
  --train_data ./public/annotations/train.json \
  --val_data ./public/annotations/val.json \
  --image_dir ./public/train/images \
  --val_image_dir ./public/val/images \
  --checkpoint_dir ./models/ \
  --epochs 50 \
  --batch_size 1 \
  --img_size 448 \
  --amp
```

## Lệnh Chạy Predict

Checkpoint mặc định: `./models/best.pth`. Nếu chưa có, `predict.py` tự tải từ GitHub.

```bash
python predict.py \
  --image_dir /path/to/images \
  --output predictions.json
```

Với validation set:

```bash
python predict.py \
  --image_dir ./public/val/images \
  --output val_predictions.json \
  --tta
```

Nếu muốn override threshold thủ công:

```bash
python predict.py \
  --image_dir ./public/val/images \
  --output val_predictions.json \
  --conf 0.05 \
  --nms_iou 0.5 \
  --tta
```

Mặc định, `predict.py` sẽ tự đọc `best_config.json` nếu file đó nằm cùng thư mục với checkpoint:

```text
my_submission/models/best.pth
my_submission/models/best_config.json
```

## Kiểm Tra Trước Khi Nộp

Trước khi nộp CSV, cần kiểm tra:

```text
1. Đã predict đúng thư mục test đầy đủ chưa?
2. Số dòng CSV có bằng số ảnh test không?
3. Header CSV có đúng là image_id,bounding_boxes không?
4. bounding_boxes có phải JSON string hợp lệ không?
5. class name có đúng một trong person/car/dog/cat/chair không?
6. confidence nằm trong [0, 1] không?
7. box có x_min < x_max và y_min < y_max không?
```

Lỗi thường gặp nhất là predict nhầm một thư mục test nhỏ hơn. Khi đó CSV vẫn tạo được nhưng số dòng bị thiếu. Vì `predict.py` tạo một entry cho mỗi file ảnh trong `--image_dir`, row count của CSV phụ thuộc trực tiếp vào thư mục ảnh đã dùng lúc predict.

Ví dụ trong workspace này, thư mục test đầy đủ là:

```text
./my_submission/datasets/test/images
```

Không nên dùng nhầm thư mục test khác nếu thư mục đó chỉ chứa một phần ảnh.

## Tại Sao Pipeline Này Hợp Lý

Pipeline này chọn FCOS thay vì anchor-based detector vì bài toán có ít class và cần một implementation gọn, kiểm soát được từng bước. Anchor-free giúp tránh phải tune anchor size, anchor ratio và matching rule phức tạp. FPN bù lại vấn đề scale của object. Focal loss xử lý mất cân bằng foreground/background. Centerness làm score dự đoán sát hơn với chất lượng localization. Cuối cùng, threshold tuning trên validation giúp lựa chọn trade-off precision/recall phù hợp với metric mAP@0.5 thay vì dùng threshold mặc định.

Nói ngắn gọn, pipeline tối ưu theo hướng:

```text
pretrained visual features
+ multi-scale feature pyramid
+ anchor-free dense prediction
+ focal loss for imbalance
+ GIoU for localization
+ centerness for box quality
+ validation-based threshold tuning
```

Đây là một pipeline detection hoàn chỉnh, đủ rõ từng bước từ dữ liệu thô đến file prediction/submission.
