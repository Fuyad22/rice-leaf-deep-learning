# Detection: YOLOv12, YOLO11 and RF-DETR

Classification answers *what disease*. Detection answers *what, where, and how many
lesions*, which is what a field app needs to show a farmer. This is the second half of
the project and needs boxes drawn around the lesions; the classification collections in
`../src/ricelab/data.py` have labels only, so they cannot train a detector.

## Licences, which decide what can ship

| model | licence | consequence |
|---|---|---|
| YOLOv12, YOLO11 (Ultralytics) | **AGPL-3.0** | fine for coursework and research; publishing an app built on it obliges you to publish your own source under the same licence |
| RF-DETR (nano to large) | **Apache-2.0** | no such obligation, so this is the one to ship |

Report the comparison across all three. Ship the Apache-2.0 one.

## Data layout

Ultralytics expects:

```
dataset/
├── data.yaml
├── train/images/*.jpg   train/labels/*.txt
├── valid/images/*.jpg   valid/labels/*.txt
└── test/images/*.jpg    test/labels/*.txt
```

Each label file holds one line per lesion: `class_id cx cy w h`, all normalised 0..1.
`data.yaml.example` in this folder is a filled-in template.

**Split the same way as the classifier**: by photo group and by collection, never at
random. A detector trained and tested on frames from one video will report a number
that collapses in the field.

## Training

```bash
pip install ultralytics                 # AGPL-3.0
yolo detect train model=yolo12n.pt data=detection/data.yaml epochs=80 imgsz=640 batch=16 seed=7
yolo detect train model=yolo11n.pt data=detection/data.yaml epochs=80 imgsz=640 batch=16 seed=7
```

```bash
pip install rfdetr                      # Apache-2.0
python -c "from rfdetr import RFDETRNano; RFDETRNano().train(dataset_dir='dataset', epochs=80, batch_size=8)"
```

## Reporting

Compare on the **same** held-out split: mAP50, mAP50-95, precision, recall, and
milliseconds per image on the hardware you would actually deploy to. A model that is two
points better and four times slower is not better for a phone.
