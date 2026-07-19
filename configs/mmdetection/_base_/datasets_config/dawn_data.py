# _base_/dawn_data.py

import sys
from pathlib import Path

# 动态寻找项目根目录并导入 config
sys.path.append(str(Path(__file__).resolve().parents[3])) 
from config import DAWN_DIR

# 将获取到的绝对路径转为字符串给 MMDetection 使用
DATA_ROOT = str(DAWN_DIR)

dataset_type = 'CocoDataset'
metainfo = dict(classes=('bus', 'car', 'truck', 'van'))

# Pipeline list
train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(640, 640), keep_ratio=True), 
    dict(type='Pad', size=(640, 640), pad_val=dict(img=(114, 114, 114))),
    dict(type='PackDetInputs')
]

val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='Resize', scale=(640, 640), keep_ratio=True),
    dict(type='Pad', size=(640, 640), pad_val=dict(img=(114, 114, 114))),
    dict(type='PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor', 'pad_param'))
]

test_pipeline = val_pipeline.copy() # val == test config


# DataLoaders List
train_dataloader = dict(
    batch_size=2, num_workers=1,
    dataset=dict(
        type=dataset_type, data_root=DATA_ROOT, metainfo=metainfo,
        ann_file='coco_annotations/dawn_train_coco.json',
        data_prefix=dict(img='images/train/'), pipeline=train_pipeline))

val_dataloader = dict(
    batch_size=2, num_workers=1,
    dataset=dict(
        type=dataset_type, data_root=DATA_ROOT, metainfo=metainfo,
        ann_file='coco_annotations/dawn_test_coco.json',
        data_prefix=dict(img='images/val/'), pipeline=val_pipeline))


# Evaluator List
val_evaluator = dict(type='CocoMetric', ann_file=DATA_ROOT + '/coco_annotations/dawn_test_coco.json', metric='bbox')