# _base_/ua_detrac_data.py
DATA_ROOT = '/workspace/data/UA-DETRAC'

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
    batch_size=4, 
    num_workers=2,
    persistent_workers=True,
    dataset=dict(
        type=dataset_type, data_root=DATA_ROOT, metainfo=metainfo,
        ann_file='coco_annotations/instances_train.json',
        data_prefix=dict(img='images/train/'), pipeline=train_pipeline))

val_dataloader = dict(
    batch_size=2, num_workers=1,
    dataset=dict(
        type=dataset_type, data_root=DATA_ROOT, metainfo=metainfo,
        ann_file='coco_annotations/instances_val.json',
        data_prefix=dict(img='images/val/'), pipeline=val_pipeline))

test_dataloader = dict(
    batch_size=2, num_workers=1,
    dataset=dict(
        type=dataset_type, data_root=DATA_ROOT, metainfo=metainfo,
        ann_file='coco_annotations/instances_test.json',
        data_prefix=dict(img='images/test/'), pipeline=test_pipeline))


# Evaluator List
val_evaluator = dict(type='CocoMetric', ann_file=DATA_ROOT + '/coco_annotations/instances_val.json', metric='bbox')
test_evaluator = val_evaluator