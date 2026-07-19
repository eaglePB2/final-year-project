# sparse-rcnn_ua_retest.py
_base_ = [
    './_base_/custom_model/sparse-rcnn.py',
    './_base_/datasets_config/ua_detrac_data.py',
]

load_from = '/workspace/outputs/mmdetection/sparse-rcnn_dawn_finetuned/best_coco_bbox_mAP_epoch_1.pth'

train_dataloader = None
train_cfg = None
optim_wrapper = None
val_dataloader = None
val_cfg = None
val_evaluator = None

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(640, 640), keep_ratio=True), # 必须与训练时的尺度一致
    dict(type='Pad', size=(640, 640), pad_val=dict(img=(114, 114, 114))),
    dict(type='LoadAnnotations', with_bbox=True), # 测试集一般需要标注来计算 mAP
    dict(type='PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor', 'pad_param'))
]

test_cfg = dict(type='TestLoop')
default_scope = 'mmdet'