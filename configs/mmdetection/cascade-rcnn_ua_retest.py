# cascade-rcnn_ua_retest.py
_base_ = [
    './_base_/custom_model/cascade-rcnn.py',
    './_base_/datasets_config/ua_detrac_data.py',
]

load_from = '/workspace/outputs/mmdetection/cascade-rcnn_dawn_finetuned/best_coco_bbox_mAP_epoch_1.pth'

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(640, 640), keep_ratio=True), 
    dict(type='Pad', size=(640, 640), pad_val=dict(img=(114, 114, 114))),
    dict(type='LoadAnnotations', with_bbox=True), 
    dict(type='PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor', 'pad_param'))
]