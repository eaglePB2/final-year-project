import sys
import os

sys.path.append(os.path.abspath(os.path.dirname(__name__)))

# cascade-rcnn_ua_retest.py
_base_ = [
    './_base_/custom_model/cascade-rcnn.py',
    './_base_/datasets/ua_detrac_data.py',
]

# 4. 纯粹的测试流水线
test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(640, 640), keep_ratio=True), 
    dict(type='Pad', size=(640, 640), pad_val=dict(img=(114, 114, 114))),
    dict(type='LoadAnnotations', with_bbox=True), 
    dict(
        type='PackDetInputs', 
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor', 'pad_param'))
]