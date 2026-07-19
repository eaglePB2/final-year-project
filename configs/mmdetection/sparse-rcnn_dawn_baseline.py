_base_ = [
    './_base_/custom_model/cascade-rcnn.py',
    './_base_/datasets_config/dawn_data.py'
]

load_from = './work_dirs/sparse_rcnn_ua/best_coco_bbox_mAP_epoch_1.pth'

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=0.000025, weight_decay=0.0001),
    clip_grad=dict(max_norm=1, norm_type=2)
)

default_scope = 'mmdet'