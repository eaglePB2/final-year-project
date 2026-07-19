_base_ = [
    './_base_/custom_model/cascade-rcnn.py',
    './_base_/datasets_config/ua_detrac_data.py'
]

load_from = 'https://download.openmmlab.com/mmdetection/v2.0/cascade_rcnn/cascade_mask_rcnn_r50_fpn_1x_coco/cascade_mask_rcnn_r50_fpn_1x_coco_20200203-9d4dcb24.pth'

optim_wrapper = dict(
    optimizer=dict(type='SGD', lr=0.0025, momentum=0.9, weight_decay=0.0001))

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook', 
        interval=1,            
        save_best='auto',      
        max_keep_ckpts=3       
    )
)