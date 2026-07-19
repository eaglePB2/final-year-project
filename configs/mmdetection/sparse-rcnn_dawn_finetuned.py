_base_ = [
    './_base_/custom_model/sparse-rcnn.py',
    './_base_/datasets_config/dawn_data.py'
]

load_from = '/workspace/outputs/mmdetection/sparse-rcnn_ua_baseline/best_coco_bbox_mAP_epoch_1.pth'

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=10, val_interval=1)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

# 优化器设置（根据基准 review 修改）
optim_wrapper = dict(
    optimizer=dict(type='AdamW', lr=0.000025, weight_decay=0.0001),
    clip_grad=dict(max_norm=1.0, norm_type=2)
)

param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=500),
    dict(type='MultiStepLR', begin=0, end=10, by_epoch=True, milestones=[7, 9], gamma=0.1)
]

default_hooks = dict(
    checkpoint=dict(
        type='CheckpointHook', 
        interval=1,            
        save_best='auto',      
        max_keep_ckpts=3       
    )
)

default_scope = 'mmdet'