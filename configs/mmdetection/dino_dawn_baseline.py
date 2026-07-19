_base_ = [
    './_base_/custom_model/dino.py',
    './_base_/datasets_config/dawn_data.py'
]

load_from = '/workspace/outputs/mmdetection/dino_dawn_baseline/best_coco_bbox_mAP_epoch_1.pth'

model = dict(
    bbox_head=dict(num_classes=4)
)

optim_wrapper = dict(
    type='OptimWrapper',
    optimizer=dict(type='AdamW', lr=0.0000125, weight_decay=0.0001),
    clip_grad=dict(max_norm=0.1, norm_type=2),
    paramwise_cfg=dict(custom_keys={'backbone': dict(lr_mult=0.1)})
)

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=50, val_interval=5)


param_scheduler = [
    dict(
        type='MultiStepLR',
        begin=0,
        end=50,            
        by_epoch=True,
        milestones=[40],    
        gamma=0.1)
]

# resume = True