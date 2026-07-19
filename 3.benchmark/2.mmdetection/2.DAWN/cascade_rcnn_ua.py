# 继承基准配置 (这里使用的是经典的 R-50 FPN)
_base_ = [
    'mmdet::cascade_rcnn/cascade-rcnn_r50_fpn_1x_coco.py',
]

load_from = 'best_model/cascade_rcnn_best.pth'

# 覆盖必要的参数以适应你的硬件
data_root = r"C:\Users\Ho Yi En\Desktop\Final Year Project\datasets\dawn_finetune"
DATA_ROOT = data_root

dataset_type = 'CocoDataset' # 明确指定使用 COCO 格式
metainfo = dict(classes=('bus', 'car', 'truck', 'van'))

num_classes = 4  # UA-DETRAC 的 4 个类

model = dict(
    roi_head=dict(
        bbox_head=[
            dict(
                type='Shared2FCBBoxHead',
                in_channels=256,
                fc_out_channels=1024,
                roi_feat_size=7,
                num_classes=num_classes,    # <--- 必须修改！第 1 级
                bbox_coder=dict(
                    type='DeltaXYWHBBoxCoder',
                    target_means=[0., 0., 0., 0.],
                    target_stds=[0.1, 0.1, 0.2, 0.2]),
                reg_class_agnostic=True,
                loss_cls=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=False,
                    loss_weight=1.0),
                loss_bbox=dict(type='SmoothL1Loss', beta=1.0, loss_weight=1.0)),
            dict(
                type='Shared2FCBBoxHead',
                in_channels=256,
                fc_out_channels=1024,
                roi_feat_size=7,
                num_classes=num_classes,    # <--- 必须修改！第 2 级
                bbox_coder=dict(
                    type='DeltaXYWHBBoxCoder',
                    target_means=[0., 0., 0., 0.],
                    target_stds=[0.05, 0.05, 0.1, 0.1]),
                reg_class_agnostic=True,
                loss_cls=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=False,
                    loss_weight=1.0),
                loss_bbox=dict(type='SmoothL1Loss', beta=1.0, loss_weight=1.0)),
            dict(
                type='Shared2FCBBoxHead',
                in_channels=256,
                fc_out_channels=1024,
                roi_feat_size=7,
                num_classes=num_classes,    # <--- 必须修改！第 3 级
                bbox_coder=dict(
                    type='DeltaXYWHBBoxCoder',
                    target_means=[0., 0., 0., 0.],
                    target_stds=[0.033, 0.033, 0.067, 0.067]),
                reg_class_agnostic=True,
                loss_cls=dict(
                    type='CrossEntropyLoss',
                    use_sigmoid=False,
                    loss_weight=1.0),
                loss_bbox=dict(type='SmoothL1Loss', beta=1.0, loss_weight=1.0))
        ]
    )
)

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations', with_bbox=True),
    # 强制将所有图片 Resize 到统一大小，例如 640x640 或 800x800
    dict(type='Resize', scale=(640, 640), keep_ratio=True), 
    dict(type='Pad', size=(640, 640), pad_val=dict(img=(114, 114, 114))),
    dict(type='PackDetInputs')
]

val_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(640, 640), keep_ratio=True), # 必须与训练时的尺度一致
    dict(type='Pad', size=(640, 640), pad_val=dict(img=(114, 114, 114))),
    dict(type='LoadAnnotations', with_bbox=True), # 测试集一般需要标注来计算 mAP
    dict(type='PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor', 'pad_param'))
]

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=10, val_interval=1) # 最多跑10轮，每轮都验证

train_dataloader = dict(
    batch_size=2,        # 【保命设置】不要开 8，Cascade R-CNN 甚至可能要降到 2
    num_workers=1,       # 【绝对限制】Windows下设为 0，防止内存复制死机
    dataset=dict(
        type=dataset_type,
        data_root=DATA_ROOT,
        metainfo=metainfo,
        ann_file='coco_annotations/dawn_train_coco.json',
        data_prefix=dict(img='images/train/'),
        pipeline=train_pipeline))

val_dataloader = dict(
    batch_size=2,        # 验证集 batch 更小，保显存
    num_workers=1,
    dataset=dict(
        type=dataset_type,
        data_root=DATA_ROOT,
        metainfo=metainfo,
        ann_file='coco_annotations/dawn_test_coco.json',
        data_prefix=dict(img='images/test/'),
        pipeline=val_pipeline))

# 优化器设置（根据基准 review 修改）
optim_wrapper = dict(
    optimizer=dict(type='SGD', lr=0.001, momentum=0.9, weight_decay=0.0001) # 原来的 1/10 或更低
)

param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=500),
    dict(type='MultiStepLR', begin=0, end=10, by_epoch=True, milestones=[7, 9], gamma=0.1)
]



# ----------------- 评测器 -----------------
val_evaluator = dict(
    type='CocoMetric', 
    ann_file=DATA_ROOT + '/coco_annotations/dawn_test_coco.json', 
    metric='bbox')