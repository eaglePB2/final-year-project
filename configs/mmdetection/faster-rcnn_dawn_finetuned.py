# 继承基准配置 (这里使用的是经典的 R-50 FPN)
_base_ = [
    'mmdet::_base_/models/faster-rcnn_r50_fpn.py',
    'mmdet::_base_/default_runtime.py'
]

load_from = 'best_model/faster_rcnn_best.pth'

# 覆盖必要的参数以适应你的硬件
DATA_ROOT = r"C:\Users\Ho Yi En\Desktop\Final Year Project\datasets\dawn_finetune" # 【重要】改为你的绝对路径

dataset_type = 'CocoDataset' # 明确指定使用 COCO 格式
metainfo = dict(classes=('bus', 'car', 'truck', 'van'))

model = dict(
    roi_head=dict(
        bbox_head=dict(num_classes=4)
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
    # 验证集也必须统一尺寸，否则会报错
    dict(type='Resize', scale=(640, 640), keep_ratio=True),
    dict(type='Pad', size=(640, 640), pad_val=dict(img=(114, 114, 114))),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor', 'pad_param'))
]

train_cfg = dict(type='EpochBasedTrainLoop', max_epochs=10, val_interval=1) # 最多跑10轮，每轮都验证
val_cfg = dict(type='ValLoop')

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
    optimizer=dict(type='SGD', lr=0.02, momentum=0.9, weight_decay=0.0001))

param_scheduler = [
    dict(type='LinearLR', start_factor=0.001, by_epoch=False, begin=0, end=500),
    dict(type='MultiStepLR', begin=0, end=10, by_epoch=True, milestones=[7, 9], gamma=0.1)
]

val_evaluator = dict(type='CocoMetric', ann_file=DATA_ROOT + '/coco_annotations/dawn_test_coco.json', metric='bbox')

