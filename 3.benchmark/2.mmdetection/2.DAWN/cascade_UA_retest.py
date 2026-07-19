# 1. 继承基准配置
_base_ = [
    'mmdet::cascade_rcnn/cascade-rcnn_r50_fpn_1x_coco.py',
]

# 2. 覆盖基础路径变量，摧毁底层默认的 'data/coco/' 路径
data_root = r"C:\Users\Ho Yi En\Desktop\Final Year Project\datasets\UA-DETRAC"
DATA_ROOT = data_root 

dataset_type = 'CocoDataset'
metainfo = dict(classes=('bus', 'car', 'truck', 'van'))
num_classes = 4

# 3. 显式覆盖 Cascade R-CNN 的 3 个级联头结构
model = dict(
    roi_head=dict(
        bbox_head=[
            dict(
                type='Shared2FCBBoxHead',
                in_channels=256,
                fc_out_channels=1024,
                roi_feat_size=7,
                num_classes=num_classes,    # 第 1 级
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
                num_classes=num_classes,    # 第 2 级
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
                num_classes=num_classes,    # 第 3 级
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

# 5. 测试数据加载器 (加入 _delete_=True 阻断深层合并污染)
test_dataloader = dict(
    _delete_=True,
    batch_size=2,        
    num_workers=0,
    dataset=dict(
        type=dataset_type,
        data_root=DATA_ROOT,
        metainfo=metainfo,
        ann_file='coco_annotations/instances_test.json',
        data_prefix=dict(img='images/test/'),
        test_mode=True,
        pipeline=test_pipeline))

# 6. 测试评测器 (必须坚决指向测试集 JSON)
test_evaluator = dict(
    _delete_=True,
    type='CocoMetric', 
    ann_file=DATA_ROOT + '/coco_annotations/instances_test.json', 
    metric='bbox',
    format_only=False
)

# 7. 激活测试循环
test_cfg = dict(type='TestLoop')