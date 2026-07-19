# 继承基准配置 (这里使用的是经典的 R-50 FPN)
_base_ = [
    'mmdet::_base_/models/faster-rcnn_r50_fpn.py',
    'mmdet::_base_/default_runtime.py'
]

# 覆盖必要的参数以适应你的硬件
DATA_ROOT = r"C:\Users\Ho Yi En\Desktop\Final Year Project\datasets\UA-DETRAC" # 【重要】改为你的绝对路径

dataset_type = 'CocoDataset' # 明确指定使用 COCO 格式
metainfo = dict(classes=('bus', 'car', 'truck', 'van'))

model = dict(
    roi_head=dict(
        bbox_head=dict(num_classes=4)
    )
)

test_pipeline = [
    dict(type='LoadImageFromFile'),
    # 验证集也必须统一尺寸，否则会报错
    dict(type='Resize', scale=(640, 640), keep_ratio=True),
    dict(type='Pad', size=(640, 640), pad_val=dict(img=(114, 114, 114))),
    dict(type='LoadAnnotations', with_bbox=True),
    dict(type='PackDetInputs', meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor', 'pad_param'))
]

test_dataloader = dict(
    batch_size=2,        # 验证集 batch 更小，保显存
    num_workers=0,
    dataset=dict(
        type=dataset_type,
        data_root=DATA_ROOT,
        metainfo=metainfo,
        ann_file='coco_annotations/instances_test.json',
        data_prefix=dict(img='images/test/'),
        pipeline=test_pipeline))

test_evaluator = dict(type='CocoMetric', ann_file=DATA_ROOT + '/coco_annotations/instances_test.json', metric='bbox')

test_cfg = dict(type='TestLoop')