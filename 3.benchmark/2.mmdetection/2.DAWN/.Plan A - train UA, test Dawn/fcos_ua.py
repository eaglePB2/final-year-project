# 1. 继承完整的 FCOS 顶层配置
_base_ = [
    'mmdet::fcos/fcos_r50-caffe_fpn_gn-head_1x_coco.py'
]

# 2. 指定你下载或训练好的权重
load_from = 'https://download.openmmlab.com/mmdetection/v2.0/fcos/fcos_r50_caffe_fpn_gn-head_1x_coco/fcos_r50_caffe_fpn_gn-head_1x_coco-821213aa.pth'

# 3. 全局路径与类别元信息
DATA_ROOT = r"C:\Users\Ho Yi En\Desktop\Final Year Project\datasets\dawn" 
dataset_type = 'CocoDataset' 
metainfo = dict(classes=('bus', 'car', 'truck', 'van'))

# 4. 精准覆盖单阶段模型的类别数 (这是你写对的地方)
model = dict(
    bbox_head=dict(
        num_classes=4  
    )
)

# 5. 纯粹的测试数据流水线
test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='Resize', scale=(640, 640), keep_ratio=True), 
    dict(type='Pad', size=(640, 640), pad_val=dict(img=(114, 114, 114))),
    dict(type='LoadAnnotations', with_bbox=True), 
    dict(
        type='PackDetInputs', 
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor', 'pad_param'))
]

# 6. 测试数据加载器
test_dataloader = dict(
    batch_size=2,        # 显存足够的话，单阶段模型测试时 batch_size 可以适当开大，比如 4 或 8
    num_workers=0,       # Windows 保命设置
    persistent_workers=False,
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=DATA_ROOT,
        metainfo=metainfo,
        ann_file='coco_annotations/dawn_test_coco.json',
        data_prefix=dict(img='images/'),
        test_mode=True,
        pipeline=test_pipeline
    )
)

# 7. 测试评测器
test_evaluator = dict(
    type='CocoMetric', 
    ann_file=DATA_ROOT + '/coco_annotations/dawn_test_coco.json', 
    metric='bbox',
    format_only=False
)

# 8. 激活测试循环
test_cfg = dict(type='TestLoop')