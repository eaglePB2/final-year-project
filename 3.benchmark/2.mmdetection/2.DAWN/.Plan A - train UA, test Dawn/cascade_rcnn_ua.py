# 继承基准配置 (这里使用的是经典的 R-50 FPN)
_base_ = [
    'mmdet::cascade_rcnn/cascade-rcnn_r50_fpn_1x_coco.py'
]

# 覆盖必要的参数以适应你的硬件
DATA_ROOT = r"C:\Users\Ho Yi En\Desktop\Final Year Project\datasets\dawn" # 【重要】改为你的绝对路径

dataset_type = 'CocoDataset' # 明确指定使用 COCO 格式
metainfo = dict(classes=('bus', 'car', 'truck', 'van'))


# 必须显式覆盖 Cascade R-CNN 的 3 个级联头
model = dict(
    roi_head=dict(
        bbox_head=[
            dict(
                type='Shared2FCBBoxHead',
                num_classes=4), # 第 1 级
            dict(
                type='Shared2FCBBoxHead',
                num_classes=4), # 第 2 级
            dict(
                type='Shared2FCBBoxHead',
                num_classes=4)  # 第 3 级
        ]
    )
)

test_pipeline = [
    dict(type='LoadImageFromFile', backend_args=None),
    dict(type='Resize', scale=(1333, 800), keep_ratio=True),
    # 核心：PackDetInputs 是解决 KeyError: 'inputs' 的唯一功臣
    dict(type='LoadAnnotations', with_bbox=True),
    dict(
        type='PackDetInputs',
        meta_keys=('img_id', 'img_path', 'ori_shape', 'img_shape', 'scale_factor'))
]


test_dataloader = dict(
    batch_size=1,             # 每次测试一张图
    num_workers=2,            # 进程数，Windows下如果卡死可以改为 0
    persistent_workers=True,  # 提升数据加载效率 (若 num_workers=0 则需改为 False)
    drop_last=False,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        type=dataset_type,
        data_root=DATA_ROOT,
        metainfo=metainfo, 
        ann_file='coco_annotations/dawn_test_coco.json', 
        data_prefix=dict(img='images/'), 
        test_mode=True,
        pipeline=test_pipeline # <--- 强行注入输油管！
    )
)

# 4. 同理，重写 Evaluator
test_evaluator = dict(
    type='CocoMetric',
    ann_file=DATA_ROOT + '/coco_annotations/dawn_test_coco.json', 
    metric='bbox',
    format_only=False
)

# 明确告诉 MMEngine，测试阶段使用标准的测试循环
test_cfg = dict(type='TestLoop')