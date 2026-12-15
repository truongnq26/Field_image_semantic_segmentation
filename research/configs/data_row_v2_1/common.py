# data_row_v2_1: corrected labels; 1898 train / 432 val / 432 test.
import sys
# Run with CUBLAS_WORKSPACE_CONFIG=:4096:8 for deterministic CUDA matmul.

research_root = '/home/pc/mmseg_AI/research'
if research_root not in sys.path:
    sys.path.insert(0, research_root)

custom_imports = dict(
    imports=['hooks.low_lr_early_stopping_hook', 'models.masked_dice_loss'],
    allow_failed_imports=False)

dataset_type = 'BaseSegDataset'
data_root = '/home/pc/mmseg_AI/data/data_row_v2_1'
crop_size = (512, 1024)
classes = ('background', 'Target corridor', 'Target crop row', 'Non target field')
palette = [[0, 0, 0], [255, 215, 0], [40, 180, 60], [220, 50, 50]]
metainfo = dict(classes=classes, palette=palette)

# Inverse-square-root weights, normalized to mean 1, calculated from train only.
class_weights = [1.29344295, 0.95498034, 0.89410318, 0.85747353]

train_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='LoadAnnotations'),
    dict(
        type='RandomResize',
        scale=(1920, 1080),
        ratio_range=(0.75, 1.10),
        keep_ratio=True),
    dict(type='RandomCrop', crop_size=crop_size, cat_max_ratio=0.90),
    dict(type='RandomFlip', prob=0.5, direction='horizontal'),
    dict(type='RandomRotate', prob=0.15, degree=3, pad_val=0, seg_pad_val=255),
    dict(type='PhotoMetricDistortion'),
    dict(type='PackSegInputs'),
]

test_pipeline = [
    dict(type='LoadImageFromFile'),
    dict(type='Resize', scale=(1280, 720), keep_ratio=True),
    dict(type='LoadAnnotations'),
    dict(type='PackSegInputs'),
]

dataset_common = dict(
    type=dataset_type,
    data_root=data_root,
    metainfo=metainfo,
    img_suffix='.jpg',
    seg_map_suffix='.png',
    reduce_zero_label=False)

train_dataloader = dict(
    batch_size=2,
    num_workers=4,
    persistent_workers=True,
    sampler=dict(type='InfiniteSampler', shuffle=True),
    dataset=dict(
        **dataset_common,
        ann_file='splits/train.txt',
        data_prefix=dict(img_path='images/train', seg_map_path='masks/train'),
        pipeline=train_pipeline))

val_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        **dataset_common,
        ann_file='splits/val.txt',
        data_prefix=dict(img_path='images/val', seg_map_path='masks/val'),
        pipeline=test_pipeline,
        test_mode=True))

test_dataloader = dict(
    batch_size=1,
    num_workers=2,
    persistent_workers=True,
    sampler=dict(type='DefaultSampler', shuffle=False),
    dataset=dict(
        **dataset_common,
        ann_file='splits/test.txt',
        data_prefix=dict(img_path='images/test', seg_map_path='masks/test'),
        pipeline=test_pipeline,
        test_mode=True))

val_evaluator = dict(type='IoUMetric', iou_metrics=['mIoU', 'mDice', 'mFscore'])
test_evaluator = val_evaluator

batch_size = 2
num_train_samples = 1898
iters_per_epoch = (num_train_samples + batch_size - 1) // batch_size
max_epochs = 80
val_every_epochs = 2
lr_decay_epochs = 40
max_iters = max_epochs * iters_per_epoch
val_interval = val_every_epochs * iters_per_epoch
warmup_iters = 2 * iters_per_epoch
lr_decay_iters = lr_decay_epochs * iters_per_epoch

train_cfg = dict(
    type='IterBasedTrainLoop', max_iters=max_iters, val_interval=val_interval)
val_cfg = dict(type='ValLoop')
test_cfg = dict(type='TestLoop')

default_scope = 'mmseg'
default_hooks = dict(
    timer=dict(type='IterTimerHook'),
    logger=dict(type='LoggerHook', interval=25, log_metric_by_epoch=False),
    param_scheduler=dict(type='ParamSchedulerHook'),
    checkpoint=dict(
        type='CheckpointHook',
        by_epoch=False,
        interval=val_interval,
        save_best='mIoU',
        rule='greater',
        max_keep_ckpts=2),
    sampler_seed=dict(type='DistSamplerSeedHook'),
    visualization=dict(type='SegVisualizationHook', draw=False))

custom_hooks = [dict(
    type='LowLREarlyStoppingHook',
    start_iter=lr_decay_iters,
    monitor='mIoU',
    min_delta=0.05,
    patience=5,
    max_lr=1.01e-6)]

param_scheduler = [
    dict(
        type='LinearLR', start_factor=0.01, by_epoch=False,
        begin=0, end=warmup_iters),
    dict(
        type='PolyLR', eta_min=1e-6, power=0.9, by_epoch=False,
        begin=warmup_iters, end=lr_decay_iters),
]

env_cfg = dict(
    cudnn_benchmark=False,
    mp_cfg=dict(mp_start_method='fork', opencv_num_threads=0),
    dist_cfg=dict(backend='nccl'))
vis_backends = [dict(type='LocalVisBackend')]
visualizer = dict(
    type='SegLocalVisualizer', vis_backends=vis_backends, name='visualizer')
log_processor = dict(by_epoch=False)
log_level = 'INFO'
load_from = None
resume = False
randomness = dict(seed=42, deterministic=True, diff_rank_seed=False)
