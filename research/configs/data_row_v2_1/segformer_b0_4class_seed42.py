# data_row_v2_1: corrected labels; 1898 train / 432 val / 432 test.
_base_ = [
    './common.py',
    '../../../repo/configs/_base_/models/segformer_mit-b0.py',
]

crop_size = (512, 1024)
pretrained = '/home/pc/mmseg_AI/pretrained/mit_b0_20220624-7e0fe6dd.pth'
class_weights = [1.29344295, 0.95498034, 0.89410318, 0.85747353]

model = dict(
    data_preprocessor=dict(size=crop_size),
    backbone=dict(init_cfg=dict(type='Pretrained', checkpoint=pretrained)),
    decode_head=dict(
        num_classes=4,
        loss_decode=[
            dict(
                type='CrossEntropyLoss', use_sigmoid=False,
                class_weight=class_weights, avg_non_ignore=True,
                loss_weight=1.0),
            dict(type='MaskedDiceLoss', use_sigmoid=False, loss_weight=0.5),
        ]),
    test_cfg=dict(mode='whole'))

optim_wrapper = dict(
    type='AmpOptimWrapper',
    loss_scale='dynamic',
    optimizer=dict(
        type='AdamW', lr=6e-5, betas=(0.9, 0.999), weight_decay=0.01),
    paramwise_cfg=dict(custom_keys={
        'pos_block': dict(decay_mult=0.0),
        'norm': dict(decay_mult=0.0),
        'head': dict(lr_mult=10.0),
    }),
    clip_grad=dict(max_norm=1.0, norm_type=2))

work_dir = '/home/pc/mmseg_AI/research/work_dirs/data_row_v2_1/segformer_b0/seed42'
