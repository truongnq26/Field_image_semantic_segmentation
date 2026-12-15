# data_row_v2_1: corrected labels; 1898 train / 432 val / 432 test.
_base_ = [
    './common.py',
    '../../../repo/configs/_base_/models/deeplabv3plus_r50-d8.py',
]

crop_size = (512, 1024)
pretrained = '/home/pc/mmseg_AI/pretrained/resnet34_8xb32_in1k_20210831-f257d4e6.pth'
class_weights = [1.29344295, 0.95498034, 0.89410318, 0.85747353]

model = dict(
    data_preprocessor=dict(size=crop_size),
    pretrained=None,
    backbone=dict(
        _delete_=True,
        type='ResNet',
        depth=34,
        num_stages=4,
        out_indices=(0, 1, 2, 3),
        dilations=(1, 1, 2, 4),
        strides=(1, 2, 1, 1),
        norm_cfg=dict(type='BN', requires_grad=True),
        norm_eval=False,
        style='pytorch',
        contract_dilation=True,
        init_cfg=dict(
            type='Pretrained', checkpoint=pretrained, prefix='backbone.')),
    decode_head=dict(
        in_channels=512,
        channels=256,
        c1_in_channels=64,
        c1_channels=48,
        num_classes=4,
        norm_cfg=dict(type='BN', requires_grad=True),
        loss_decode=[
            dict(
                type='CrossEntropyLoss', use_sigmoid=False,
                class_weight=class_weights, avg_non_ignore=True,
                loss_weight=1.0),
            dict(type='MaskedDiceLoss', use_sigmoid=False, loss_weight=0.5),
        ]),
    auxiliary_head=dict(
        in_channels=256,
        channels=128,
        num_classes=4,
        norm_cfg=dict(type='BN', requires_grad=True),
        loss_decode=dict(
            type='CrossEntropyLoss', use_sigmoid=False,
            class_weight=class_weights, avg_non_ignore=True,
            loss_weight=0.4)),
    test_cfg=dict(mode='whole'))

optim_wrapper = dict(
    type='AmpOptimWrapper',
    loss_scale='dynamic',
    optimizer=dict(
        type='AdamW', lr=1e-4, betas=(0.9, 0.999), weight_decay=0.01),
    clip_grad=dict(max_norm=1.0, norm_type=2))

work_dir = '/home/pc/mmseg_AI/research/work_dirs/data_row_v2_1/deeplab_r34/seed42'
