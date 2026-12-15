# data_row_v2_1: corrected labels; 1898 train / 432 val / 432 test.
import sys

external_root = '/home/pc/mmseg_AI/research/external/agri_pidnet_official'
if external_root not in sys.path:
    sys.path.insert(0, external_root)

_base_ = ['./common.py']

custom_imports = dict(
    imports=['hooks.low_lr_early_stopping_hook', 'agri_pidnet'],
    allow_failed_imports=False)

crop_size = (512, 1024)
class_weights = [1.29344295, 0.95498034, 0.89410318, 0.85747353]

model = dict(
    type='AgriEncoderDecoder',
    data_preprocessor=dict(
        type='SegDataPreProcessor',
        mean=[123.675, 116.28, 103.53],
        std=[58.395, 57.12, 57.375],
        bgr_to_rgb=True,
        pad_val=0,
        seg_pad_val=255,
        size=crop_size),
    # LOCAL protocol: this custom network starts from scratch.
    # This is not a claim about the paper initialization protocol.
    pretrained=None,
    decode_head=dict(
        type='AgriPIDNetSHead',
        m=2,
        n=3,
        num_classes=4,
        planes=32,
        ppm_planes=96,
        head_planes=128,
        use_ca_mkir=True,
        use_sae_d2t=True,
        use_bwr_bag=True,
        use_ca=True,
        use_mbcr=True,
        use_window_attention=True,
        use_boundary_loss=True,
        boundary_loss_weight=0.20,
        edge_width=4,
        sampler=dict(type='OHEMPixelSampler', thresh=0.7, min_kept=16384),
        loss_decode=[
            dict(
                type='CrossEntropyLoss', use_sigmoid=False,
                loss_weight=0.40, class_weight=class_weights,
                avg_non_ignore=True, loss_name='loss_ce'),
            dict(
                type='AgriDiceLoss', use_sigmoid=False,
                loss_weight=0.25, class_weight=class_weights,
                loss_name='loss_dice'),
            dict(
                type='LovaszLoss', loss_type='multi_class', classes='all',
                per_image=False, reduction='none', loss_weight=0.15,
                class_weight=class_weights, loss_name='loss_lovasz'),
        ]),
    train_cfg=dict(),
    test_cfg=dict(mode='whole'))

optim_wrapper = dict(
    type='AmpOptimWrapper',
    # Lower initial AMP scale avoids first-step overflow in the custom network.
    # Growth/backoff remains dynamic; validated by the data_row smoke test.
    loss_scale=dict(init_scale=512.0, growth_interval=2000),
    optimizer=dict(
        type='AdamW', lr=5e-4, betas=(0.9, 0.999), weight_decay=0.01),
    clip_grad=dict(max_norm=1.0, norm_type=2))

param_scheduler = [
    dict(
        type='LinearLR', start_factor=0.001, by_epoch=False,
        begin=0, end=1898),
    dict(
        type='PolyLR', eta_min=1e-6, power=0.9, by_epoch=False,
        begin=1898, end=37960),
]

work_dir = '/home/pc/mmseg_AI/research/work_dirs/data_row_v2_1/agri_pidnet_s/seed42'

# CUDA adaptive pooling in the official modules is not fully deterministic.
randomness = dict(seed=42, deterministic=False, diff_rank_seed=False)
