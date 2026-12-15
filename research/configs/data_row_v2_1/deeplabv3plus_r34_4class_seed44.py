# Same locked data and hyperparameters as seed 42; change training seed only.
_base_ = ['./deeplabv3plus_r34_4class_seed42.py']
randomness = dict(seed=44)
work_dir = '/home/pc/mmseg_AI/research/work_dirs/data_row_v2_1/deeplab_r34/seed44'
