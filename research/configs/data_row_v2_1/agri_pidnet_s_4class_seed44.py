# Same locked data and hyperparameters as seed 42; change training seed only.
_base_ = ['./agri_pidnet_s_4class_seed42.py']
randomness = dict(seed=44)
work_dir = '/home/pc/mmseg_AI/research/work_dirs/data_row_v2_1/agri_pidnet_s/seed44'
