"""Two real GPU training steps + two validation images; NOT a research run."""
import argparse
import json
from pathlib import Path
import torch
from mmengine.config import Config
from mmengine.runner import Runner

def main():
    ap=argparse.ArgumentParser();ap.add_argument('config',type=Path);ap.add_argument('--tag',default='final');a=ap.parse_args()
    cfg=Config.fromfile(a.config);name=a.config.stem
    out=Path('/home/pc/mmseg_AI/research/results/data_row_v2_smoke')/(name+'_'+a.tag)
    assert not out.exists();out.mkdir(parents=True)
    assert cfg.data_root=='/home/pc/mmseg_AI/data/data_row_v2'
    assert cfg.train_dataloader.batch_size==2 and cfg.train_cfg.max_iters==75920
    assert cfg.custom_hooks[0].patience==5 and cfg.custom_hooks[0].start_iter==37960
    cfg.dump(str(out/'resolved_production_config.py'))
    cfg.work_dir=str(out);cfg.train_cfg.max_iters=2;cfg.train_cfg.val_interval=2
    for key in ['train_dataloader','val_dataloader','test_dataloader']:
        cfg[key].num_workers=0;cfg[key].persistent_workers=False
        cfg[key].dataset.indices=[0,1,2,3] if key=='train_dataloader' else [0,1]
    cfg.default_hooks.checkpoint=None;cfg.default_hooks.logger.interval=1
    torch.set_num_threads(4);torch.cuda.reset_peak_memory_stats()
    runner=Runner.from_cfg(cfg)
    from mmengine.hooks import Hook
    records=[]
    class CheckFinite(Hook):
        def after_train_iter(self,runner,batch_idx,data_batch=None,outputs=None):
            assert torch.isfinite(outputs['loss']).all(),outputs
            records.append(dict(iter=batch_idx,loss=float(outputs['loss'].detach().cpu())))
    runner.register_hook(CheckFinite())
    runner.train()
    assert len(records)==2
    params=sum(p.numel() for p in runner.model.parameters())
    result=dict(status='PASS',config=str(a.config),parameters=params,steps=records,
                gpu=torch.cuda.get_device_name(0),peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                scope='Two training steps + two validation images only. No meaningful accuracy/FPS evaluation.')
    (out/'smoke.json').write_text(json.dumps(result,indent=2)+'\n');print(json.dumps(result,indent=2))

if __name__=='__main__':main()
