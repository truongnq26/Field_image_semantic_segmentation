import json
from pathlib import Path
import torch
from mmengine.optim.scheduler import LinearLR,PolyLR

p=torch.nn.Parameter(torch.zeros(1));q=torch.nn.Parameter(torch.zeros(1))
opt=torch.optim.AdamW([{'params':[p],'lr':6e-5},{'params':[q],'lr':6e-4}])
schedulers=[LinearLR(opt,start_factor=.01,begin=0,end=1898,by_epoch=False),
            PolyLR(opt,eta_min=1e-6,power=.9,begin=1898,end=37960,by_epoch=False)]
records=[]
for it in range(75920):
    if it in [0,949,1897,1898,18980,37959,37960,47450,75919]:
        records.append(dict(completed_before_step=it,lrs=[g['lr'] for g in opt.param_groups]))
    opt.step()
    for s in schedulers:s.step()
    if it+1>=37960:assert max(g['lr'] for g in opt.param_groups)<=1.01e-6
out=Path('/home/pc/mmseg_AI/research/results/software_checks/scheduler_check.json')
out.parent.mkdir(parents=True, exist_ok=True)
out.write_text(json.dumps(dict(status='PASS',records=records),indent=2)+'\n')
print('PASS: all parameter groups reach low-LR gate by 37960 and remain low to 75920')
