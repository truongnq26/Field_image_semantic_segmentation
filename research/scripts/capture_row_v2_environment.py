"""Capture reproducibility evidence without environment secrets."""
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from pathlib import Path
import torch

R=Path('/home/pc/mmseg_AI/research');E=R/'experiments/data_row_v2_20261124'
def cmd(*args):return subprocess.check_output(args,text=True,stderr=subprocess.STDOUT).strip()
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()

def main():
    packages={name:importlib.metadata.version(name) for name in ['torch','torchvision','mmcv','mmengine','mmsegmentation','numpy','opencv-python']}
    info=dict(python=sys.version,platform=platform.platform(),os=platform.freedesktop_os_release(),packages=packages,
              cuda_runtime=torch.version.cuda,cudnn=torch.backends.cudnn.version(),cuda_available=torch.cuda.is_available(),
              gpu=cmd('nvidia-smi','--query-gpu=name,memory.total,driver_version','--format=csv,noheader'),
              cpu=cmd('lscpu'),memory=cmd('free','-b'),nvcc=cmd('nvcc','--version'),
              repo_commit=cmd('git','-C','/home/pc/mmseg_AI/repo','rev-parse','HEAD'),
              repo_status=cmd('git','-C','/home/pc/mmseg_AI/repo','status','--short'),
              pretrained={str(p):sha(p) for p in [Path('/home/pc/mmseg_AI/pretrained/mit_b0_20220624-7e0fe6dd.pth'),Path('/home/pc/mmseg_AI/pretrained/resnet34_8xb32_in1k_20210831-f257d4e6.pth')]})
    (E/'environment.json').write_text(json.dumps(info,ensure_ascii=False,indent=2)+'\n')
    (E/'pip_freeze.txt').write_text(cmd(sys.executable,'-m','pip','freeze')+'\n')
    (E/'repo_local_changes.patch').write_text(cmd('git','-C','/home/pc/mmseg_AI/repo','diff')+'\n')
    print(json.dumps({k:info[k] for k in ['packages','gpu','cuda_runtime','cudnn']},indent=2))

if __name__=='__main__':main()
