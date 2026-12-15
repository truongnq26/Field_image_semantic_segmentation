#!/usr/bin/env python3
"""Evaluate the validation-selected best checkpoint; no checkpoint selection on test."""
import argparse
from datetime import datetime
import json
import os
from pathlib import Path
import subprocess
import sys

from mmengine.config import Config


def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('config',type=Path)
    ap.add_argument('--run-dir',type=Path)
    ap.add_argument('--checkpoint',type=Path)
    ap.add_argument('--output-dir',type=Path)
    ap.add_argument('--subsets',nargs='+',choices=['test','test_old','test_new'],default=['test','test_old','test_new'])
    args=ap.parse_args()
    cfg=Config.fromfile(args.config)
    run=args.run_dir or Path(cfg.work_dir)
    if args.checkpoint:
        ckpt=args.checkpoint.resolve()
    else:
        checkpoints=sorted(run.glob('best_mIoU_iter_*.pth'))
        if len(checkpoints)!=1:
            raise RuntimeError(f'Expected ONE validation-best checkpoint in {run}, found {len(checkpoints)}; use --checkpoint explicitly')
        ckpt=checkpoints[0].resolve()
    if not ckpt.is_file():
        raise FileNotFoundError(ckpt)
    root=Path(cfg.data_root)
    output=args.output_dir or run/'evaluation'/datetime.now().strftime('%Y%m%d_%H%M%S')
    output.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy();env.pop('LD_LIBRARY_PATH',None)
    scripts=Path(__file__).resolve().parent
    repo=Path('/home/pc/mmseg_AI/repo')
    plan={'checkpoint':str(ckpt),'config':str(args.config.resolve()),'dataset':str(root),'commands':[]}
    for subset in args.subsets:
        cmd=[sys.executable,str(repo/'tools/test.py'),str(args.config.resolve()),str(ckpt),
             '--work-dir',str(output/subset),'--cfg-options',
             f'test_dataloader.dataset.ann_file=splits/{subset}.txt']
        plan['commands'].append(cmd)
        (output/'evaluation_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
        # test_old/new lists use the SAME images/test and masks/test directories.
        with (output/(subset+'_console.log')).open('w') as logfile:
            print('Running:', ' '.join(cmd), flush=True)
            process=subprocess.Popen(cmd,cwd=repo,env=env,stdout=subprocess.PIPE,stderr=subprocess.STDOUT,text=True,bufsize=1)
            for line in process.stdout:
                print(line,end='',flush=True);logfile.write(line);logfile.flush()
            if process.wait()!=0:
                raise RuntimeError(f'Test failed: {subset}; see console log')
    # Fixed seed produces identical five-image selection for all models.
    cmd=[sys.executable,str(scripts/'test_visualize_5x3.py'),str(args.config.resolve()),str(ckpt),
         '--data-root',str(root),'--split','test','--count','5','--seed','42',
         '--output-dir',str(output/'visual_5x3')]
    plan['commands'].append(cmd)
    (output/'evaluation_plan.json').write_text(json.dumps(plan,indent=2)+'\n')
    subprocess.run(cmd,cwd=repo,env=env,check=True)
    (output/'EVALUATION_COMPLETE').write_text(str(ckpt)+'\n')
    print(f'Completed: {output}')


if __name__=='__main__':
    main()
