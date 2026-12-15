"""Infer three completed v2_1 models and compare identical unlabelled images."""
import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
import cv2
import numpy as np
from infer_image_folder import panel, save

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--image-dir',type=Path,required=True)
    ap.add_argument('--output-dir',type=Path,required=True)
    args=ap.parse_args()
    root=Path('/home/pc/mmseg_AI/research')
    experiments=json.loads((root/'results/data_row_v2_1_completed_20261125/experiment_results.json').read_text())
    models=['segformer_b0','deeplab_r34','agri_pidnet_s']
    selected=[max((r for r in experiments['records'] if r['model']==m),key=lambda r:r['best_val']['mIoU']) for m in models]
    paths=sorted(p for p in args.image_dir.iterdir() if p.suffix.lower() in {'.jpg','.jpeg','.png','.bmp'})
    if not paths:raise ValueError('No input images')
    args.output_dir.mkdir(parents=True,exist_ok=False)
    plan=dict(source=str(args.image_dir),count=len(paths),selection='Highest validation mIoU across seeds; never test score',
              models=[{k:r[k] for k in ['model','seed','config','checkpoint','best_val']} for r in selected],
              has_ground_truth=False,postprocessing=False)
    (args.output_dir/'run_plan.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
    env=os.environ.copy();env.pop('LD_LIBRARY_PATH',None)
    env.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONUNBUFFERED='1')
    reports=[]
    for r in selected:
        name=f"{r['model']}_seed{r['seed']}"
        print('START',name,flush=True)
        cmd=[sys.executable,str(root/'scripts/infer_image_folder.py'),r['config'],r['checkpoint'],str(args.image_dir),'--output-dir',str(args.output_dir/name)]
        with (args.output_dir/(name+'.log')).open('w') as log:
            subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        report=json.loads((args.output_dir/name/'report.json').read_text())
        reports.append(dict(model=r['model'],seed=r['seed'],folder=name,success=report['success_count'],errors=report['errors']))
        if report['errors'] or report['success_count']!=len(paths):
            raise RuntimeError(f'Incomplete inference: {name}; inspect log and report')
        print('DONE',name,report['success_count'],flush=True)
    (args.output_dir/'comparison_masks').mkdir()
    (args.output_dir/'comparison_overlays').mkdir()
    chosen=set(np.linspace(0,len(paths)-1,min(5,len(paths))).astype(int).tolist())
    previews={kind:[] for kind in ['masks','overlays']}
    buffers={kind:[] for kind in previews}
    display_names={'segformer_b0':'SegFormer','deeplab_r34':'DeepLab','agri_pidnet_s':'Agri PIDNet'}
    titles=[f"{display_names[r['model']]} seed{r['seed']}" for r in selected]
    for i,path in enumerate(paths):
        original=cv2.imread(str(path))
        for kind in previews:
            row=[panel(original,f'{i+1:03d} Original (no GT)')]
            for r,title in zip(reports,titles):
                sub='mask_color' if kind=='masks' else 'overlays'
                ext='.png' if kind=='masks' else '.jpg'
                img=cv2.imread(str(args.output_dir/r['folder']/sub/(path.name+ext)))
                if img is None:raise RuntimeError(f'Missing output for {path.name}')
                row.append(panel(img,title,nearest=kind=='masks'))
            row=np.hstack(row)
            buffers[kind].append(row)
            if i in chosen:previews[kind].append(row)
            if len(buffers[kind])==5 or i==len(paths)-1:
                save(args.output_dir/f'comparison_{kind}'/f'page_{i//5+1:03d}.jpg',np.vstack(buffers[kind]))
                buffers[kind]=[]
        if (i+1)%50==0:print('COMPARE',i+1,len(paths),flush=True)
    for kind in previews:
        save(args.output_dir/f'preview_5x4_{kind}.jpg',np.vstack(previews[kind]))
    summary=dict(**plan,completed=True,reports=reports,preview_indices_1based=[i+1 for i in sorted(chosen)],
                 preview_images=[str(paths[i]) for i in sorted(chosen)],
                 comparison_columns=['Original']+titles,
                 note='No GT, no IoU or accuracy. Softmax confidence is not calibrated accuracy. Integer mask IDs 0 background, 1 corridor, 2 crop, 3 non-target. No filtering or morphological smoothing.')
    (args.output_dir/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2)+'\n')
    print('COMPLETE',args.output_dir,flush=True)

if __name__=='__main__':main()
