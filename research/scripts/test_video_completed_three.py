"""Compare three validation-selected v2_1 checkpoints over a complete video."""
import argparse
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
import cv2
import numpy as np
from infer_image_folder import panel, save, PALETTE

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument('--video',type=Path,required=True)
    ap.add_argument('--output-dir',type=Path,required=True)
    ap.add_argument('--sample-fps',type=float,default=6)
    ap.add_argument('--fast', action='store_true')
    ap.add_argument('--models', nargs='+', choices=['segformer_b0','deeplab_r34','agri_pidnet_s'], default=['segformer_b0','deeplab_r34','agri_pidnet_s'])
    args=ap.parse_args()
    root=Path('/home/pc/mmseg_AI/research')
    data=json.loads((root/'results/data_row_v2_1_completed_20261125/experiment_results.json').read_text())
    models=args.models
    chosen=[max((r for r in data['records'] if r['model']==m),key=lambda r:r['best_val']['mIoU']) for m in models]
    names={'segformer_b0':'SegFormer','deeplab_r34':'DeepLab','agri_pidnet_s':'Agri PIDNet'}
    args.output_dir.mkdir(parents=True,exist_ok=False)
    env=os.environ.copy();env.pop('LD_LIBRARY_PATH',None)
    env.update(OMP_NUM_THREADS='4',MKL_NUM_THREADS='4',PYTHONUNBUFFERED='1')
    summaries=[];dirs=[];titles=[]
    for r in chosen:
        name=f"{r['model']}_seed{r['seed']}";out=args.output_dir/name
        title=f"{names[r['model']]} seed{r['seed']}";titles.append(title)
        print('START',name,flush=True)
        cmd=[sys.executable,str(root/'scripts/infer_video.py'),r['config'],r['checkpoint'],str(args.video),
             '--output-dir',str(out),'--sample-fps',str(args.sample_fps),'--output-width','1280']
        if args.fast: cmd.append('--fast')
        with (args.output_dir/(name+'.log')).open('w') as log:
            subprocess.run(cmd,env=env,stdout=log,stderr=subprocess.STDOUT,check=True)
        s=json.loads((out/'video_metrics.json').read_text())
        expected=(s['input']['frames']+s['sampling']['stride']-1)//s['sampling']['stride']
        if s['sampling']['processed_frames']!=expected:raise RuntimeError(f'Incomplete decode: {name}')
        with (out/'encode.log').open('w') as log:
            subprocess.run(['ffmpeg','-nostdin','-v','error','-i',str(out/'overlay_sampled.mp4'),'-an',
                            '-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p',
                            '-threads','4','-movflags','+faststart',str(out/'overlay_h264.mp4')],stdout=log,stderr=subprocess.STDOUT,check=True)
        snapshots=sorted((out/'snapshots').glob('*_mask.png'))
        rows=[]
        for path in snapshots:
            prefix=path.name.removesuffix('_mask.png')
            original=cv2.imread(str(out/'snapshots'/f'{prefix}_original.jpg'))
            mask=cv2.imread(str(path),0)
            overlay=cv2.imread(str(out/'snapshots'/f'{prefix}_overlay.jpg'))
            rows.append(np.hstack([panel(original,prefix),panel(PALETTE[mask],title,True),panel(overlay,'Overlay - no GT')]))
        save(out/'preview_5x3.jpg',np.vstack(rows))
        summaries.append(s);dirs.append(out)
        print('DONE',name,s['sampling']['processed_frames'],flush=True)
    allrows={k:[] for k in ['masks','overlays']}
    for path in sorted((dirs[0]/'snapshots').glob('*_mask.png')):
        prefix=path.name.removesuffix('_mask.png')
        original=cv2.imread(str(dirs[0]/'snapshots'/f'{prefix}_original.jpg'))
        for kind in allrows:
            row=[panel(original,f'Original {prefix}')]
            for folder,title in zip(dirs,titles):
                if kind=='masks':
                    mask=cv2.imread(str(folder/'snapshots'/f'{prefix}_mask.png'),0);img=PALETTE[mask]
                else:img=cv2.imread(str(folder/'snapshots'/f'{prefix}_overlay.jpg'))
                row.append(panel(img,title,kind=='masks'))
            allrows[kind].append(np.hstack(row))
    for kind,rows in allrows.items():save(args.output_dir/f'preview_5x{len(dirs)+1}_{kind}.jpg',np.vstack(rows))
    stride=summaries[0]['sampling']['stride'];fps=summaries[0]['sampling']['fps']
    cmd=['ffmpeg','-nostdin','-v','error','-i',str(args.video)]
    for out in dirs:cmd+=['-i',str(out/'overlay_h264.mp4')]
    filters=[]
    for i,title in enumerate(['Original']+titles):
        sample=f"select='not(mod(n,{stride}))',setpts=N/({fps}*TB)," if i==0 else 'setpts=PTS-STARTPTS,'
        filters.append(f"[{i}:v]{sample}scale=640:360,setsar=1,drawtext=text='{title}':x=10:y=10:fontsize=22:fontcolor=white:box=1:boxcolor=black@0.6[v{i}]")
    if len(dirs)==3:
        filters.append('[v0][v1][v2][v3]xstack=inputs=4:layout=0_0|w0_0|0_h0|w0_h0:shortest=1[v]')
    else:
        filters.append(''.join(f'[v{i}]' for i in range(len(dirs)+1))+f'hstack=inputs={len(dirs)+1}:shortest=1[v]')
    cmd+=['-filter_complex_threads','1','-filter_complex',';'.join(filters),'-map','[v]','-an','-r',str(fps),
          '-frames:v',str(summaries[0]['sampling']['processed_frames']),
          '-c:v','libx264','-preset','fast','-crf','20','-pix_fmt','yuv420p','-threads','4','-movflags','+faststart',
          str(args.output_dir/('comparison_2x2.mp4' if len(dirs)==3 else 'comparison_side_by_side.mp4'))]
    print('ENCODING comparison',flush=True)
    with (args.output_dir/'comparison_encode.log').open('w') as log:
        subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
    report=dict(video=str(args.video),video_sha256=hashlib.sha256(args.video.read_bytes()).hexdigest(),
                completed=True,has_ground_truth=False,selection='highest validation mIoU per model',
                input=summaries[0]['input'],sampling=summaries[0]['sampling'],
                models=[dict(model=r['model'],seed=r['seed'],config=r['config'],checkpoint=r['checkpoint'],
                             processed_frames=s['sampling']['processed_frames']) for r,s in zip(chosen,summaries)],
                note='No GT: no IoU or accuracy. Sampled across full video. No temporal smoothing, no training, output videos have no audio. Raw change fraction includes camera motion and is not a stability metric. Softmax confidence is not accuracy.')
    (args.output_dir/'summary.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
    print('COMPLETE',args.output_dir,flush=True)

if __name__=='__main__':main()
