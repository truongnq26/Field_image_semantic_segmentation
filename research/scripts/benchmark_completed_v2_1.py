"""Bounded FP32 benchmark of seed42 validation-best checkpoints on this host.

No training, checkpoint changes, TensorRT, TTA or disk I/O in timed regions.
"""
import gc
import json
import time
import datetime as dt
from pathlib import Path
import cv2
import numpy as np
import torch
from mmseg.apis import init_model, inference_model
from mmseg.apis.utils import _preprare_data

OUT=Path('/home/pc/mmseg_AI/research/results/data_row_v2_1_completed_20261125')
data=json.loads((OUT/'experiment_results.json').read_text())
torch.set_num_threads(4)
cv2.setNumThreads(1)
torch.backends.cudnn.benchmark=False
torch.backends.cudnn.deterministic=False
torch.backends.cuda.matmul.allow_tf32=False
torch.backends.cudnn.allow_tf32=False
root=Path('/home/pc/mmseg_AI/data/data_row_v2_1')
stems=(root/'splits/test.txt').read_text().splitlines()
paths=[root/'images/test'/f'{x}.jpg' for x in stems[:10]]
images=[cv2.imread(str(x)) for x in paths]
assert all(x is not None and x.shape==(1080,1920,3) for x in images)
results=[]

def measure(fn):
    for i in range(10): fn(i)
    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    rounds=[]
    for trial in range(3):
        times=[]
        for i in range(30):
            torch.cuda.synchronize()
            begin=time.perf_counter()
            fn(i)
            torch.cuda.synchronize()
            times.append((time.perf_counter()-begin)*1000)
        rounds.append(times)
    arr=np.asarray(rounds)
    return dict(mean_ms=float(arr.mean()), p50_ms=float(np.median(arr)),p95_ms=float(np.percentile(arr,95)),
                fps=1000/float(arr.mean()),round_mean_ms=arr.mean(1).tolist(),
                peak_allocated_MiB=torch.cuda.max_memory_allocated()/2**20,
                raw_ms=rounds)

with torch.inference_mode():
    for rec in [r for r in data['records'] if r['seed']==42]:
        model=init_model(rec['config'],rec['checkpoint'],device='cuda:0')
        prepared,_=_preprare_data(images[0],model)
        processed=model.data_preprocessor(prepared,False)
        x=processed['inputs']
        meta=[s.metainfo for s in processed['data_samples']]
        params=sum(p.numel() for p in model.parameters())
        aux=sum(p.numel() for p in model.auxiliary_head.parameters()) if model.with_auxiliary_head else 0
        def forward(i):
            return model.encode_decode(x,meta)
        def pipeline(i):
            result=inference_model(model,images[i%len(images)])
            return result.pred_sem_seg.data.cpu().numpy()
        record=dict(model=rec['model'],seed=42,checkpoint=rec['checkpoint'],config=rec['config'],
                    parameters=params, auxiliary_parameters=aux,parameter_fp32_MiB=params*4/2**20,
                    input_shape=list(x.shape),forward=measure(forward),rgb_ram_to_mask_cpu=measure(pipeline))
        results.append(record)
        print(json.dumps({k:v for k,v in record.items() if k not in ['forward','rgb_ram_to_mask_cpu']}),flush=True)
        print('Forward ms',record['forward']['mean_ms'],'pipeline ms',record['rgb_ram_to_mask_cpu']['mean_ms'],flush=True)
        del model,x,meta,processed,prepared
        gc.collect();torch.cuda.empty_cache()
result=dict(created=dt.datetime.now().isoformat(),gpu=torch.cuda.get_device_name(0),torch=torch.__version__,
            cuda=torch.version.cuda,cudnn=torch.backends.cudnn.version(),precision='FP32; TF32 disabled; no autocast',
            batch_size=1,cpu_threads=4,opencv_threads=1,cudnn_benchmark=False,
            warmup_per_mode=10,rounds=3,iterations_per_round=30,images=[str(p) for p in paths],
            protocol='CUDA synchronized perf_counter. Forward uses one normalized resident GPU tensor and encode_decode, including resize to input shape. Pipeline cycles 10 RGB photos already in CPU RAM through MMSeg inference_model and returns original-resolution integer mask to CPU. Excludes image decode, video capture, visualization, metrics and control. Desktop GPU services remain active; no exclusive device lock.',
            results=results)
(OUT/'speed_benchmark.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
