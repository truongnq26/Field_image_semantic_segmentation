"""Read completed v2_1 experiments without modifying training artifacts."""
import datetime as dt
import json
import re
import statistics as st
from pathlib import Path

R = Path('/home/pc/mmseg_AI/research')
OUT = R / 'results/data_row_v2_1_completed_20261125'
OUT.mkdir(parents=True, exist_ok=True)
records = []
classes = ['background', 'Target corridor', 'Target crop row', 'Non target field']
for model in ['segformer_b0', 'deeplab_r34', 'agri_pidnet_s']:
    for seed in [42, 43, 44]:
        wd = R/'work_dirs/data_row_v2_1'/model/f'seed{seed}'
        ev = sorted((wd/'evaluation').glob('*/evaluation_plan.json'))[-1].parent
        plan = json.loads((ev/'evaluation_plan.json').read_text())
        scalar_file = sorted(wd.glob('*/vis_data/scalars.json'))[-1]
        log_file = scalar_file.parent.parent/(scalar_file.parent.parent.name+'.log')
        log = log_file.read_text()
        scalars = [json.loads(s) for s in scalar_file.read_text().splitlines() if s]
        train = [s for s in scalars if 'loss' in s]
        val = [s for s in scalars if 'mIoU' in s]
        best_iter = int(re.search(r'iter_(\d+)', plan['checkpoint']).group(1))
        best_val = next(s for s in val if s['step'] == best_iter)
        stops = re.findall(r'LowLR stop: iter=(\d+).*', log)
        assert stops and 'Early stop: validation plateau' in log
        start = dt.datetime.strptime(scalar_file.parent.parent.name, '%Y%m%d_%H%M%S')
        end_string = re.findall(r'(\d{4}/\d{2}/\d{2} \d{2}:\d{2}:\d{2}).*Early stop:', log)[-1]
        end = dt.datetime.strptime(end_string, '%Y/%m/%d %H:%M:%S')
        rec = dict(model=model, seed=seed, config=plan['config'], checkpoint=plan['checkpoint'],
                   evaluation=str(ev), train_log=str(log_file), scalar_file=str(scalar_file),
                   best_iter=best_iter, best_epoch=best_iter/949, best_val=best_val,
                   last_val=val[-1], stop_iter=int(stops[-1]), start=start.isoformat(), end=end.isoformat(),
                   wall_hours=(end-start).total_seconds()/3600,
                   train_logged_mean_iter_s=st.mean(x['time'] for x in train),
                   train_logged_max_memory_MiB=max(x.get('memory',0) for x in train),
                   final_train_loss=train[-1]['loss'], val_history=val)
        for split, count in [('test',432),('test_old',307),('test_new',125)]:
            js = sorted((ev/split).glob('*/*.json'))[-1]
            metrics = json.loads(js.read_text())
            txt = js.with_suffix('.log').read_text()
            assert f'[{count}/{count}]' in txt
            per_class = {}
            for cl in classes:
                row = [x for x in txt.splitlines() if re.match(r'\|\s*'+re.escape(cl)+r'\s*\|',x)][-1]
                nums = [float(x.strip()) for x in row.split('|')[2:-1]]
                per_class[cl] = dict(zip(['IoU','Acc','Dice','Fscore','Precision','Recall'], nums))
            rec[split] = dict(metrics=metrics, classes=per_class, source=str(js), count=count)
        assert (ev/'visual_5x3/metrics_5x3.json').exists()
        records.append(rec)
summary = {}
for model in sorted({x['model'] for x in records}):
    rows = [x for x in records if x['model']==model]
    summary[model] = {'n': len(rows)}
    for split in ['test','test_old','test_new']:
        fields = {}
        for metric in ['mIoU','mDice','aAcc','mAcc','mPrecision','mRecall']:
            values = [r[split]['metrics'][metric] for r in rows]
            fields[metric] = dict(mean=st.mean(values), sd=st.stdev(values))
        fields['classes'] = {}
        for cl in classes:
            fields['classes'][cl] = {}
            for metric in ['IoU','Dice','Precision','Recall']:
                values = [r[split]['classes'][cl][metric] for r in rows]
                fields['classes'][cl][metric] = dict(mean=st.mean(values),sd=st.stdev(values))
        summary[model][split] = fields
    for field in ['wall_hours','train_logged_mean_iter_s','train_logged_max_memory_MiB']:
        values=[r[field] for r in rows]
        summary[model][field] = dict(mean=st.mean(values),sd=st.stdev(values))
result = dict(created=dt.datetime.now().isoformat(), records=records, summary=summary,
              notes=['SD uses n-1 across seeds; source metrics rounded to 2 decimals.',
                     'Wall time includes initialization, validation and checkpoint writes.',
                     'Logger iteration times are sampled moving averages, not isolated latency benchmarks.'])
(OUT/'experiment_results.json').write_text(json.dumps(result,ensure_ascii=False,indent=2)+'\n')
for r in records:
    print(r['model'],r['seed'],r['best_iter'],r['best_val']['mIoU'],r['test']['metrics']['mIoU'],round(r['wall_hours'],3),r['stop_iter'])
print(json.dumps(summary,indent=2))
