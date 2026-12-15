"""Reproducible plots from original MMEngine training scalars (no test mixing)."""
import argparse
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt


def loss_by_validation(train, val):
    """Mean of logged train losses in (previous val step, current val step].

    Not a validation loss, nor an exact mean over every training batch.
    """
    result = []
    previous = 0
    for row in val:
        step = row['step']
        values = [r['loss'] for r in train if previous < r['step'] <= step]
        if not values:
            raise ValueError(f'No train loss records in ({previous}, {step}]')
        result.append(dict(step=step, loss=float(np.mean(values)), log_count=len(values)))
        previous = step
    return result


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--root', type=Path, default=Path('/home/pc/mmseg_AI/research/work_dirs/data_row_v2_1'))
    parser.add_argument('--output', type=Path, default=Path('/home/pc/mmseg_AI/research/results/training_curves_9seeds_valsteps_20261202'))
    args = parser.parse_args(); args.output.mkdir(parents=True, exist_ok=True)
    names = {'segformer_b0':'SegFormer-B0', 'deeplab_r34':'DeepLabv3+ R34', 'agri_pidnet_s':'Agri-PIDNet-S'}
    colors = ['#2563eb', '#ea580c', '#16a34a']
    plt.rcParams.update({'font.family':'DejaVu Sans','font.size':10,'axes.spines.top':False,'axes.spines.right':False})
    runs = {}; summary = []; loss_intervals = []
    for model in names:
        runs[model] = []
        for seed in [42,43,44]:
            files = sorted((args.root/model/f'seed{seed}').glob('*/vis_data/scalars.json'))
            if len(files) != 1: raise RuntimeError(f'Expected one training log for {model}/{seed}: {files}')
            rows = [json.loads(line) for line in files[0].read_text().splitlines() if line.strip()]
            train = [r for r in rows if 'loss' in r and 'iter' in r]
            val = [r for r in rows if 'mIoU' in r]
            for group in [train,val]:
                steps = [r['step'] for r in group]
                assert steps == sorted(set(steps)), (files[0], 'duplicate/nonmonotonic steps')
            best = max(val, key=lambda r:r['mIoU'])
            logs = list(files[0].parents[1].glob('*.log'))
            stops = [s for s in logs[0].read_text().splitlines() if 'LowLR stop:' in s] if logs else []
            entry = dict(model=model, seed=seed, scalar_source=str(files[0]), training_records=len(train), validation_records=len(val),
                         last_iter=train[-1]['step'], best_val_mIoU=best['mIoU'], best_val_iter=best['step'],
                         final_val_mIoU=val[-1]['mIoU'], final_val_aAcc=val[-1]['aAcc'],
                         logged_lr_max=max(r['lr'] for r in train), logged_lr_final=train[-1]['lr'],
                         last_stop_log=stops[-1] if stops else None)
            summary.append(entry); runs[model].append((seed,train,val))
            loss_intervals.append(dict(model=model, seed=seed, points=loss_by_validation(train,val)))
    def draw(ax, rows, key, color, label, smooth=False):
        x=np.array([r['step'] for r in rows]); y=np.array([r[key] for r in rows])
        if smooth:
            ax.plot(x,y,color=color,alpha=.13,lw=.55)
            # Trailing mean, not centered; first points use available observations.
            y=np.array([y[max(0,i-19):i+1].mean() for i in range(len(y))])
        ax.plot(x,y,color=color,label=label,lw=1.5)
        ax.set_xlabel('Training iteration'); ax.grid(alpha=.2)
    def save(fig, name):
        fig.savefig(args.output/(name+'.png'),dpi=180,bbox_inches='tight')
        fig.savefig(args.output/(name+'.svg'),bbox_inches='tight'); plt.close(fig)
    fig, axes=plt.subplots(3,3,figsize=(16,12),layout='constrained')
    for row,(model,title) in enumerate(names.items()):
        for i,(seed,train,val) in enumerate(runs[model]):
            draw(axes[row,0],train,'lr',colors[i],f'Seed {seed}')
            draw(axes[row,1],loss_by_validation(train,val),'loss',colors[i],f'Seed {seed}')
            axes[row,1].lines[-1].set_marker('.')
            draw(axes[row,2],val,'mIoU',colors[i],f'Seed {seed}')
            best=max(val,key=lambda r:r['mIoU'])
            axes[row,2].scatter(best['step'],best['mIoU'],color=colors[i],marker='*',s=100,zorder=5)
        for col,metric in enumerate(['Logged learning rate (log scale)','Train loss: mean logs per validation interval','Validation mIoU (%) — star: best']):
            axes[row,col].set_title(title+'\n'+metric); axes[row,col].legend(fontsize=8)
        axes[row,0].set_yscale('log')
    fig.suptitle('3 models × seeds 42, 43, 44',fontsize=15)
    save(fig,'01_overview_9runs')
    metrics=[('loss','Train loss: mean logs per validation interval',True),('decode.acc_seg','Train batch pixel accuracy (%)',True),
             ('mIoU','Validation mIoU (%)',False),('mDice','Validation mDice (%)',False),
             ('aAcc','Validation pixel accuracy (%)',False),('mAcc','Validation mean class accuracy (%)',False)]
    for model,title in names.items():
        fig,axes=plt.subplots(2,3,figsize=(16,8),layout='constrained')
        for ax,(key,label,is_train) in zip(axes.flat,metrics):
            for i,(seed,train,val) in enumerate(runs[model]):
                if key == 'loss':
                    draw(ax,loss_by_validation(train,val),key,colors[i],f'Seed {seed}')
                    ax.lines[-1].set_marker('.')
                else:
                    draw(ax,train if is_train else val,key,colors[i],f'Seed {seed}',is_train)
            ax.set_title(label); ax.legend(fontsize=8)
        fig.suptitle(title+' | Train loss aggregated by validation interval; train accuracy smoothed',fontsize=15)
        save(fig,'02_'+model+'_details')
    fig,axes=plt.subplots(1,3,figsize=(16,5),layout='constrained')
    for ax,key in zip(axes,['mIoU','mDice','aAcc']):
        for color,(model,title) in zip(colors,names.items()):
            vals=[v for _,_,v in runs[model]]
            common=sorted(set.intersection(*[set(r['step'] for r in v) for v in vals]))
            maps=[{r['step']:r[key] for r in v} for v in vals]
            values=np.array([[m[t] for t in common] for m in maps])
            mean=values.mean(axis=0); std=values.std(axis=0,ddof=1)
            ax.plot(common,mean,label=title,color=color)
            ax.fill_between(common,mean-std,mean+std,color=color,alpha=.16)
        ax.set_title('Validation '+key+' (%)'); ax.set_xlabel('Training iteration'); ax.grid(alpha=.2); ax.legend(fontsize=8)
    fig.suptitle('Mean ± sample SD across 3 seeds | common evaluation iterations only; not a confidence interval')
    save(fig,'03_validation_mean_sd')
    (args.output/'summary.json').write_text(json.dumps(summary,ensure_ascii=False,indent=2))
    (args.output/'train_loss_by_validation_interval.json').write_text(json.dumps(loss_intervals,indent=2))
    report=['TÓM TẮT ĐƯỜNG CONG HUẤN LUYỆN — data_row_v2_1',
            'Nguồn: scalars.json của 9 lượt train; không lấy log evaluation/test.',
            'Learning rate: giá trị lr được logger ghi; không suy diễn toàn bộ nhóm tham số.',
            'Train loss: 25 điểm theo mốc validation; mỗi điểm là trung bình các log train loss trong (mốc val trước, mốc val hiện tại]. Không phải validation loss hoặc trung bình chính xác mọi batch.',
            'Train accuracy: đường đậm trung bình trượt 20 điểm log; đường mờ dữ liệu gốc.',
            'Validation không làm mượt. mIoU/mDice/aAcc/mAcc dùng đơn vị %.',
            'Mean ± SD dùng SD mẫu của 3 seed, không phải CI95%.',
            'Loss khác định nghĩa giữa model nên không xếp hạng model theo độ lớn loss.',
            'Train batch accuracy dùng ảnh augmentation, không tương đương full-train evaluation.',
            'Không có validation loss trong scalar đã đọc; không tự tạo đường validation loss.', '']
    for e in summary:
        report.append(f"{e['model']} seed {e['seed']}: best val mIoU={e['best_val_mIoU']:.2f}% @ {e['best_val_iter']}; final={e['final_val_mIoU']:.2f}%; last iter={e['last_iter']}; final logged lr={e['logged_lr_final']:.6g}")
    (args.output/'GIAI_THICH.txt').write_text('\n'.join(report),encoding='utf-8')
    print(json.dumps(summary,ensure_ascii=False,indent=2))


if __name__ == '__main__': main()
