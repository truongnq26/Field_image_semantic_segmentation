"""CPU-only unit tests for plateau gating, significance and checkpoint state."""
import sys
from types import SimpleNamespace as N
sys.path.insert(0,'/home/pc/mmseg_AI/research')
from hooks.low_lr_early_stopping_hook import LowLREarlyStoppingHook

def runner():
    r=N(iter=0,logger=N(info=lambda *a:None),train_loop=N(stop_training=False,val_interval=2),
        optim_wrapper=N(optimizer=N(param_groups=[dict(lr=1e-6)])))
    r.val_loop=N(run=lambda:None)
    return r

def main():
    r=runner();h=LowLREarlyStoppingHook(40)
    for i in range(2,42,2):r.iter=i;h.after_val_epoch(r,{'mIoU':80})
    assert h.wait_count==0 and not r.train_loop.stop_training
    for i in (42,44,46,48):r.iter=i;h.after_val_epoch(r,{'mIoU':79})
    assert h.wait_count==4 and not r.train_loop.stop_training
    ck={};h.before_save_checkpoint(r,ck)
    h2=LowLREarlyStoppingHook(40);h2.after_load_checkpoint(r,ck)
    r.iter=50;h2.after_val_epoch(r,{'mIoU':79})
    assert h2.wait_count==5 and r.train_loop.stop_training
    r=runner();h=LowLREarlyStoppingHook(40)
    r.iter=40;h.after_val_epoch(r,{'mIoU':80})
    r.iter=42;r.optim_wrapper.optimizer.param_groups[0]['lr']=1e-5;h.after_val_epoch(r,{'mIoU':79})
    assert h.wait_count==0
    r.optim_wrapper.optimizer.param_groups[0]['lr']=1e-6
    r.iter=44;h.after_val_epoch(r,{'mIoU':80.04});assert h.wait_count==1
    r.iter=46;h.after_val_epoch(r,{'mIoU':80.06});assert h.wait_count==0
    r.iter=48
    try:h.after_val_epoch(r,{'mIoU':float('nan')})
    except RuntimeError:pass
    else:raise AssertionError('NaN must fail')
    ck={};h.before_save_checkpoint(r,ck)
    bad=LowLREarlyStoppingHook(40,patience=6)
    try:bad.after_load_checkpoint(r,ck)
    except RuntimeError:pass
    else:raise AssertionError('Changed policy must fail')
    h3=LowLREarlyStoppingHook(40);h3.after_load_checkpoint(r,ck)
    called=[];r.val_loop=N(run=lambda:called.append(1));h3.before_train(r)
    assert called==[1]
    print('PASS: low-LR gate, global significant best, 5 checks, resume, policy guard, NaN, pending validation')

if __name__=='__main__':main()
