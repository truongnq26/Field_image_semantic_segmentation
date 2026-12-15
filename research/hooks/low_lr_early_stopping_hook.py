"""Validation plateau stopping only after a low-LR phase; resumable state."""
import math
from mmengine.hooks import Hook
from mmengine.registry import HOOKS

@HOOKS.register_module()
class LowLREarlyStoppingHook(Hook):
    # Update state before CheckpointHook.after_val_epoch saves the best model.
    priority='LOW'

    def __init__(self,start_iter,patience=5,min_delta=0.05,monitor='mIoU',max_lr=1.01e-6):
        if start_iter<0 or patience<1 or min_delta<0:raise ValueError('Invalid early stopping options')
        self.start_iter=int(start_iter);self.patience=int(patience);self.min_delta=float(min_delta)
        self.monitor=monitor;self.max_lr=float(max_lr)
        self.best_score=None;self.wait_count=0;self.last_val_iter=0;self.restored=False

    def before_train(self,runner):
        # Regular iteration checkpoints are written just BEFORE validation.
        # On resume, replay that pending validation rather than silently lose it.
        interval=runner.train_loop.val_interval
        if self.restored and runner.iter>self.last_val_iter and runner.iter%interval==0:
            runner.logger.info('Replaying pending validation after checkpoint resume.')
            runner.val_loop.run()

    def after_val_epoch(self,runner,metrics):
        if self.monitor not in metrics:raise RuntimeError(f'Missing validation metric: {self.monitor}')
        score=float(metrics[self.monitor])
        if not math.isfinite(score):raise RuntimeError(f'Non-finite validation {self.monitor}: {score}')
        # IterBasedTrainLoop increments the completed-step count BEFORE validation.
        completed=int(runner.iter)
        if completed==self.last_val_iter and self.best_score is not None:return
        lr=max(float(g['lr']) for g in runner.optim_wrapper.optimizer.param_groups)
        improved=self.best_score is None or score>self.best_score+self.min_delta
        eligible=completed>self.start_iter and lr<=self.max_lr
        if improved:
            self.best_score=score;self.wait_count=0
        elif eligible:self.wait_count+=1
        else:self.wait_count=0
        self.last_val_iter=completed
        runner.logger.info(f'LowLR stop: iter={completed}, max_lr={lr:.3g}, mIoU={score:.3f}, '
                           f'significant_best={self.best_score:.3f}, wait={self.wait_count}/{self.patience}, eligible={eligible}')
        if eligible and self.wait_count>=self.patience:
            runner.train_loop.stop_training=True
            runner.logger.info('Early stop: validation plateau after full LR decay. Use validation-best checkpoint for test.')

    def before_save_checkpoint(self,runner,checkpoint):
        checkpoint['low_lr_early_stop']=dict(best_score=self.best_score,wait_count=self.wait_count,
                                             last_val_iter=self.last_val_iter,
                                             settings=dict(start_iter=self.start_iter,patience=self.patience,
                                                           min_delta=self.min_delta,monitor=self.monitor,max_lr=self.max_lr))

    def after_load_checkpoint(self,runner,checkpoint):
        state=checkpoint.get('low_lr_early_stop')
        if state is None:return
        expected=dict(start_iter=self.start_iter,patience=self.patience,min_delta=self.min_delta,
                      monitor=self.monitor,max_lr=self.max_lr)
        if state['settings']!=expected:raise RuntimeError('Do not resume with different early-stop settings')
        self.best_score=state['best_score'];self.wait_count=int(state['wait_count'])
        self.last_val_iter=int(state['last_val_iter']);self.restored=True
