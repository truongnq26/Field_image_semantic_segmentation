from mmengine.hooks import EarlyStoppingHook
from mmengine.registry import HOOKS


@HOOKS.register_module()
class DelayedEarlyStoppingHook(EarlyStoppingHook):
    """Enable early stopping only after a minimum training iteration.

    Validation before ``start_iter`` is still used by CheckpointHook to save
    the best model, but it does not update this hook's patience counter. This
    lets the learning-rate scheduler finish its decay before plateau-based
    stopping is allowed.
    """

    def __init__(self, start_iter: int = 0, **kwargs):
        super().__init__(**kwargs)
        if start_iter < 0:
            raise ValueError('start_iter must be non-negative')
        self.start_iter = start_iter

    def after_val_epoch(self, runner, metrics):
        completed_iters = runner.iter + 1
        if completed_iters < self.start_iter:
            return
        super().after_val_epoch(runner, metrics)
