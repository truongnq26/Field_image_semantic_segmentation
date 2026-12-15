"""Preserve local squared-Dice formula while fully excluding ignore pixels."""
import torch
import torch.nn as nn
import torch.nn.functional as F
from mmseg.registry import MODELS

@MODELS.register_module()
class MaskedDiceLoss(nn.Module):
    def __init__(self,loss_weight=.5,eps=1e-3,ignore_index=255,loss_name='loss_dice',use_sigmoid=False):
        super().__init__()
        if use_sigmoid:raise ValueError('This loss is for multiclass softmax')
        self.loss_weight=loss_weight;self.eps=eps;self.ignore_index=ignore_index;self._loss_name=loss_name

    @property
    def loss_name(self):return self._loss_name

    def forward(self,pred,target,weight=None,avg_factor=None,reduction_override=None,ignore_index=None,**kwargs):
        idx=self.ignore_index if ignore_index is None else ignore_index
        valid=target!=idx
        safe=target.masked_fill(~valid,0)
        prob=pred.softmax(1)
        truth=F.one_hot(safe.long(),pred.shape[1]).permute(0,3,1,2).to(prob.dtype)
        mask=valid.unsqueeze(1).to(prob.dtype)
        if weight is not None:
            if weight.shape!=target.shape:raise ValueError('Expected spatial pixel weight')
            mask=mask*weight.unsqueeze(1)
        p=(prob*mask).flatten(1);t=(truth*mask).flatten(1)
        # Arithmetic in FP32 also prevents summation overflow under AMP.
        p=p.float();t=t.float()
        losses=1-2*(p*t).sum(1)/(p.square().sum(1)+t.square().sum(1)+2*self.eps)
        nonempty=(mask.flatten(1).sum(1)>0).to(losses.dtype)
        losses=losses*nonempty
        reduction=reduction_override or 'mean'
        if reduction=='none':result=losses
        elif reduction=='sum':result=losses.sum()
        elif reduction=='mean':result=losses.sum()/(nonempty.sum().clamp_min(1) if avg_factor is None else max(float(avg_factor),1e-12))
        else:raise ValueError(reduction)
        return self.loss_weight*result
