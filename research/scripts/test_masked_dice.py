import sys
import torch
sys.path.insert(0,'/home/pc/mmseg_AI/research')
from models.masked_dice_loss import MaskedDiceLoss
from mmseg.models.losses import DiceLoss

torch.manual_seed(42)
loss=MaskedDiceLoss()
x=torch.randn(2,4,5,7,requires_grad=True);y=torch.randint(0,4,(2,5,7));y[:,0,:]=255
a=loss(x,y);a.backward();assert x.grad[:,:,0,:].abs().max()==0
changed=x.detach().clone();changed[:,:,0,:]=100*torch.randn_like(changed[:,:,0,:])
assert torch.allclose(a.detach(),loss(changed,y))
assert loss(x,torch.full_like(y,255))==0
y=torch.randint(0,4,(2,5,7));assert torch.allclose(loss(x,y),DiceLoss(use_sigmoid=False,loss_weight=.5)(x,y),atol=1e-6)
print('PASS: ignore gradients zero, ignored logits invariant, all-ignore safe, no-ignore equals prior squared Dice')
