"""Check overflow retry does not consume optimizer updates or double-update BatchNorm."""
from types import SimpleNamespace
from unittest.mock import patch
import torch
from torch import nn
from run1_pipeline import update_batch


class TinyModel(nn.Module):
    def __init__(self):
        super().__init__()
        self.conv = nn.Conv2d(3,4,1)
        self.bn = nn.BatchNorm2d(4)
        # The runner asserts that the stem receives gradients.
        self.encoder = SimpleNamespace(pope=SimpleNamespace(patch_embed=[SimpleNamespace(conv=self.conv)]))

    def forward(self, image, data=None):
        return self.bn(self.conv(image)).float().square().mean()


torch.manual_seed(48)
model = TinyModel()
optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
scaler = torch.amp.GradScaler('cpu')
batch = [torch.randn(2,3,8,8)]
def loss_fn(pred, batch):
    return dict.fromkeys(['loss','ctc_loss','gtc_loss','sdm_loss','moe_loss'],pred)
original = torch.nn.utils.clip_grad_norm_
count = 0
def overflow_once(*args, **kwargs):
    global count
    count += 1
    if count == 1: return torch.tensor(float('inf'))
    return original(*args, **kwargs)
with patch('torch.nn.utils.clip_grad_norm_',side_effect=overflow_once):
    losses,norm,retries=update_batch(model,loss_fn,optimizer,scaler,batch,torch.device('cpu'))
assert retries == 1 and model.bn.num_batches_tracked.item() == 1
assert all(s['step']==1 for s in optimizer.state.values())
assert torch.isfinite(norm) and torch.isfinite(losses['loss'])
print('PASS: forced AMP overflow retries once, restores BatchNorm, and performs one optimizer update.')

# A nonfinite forward loss must retry in float32 before any optimizer/scaler step.
model = TinyModel()
optimizer = torch.optim.AdamW(model.parameters(),lr=.001)
scaler = torch.amp.GradScaler('cpu')
calls = []
def nonfinite_once(pred, batch):
    calls.append(torch.is_autocast_enabled('cpu'))
    result = loss_fn(pred,batch)
    if len(calls)==1: result['loss'] = pred * float('nan')
    return result
losses,norm,retries = update_batch(model,nonfinite_once,optimizer,scaler,batch,torch.device('cpu'))
assert calls == [True,False] and retries == 1
assert model.bn.num_batches_tracked.item() == 1
assert all(s['step']==1 for s in optimizer.state.values())
print('PASS: nonfinite forward retries the same batch in float32 with one BatchNorm/optimizer update.')

def always_bad(pred,batch):
    result=loss_fn(pred,batch); result['ctc_loss']=pred*float('inf'); return result
try: update_batch(model,always_bad,optimizer,scaler,batch,torch.device('cpu'))
except RuntimeError as exc:
    assert 'Nonfinite float32 loss components' in str(exc) and 'ctc_loss' in str(exc)
else: raise AssertionError('Persistent nonfinite component was accepted.')
print('PASS: persistent float32 failure reports individual loss components.')
