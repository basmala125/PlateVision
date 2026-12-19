"""Small residual U-Net for single-channel images divisible by 16."""
import torch
from torch import nn
from functools import lru_cache
from pathlib import Path

torch.set_num_threads(min(torch.get_num_threads(),3))
def block(i,o,stride=1):
    return nn.Sequential(nn.Conv2d(i,o,3,stride,1),nn.LeakyReLU(.1))

class ResidualUNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.enc=nn.Sequential(nn.PixelUnshuffle(4),block(16,16))
        self.down=block(16,24,2)
        self.middle=nn.Sequential(block(24,32,2),block(32,32))
        self.dec1=block(56,24)
        self.dec2=block(40,16)
        self.out=nn.Sequential(nn.Conv2d(16,16,3,padding=1),nn.PixelShuffle(4))
        nn.init.zeros_(self.out[0].weight)
        nn.init.zeros_(self.out[0].bias)
    def forward(self,x):
        def join(low,skip):
            return torch.cat((nn.functional.interpolate(low,scale_factor=2),skip),1)
        a=self.enc(x-.5)
        b=self.down(a)
        c=self.middle(b)
        d=self.dec1(join(c,b))
        return x+self.out(self.dec2(join(d,a)))

@lru_cache(None)
def network():
    net=ResidualUNet()
    net.load_state_dict(torch.load(Path(__file__).with_name('best.pt'),map_location='cpu',weights_only=True))
    return net.eval()

@torch.inference_mode()
def restore(x):
    t=torch.from_numpy(x.copy()).float()[None,None]/255
    return network()(t)[0,0].clamp(0,1).mul(255).round().byte().numpy()
