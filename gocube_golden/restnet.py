"""Torus adaptation of IJCAI 2025 ResTNet (https://github.com/rlglab/restnet).
Original implementation uses fixed board heads and ordinary convolution. Here we
use circular convolution, periodic relative bias and shared V5 head contract.
"""
import torch
from torch import nn
from torch.nn import functional as F
from .torus9_m137_5ch import MultiValueGraphNet, RESTNET_ARCHITECTURE_ID

class R(nn.Module):
    def __init__(self,n,c=256):
        super().__init__(); self.n=n
        self.conv1=nn.Conv2d(c,c,3,padding=1,padding_mode='circular',bias=False); self.bn1=nn.BatchNorm2d(c)
        self.conv2=nn.Conv2d(c,c,3,padding=1,padding_mode='circular',bias=False); self.bn2=nn.BatchNorm2d(c)
    def forward(self,x):
        z=x.transpose(1,2).reshape(x.shape[0],256,self.n,self.n).contiguous()
        y=self.bn2(self.conv2(F.relu(self.bn1(self.conv1(z)))))
        return F.relu(z+y).flatten(2).transpose(1,2)

class T(nn.Module):
    def __init__(self,n,c=256):
        super().__init__()
        self.q,self.k,self.v,self.out=[nn.Linear(c,c) for _ in range(4)]
        self.ln1=nn.LayerNorm(c);self.ln2=nn.LayerNorm(c)
        self.ff=nn.Sequential(nn.Linear(c,2*c),nn.GELU(),nn.Linear(2*c,c))
        self.bias=nn.Parameter(torch.zeros(19*19,4))
        a=torch.arange(n*n)
        dx=(a[:,None]%n-a[None,:]%n+n//2)%n-n//2
        dy=(a[:,None]//n-a[None,:]//n+n//2)%n-n//2
        self.register_buffer('idx', (dx+9)*19+dy+9,persistent=False)
    def forward(self,x):
        y=self.ln1(x);b,l,c=y.shape
        q,k,v=[p(y).reshape(b,l,4,64).transpose(1,2) for p in (self.q,self.k,self.v)]
        rel=self.bias[self.idx].permute(2,0,1)
        a=((q@k.transpose(-1,-2))/8+rel).softmax(-1)
        z=x+self.out((a@v).transpose(1,2).reshape(b,l,c))
        return z+self.ff(self.ln2(z))

class ResTNet(MultiValueGraphNet):
    def __init__(self, *, hidden, blocks, board, inference_only=False):
        if (hidden, blocks) != (256, 6):
            raise ValueError("RRTRRT requires hidden=256, blocks=6")
        n = board.width
        pattern = "RRTRRT"
        super().__init__(hidden=hidden,blocks=1,board=board,inference_only=inference_only)
        self.architecture_id = RESTNET_ARCHITECTURE_ID
        self.blocks=nn.ModuleList(R(n) if b=='R' else T(n) for b in pattern)
        self.blocks_count=len(pattern)
        self.input_projection=nn.Conv2d(5,256,3,padding=1,padding_mode='circular',bias=False)
        self.embed_bn=nn.BatchNorm2d(256)
        self.output_norm=nn.Identity()
        for m in self.modules():
            if isinstance(m,nn.Linear):
                nn.init.trunc_normal_(m.weight,std=.02)
                if m.bias is not None:nn.init.zeros_(m.bias)
    @property
    def architecture_config(self):
        cfg = super().architecture_config
        cfg["restnet"] = {"pattern": "RRTRRT", "attention_heads": 4, "ff_ratio": 2, "relative_bias": "canonical-wrapped-offset-19x19", "conv": "circular-3x3", "norm": "BN-residual-preLN-transformer"}
        return cfg

    def encode(self,obs):
        if obs.ndim == 2: obs = obs.unsqueeze(0)
        if tuple(obs.shape[1:]) != self.board.observation_shape: raise ValueError("Invalid ResTNet observation")
        b,_,p=obs.shape;n=self.board.width
        x=F.relu(self.embed_bn(self.input_projection(obs.reshape(b,5,n,n)))).flatten(2).transpose(1,2)
        x=x+self.size_input(self.size_features)+self.komi_input(obs[:,2,:1]*(-self.board.komi/n)).unsqueeze(1)
        for block in self.blocks:x=block(x)
        return x

