"""PairExchange (2026-12-21 GPT 第三轮原型): pairwise visual exchange before projector.
独立多边形流：每栋用自己的坐标流解码，这里只交换视觉特征。
Inputs: loc [N,196,D], crop [N,5] = actual tile cx cy W H angle_rad,
obb [N,5] = tight boxes in same coordinates, links [N,K] padded -1.
Supply only links from the same tile. No GT polygons. No iterative message passing.
"""
import torch
from torch import nn
import torch.nn.functional as F

def rot(z,t):
    x,y=z.unbind(-1)
    c,s=t.cos(),t.sin()
    return torch.stack((c*x-s*y,s*x+c*y),-1)

def correspondence(crop,obb,links,side):
    # Grid sample uses pixel centers (align_corners=False).
    ix=links.clamp_min(0)
    a=torch.arange(side,device=crop.device,dtype=torch.float32)
    a=(a+.5)/side-.5
    xy=torch.stack(torch.meshgrid(a,a,indexing='xy'),-1).reshape(1,-1,2)
    world=crop[:,None,:2]+rot(xy*crop[:,None,2:4],crop[:,None,4])
    other=crop[ix][:,:,None,:]
    uv=rot(world[:,None]-other[...,:2],-other[...,4])/other[...,2:4]
    grid=2*uv
    box=obb[ix][:,:,None,:]
    local=rot(world[:,None]-box[...,:2],-box[...,4])/box[...,2:4]
    gap=(local.abs()-.5).amax(-1)
    valid=(links>=0)&(links!=torch.arange(len(crop),device=links.device)[:,None])
    valid=valid[...,None]&(grid.abs().amax(-1)<=1)&(gap<=.08)
    phi=box[...,4]-crop[:,None,None,4]
    angles=torch.stack([(2*phi).cos(),(2*phi).sin()],-1).expand_as(local)
    size=(box[...,2:4]/obb[:,None,None,2:4]).log().clamp(-3,3).expand_as(local)
    geom=torch.cat([local,angles,size,gap[...,None]],-1)
    return grid,geom,valid

class PairExchange(nn.Module):
    def __init__(self,d=384,h=64,cap=.15):
        super().__init__()
        self.emb=nn.Sequential(nn.LayerNorm(d),nn.Linear(d,h))
        self.rel=nn.Sequential(nn.Linear(3*h+7,h),nn.SiLU(),nn.Linear(h,h+1))
        self.out=nn.Linear(h,d,bias=False)
        nn.init.zeros_(self.out.weight)
        self.cap=cap

    def forward(self,loc,crop,obb,links,mode='pair'):
        # geom: no peer feature. self: same-point local feature.
        # average: peer mean only. roll: spatially misregistered peer.
        assert mode in ('pair','geom','self','average','roll')
        b,t,d=loc.shape
        side=int(t**.5);k=links.shape[1]
        assert side*side==t and k>=1 and links.shape[0]==b
        grid,geom,valid=correspondence(crop.float(),obb.float(),links,side)
        z=self.emb(loc)
        own=z[:,None].expand(-1,k,-1,-1)
        if mode=='geom':peer=torch.zeros_like(own)
        elif mode=='self':peer=own
        elif mode=='average':peer=z.mean(1)[links.clamp_min(0)][:,:,None].expand_as(own)
        else:
            bank=z.transpose(1,2).reshape(b,-1,side,side)
            if mode=='roll':bank=bank.roll(side//2,-1)
            bank=bank[links.clamp_min(0)].flatten(0,1)
            sample=F.grid_sample(bank.float(),grid.reshape(b*k,side,side,2),
                                 align_corners=False,padding_mode='border')
            peer=sample.flatten(2).transpose(1,2).reshape_as(own).to(z.dtype)
        q=self.rel(torch.cat([own,peer,own-peer,geom.to(z.dtype)],-1))
        score=q[...,0].float().masked_fill(~valid,-1.e4)
        # Null choice lets the query reject every neighbor.
        weights=torch.cat([score,torch.zeros_like(score[:,:1])],1).softmax(1)[:,:k]
        msg=(weights[...,None]*q[...,1:].float()).sum(1)
        r=self.out(msg.to(loc.dtype)).float()
        bound=self.cap*loc.float().norm(dim=-1,keepdim=True)
        r=r*(bound/r.norm(dim=-1,keepdim=True).clamp_min(1e-6)).clamp_max(1)
        return loc+r.to(loc.dtype)

def check():
    torch.manual_seed(1221);torch.set_num_threads(1)
    m=PairExchange()
    loc=torch.randn(4,196,384,requires_grad=True)
    obb=torch.tensor([[32.,50,40,28,0],[58,55,37,20,.28],[33,68,36,22,-.5],[210,75,32,24,0]])
    crop=obb.clone();crop[:,2:4]=(1.45*obb[:,2:4]).round()
    links=torch.tensor([[1,2],[0,2],[1,0],[-1,-1]])
    grid,_,valid=correspondence(crop,obb,links,14)
    assert valid.any() and not valid[-1].any()
    # Check physical point equivalence against existing geometry implementation.
    from .rbox import tile_to_crop,crop_to_tile
    def tf(b):
        return dict(c=b[:2].tolist(),size=b[2:4].tolist(),angle=b[4].item(),ok=True)
    for i,j in [(0,1),(1,0),(2,1)]:
        a,b=tf(crop[i]),tf(crop[j])
        p=[((x+.5)*a['size'][0]/14,(y+.5)*a['size'][1]/14) for y in range(14) for x in range(14)]
        ref=torch.tensor(tile_to_crop(crop_to_tile(p,a),b))/torch.tensor(b['size'])*2-1
        assert torch.allclose(grid[i,0],ref,atol=2.e-6)
    assert torch.equal(m(loc,crop,obb,links),loc)
    opt=torch.optim.AdamW(m.parameters(),lr=.001)
    target=torch.randn_like(loc)
    for step in range(2):
        opt.zero_grad()
        y=m(loc,crop,obb,links)
        loss=(y*target).mean()
        loss.backward()
        assert m.out.weight.grad.abs().sum()>0
        if step:assert m.emb[1].weight.grad.abs().sum()>0
        opt.step()
    y=m(loc,crop,obb,links)
    assert torch.equal(y[-1],loc[-1])
    assert torch.equal(m(loc,crop,obb,links*0-1),loc)
    assert torch.allclose(y,m(loc,crop,obb,links.flip(1)),atol=1e-6)
    p=torch.tensor([2,0,3,1])
    ix=links[p]
    new=torch.where(ix<0,-1,p.argsort()[ix])
    assert torch.allclose(y[p],m(loc[p],crop[p],obb[p],new),atol=1e-6)
    assert (y-loc).norm(dim=-1).le(.15001*loc.norm(dim=-1)).all()
    for mode in ('self','geom','roll','average'):
        z=m(loc,crop,obb,links,mode)
        assert torch.isfinite(z).all() and not torch.allclose(y,z)
    print('PASS transforms, identity, empty, order, cap, controls, gradients')
    print('params',sum(p.numel() for p in m.parameters()))
if __name__=='__main__':check()
