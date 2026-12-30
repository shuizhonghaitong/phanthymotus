import math
import torch
from torch import nn
import torch.nn.functional as F

def unpack(path,device):
    weights={}
    for key,value in torch.load(path,map_location='cpu',weights_only=True).items():
        if isinstance(value,tuple):
            code,scale,offset,shape=value
            code=code.to(device)
            indices=torch.stack([code>>4,code&15],-1).reshape(-1,64)
            value=(indices.float()*scale.to(device).float()+offset.to(device).float()).view(shape)
        weights[key]=value.to(device,torch.float16 if device=='cuda' else torch.float32)
    return weights

def encode(w,waves,lens):
    dev=waves.device
    spec=torch.stft(waves,400,160,window=torch.hann_window(400,device=dev),return_complex=True)[...,:-1].abs().square()
    mel=(w['mel'].float()@spec).clamp_min(1e-10).log10()
    mel=(torch.maximum(mel,mel.amax((1,2),keepdim=True)-8)+4)/4
    n=lens//160
    mel.masked_fill_(torch.arange(mel.size(-1),device=dev)[None,None,:]>=n[:,None,None],0)
    size=mel.size(0)
    x=F.pad(mel,(0,(-mel.size(-1))%100)).transpose(1,2).reshape(-1,100,128).transpose(1,2).unsqueeze(1).to(w['mel'].dtype)
    def linear(x,k):
        return F.linear(x,w[k+'.weight'],w.get(k+'.bias'))
    def norm(x,k):
        return F.layer_norm(x,(896,),w[k+'.weight'],w[k+'.bias'])
    ys=[]
    for z in x.split(64):
        for i in range(1,4):
            k='conv2d'+str(i)
            z=F.gelu(F.conv2d(z,w[k+'.weight'],w[k+'.bias'],2,1))
        ys.append(linear(z.permute(0,3,1,2).flatten(2),'conv_out'))
    x=torch.cat(ys)
    pos=torch.arange(13,device=dev)[:,None]*torch.exp(-math.log(10000)/447*torch.arange(448,device=dev))
    x=(x+torch.cat([pos.sin(),pos.cos()],1).to(x)).reshape(size,-1,896)
    lengths=n//100*13+(n%100+7)//8
    idx=torch.arange(x.size(1),device=dev)
    mask=(idx[None,:]<lengths[:,None])[:,None,None,:]
    # Keep context across the full utterance.
    for i in range(16):
        p='layers.'+str(i)+'.'
        a=norm(x,p+'self_attn_layer_norm')
        q,k,v=[linear(a,p+'self_attn.'+j+'_proj').view(size,-1,14,64).transpose(1,2) for j in 'qkv']
        y=F.scaled_dot_product_attention(q,k,v,attn_mask=mask)
        x=x+linear(y.transpose(1,2).reshape_as(x),p+'self_attn.out_proj')
        x=x+linear(F.gelu(linear(norm(x,p+'final_layer_norm'),p+'fc1')),p+'fc2')
    return F.layer_norm(x,(896,)),lengths

class Head(nn.Module):
    def __init__(self,classes):
        super().__init__()
        self.input=nn.Sequential(nn.Dropout(.15),nn.Linear(896,512),nn.LayerNorm(512),nn.GELU())
        self.rnn=nn.GRU(512,256,2,batch_first=True,bidirectional=True,dropout=.2)
        self.up=nn.Sequential(nn.Linear(512,3*256),nn.GELU(),nn.Dropout(.15))
        self.out=nn.Linear(256,classes)
    def forward(self,x):
        x=self.input(x)
        return self.out(self.up(x+self.rnn(x)[0]).view(x.shape[0],-1,256))
