"""CTC prefix beam search with a small character backoff model."""
import math
import struct
from functools import lru_cache

class Decoder:
    def __init__(self,path,alphabet,lang):
        with open(path,'rb') as f:
            self.counts=dict(struct.iter_unpack('<QH',f.read()))
        self.alphabet=alphabet
        self.index={letter:i for i,letter in enumerate(alphabet)}
        self.weight=.10 if lang in ('ja','zh') else .22
        self.reference=5.5 if lang in ('ja','zh') else 2.75

    def __call__(self,logits):
        # Keep paths ending in blank and nonblank distinct until the next frame.
        probabilities=(logits/1.13).softmax(-1)
        values,indices=probabilities[:,1:].topk(6,dim=-1)
        frames=zip(probabilities[:,0].tolist(),values.tolist(),indices.tolist())
        beams={'':(1.,0.)}
        counts=self.counts
        @lru_cache(maxsize=4096)
        def prior(suffix):
            key=0
            p=1/max(1,len(self.alphabet))
            for i,c in enumerate(reversed(suffix)):
                key |= self.index[c] << (12*i)
                freq=counts.get(key,0)
                total=counts.get(key>>12,0)
                if not total:
                    break
                p=(freq+8*p)/(total+8)
            return math.exp(self.weight*(self.reference+math.log(max(p,1e-6))))
        for blank,values,ids in frames:
            if blank>.995:
                beams={s:(a+b,0.) for s,(a,b) in beams.items()}
                continue
            choices=[(self.alphabet[i+1],p) for i,p in zip(ids,values) if p>=.002]
            new={}
            for s,(a,b) in beams.items():
                total=a+b
                item=new.setdefault(s,[0.,0.])
                item[0]+=total*blank
                for c,p in choices:
                    same=s.endswith(c)
                    if same:
                        item[1]+=b*p
                    source=a if same else total
                    if source:
                        t=s+c
                        new.setdefault(t,[0.,0.])[1]+=source*p*prior(t[-4:])
            best=sorted(new.items(),key=lambda kv:sum(kv[1]),reverse=True)[:6]
            scale=sum(best[0][1])
            if scale<=0:
                continue
            beams={s:(a/scale,b/scale) for s,(a,b) in best}
        return next(iter(beams)).strip()
