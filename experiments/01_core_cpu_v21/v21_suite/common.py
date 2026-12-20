import fence
from fence import ROOT,check
import hashlib,json,time,os,sys,platform,threading
from pathlib import Path
import numpy as np
import psutil
import torch
torch.set_num_threads(4)
torch.use_deterministic_algorithms(True)
rng=np.random.default_rng
def dump(path,x):
    Path(path).write_text(json.dumps(x,indent=1,allow_nan=False,default=lambda a:a.tolist(),sort_keys=True),encoding="utf8")
def digest(path):
    with open(path,"rb") as f:
        return hashlib.file_digest(f,"sha256").hexdigest()
def weight_sha(model):
    h=hashlib.sha256()
    for name,w in model.state_dict().items():
        h.update(name.encode())
        h.update(w.detach().contiguous().view(torch.uint8).numpy().tobytes())
    return h.hexdigest()
def profile(fn,*args):
    proc=psutil.Process()
    peak=[proc.memory_info().rss]
    end=threading.Event()
    def sample():
        while not end.wait(.01):
            peak[0]=max(peak[0],proc.memory_info().rss)
    th=threading.Thread(target=sample)
    start=time.perf_counter()
    th.start()
    try:
        result=fn(*args)
    finally:
        end.set()
        th.join()
    mem=proc.memory_info()
    return result,dict(seconds=time.perf_counter()-start,peak_sampled_MiB=max(peak[0],mem.rss)/2**20,
                       process_highwater_MiB=getattr(mem,'peak_wset',peak[0])/2**20)

def interval(x):
    x=np.asarray(x,dtype=float)
    sample=rng(915).choice(x,(4000,len(x))).mean(1)
    return [float(x.mean()),*np.quantile(sample,[.025,.975]).tolist()]
def matrix(x):
    return x.detach().double().numpy()
def lowdin(x):
    a,v=np.linalg.eigh(x.T@x)
    check(a[0]>0,'singular frame')
    return x@((v/np.sqrt(a))@v.T)
def dots(x,w,q=16):
    # Exact int64 fast path, with a conservative absolute-sum certificate.
    u,v=(torch.round(a.double()*(1<<q)) for a in (x,w))
    bound=u.abs().max().item()*v.abs().max().item()*x.shape[-1]
    check(bound<2**62,'sum outside fast path')
    return (u.long()*v.long()).sum(-1)
def read(x,w):
    return (x*w).sum(-1)
class Bank:
    def __init__(self,base):
        self.base=base
        self.value=torch.zeros_like(base,dtype=torch.int64)
        self.keys={}
    def apply(self,k,v):
        if k in self.keys:
            if not torch.equal(self.keys[k],v):
                raise ValueError('conflicting payload')
            return False
        self.keys[k]=v.clone()
        self.value+=v
        return True
    def serve(self):
        return self.base+self.value
def wash(base,a,b):
    base,a,b=[t.contiguous() for t in torch.broadcast_tensors(base,a,b)]
    bank=Bank(base)
    before=bank.serve().numpy().tobytes()
    out=[]
    for key,t in [(7,a),(7,a),(11,b),(8,-a),(8,-a),(12,-b),(7,a)]:
        if bank.apply(key,t):
            out.append(bank.serve())
    check(torch.equal(out[0],base+a) and torch.equal(out[1],base+a+b) and torch.equal(out[2],base+b),'live taps')
    try:
        bank.apply(7,-a-1)
    except ValueError:
        pass
    else:
        raise RuntimeError('conflict accepted')
    check(bank.serve().numpy().tobytes()==before and torch.equal(out[-1],base),'washout')
    return out[1]-out[0]-out[2]+out[3]
def phantom(x,a,b,w,scale=.001):
    # Decoupled addends are aligned *before* injection. Each call is a live corner bank.
    a,b=a*scale,b*scale
    X,A,B,W=[t.bfloat16() for t in (x,a,b,w)]
    z=[read((X+i*A+j*B),W).float() for i,j in [(1,1),(1,0),(0,1),(0,0)]]
    bf=z[0]-z[1]-z[2]+z[3]
    q=[torch.round(t.double()*65536).long() for t in (x,a,b,w)]
    check(max(t.abs().max().item() for t in q)**2*x.shape[-1]*4<2**63,'bank overflow')
    e=(wash(*q[:3])*q[3]).sum(-1)
    return dict(bf16_nonzero=float((bf!=0).double().mean()),mw_nonzero=int((e!=0).sum()),washed=bf.numel(),
                bf16=matrix(bf),mw=e.numpy())
def compare(fp,bf,mw,B):
    t=fp.abs()
    return dict(n=fp.numel(),bf_sign=float((fp.sign()!=bf.sign()).double().mean()),
        mw_sign=float((fp.sign()!=mw.sign()).double().mean()),bf_support=float(((fp==0)!=(bf==0)).double().mean()),
        mw_support=float(((fp==0)!=(mw==0)).double().mean()),max_delta=float((mw-fp).abs().max()),
        mean_B=float(B.mean()),near=[dict(n=int(mask.sum()),flips=int(((mw.sign()!=fp.sign())&mask).sum()),
        reversals=int(((mw*fp<0)&mask).sum())) for mask in (t<=B,(t>B)&(t<=2*B),t>2*B)])
def trace(name,model,sha,L,H,labels,z,examples,names,effects,gens,swaps,diamond):
    after=weight_sha(model)
    check(sha==after,'mutated weights')
    a=np.asarray(examples,dtype=float)
    a-=a.mean(0)
    u,s,v=np.linalg.svd(a,full_matrices=False)
    coords=a@v[:3].T
    rot=lowdin(coords)
    def specimen(x):
        return np.asarray(x)[0].tolist()
    effects=np.asarray(effects)
    pairs=[]
    for i in range(len(labels)):
        for j in range(i):
            x,y=map(float,(effects[i],effects[j]))
            pairs.append(dict(a=labels[i],b=labels[j],unsigned_sum=x+y,rademacher_energy=x*x+y*y,
                              cancelled=bool(x*y<0 and abs(x+y)<.25*(abs(x)+abs(y)))))
    return dict(schema="anonymous.glasswing_trace.v1",specimen=dict(name=name,params=sum(p.numel() for p in model.parameters()),
        layers=L,heads_per_layer=H,base_weight_sha256=sha,post_washout_sha256=after,delsha_zero_verified=sha==after),
        view1_fog_vs_crystal=dict(node_labels=labels,commutator_bf16=specimen(z['bf16']),commutator_mwe6_exact=specimen(z['mw']),
            decoupled_bf16_floor=z['bf16_nonzero'],decoupled_mwe6_floor=z['mw_nonzero'],scale=.001,units="bf16 output, integer product ticks, floors are nonzero rates"),
        view2_hwang_cancellation=dict(pairs=pairs),
        view3_geode_unwinder=dict(circuit_id="centered PC scores then polar whitening",standard_basis_coords_3d=coords,
            loewdin_crystal_coords_3d=rot,token_labels=names,explained_variance_ratio=float(sum(s[:3]**2)/sum(s**2))),
        view4_diamond_hydra=dict(forward_cone_nodes=diamond,backward_cone_nodes=diamond,diamond_nodes=diamond,generations=gens),
        view5_crystallizer_gcert=dict(swaps=swaps,gcert_preview={"certified":False,"scope":"frozen port only"}))
