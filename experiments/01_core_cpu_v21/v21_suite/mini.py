import fence
from common import *
from controls import contest,moments
from torch import nn
import torch.nn.functional as F

P=29
class Mini(nn.Module):
    """Two pre-norm attention blocks with a specified circular input prior."""
    def __init__(self):
        super().__init__()
        self.embed=nn.Linear(2,32)
        self.layers=nn.ModuleList([nn.TransformerEncoderLayer(32,4,64,dropout=0,activation="gelu",
                              batch_first=True,norm_first=True) for _ in range(2)])
        self.norm=nn.LayerNorm(32)
        self.head=nn.Linear(32,P,bias=False)
    def forward(self,x,cut=None,detail=False):
        angle=x.float()*(2*torch.pi/P)
        z=self.embed(torch.stack([angle.cos(),angle.sin()],-1))
        heads=[]
        for i,l in enumerate(self.layers):
            a=l.self_attn
            q,k,v=[t.reshape(len(x),2,4,8).transpose(1,2) for t in F.linear(l.norm1(z),a.in_proj_weight,a.in_proj_bias).chunk(3,-1)]
            h=((q@k.transpose(-2,-1)/8**.5).softmax(-1)@v).transpose(1,2)
            if cut is not None and cut//4==i:
                h=h.clone()
                h[:,:,cut%4]=0
            heads.append(torch.einsum('bhi,dhi->bhd',h.mean(1),a.out_proj.weight.reshape(32,4,8)))
            z=z+a.out_proj(h.reshape(len(x),2,32))
            z=z+l.linear2(l.activation(l.linear1(l.norm2(z))))
        r=self.norm(z.mean(1))
        y=self.head(r)
        return (y,r,torch.cat(heads,1)) if detail else y
def accuracy(y,target):
    return float((y.argmax(-1)==target).double().mean())
def feats(x,sign,k):
    theta=2*np.pi*k*(x[:,0]+sign*x[:,1])/P
    return np.column_stack([np.sin(theta),np.cos(theta)])
def transplant(x,y,fit,test,truth,rs):
    # Grammar and count fixed before evaluation. Choose two harmonics without labels.
    Y=matrix(y)
    choices=[]
    for s in (-1,1):
        for k in range(1,15):
            f=feats(x,s,k)
            pred=f@np.linalg.lstsq(f[fit],Y[fit],rcond=None)[0]
            choices.append((float(np.linalg.norm(pred[fit]-Y[fit])),s,k))
    best=sorted(choices)[:2]
    u=np.column_stack([feats(x,s,k) for _,s,k in best])
    coefficients=np.linalg.lstsq(u[fit],Y[fit],rcond=None)[0]
    symbolic=u@coefficients
    # 29 public bag-of-token features. Two 29x2 factors versus four 29-vectors.
    X=np.eye(P)[x].sum(1)
    W=np.linalg.lstsq(X[fit],Y[fit],rcond=None)[0]
    V=np.linalg.svd(X[fit]@W,full_matrices=False)[2][:2].T
    linear=X@(W@V)@V.T
    out={}
    for key,v in [('symbolic',symbolic),('linear',linear),('shuffle',u@coefficients[:,rs.permutation(P)]),
                  ('silence',np.zeros_like(Y)),('rescue',Y)]:
        pred=torch.tensor(v[test])
        ref=torch.tensor(Y[test])
        err=pred-ref
        out[key]=dict(accuracy=accuracy(pred,truth[test]),KL=float(F.kl_div(pred.log_softmax(-1),ref.softmax(-1),reduction='batchmean')),
            worst=float(err.abs().max()),p95=float(err.abs().amax(-1).quantile(.95)),residual=float(err.norm()/ref.norm()))
    return dict(choices=best,coefs=coefficients,metrics=out),u
def relay(y,rs,target):
    # Separate post-logit intervention head. Injected signed pathways remain concealed from discovery.
    live=rs.choice(64,6,replace=False)
    c=np.zeros(64,dtype='int64')
    c[live]=[17,7,-7,11,-11,0]
    rows=rs.choice([-1,1],(12,len(c)))
    scores=contest(c,rows,67,5,[32,64,96,160],rs.permutation(len(c)),True)
    # Make the primary and backup carry actual test logits through the instrumented head.
    packet=torch.round(y.double()*65536).long()
    def output(mask):
        # The secondary head receives the packet only when the primary is missing.
        primary=int(mask[live[0]])
        secondary=int(mask[live[5]])*(1-primary)
        return (primary+secondary)*packet
    def assay(mask):
        # Probe the signed branch using a nonzero scalar tap of the model packet.
        v=int(packet.abs().max())
        check(v>0,'empty packet')
        def corner(signals,gate):
            coeff=sum(int(signals[j])*int(c[j]) for j in range(64))
            return v+coeff+gate+gate*coeff*v
        zero=np.zeros(64)
        return (corner(mask,1)-corner(mask,0)-corner(zero,1)+corner(zero,0))//v
    mask=np.ones(64,bool)
    before=output(mask)
    def scan():
        def observe(v):
            probe=mask.copy()
            probe[v.astype(bool)]=False
            # The closure is used for singletons only.
            return int((output(mask)-output(probe)).abs().sum())
        return [i for i in np.flatnonzero(mask).tolist() if observe(np.eye(64,dtype=int)[i])]
    gen=[]
    for i in range(3):
        # Isolate primary via the signed assay. At baseline a cut is immediately compensated.
        if i==0:
            discovered=moments(64,7,67,assay)
            found=[max(discovered,key=lambda j:abs(discovered[j]))]
        else:
            found=scan()
        gen.append(dict(gen=i+1,ablated=[str(j) for j in np.flatnonzero(~mask)],active_circuit=list(map(str,found)),
                        ville_e_value=1.,accuracy=accuracy(output(mask),target)))
        mask[found]=False
    mask[:]=True
    check(torch.equal(output(mask),before) and int(gen[1]['active_circuit'][0])==live[5],'backup')
    wash(packet,-packet,packet)
    return scores,gen,live

def train(seed,expose=False):
    torch.manual_seed(seed)
    rs=rng(seed)
    full=np.array([(i,j) for i in range(P) for j in range(i,P)])
    rs.shuffle(full)
    fit=np.arange(348)
    test=np.arange(348,len(full))
    # A public sign bit routes the second symbol through modular negation.
    signs=rs.choice([-1,1],len(full))
    raw=full.copy()
    raw[:,1]=raw[:,1]*signs%P
    x=torch.tensor(np.column_stack([raw[:,0],raw[:,1]*signs%P]))
    labels=x.sum(1)%P
    m=Mini()
    opt=torch.optim.AdamW(m.parameters(),lr=.004,weight_decay=.05)
    curve=[]
    for step in range(1,401):
        opt.zero_grad(set_to_none=True)
        loss=F.cross_entropy(m(x[fit]),labels[fit])
        loss.backward()
        opt.step()
        if step in [1,25,50,100,200,300,400]:
            with torch.no_grad():
                pred=m(x)
                curve.append([step,accuracy(pred[fit],labels[fit]),accuracy(pred[test],labels[test])])
    m.eval()
    with torch.inference_mode():
        sha=weight_sha(m)
        if expose:
            return m,x,fit,test,labels,sha
        y,r,h=m(x,detail=True)
        W=m.head.weight
        import copy
        native=copy.deepcopy(m).bfloat16()
        native.embed.register_forward_pre_hook(lambda _,args:(args[0].bfloat16(),))
        ybf=native(x).float()
        grid=dots(r[:,None],W).double()/2**32
        resp=torch.stack([m(x,cut=i) for i in range(8)],1)-y[:,None]
        rank=resp[fit].square().mean((0,2)).argsort(descending=True)
        main=int(rank[0])
        cut=m(x,cut=main)
        target=labels[test]
        z=phantom(r[test,None,None],h[test,:,None],h[test,None,:],W[target,None,None])
        scores,gens,live=relay(y[test],rs,target)
        tx,u=transplant(full,y,fit,test,labels,rs)
        # Learned two-axis clock in the pooled state. Compare fixed token order and reverse enrollment.
        R=matrix(r)
        A=np.linalg.lstsq(R[fit],u[fit,:2],rcond=None)[0]
        polar=lowdin(A)
        qr=lambda a:np.linalg.qr(a)[0]*np.sign(np.diag(np.linalg.qr(a)[1]))
        ring={}
        for k,a in [('raw',np.eye(32)[:,:2]),('polar',polar),('GS',qr(A))]:
            Y=R@a
            rot=np.linalg.svd(Y[fit].T@u[fit,:2],full_matrices=False)
            Y=Y@(rot[0]@rot[2])
            Y=Y/np.maximum(1e-12,np.linalg.norm(Y,axis=1,keepdims=True))
            ring[k]=float(np.linalg.norm(Y[test]-u[test,:2])/np.sqrt(len(test)))
        ring.update(GS_order=float(np.linalg.norm(qr(A[:,::-1])[:,::-1]-qr(A))),
                    polar_order=float(np.linalg.norm(lowdin(A[:,::-1])[:,::-1]-polar)))
        name=[f'L{i//4}.H{i%4}' for i in range(8)]
        contrast=resp[test].gather(2,target[:,None,None].expand(-1,8,1)).squeeze(-1)
        tr=trace('Mini-'+str(seed),m,sha,2,4,name,z,R[test],[str(row.tolist()) for row in full[test]],
            matrix(contrast.mean(0)),gens,[dict(step=1,circuit='pooled logits',symbolic_formula=str(tx['choices']),
                accuracy=tx['metrics']['symbolic']['accuracy'],dark_matter_fraction=tx['metrics']['symbolic']['residual'])],
            list(map(str,range(64))))
        tr['view3_geode_unwinder']['learned_ring_2d']=R[test]@polar
        vals=[v[test] for v in (y,ybf,grid)]
        delta=(vals[0]-vals[2]).abs().amax(-1)
        B=2*delta[:,None].expand(-1,P)
        margins=[v-v.gather(1,target[:,None]) for v in vals]
        rec=dict(seed=seed,sha=sha,curve=curve,accuracy=[accuracy(v,target) for v in vals],delta_q=float(delta.max()),
            margins=compare(*margins,B),signed=scores,positions=live,gen=gens,transplant=tx,ring=ring,
            ablated=main,cut_acc=accuracy(cut[test],target),hidden_effects=matrix(contrast),
            phantom={k:v for k,v in z.items() if k not in ('bf16','mw')})
        print(seed,rec['accuracy'],main,rec['cut_acc'],flush=True)
        return rec,tr
def experiment():
    torch.set_num_threads(2)
    runs=[]
    for seed in range(6201,6206):
        rec,t=train(seed)
        if not runs:
            tr=t
        runs.append(rec)
    ci={k:interval([f(r) for r in runs]) for k,f in dict(fp=lambda r:r['accuracy'][0],bf=lambda r:r['accuracy'][1],
        mw=lambda r:r['accuracy'][2],phantom=lambda r:r['phantom']['bf16_nonzero'],cut=lambda r:r['cut_acc'],
        delta=lambda r:r['delta_q']).items()}
    for k in runs[0]['transplant']['metrics']:
        for j in ['accuracy','KL','worst','residual']:
            ci[k+'_'+j]=interval([r['transplant']['metrics'][k][j] for r in runs])
    return dict(seeds=runs,ci=ci,threads=2),tr
