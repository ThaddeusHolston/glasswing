"""Blind response fitting. Only score() and run_seed() see the evaluation table."""
import fence
from common import *
import itertools
from torch import nn
from torch.nn import functional as F

class GroupNet(nn.Module):
    def __init__(self,both=False):
        super().__init__()
        self.both=both
        self.symbol=nn.Embedding(24,128)
        self.position=nn.Embedding(2,128)
        self.Q,self.K,self.V,self.O=[nn.Linear(128,128,bias=False) for _ in range(4)]
        self.hidden=nn.Sequential(nn.Linear(128,512),nn.ReLU(),nn.Linear(512,128))
        self.readout=nn.Linear(128,24,bias=False)
    def forward(self,tokens):
        z=self.symbol(tokens)+(self.position(torch.arange(2)[None]) if self.both else self.position.weight)
        def split(t):
            return t.view(len(z),2,4,32).transpose(1,2)
        q,k,v=[split(f(z)) for f in [self.Q,self.K,self.V]]
        p=(q@k.transpose(2,3)/32**.5).softmax(-1)
        a=(p@v).transpose(1,2).reshape(len(z),2,128)
        if self.both:
            r=z+self.O(a)
            return self.readout((r+self.hidden(r))[:,1,:])
        r=z[:,1]+self.O(a[:,1])
        return self.readout(r+self.hidden(r))

def predict(par,pairs):
    a,b=pairs.T
    if 'A' in par:
        z=par['A'][a]
        return par['bias']+(z*par['B'][b])@par['C']+z@par['D']
    product=par['R'][a]@par['R'][b]
    return par['bias']+(par['s'][a]*par['s'][b])[:,None]*par['w']+product.flatten(1)@par['M'].flatten(1).T

def fit(pairs,Y,r,d,mode):
    g=torch.Generator().manual_seed(123+d)
    def init(*shape):
        return nn.Parameter(torch.randn(*shape,generator=g)*.5)
    if mode=='bilinear':
        params=dict(A=init(24,5),B=init(24,5),C=init(5,r),D=init(5,r))
    else:
        params=dict(s=init(24),w=init(r),R=init(24,d,d),M=init(r,d,d))
    params['bias']=nn.Parameter(torch.zeros(r))
    opt=torch.optim.Adam(list(params.values()),lr=.05)
    def retract():
        with torch.no_grad():
            u,_,v=torch.linalg.svd(params['R'])
            params['R'].copy_(u@v)
    if mode=='hard':
        retract()
        start=torch.linalg.det(params['R']).sign().detach()
    for j in range(2800):
        loss=F.mse_loss(predict(params,pairs),Y)
        if mode!='bilinear' and j>=800:
            R=params['R']
            loss=loss+.05*((R.mT@R-torch.eye(d)).square().mean()+(params['s'].square()-1).square().mean())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if mode=='hard':
            retract()
    out={k:v.detach() for k,v in params.items()}
    changes=int((torch.linalg.det(out['R']).sign()!=start).sum()) if mode=='hard' else None
    return out,changes

def extract(pairs,centered,hard=False):
    check(len(pairs)==432 and centered.shape==(432,24),'training-only interface')
    _,spec,V=torch.linalg.svd(centered.double(),full_matrices=False)
    c=spec.square().cumsum(0)
    r=int(torch.searchsorted(c,.99*c[-1]))+1
    Q=V[:r].T.float()
    a,b=pairs.T
    identity=int(torch.stack([centered[a==j,b[a==j]].mean() for j in range(24)]).argmax())
    models={}
    for d,key in [(1,'1'),(2,'2'),(3,'3'),(3,'bilinear')]+([(3,'hard')] if hard else []):
        models[key]=fit(pairs,centered@Q,r,d,key)
    return dict(rank=r,cliff=float(spec[r-1]/spec[r]),identity=identity,spectrum=matrix(spec),Q=Q,models=models)

def score(fit_result,X,y,train,test,L):
    q=fit_result.pop('Q')
    candidates=fit_result.pop('models')
    out=dict(fit_result,Q=matrix(q),fits={})
    a,b=X.T
    def audit(x):
        prod=x[a]@x[b]
        ref=x[y]
        cos=F.cosine_similarity(prod.flatten(1),ref.flatten(1),dim=1)
        return dict(all=float(cos.mean()),held=float(cos[test].mean()),error=float((prod-ref).norm(dim=(1,2)).mean()))
    for key,(par,changed) in candidates.items():
        pred=predict(par,X)@q.T
        err=(pred-L).double()
        n=sum(p.numel() for p in par.values())+q.numel()
        row=dict(scalars=n,compression=203648/n,parameters={k:matrix(v) for k,v in par.items()},
             train_hits=int((pred[train].argmax(1)==y[train]).sum()),hits=int((pred[test].argmax(1)==y[test]).sum()),
             residual=float(err[test].square().sum()/L[test].double().square().sum()),
             cosine=float(F.cosine_similarity(pred[test].double().reshape(-1),L[test].double().reshape(-1),dim=0)))
        if 'R' in par:
            R=par['R'].double()
            e=out['identity']
            C=R@torch.linalg.inv(R[e])
            G=(C.mT@C).mean(0)
            ev,V=torch.linalg.eigh(G)
            check(float(ev.min())>0,'singular metric')
            B=(V*ev.sqrt())@V.T
            W=B@C@torch.linalg.inv(B)
            u,_,v=torch.linalg.svd(W)
            O=u@v
            s=par['s'].sign()*par['s'][e].sign()
            positive=int((torch.linalg.det(O)>0).sum())
            row.update(raw=audit(W),polar=audit(O),proper=positive,negative=24-positive,det_changes=changed,
                sign_hits=int((s[a]*s[b]==s[y]).sum()),sign_held=int((s[a[test]]*s[b[test]]==s[y[test]]).sum()),
                signs=matrix(s),weyl=matrix(W),orthogonal=matrix(O),condition=float(torch.linalg.cond(R[e])))
        out['fits'][key]=row
    check(out['fits']['3']['scalars']==out['fits']['bilinear']['scalars'],'matched budget')
    return out

def run_seed(seed,both=False,extended=False):
    torch.set_num_threads(4 if both else 1)
    last=3250 if both and not extended else 5000
    torch.manual_seed(seed)
    perms=list(itertools.permutations(range(4)))
    index={g:j for j,g in enumerate(perms)}
    table=torch.tensor([[index[tuple(g[i] for i in h)] for h in perms] for g in perms])
    check(int((table!=table.T).sum())==456,'group')
    X=torch.cartesian_prod(torch.arange(24),torch.arange(24))
    y=table.flatten()
    order=torch.randperm(576)
    tr,te=order[:432],order[432:]
    m=GroupNet(both)
    check(sum(v.numel() for v in m.parameters())==203648,'model size')
    opt=torch.optim.AdamW(m.parameters(),lr=.001,weight_decay=2.,betas=(.9,.98))
    curve=[]
    checkpoints={}
    for epoch in range(1,last+1):
        opt.zero_grad(set_to_none=True)
        F.cross_entropy(m(X[tr]),y[tr]).backward()
        opt.step()
        if epoch%250==0 or epoch in (1,400):
            with torch.no_grad():
                logits=m(X)
                good=logits.argmax(1)==y
                curve.append([epoch,int(good[tr].sum()),int(good[te].sum())])
                if extended and epoch==3250:
                    fingerprint=weight_sha(m)
                if epoch==last or (epoch==400 and not extended):
                    checkpoints[epoch]=(logits-logits.mean(1,keepdim=True),weight_sha(m))
            if epoch%1000==0 or epoch==400:
                print(seed,curve[-1],flush=True)
    # Evaluation is deferred until both fits have been frozen. No test-dependent stopping.
    torch.set_num_threads(1)
    blind={j:extract(X[tr],z[tr],seed==42 and j==last) for j,(z,_) in checkpoints.items()}
    stats={}
    for j,(z,sha) in checkpoints.items():
        s=score(blind[j],X,y,tr,te,z)
        s.update(sha256=sha,centered_logits=matrix(z))
        stats[str(j)]=s
        r=s['fits']['3']
        print('matrix',seed,j,s['rank'],s['cliff'],r['hits'],r['residual'],r['proper'],flush=True)
    keep=torch.zeros(576,dtype=torch.bool)
    keep[te]=True
    k=keep.reshape(24,24)
    collisions=int(((table!=table.T)&k&k.T).sum())//2
    nc=int(((table!=table.T)&k).sum())
    if extended:
        stats[str(last)]["at3250"]=fingerprint
    return dict(seed=seed,curve=curve,train=tr.tolist(),test=te.tolist(),noncommuting_test=nc,
        ceiling_hits=144-collisions,symmetric_score=1-nc/288,
        first_99=next((e for e,a,b in curve if a==432 and b>=143),None),checkpoints=stats)

if __name__=='__main__':
    home=Path(os.environ.get('RUN_DIR','runs'))
    home.mkdir(exist_ok=True,parents=True)
    both='--both' in sys.argv
    for i in ([int(sys.argv[-1])] if sys.argv[-1].isnumeric() else range(42,45)):
        extend='--extend' in sys.argv
        res,cost=profile(run_seed,i,both,extend)
        prefix='literal' if both else 'group'
        if extend:
            prefix='extension'
        dump(home/(prefix+str(i)+'.json'),dict(result=res,profile=cost))
        print('finished',i,cost,flush=True)
