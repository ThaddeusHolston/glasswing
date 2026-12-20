"""Mean ablations with fixed proposal means. Each intervention covers every token."""
import fence
from common import *
from pretrained import Scope,MODELS,AutoModelForCausalLM,cached_file
import itertools

class Branch:
    def __init__(self,s,rows,means=None):
        self.s=s
        self.x,_,p,n=map(torch.tensor,zip(*rows))
        self.w=s.out[p]-s.out[n]
        self.means={} if means is None else means
        self.caches={}
        self.memo={}
        self.max_error=0.
        self.base=self.attach((),means is None)
    def key(self,j):
        return 'L%d.H%d'%divmod(j,self.s.H)
    def readout(self,u):
        return matrix((u[:,-1]*self.w).sum(1))
    def hooks(self,intervention,save=False):
        handles=[]
        by_layer={}
        for j,a in intervention.items():
            l,h=divmod(j,self.s.H)
            by_layer.setdefault(l,[]).append((h,a))
        for l in range(self.s.L):
            if save or l in by_layer:
                def hook(mod,args,l=l):
                    x=args[0].view(*args[0].shape[:2],self.s.H,64)
                    if save:
                        self.means[l]=x.mean((0,1)).clone()
                    if l in by_layer:
                        y=x.clone()
                        for h,a in by_layer[l]:
                            y[:,:,h]+=a*(self.means[l][h]-x[:,:,h])
                        return (y.reshape(args[0].shape),)
                handles.append(self.s.P[l].register_forward_pre_hook(hook))
        return handles
    def attach(self,cuts,save=False):
        states=[]
        def capture(mod,args,kwargs):
            states.append((args,kwargs))
        hooks=[b.register_forward_pre_hook(capture,with_kwargs=True) for b in self.s.blocks]
        hooks+=self.hooks(dict.fromkeys(cuts,1.),save)
        try:
            y=self.readout(self.s.core(input_ids=self.x,use_cache=False).last_hidden_state)
        finally:
            for h in hooks:
                h.remove()
        self.caches[tuple(cuts)]=(states,y)
        return y
    def get(self,cuts):
        t=tuple(cuts)
        if t not in self.caches:
            self.attach(t)
        return self.caches[t][1]
    def full(self,p):
        hooks=self.hooks(p)
        try:
            return self.readout(self.s.core(input_ids=self.x,use_cache=False).last_hidden_state)
        finally:
            for h in hooks:
                h.remove()
    def cut(self,cuts,p):
        # Restart at the first additional intervention, with the pre-existing
        # cut set active in the cached prefix and in the recomputed suffix.
        key=(tuple(cuts),tuple(sorted(p.items())))
        if key in self.memo:
            return self.memo[key]
        self.get(cuts)
        states=self.caches[tuple(cuts)][0]
        plan=dict.fromkeys(cuts,1.)|p
        hooks=self.hooks(plan)
        i=min(p)//self.s.H
        z=states[i][0][0]
        try:
            for j in range(i,self.s.L):
                args,kwargs=states[j]
                z=self.s.blocks[j](z,*args[1:],**kwargs)
                if isinstance(z,tuple):
                    z=z[0]
            v=self.readout(self.s.norm(z))
        finally:
            for h in hooks:
                h.remove()
        self.memo[key]=v
        if len(self.memo)==1 or len(self.memo)%100==0:
            self.max_error=max(self.max_error,float(max(abs(v-self.full(plan)))))
            check(self.max_error<2e-5,'suffix consistency')
        return v
    def impact(self,cuts,j):
        return self.get(cuts)-self.cut(cuts,{j:1.})
    def scan(self,cuts,sites):
        return {j:float(self.impact(cuts,j).mean()) for j in sites if j not in cuts}

def descent(pr,te,sites,steps,initial):
    cuts=[]
    records=[]
    prev=None
    for i in range(len(steps)+1):
        cur=te.get(cuts)
        record=dict(stage=i,cut=[pr.key(j) for j in cuts],ld=interval(cur),accuracy=interval(cur>0),outcomes=cur,
                    proposal_ld=float(pr.get(cuts).mean()))
        records.append(record)
        print('cuts',record['cut'],record['accuracy'][0],record['ld'][0],flush=True)
        if i==len(steps):
            break
        ranks=pr.scan(cuts,sites) if i else {j:initial[j] for j in sites}
        record['proposal_effects']={pr.key(j):v for j,v in ranks.items()}
        if prev is not None:
            rise=sorted([j for j in ranks if ranks[j]-prev[j]>.015],key=lambda j:prev[j]-ranks[j])
            roster=[]
            for j in rise:
                a=te.impact(old,j)
                b=te.impact(cuts,j)
                roster.append(dict(head=pr.key(j),proposal_gain=ranks[j]-prev[j],before=interval(a),after=interval(b),
                     gain=interval(b-a),before_values=a,after_values=b))
            record.update(roster=roster,proposal_n=len(roster),confirmed=sum(r['gain'][0]>.015 for r in roster),
                          positive_ci=sum(r['gain'][1]>0 for r in roster))
        chosen=sorted([j for j in ranks if ranks[j]>0],key=lambda j:-ranks[j])[:steps[i]]
        record['next']=[pr.key(j) for j in chosen]
        prev,old=ranks,cuts
        cuts=cuts+chosen
    return records

def tangent(te,order):
    sites=order[:8]
    A=rng(7701).choice([-1.,1.],(16,8))
    def top(x):
        return sorted([te.key(sites[j]) for j in abs(x).argsort()[-3:]])
    results=[]
    for alpha in [.05,.1,.25,.5,1.]:
        singles=np.array([te.base-te.cut([],{j:alpha}) for j in sites])
        pool=te.base-te.cut([],dict.fromkeys(sites,alpha))
        signed=np.array([te.base-te.cut([],dict(zip(sites,alpha*row))) for row in A])
        c=singles.mean(1)
        y=signed.mean(1)
        lin=A@c
        def relative(a,b):
            return float(np.linalg.norm(a-b)/np.linalg.norm(b))
        estimate=np.linalg.solve(A.T@A+1e-4*np.eye(8),A.T@y)
        ratio=relative(y,lin)
        results.append(dict(alpha=alpha,ratio=ratio,snr=-20*np.log10(ratio),recovery=relative(estimate,c),
            true_top=top(c),estimated_top=top(estimate),match=bool(top(c)==top(estimate)),hankel_safe=False,
            pooled_ratio=relative(pool,singles.sum(0)),prompt_mask_ratio=relative(signed,A@singles),
            recovered=estimate,single=singles,observed=signed,pool=pool))
        print('alpha',alpha,ratio,results[-1]['match'],flush=True)
    return dict(heads=[te.key(j) for j in sites],masks=A,curve=results)

def signature(te,l):
    pairs=list(itertools.combinations(range(9),2))
    js=list(range(l*9,l*9+9))
    singles=[te.impact([],j) for j in js]
    C=np.array([te.cut([],{js[i]:1.,js[j]:1.})-te.base+singles[i]+singles[j] for i,j in pairs])
    rms=np.sqrt((C**2).mean(1))
    def inside(groups):
        return np.array([groups[i]==groups[j] for i,j in pairs])
    same=inside(np.arange(9)//3)
    rs=rng(2121+l)
    # Every unlabeled partition into triples has the same multiplicity.
    parts=[]
    for other in itertools.combinations(range(1,9),2):
        left=sorted(set(range(1,9))-set(other))
        for more in itertools.combinations(left[1:],2):
            membership=np.zeros(9,dtype=int)
            membership[left]=2
            membership[[left[0],*more]]=1
            parts.append(inside(membership))
    check(len(parts)==280,'partitions')
    def diff(g):
        return abs(rms[~g].mean()-rms[g].mean())
    null=np.array([diff(t) for t in parts])
    exact=float(np.mean(null>=diff(same)-1e-14))
    n=sum(diff(inside(rs.permutation(9)//3))>=diff(same)-1e-14 for _ in range(10000))
    samples=rs.multinomial(80,np.ones(80)/80,4000)
    boot=np.sqrt(samples@(C**2).T/80)
    ci=np.quantile(boot[:,~same].mean(1)/boot[:,same].mean(1),[.025,.975])
    return dict(layer=l,intra=float(rms[same].mean()),cross=float(rms[~same].mean()),median_in=float(np.median(rms[same])),
        median_cross=float(np.median(rms[~same])),ratio=float(rms[~same].mean()/rms[same].mean()),ci=ci,
        exact_p=exact,permutation_p=float((int(n)+1)/10001),rms=rms,pairs=pairs,contrasts=C)

def smol(pr,te):
    layers=[float((pr.base-pr.cut([],{l*9+i:1. for i in range(9)})).mean()) for l in range(30)]
    rank=sorted(range(30),key=lambda l:-abs(layers[l]))
    print('layers',rank,flush=True)
    # A coarse search followed by a global single-head audit for the opposing-sign control.
    order=[i*9+j for i in rank for j in range(9)]
    initial=pr.scan([],order)
    fine=order[:90]
    stages=descent(pr,te,fine,[3,5],initial)
    a,b=27*9+8,27*9+7
    sib=[]
    for j in range(27*9,27*9+8):
        pre,post=te.impact([],j),te.impact([a],j)
        sib.append(dict(head=te.key(j),same=j//3==a//3,before=interval(pre),after=interval(post),
              gain=interval(post-pre),differences=post-pre))
    high,low=max(initial,key=initial.get),min(initial,key=initial.get)
    check(initial[low]<0<initial[high],'opposed pair')
    # Descriptive match uses only proposal effects and requires both magnitudes >= .015.
    choices=[(i,j) for i in initial for j in initial if initial[i]>=.015 and initial[j]<=-.015]
    pairs=[('extremes',high,low)]
    if choices:
        i,j=min(choices,key=lambda ij:abs(initial[ij[0]]+initial[ij[1]])/(initial[ij[0]]-initial[ij[1]]))
        pairs.append(('matched',i,j))
    H3={}
    for key,i,j in pairs:
        p,n=te.impact([],i),te.impact([],j)
        both=te.base-te.cut([],{i:1.,j:1.})
        H3[key]=dict(sites=[te.key(i),te.key(j)],proposal=[initial[i],initial[j]],first=interval(p),second=interval(n),
                    signed_sum=interval(p+n),joint=interval(both),mixed=interval(p+n-both),values=[p,n,both])
    indices=list(dict.fromkeys(rank[:3]+[26,27,11]))
    tests=[signature(te,l) for l in indices]
    best=te.impact([],high)
    return dict(layers=layers,rank=rank,stages=stages,sibling=sib,tests=tests,opposition=H3,global_best=te.key(high),
        all_proposal={te.key(j):v for j,v in initial.items()},best_impact=interval(best),share=float(best.mean()/te.base.mean()),
        l26h0_share=float(te.impact([],26*9).mean()/te.base.mean()))

@torch.inference_mode()
def experiment(key):
    name,rev,_=MODELS[key]
    task='IOI' if key=='R2' else 'agreement'
    data=json.loads((Path(os.environ.get('RUN_DIR','runs'))/(key+'.json')).read_text(encoding='utf8'))['result']
    rows=data['tasks'][task]['prompts']
    path=Path(cached_file(name,'config.json',local_files_only=True,revision=rev)).parent
    model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.float32,attn_implementation='eager').eval()
    def checksum():
        h=hashlib.sha256()
        for p in model.parameters():
            h.update(p.detach().cpu().contiguous().view(torch.uint8).numpy().tobytes())
        return h.hexdigest()
    sha=checksum()
    check(weight_sha(model)==data['tasks'][task]['checkpoint_sha'],'cached fp32 checkpoint')
    s=Scope(model,key=='R3')
    pr=Branch(s,rows[:40])
    te=Branch(s,rows[40:],pr.means)
    if key=='R2':
        init=pr.scan([],range(144))
        result=dict(full=descent(pr,te,list(range(144)),[3]*3,init),
            late=descent(pr,te,list(range(108,144)),[3]*3,init),
            tangent=tangent(te,sorted(init,key=lambda j:-abs(init[j]))))
    else:
        result=smol(pr,te)
    drift=max(abs(te.base-te.full({})).max(),abs(pr.base-pr.full({})).max())
    after=checksum()
    check(sha==after and drift==0,'washout')
    return dict(result,sha_before=sha,sha_after=after,drift=float(drift),parameters=sum(p.numel() for p in model.parameters()),
               max_suffix_error=max(pr.max_error,te.max_error),proposal=pr.base,held=te.base,means={str(j):matrix(t) for j,t in pr.means.items()})

if __name__=='__main__':
    for name,key in [('neck','R2'),('gqa','R3')]:
        if len(sys.argv)>1 and sys.argv[1]!=name:
            continue
        data,cost=profile(experiment,key)
        dump(Path(os.environ.get('RUN_DIR','runs'))/(name+'.json'),dict(result=data,profile=cost))
        print(name,cost,flush=True)
