import fence
from common import *
import math,itertools
from functools import lru_cache
from scipy.stats import beta

def bf16(x):
    x=np.asarray(x,dtype=np.float64)
    _,e=np.frexp(x)
    # Power of two scaling is exact around every half-way value.
    k=np.maximum(e-8,-133)
    y=np.ldexp(np.rint(np.ldexp(x,-k)),k)
    return np.where(abs(y)>=2.**128,np.copysign(np.inf,y),y)
def S1():
    x=1+2**-8+2**-40
    check(bf16(x)==1+2**-7 and bf16(np.float32(x))==1,'double-round witness')
    check(np.array_equal(bf16([1+2**-8,1+3*2**-8,2**-134,-3*2**-134]),[1,1+2**-6,0,-2**-132]),'ties')
    check(np.isinf(bf16(2.**128-2.**119)) and np.isfinite(bf16(2.**128-2.**120*3)),'range')
    def carry(a,b):
        h,l=divmod(a,1<<64)
        g,r=divmod(b,1<<64)
        c,s=divmod(l+r,1<<64)
        if not -(1<<63)<=h+g+c<1<<63:
            raise OverflowError
        return ((h+g+c)<<64)+s
    check(carry(-2**127,2**127-1)==-1 and carry(2**64-1,1)==2**64,'carry')
    for end,add in [(2**127-1,1),(-2**127,-1)]:
        try:
            carry(end,add)
        except OverflowError:
            continue
        raise RuntimeError('unchecked overflow')
    rs=rng(6101)
    a=bf16(rs.integers(-256,257,(4096,64))*np.exp2(rs.integers(0,19,(4096,64))))
    def f(t):
        seq=np.zeros(len(t))
        acc=seq.copy()
        c=seq.copy()
        for v in t.T:
            seq=bf16(seq+v)
            y=bf16(v-c)
            z=bf16(acc+y)
            c=bf16(bf16(z-acc)-y)
            acc=z
        p=t
        while p.shape[1]>1:
            p=bf16(p[:,::2]+p[:,1::2])
        total=t.astype(np.int64).sum(1)
        exact=bf16(total)
        return dict(serial=seq,pairwise=p[:,0],compensated=acc,fp32=bf16(t.astype('f').sum(1)),exact=exact)
    out={}
    for n in (4,8,16,32,64):
        t=a[:,:n]
        v,w=f(t),f(t[:,::-1])
        out[n]={k:dict(order_changes=int((v[k]!=w[k]).sum()),mismatches=int((v[k]!=v['exact']).sum()),
                       mae=float(np.abs(v[k]-v['exact']).mean())) for k in v}
    return dict(depth=out,double_round=[x,float(bf16(x)),float(bf16(np.float32(x)))],ties=[0,2],count=4096)
def S2():
    rs=rng(6102)
    out=[]
    for k in [1,10,100,1000,10000]:
        q=np.linalg.qr(rs.normal(size=(32,6)))[0]
        r=np.linalg.qr(rs.normal(size=(6,6)))[0]
        u=(q*np.geomspace(1,1/math.sqrt(k),6))@r.T
        def gs(x):
            a,b=np.linalg.qr(x)
            return a*np.sign(np.diag(b))
        for mask in [np.arange(6),np.array([0,2,4,5]),np.array([1,2,5])]:
            x=u[:,mask]
            w=rs.normal(size=(32,5))
            for method in ['presort','eigh','GS','staleGS']:
                y0=lowdin(x) if method in ['presort','eigh'] else gs(x)
                errors=[]
                for _ in range(50):
                    perm=rs.permutation(len(mask))
                    xp=x[:,perm]
                    inv=perm.argsort()
                    if method=='presort':
                        y=lowdin(xp[:,inv])
                    elif method=='staleGS':
                        pi=rs.permutation(6)
                        y=gs(u[:,pi])[:,pi.argsort()][:,mask]
                    else:
                        y=(lowdin if method=='eigh' else gs)(xp)[:,inv]
                    errors.append([np.linalg.norm(y-y0),np.linalg.norm(y@y.T-y0@y0.T),np.linalg.norm((y-y0).T@w)])
                out.append(dict(k=k,survivors=len(mask),method=method,max=np.max(errors,0)))
    schedule=[(7,1),(8,-1),(7,1),(13,5),(10,-5)]
    count=0
    for order in set(itertools.permutations(schedule)):
        b=Bank(torch.tensor(0))
        for key,val in order:
            b.apply(key,torch.tensor(val))
        check(b.serve()==0,'reorder')
        try:
            b.apply(7,torch.tensor(4))
        except ValueError:
            count+=1
    cold=Bank(torch.tensor(0))
    for t in (cold,b):
        t.apply(7,torch.tensor(1))
    check(int(cold.serve())==1 and int(b.serve())==0 and count==60,'redelivery')
    return dict(frames=out,orders=count,duplicate_hot=int(b.serve()),duplicate_cold=int(cold.serve()))

def bits(x):
    return (x-1).bit_length()
@lru_cache(None)
def lengths(n,r):
    return [1<<bits(math.comb(n-j-1,r-1)) for j in range(n-r+1)]
def split(n,d,test):
    lo,out=0,[]
    for r in range(d,0,-1):
        budget=bits(math.comb(n-lo,r))+int(r>1)
        widths=lengths(n-lo,r)
        l,h=0,len(widths)
        while h-l>1:
            budget-=1
            mid,cap=l,1<<budget
            while mid<h and widths[mid]<=cap:
                cap-=widths[mid]
                mid+=1
            check(mid>l,'width')
            if mid==h or test(lo,lo+mid):
                h=mid
            else:
                l=mid
        lo+=l
        out.append(lo)
        lo+=1
    return out
def unknown(n,test):
    def rec(i,j):
        if not test(i,j):
            return []
        if i+1==j:
            return [i]
        k=(i+j)//2
        return rec(i,k)+rec(k,j)
    return rec(0,n)
@lru_cache(None)
def masks(n,d,p):
    check(p>n and all(p%i for i in range(2,math.isqrt(p)+1)),'prime')
    xs=np.arange(n,dtype=object if p*n>2**63-1 else np.int64)
    v=np.ones(n,dtype=np.int64)
    rows=[v]
    for j in range(1,2*d):
        v=v*xs%p
        rows.extend((v>>i)&1 for i in range(bits(p)))
    return np.array(rows)
def moments(n,d,p,observe):
    # d may be an upper bound. H_D has exact rank s over the prime field.
    # Preserve exact integer oracle values even beyond the binary64 precision range.
    def tick(a):
        return int(a) if isinstance(a,(int,np.integer)) else round(a)
    data=[tick(observe(mask)) for mask in masks(n,d,p)]
    w=bits(p)
    m=[data[0]%p]+[sum(c<<j for j,c in enumerate(data[i:i+w]))%p for i in range(1,len(data),w)]
    def solve(mat):
        for j in range(len(mat)):
            i=next((z for z in range(j,len(mat)) if mat[z][j]%p),None)
            if i is None:
                return None
            mat[i],mat[j]=mat[j],mat[i]
            row=[x*pow(mat[j][j],-1,p)%p for x in mat[j]]
            for k in range(len(mat)):
                if k!=j:
                    mat[k]=[(x-mat[k][j]*y)%p for x,y in zip(mat[k],row)]
            mat[j]=row
        return [v[-1] for v in mat]
    for s in range(d,0,-1):
        c=solve([m[i:i+s]+[-m[i+s]] for i in range(s)])
        if c is not None:
            roots=[i for i in range(n) if sum(v*pow(i,j,p) for j,v in enumerate(c+[1]))%p==0]
            if len(roots)!=s:
                return {}
            a=solve([[pow(x,j,p) for x in roots]+[m[j]] for j in range(s)])
            if any(sum(v*pow(x,i,p) for x,v in zip(roots,a))%p!=y for i,y in enumerate(m)):
                return {}
            return {x:(v if v<=p//2 else v-p) for x,v in zip(roots,a)}
    return {}
def contest(c,rows,p,d,cap,order,extra=False):
    n=len(c)
    truth=set(np.flatnonzero(c).tolist())
    out={}
    def log(key,ans,count,elapsed,history=None):
        ans=set(map(int,ans))
        if history is None:
            history=[(count,i) for i in ans]
        hit={b:[i for t,i in history if t<=b] for b in cap}
        out[key]=dict(cubes=count,seconds=time.perf_counter()-elapsed,correct=ans==truth,
            recall=len(ans&truth)/len(truth),support=sorted(ans),
            at={b:[len(set(v)&truth)/len(truth),len(set(v)&truth)/max(1,len(v)),int(set(v)==truth)] for b,v in hit.items()})
    for key,R,early,blind,noise in [('unsigned',1,False,False,0),('batch12',12,False,False,0),('early12',12,True,False,0),
            ('early10',10,True,False,0),('unknown',10,True,True,0),('noisy_split',10,True,False,.51)]:
        t=time.perf_counter()
        count=0
        def test(i,j):
            nonlocal count
            for k in range(R):
                val=c[i:j].sum() if key=='unsigned' else c[i:j]@rows[k,i:j]
                count+=1
                if abs(val+noise)>noise:
                    if not early:
                        count+=R-1-k
                    return True
            return False
        ans=unknown(n,test) if blind else split(n,d,test)
        log(key,ans,count,t)
    for key,bound,noise in [('moments',d,0),('unknown_bound',d+2,0),('below_half',d,.49),('above_half',d,.51)]:
        t=time.perf_counter()
        count=0
        def observe(v):
            nonlocal count
            count+=1
            return int(v@c) if noise==0 else v@c+noise
        ans=moments(n,bound,p,observe)
        log(key,ans.keys(),count,t)
        out[key]['signed_exact']=ans=={i:int(c[i]) for i in truth}
    for key,seq in [('singleton',range(n)),('random',order)]:
        t=time.perf_counter()
        hist=[(j,int(i)) for j,i in enumerate(seq,1) if c[i]]
        log(key,[i for j,i in hist],n,t,hist)
    if extra:
        # A two-coordinate path query observes the pair sum, then resolves both by one singleton.
        t=time.perf_counter()
        hist=[]
        for j in range(0,n,2):
            v=c[j:j+2].sum()
            u=c[j]
            hist.extend((j+2,j+k) for k,a in enumerate([u,v-u]) if a)
        log('pair_path',[i for j,i in hist],n,t,hist)
    return out
def S3():
    n,d=1024,8
    cases=[]
    for seed in [6103,*range(7110,7210)]:
        rs=rng(seed)
        truth=sorted(rs.choice(n,d,replace=False))
        rows=rs.choice([-1,1],(12,n))
        c=np.zeros(n,dtype='int64')
        c[truth]=[7,-7]*4 if seed==6103 or seed%2 else rs.choice([-13,-7,7,13],d)
        rec=contest(c,rows,1031,d,[166,315,369,804,1024],rs.permutation(n))
        cases.append(dict(seed=seed,truth=truth,weights=c[truth],scores=rec))
    a=cases[0]['scores']
    check([a[k]['cubes'] for k in ['unsigned','batch12','early12','early10','moments']]==[41,804,369,315,166],'seed costs')
    agg={}
    for name in a:
        vals=[j['scores'][name] for j in cases[1:]]
        agg[name]={k:interval([v[k] for v in vals]) for k in ['correct','cubes','recall','seconds']}
        agg[name]['at']={b:np.mean([v['at'][b] for v in vals],0) for b in vals[0]['at']}
    return dict(seed=cases[0],cases=cases[1:],aggregate=agg)
def binci(v):
    k=int(np.sum(v))
    n=len(v)
    return [k/n,0 if k==0 else float(beta.ppf(.025,k,n-k+1)),1 if k==n else float(beta.ppf(.975,k+1,n-k))]
def S4():
    rs=rng(6104)
    A=[0,1025,2050]
    n=3075
    req=2+np.array([i.bit_length() for i in range(1,n+1)])
    keep=np.ones(n,bool)
    keep[A]=False
    data={}
    for trial in [0,.35,.5,.7]:
        records={k:[] for k in ('priced','free')}
        for _ in range(100):
            # Number of successive correct predictions before the first miss.
            run=rs.geometric(.75,(100,n))-1
            if trial:
                shared=rs.geometric(1-trial,(100,1))-1
                run[:,A]=np.where(rs.random((100,3))<.75,shared,rs.geometric(1-trial,(100,3))-1)
            for name,r in [('priced',req),('free',2*np.ones(n,dtype=int))]:
                cross=run>=r
                false=cross[:,keep].sum(1) if trial else cross.sum(1)
                true=cross[:,A].sum(1) if trial else np.zeros(100)
                total=cross.sum(1)
                cost=np.minimum(run+1,r).sum(1)
                records[name].append(np.column_stack([false,true,false/np.maximum(total,1),cost,
                    (cross*r).sum(1),cross[:,A]]))
        for name,blocks in records.items():
            a=np.concatenate(blocks)
            key=str(trial)+'_'+name
            data[key]=dict(fwer=binci(a[:,0]>0),fdp=float(a[:,2].mean()),fdp_se=float(a[:,2].std(ddof=1)/100),
                power=float(a[:,1].mean()/3) if trial else None,any_power=binci(a[:,1]>0) if trial else None,
                power_by_slot=[binci(col) for col in a[:,5:].T] if trial else [],
                mean_observations=float(a[:,3].mean()),mean_crossing_time=float(a[:,4].sum()/max(1,a[:,:2].sum())),
                schedules=a.astype(float))
    return dict(summary={k:{i:j for i,j in v.items() if i!='schedules'} for k,v in data.items()},
        runs={k:v['schedules'] for k,v in data.items()},schedule_n=10000,
        analytic_none=[float(np.prod(1-4.**(-req[keep]))),float((15/16)**3072)])
