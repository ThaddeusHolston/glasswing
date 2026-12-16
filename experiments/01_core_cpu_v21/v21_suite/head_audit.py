"""Post-hoc physical head substitution on the same five models and splits."""
import fence
from common import *
from mini import train,accuracy,P
import torch.nn.functional as F

@torch.inference_mode()
def study(m,x,fit,test,target,sha,seed):
    saved=json.loads((Path(os.environ.get('RUN_DIR','runs'))/'R1.json').read_text(encoding='utf8'))['result']['seeds'][seed-6201]
    check(saved['sha']==sha,'trained subject changed')
    ref=m(x)
    one=[m(x,cut=j) for j in range(8)]
    j=int(torch.stack([(y[fit]-ref[fit]).square().mean() for y in one]).argmax())
    check(j==saved['ablated'],'head changed')
    layer=m.layers[j//4]
    select=slice(j%4*8,j%4*8+8)
    h=[]
    handles=[layer.norm1.register_forward_hook(lambda mod,args,y:h.append(y.clone())),
        layer.self_attn.out_proj.register_forward_pre_hook(lambda mod,args:h.append(args[0][:,:,select].clone()))]
    try:
        m(x)
    finally:
        for handle in handles:
            handle.remove()
    inputs=matrix(h[0]).reshape(-1,32)
    output=matrix(h[1]).reshape(-1,8)
    a=matrix(x).reshape(-1)
    b=matrix(x.flip(1)).reshape(-1)
    rows=(fit[:,None]*2+[0,1]).flatten()
    # Two shared phase functions, with token-specific orientation.
    candidates=[]
    for sign in (1,-1):
        for k in range(1,15):
            phase=(a+sign*b)*k*(2*np.pi/P)
            M=np.stack([np.sin(phase),np.cos(phase)],1)
            design=np.column_stack([np.ones(len(rows)),M[rows]])
            w=np.linalg.lstsq(design,output[rows],rcond=None)[0]
            candidates.append((np.linalg.norm(design@w-output[rows]),sign,k,M))
    top=sorted(candidates,key=lambda t:t[:3])[:2]
    f=np.column_stack([np.ones(len(a)),top[0][3],top[1][3]])
    W=np.linalg.lstsq(f[rows],output[rows],rcond=None)[0]
    predict=f@W
    A=np.linalg.lstsq(inputs[rows],output[rows],rcond=1e-6)[0]
    v=np.linalg.svd(inputs[rows]@A,full_matrices=False)[2][:1].T
    linear=(inputs@(A@v))@v.T
    shuffle=predict.reshape(-1,2,8).copy()
    for ix in [fit,test]:
        shuffle[ix]=shuffle[rng(seed).permutation(ix)]
    def replace(values,second=None):
        def before(mod,args):
            t=args[0].clone()
            t[:,:,select]=torch.as_tensor(values.reshape(-1,2,8),dtype=t.dtype)
            return (t,)
        handle=layer.self_attn.out_proj.register_forward_pre_hook(before)
        try:
            return m(x,cut=second)
        finally:
            handle.remove()
    def measure(y):
        v=y[test].double()
        z=ref[test].double()
        return dict(accuracy=accuracy(v,target[test]),KL=float(F.kl_div(v.log_softmax(-1),z.softmax(-1),reduction='batchmean')),
            worst=float((z-v).abs().max()),relative=float((z-v).norm()/z.norm()))
    null=np.zeros_like(output)
    check(torch.equal(replace(null),one[j]) and torch.equal(replace(output),ref),'hook controls')
    metrics={k:measure(replace(v)) for k,v in [('symbolic',predict),('rank1',linear),('shuffle',shuffle),
             ('cut',null),('original',output)]}
    # A candidate surviving head is tested alongside the primary, with all downstream operations live.
    effects={}
    for i in range(8):
        if i==j:
            continue
        both=replace(null,i)
        before=(one[i]-ref)[test]
        after=(both-one[j])[test]
        effects[str(i)]=dict(before_l2=float(before.norm(dim=-1).mean()),after_l2=float(after.norm(dim=-1).mean()),
            mixed_l2=float((before-after).norm(dim=-1).mean()),joint_acc=accuracy(both[test],target[test]),
            baseline_acc=accuracy(one[i][test],target[test]),later=i//4>j//4)
    check(weight_sha(m)==sha and torch.equal(m(x),ref),'restoration')
    return dict(seed=seed,sha=sha,head=j,frequencies=[r[1:3] for r in top],coefficients=W,metrics=metrics,other_head_cuts=effects)
def experiment():
    torch.set_num_threads(2)
    rows=[study(*train(seed,expose=True),seed) for seed in range(6201,6206)]
    ci={k:{a:interval([r['metrics'][k][a] for r in rows]) for a in row} for k,row in rows[0]['metrics'].items()}
    return dict(seeds=rows,ci=ci)
if __name__=='__main__':
    out,cost=profile(experiment)
    print(out['ci'])
    dump(Path(sys.argv[1]) if len(sys.argv)>1 else 'head_audit.json',dict(result=out,profile=cost))
