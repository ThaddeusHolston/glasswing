"""Independent, post-hoc paired check. Reads cached assets and the frozen test splits."""
import fence
from common import *
from pretrained import Scope,MODELS,cached_file,AutoModelForCausalLM

def diamond(L,H,goal):
    # r_i is the residual just before layer i. The residual and MLP block have a skip.
    # This is an outer approximation on the last position. No unobserved edge is deleted.
    graph={'input':['r0']}
    sites=[]
    for i in range(L):
        layer=[f'L{i}.H{j}' for j in range(H)]
        sites+=layer
        graph['r'+str(i)]=layer+['r'+str(i+1)]
        for h in layer:
            graph[h]=['r'+str(i+1)]
    rev={}
    for a,nb in graph.items():
        for b in nb:
            rev.setdefault(b,[]).append(a)
    def reach(adj,start):
        todo=[start]
        seen=set(todo)
        while todo:
            for v in adj.get(todo.pop(),[]):
                if v not in seen:
                    seen.add(v)
                    todo.append(v)
        return seen
    keep=set(sites)&reach(graph,'input')&reach(rev,goal)
    return dict(K=len(sites),retained=len(keep),ratio=len(sites)/len(keep),nodes=sorted(keep))

def exact(x,w,q):
    # Python integers allow a sweep past the signed 64-bit product-sum fast path.
    a,b=[torch.round(t.double()*(1<<q)).long().tolist() for t in (x,w)]
    z=[sum(i*j for i,j in zip(s,r)) for s,r in zip(a,b)]
    return torch.tensor([i/(1<<(2*q)) for i in z],dtype=torch.float64)

@torch.inference_mode()
def replay():
    out={}
    for key,(name,rev,tasks) in MODELS.items():
        data=json.loads((Path(os.environ.get('RUN_DIR','runs'))/(key+'.json')).read_text(encoding='utf8'))['result']
        path=Path(cached_file(name,'config.json',revision=rev,local_files_only=True)).parent
        check(digest(path/'model.safetensors')==data['files']['model.safetensors'],'weight file')
        m=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.float32,attn_implementation='eager').eval()
        s=Scope(m,key=='R3')
        for task in tasks:
            t=data['tasks'][task]
            rows=t['prompts'][40:]
            x,_,a,b=map(torch.tensor,zip(*rows))
            _,_,u=s.collect(x)
            w=s.out[a]-s.out[b]
            base=read(u,w).double()
            check(float((base>0).double().mean())==t['accuracy'][0] and abs(float(base.mean())-t['fp32_diff'][0])<1e-10,'fp baseline')
            layers=diamond(s.L,s.H,'r'+str(s.L))
            check(all(layers[k]==v for k,v in t['diamond'].items()),'full endpoint')
            record=dict(fp32=base.tolist(),test_start=40,full_readout=layers,restricted_receiver=diamond(s.L,s.H,t['selected'][2]),sweep={})
            for q in (4,6,8,10,12,14,16,20,24):
                z=exact(u,w,q)
                match=z.sign()==base.sign()
                l=torch.stack([base,torch.zeros_like(z)],-1).log_softmax(-1)
                p=torch.stack([z,torch.zeros_like(z)],-1).log_softmax(-1)
                kl=(l.exp()*(l-p)).sum(-1)
                rec=dict(agreement=int(match.sum()),n=len(z),min_abs_fp=float(base.abs().min()),max_gap=float((base-z).abs().max()),
                    accuracy=float((z>0).double().mean()),mean_binary_KL=float(kl.mean()),contrast=z.tolist())
                if q==16:
                    check(torch.equal(z,dots(u,w).double()/2**32),'cross-integer check')
                    check(abs(rec['max_gap']-t['delta_q'])<1e-10 and rec['accuracy']==t['accuracy'][2],'grid reproduction')
                record['sweep'][str(q)]=rec
            out[key+'_'+task]=record
            print(key,task,[r['agreement'] for r in record['sweep'].values()],flush=True)
        del s,m
    return out

if __name__=='__main__':
    out,cost=profile(replay)
    dump(Path(sys.argv[1]) if len(sys.argv)>1 else 'readout_audit.json',dict(result=out,profile=cost))
