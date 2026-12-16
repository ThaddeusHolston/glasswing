import fence
from common import *
import itertools
from transformers import AutoModelForCausalLM,AutoTokenizer
from transformers.utils import cached_file

MODELS={'R2':('gpt2','607a30d783dfa663caf39e06633721c8d4cfcd7e',['IOI','induction']),
'R3':('HuggingFaceTB/SmolLM2-135M','93efa2f097d58c2a74874c7e644dbc9b0cee75a2',['agreement','induction'])}
def prompts(tok,task):
    def ids(x):
        return tok.encode(x,add_special_tokens=False)
    def vocab(words):
        return [ids(' '+x)[0] for x in words.split() if len(ids(' '+x))==1]
    names=vocab('John Mary James Alice David Sarah Bob Tom Peter Susan Michael Anna Paul Jack Sam Robert Lisa Daniel George Lucy Alex Frank')
    words=vocab('house park city street school river table room book lake store building farm chair sun car rock train beach paper road bridge fish tree bird cat dog star horse red blue green gold silver black white')
    nouns=[(ids(' '+x)[0],ids(' '+x+'s')[0]) for x in 'dog cat boy girl bird horse student teacher man worker doctor player car house tree building book table child chair friend soldier officer'.split() if x not in ('man','child') and len(ids(' '+x))==len(ids(' '+x+'s'))==1]
    rs=rng(700+len(task))
    rows=[]
    seen=set()
    while len(rows)<120:
        test=len(rows)>=40
        if task=='induction':
            s=rs.choice(words,8,replace=False).tolist()
            k=4 if test else 2
            a,b=s[k],s[k+2]
            x=s+s[:k]
            y=x.copy()
            y[k],y[k+2]=b,a
        elif task=='IOI':
            a,b=rs.choice(names,2,replace=False).tolist()
            pair=[a,b] if rs.integers(2) else [b,a]
            prefix=ids('When' if test else 'After')+[pair[0]]+ids(' and')+[pair[1]]+ids(' went to the' if test else ' left the')+[int(rs.choice(words))]+ids(',')
            end=ids(' gave a book to' if test else ' sent a letter to')
            x,y=prefix+[b]+end,prefix+[a]+end
        else:
            i,j=rs.choice(len(nouns),2,replace=False)
            h=int(rs.integers(2))
            a,b=(ids(' are')[0],ids(' is')[0]) if h else (ids(' is')[0],ids(' are')[0])
            end=ids(' beside the' if test else ' near the')+[nouns[j][1-h]]
            x,y=[*ids('The'),nouns[i][h]]+end,[*ids('The'),nouns[i][1-h]]+end
        if tuple(x) not in seen:
            seen.add(tuple(x))
            rows.append((x,y,a,b))
    return rows

class Scope:
    def __init__(self,m,ll):
        self.ll=ll
        self.core=m.model if ll else m.transformer
        self.blocks=self.core.layers if ll else self.core.h
        self.norm=self.core.norm if ll else self.core.ln_f
        self.H=m.config.num_attention_heads
        self.L=len(self.blocks)
        self.out=m.lm_head.weight
        self.D=self.out.shape[1]
        self.P=[b.self_attn.o_proj if ll else b.attn.c_proj for b in self.blocks]
    def collect(self,x):
        heads=[]
        res=[]
        handles=[p.register_forward_pre_hook(lambda mod,args:heads.append(args[0][:,-1].clone())) for p in self.P]
        handles.append(self.norm.register_forward_pre_hook(lambda mod,args:res.append(args[0][:,-1].clone())))
        try:
            z=self.core(input_ids=x,use_cache=False).last_hidden_state[:,-1]
        finally:
            for h in handles:
                h.remove()
        return torch.stack(heads,1).view(len(x),-1,64),res[0],z
    def edges(self,c,h):
        d=(h-c).reshape(len(c),self.L,self.H,64)
        return torch.cat([torch.einsum('bhi,hij->bhj',d[:,i],(p.weight.T if self.ll else p.weight).reshape(self.H,64,-1))
                          for i,p in enumerate(self.P)],1)
    def direct(self,rows):
        x,y,a,b=map(torch.tensor,zip(*rows))
        c,r,u=self.collect(x)
        h,_,_=self.collect(y)
        w=self.out[a]-self.out[b]
        edge=self.edges(c,h)
        base=read(u,w).float()
        vals=[]
        quant=[]
        for part in edge.split(24,1):
            post=self.norm(r[:,None]+part)
            vals.append(read(post,w[:,None]).float()-base[:,None])
            quant.append(dots(post,w[:,None])-dots(u,w)[:,None])
        return torch.cat(vals,1),torch.cat(quant,1).double()/2**32,base,dots(u,w).double()/2**32,edge,r,u,w,c,h
    def suffix(self,rows,edges,picks):
        """Single last-token patch per head. Earlier token states are causal constants."""
        x,y,a,b=map(torch.tensor,zip(*rows))
        cache=[]
        handles=[block.register_forward_pre_hook(lambda mod,args:cache.append(args[0].clone())) for block in self.blocks]
        try:
            orig=self.core(input_ids=x,use_cache=False).last_hidden_state[:,-1]
        finally:
            for hook in handles:
                hook.remove()
        w=self.out[a]-self.out[b]
        B,T=x.shape
        if self.ll:
            cos,sin=self.core.rotary_emb(cache[0],position_ids=torch.arange(T)[None])
            def rot(z,part=False):
                c,s=(cos[:,-1:],sin[:,-1:]) if part else (cos,sin)
                return z*c[:,None]+torch.cat([-z[...,32:],z[...,:32]],-1)*s[:,None]
        state=None
        via=None
        sender,receiver=picks[0],picks[2]
        for i,block in enumerate(self.blocks):
            att=block.self_attn if self.ll else block.attn
            pre=block.input_layernorm if self.ll else block.ln_1
            mid=block.post_attention_layernorm if self.ll else block.ln_2
            z=pre(cache[i])
            def heads(q):
                return q.reshape(B,q.shape[1],-1,64).transpose(1,2)
            def qkv(t,part):
                if self.ll:
                    q=rot(heads(att.q_proj(t)),part)
                    k=rot(heads(att.k_proj(t)),part)
                    v=heads(att.v_proj(t))
                    return q,k.repeat_interleave(3,1),v.repeat_interleave(3,1)
                return tuple(heads(e) for e in att.c_attn(t).chunk(3,-1))
            q,k,v=qkv(z,False)
            clean=((q[:,:,-1:]@k.transpose(-1,-2)/8).softmax(-1)@v).transpose(1,2).reshape(B,1,self.D)
            start=cache[i][:,-1:]+self.P[i](clean)
            if state is not None:
                q1,k1,v1=qkv(pre(state),True)
                alpha=torch.cat([q1@k[:,:,:-1].transpose(-1,-2),(q1*k1).sum(-1,keepdim=True)],-1)
                beta=(alpha/8).softmax(-1)
                top=(beta[...,:-1]@v[:,:,:-1]+beta[...,-1:]*v1).transpose(1,2).reshape(B,-1,self.D)
                state=state+self.P[i](top)
                if i==receiver//self.H:
                    # Keep only receiver's response to the sender. Remove all other incoming differences.
                    j=(receiver%self.H)*64
                    alt=clean.clone()
                    alt[:,:,j:j+64]=top[:,sender:sender+1,j:j+64]
                    via=cache[i][:,-1:]+self.P[i](alt)
            new=start+edges[:,i*self.H:(i+1)*self.H]
            state=torch.cat([state,new],1) if state is not None else new
            if i==receiver//self.H:
                state=torch.cat([state,via],1)
                path_index=state.shape[1]-1
            state=state+block.mlp(mid(state))
        vals=read(self.norm(state),w[:,None])-read(orig,w)[:,None]
        return torch.cat([vals[:,:path_index],vals[:,path_index+1:]],1),vals[:,path_index]
    def joint(self,rows,picks,c,h):
        # Real last-position activation replacements. All later operations run normally.
        x,y,a,b=map(torch.tensor,zip(*rows))
        w=self.out[a]-self.out[b]
        def patch(spec):
            handles=[]
            for layer in {j//self.H for j in spec}:
                def change(mod,args,layer=layer):
                    out=args[0].clone()
                    for j,scale in spec.items():
                        if j//self.H==layer:
                            k=(j%self.H)*64
                            out[:,-1,k:k+64]=c[:,j]+scale*(h[:,j]-c[:,j])
                    return (out,)
                handles.append(self.P[layer].register_forward_pre_hook(change))
            try:
                v=self.core(input_ids=x,use_cache=False).last_hidden_state[:,-1]
            finally:
                for hook in handles:
                    hook.remove()
            return torch.stack([read(v,w).double(),dots(v,w).double()/2**32],-1)
        zero=patch({})
        singles={j:patch({j:1})-zero for j in picks}
        pairs=list(itertools.combinations(picks,2))
        mix=torch.stack([patch({i:1,j:1})-zero-singles[i]-singles[j] for i,j in pairs],1)
        return torch.stack(list(singles.values()),1),mix,zero
    def box(self,r,w,edges):
        # Exhaust the 4-sign direct path cube. Two slots, two coordinates each.
        masks=torch.tensor(list(itertools.product([-1,1],repeat=4)),dtype=edges.dtype)
        a=masks[:,:2]@edges[:,:2]
        b=masks[:,2:]@edges[:,2:]
        def corner(x):
            u=self.norm(x)
            return torch.stack([read(u,w[:,None]).double(),dots(u,w[:,None]).double()/2**32],-1)
        x=r[:,None]
        c=torch.stack([corner(x+a+b),corner(x+a),corner(x+b),corner(x).expand(-1,16,-1)])
        t=c[0]-c[1]-c[2]+c[3]
        basis=(masks[:,0:2,None]*masks[:,None,2:4]).reshape(16,4).double()
        fit=(t.transpose(1,2)@basis@basis.T/16).transpose(1,2)
        return t,c,(t-fit).square().sum(1),t.square().sum(1)

def run_task(model,tok,rows,ll,task,after):
    model.float()
    s=Scope(model,ll)
    proposal=s.direct(rows[:40])[0].abs().mean(0)
    # Choose one strong and one median port in each depth half, using proposal only.
    picks=[]
    for group in proposal.chunk(2):
        rank=group.argsort(descending=True)
        picks.extend([int(rank[j])+len(picks)//2*len(group) for j in [0,len(group)//2]])
    limit=len(proposal)
    labels=[f'L{i//s.H}.H{i%s.H}' for i in range(limit)]
    held=rows[40:]
    print(task,limit,picks,flush=True)
    def study():
        d,q,base,qbase,edges,r,u,w,c,h=s.direct(held)
        sub=edges[:,picks]
        t,corner,leak,energy=s.box(r,w,sub)
        nie,mix,untouched=s.joint(held,picks,c,h)
        return dict(d=d,q=q,base=base,qbase=qbase,t=t,corner=corner,leak=leak,energy=energy,
                    nie=nie,mix=mix,sub=sub,r=r,u=u,w=w,zero=untouched)
    f=study()
    all_nie,via=s.suffix(held,s.direct(held)[4],picks)
    validate=float((all_nie[:,picks]-f['nie'][:,:,0]).abs().max())
    print('max suffix error',validate,flush=True)
    check(validate<.005,'suffix mismatch')
    import copy
    model=copy.deepcopy(model).bfloat16()
    s=Scope(model,ll)
    b=study()
    model.float()
    direct=f['d']
    diff=f['base']
    target=f['mix'][:,:,0]
    nie=f['nie'][:,:,0]
    noise=(f['corner'][...,0]-f['corner'][...,1]).abs().sum(0)
    z=phantom(f['r'][:,None,None],f['sub'][:,:,None],f['sub'][:,None],f['w'][:,None,None])
    z2=phantom(f['r'][:,None,None],f['sub'][:,:,None],f['sub'][:,None],f['w'][:,None,None],.0001)
    def label(j):
        return labels[picks[j]]
    pairs=[]
    for k,(i,j) in enumerate(itertools.combinations(range(4),2)):
        a,b0=nie[:,i],nie[:,j]
        pairs.append(dict(nodes=[label(i),label(j)],mixed=interval(matrix(target[:,k])),mean_abs=float(target[:,k].abs().mean()),
            opposed=int((a*b0<0).sum()),strong_cancel=int(((a+b0).abs()<.25*(a.abs()+b0.abs())).sum()),
            hidden=int(((torch.maximum(a.abs(),b0.abs())<.05)&(target[:,k].abs()>=.05)).sum())))
    energy=f['energy'][:,1]
    err=f['leak'][:,1]
    res=dict(task=task,proposal_n=40,test_n=80,prompts=rows,heads=limit,selected=[labels[j] for j in picks],
        checkpoint_sha=after,fp32_diff=interval(matrix(diff)),bf16_diff=interval(matrix(b['base'])),
        mw_diff=interval(matrix(f['qbase'])),accuracy=[float((v>0).double().mean()) for v in [diff,b['base'],f['qbase']]],
        delta_q=float((f['qbase']-diff).abs().max()),bf_delta=float((b['base']-diff).abs().max()),
        all_direct=compare(direct,b['d'],f['q'],(direct-f['q']).abs()),direct_path=matrix(direct),proposal_score=matrix(proposal),
        native_path=matrix(b['d']),wrapped_path=matrix(f['q']),nie=matrix(nie),mixed=matrix(target),pairs=pairs,
        mixed_comparison=compare(target,b['mix'][:,:,0],f['mix'][:,:,1],4*max(float((f[n][...,0]-f[n][...,1]).abs().max()) for n in ('mix','nie','zero'))*torch.ones_like(target)),
        box=compare(f['t'][:,:,0],b['t'][:,:,0],f['t'][:,:,1],noise),
        grid_signed_box=torch.round(f['t'][:,:,1]*2**32).long().numpy(),
        off_contract=float(err.sum()/energy.sum()),prompt_fraction=interval(matrix(err/energy.clamp_min(1e-30))),
        diamond=dict(K=limit,retained=limit,ratio=limit/len(labels)),
        phantom=[{k:v for k,v in el.items() if k not in ('bf16','mw')} for el in (z,z2)],
        all_head_nie=matrix(all_nie),via_sender_receiver=matrix(via),via_ci=interval(matrix(via)),suffix_max_error=validate,
        path_vs_nie_mae=float((direct-all_nie).abs().mean()))
    gens=[dict(gen=1,ablated=[],active_circuit=res['selected'],ville_e_value=1.,accuracy=res['accuracy'][0])]
    return res,(res['selected'],z,matrix(f['u']),[str(i) for i in range(80)],matrix(nie.mean(0)),gens,[],labels)
@torch.inference_mode()
def pretrained(key):
    name,rev,tasks=MODELS[key]
    kw=dict(revision=rev,local_files_only=True)
    # Resolve the exact snapshot once, so all assets come from the same revision.
    path=Path(cached_file(name,'config.json',**kw)).parent
    tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
    files={p.name:digest(p) for p in path.iterdir() if p.is_file()}
    results={}
    for task in tasks:
        model=AutoModelForCausalLM.from_pretrained(path,local_files_only=True,dtype=torch.float32,attn_implementation='eager').eval()
        sha=weight_sha(model)
        rows=prompts(tok,task)
        # Precision conversion uses a distinct copy, preserving the reference trunk.
        import copy
        study=model
        results[task],args=run_task(study,tok,rows,key=='R3',task,sha)
        check(weight_sha(model)==sha,'base mutation')
        if task=='induction':
            tr=trace(name,model,sha,model.config.num_hidden_layers,model.config.num_attention_heads,*args)
        del model,study
        print(task,results[task]['off_contract'],flush=True)
    return dict(name=name,revision=rev,files=files,tasks=results),tr
