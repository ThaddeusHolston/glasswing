"""Recompute scientific checks directly from transcripts, separately from plotting."""
import fence
from fence import check
import itertools, json
from pathlib import Path
import numpy as np

def compare(data,trace):
    outcomes={}
    def result(k):
        folder='' if k.endswith('_audit') else 'runs/'
        x=json.loads(Path(folder+k+'.json').read_text(encoding='utf8'))
        check(data[k]==x and x['profile']['seconds']>0,'study shard '+k)
        return x['result']
    for key in ['head_audit','readout_audit']:
        result(key)
    perms=list(itertools.permutations(range(4)))
    ids=np.array([[perms.index(tuple(p[i] for i in q)) for q in perms] for p in perms])
    check((ids!=ids.T).sum()==456,'commutativity')
    a,b=np.indices((24,24)).reshape(2,-1)
    y=ids.ravel()
    total=0
    models=0
    for j,k in enumerate(['group42','group43','group44','literal42','literal43','literal44','extension44']):
        s=result(k)
        T,U=s['train'],s['test']
        check(len(T)==432 and len(U)==144 and sorted(T+U)==list(range(576)),'group split')
        sym=np.isin(24*b+a,U)&(y!=ids.T.ravel())
        check(s['ceiling_hits']==144-sym[U].sum()//2,'symmetric ceiling')
        for ep,c in s['checkpoints'].items():
            total+=1
            z=np.array(c['centered_logits'])
            record=next(t for t in s['curve'] if t[0]==int(ep))
            check(record[1:]==[int((z[I].argmax(1)==y[I]).sum()) for I in (T,U)],'network hits')
            train=z[T]
            sv=np.linalg.svd(train,compute_uv=False)
            r=int(np.searchsorted(np.cumsum(sv**2),.99*(sv@sv)))+1
            e=np.argmax([train[a[T]==i,b[T][a[T]==i]].mean() for i in range(24)])
            check(r==c['rank'] and e==c['identity'] and np.isclose(sv[r-1]/sv[r],c['cliff']),'blind statistics')
            Q=np.array(c['Q'])
            for tag,model in c['fits'].items():
                models+=1
                param={t:np.array(u) for t,u in model['parameters'].items()}
                check(model['scalars']==Q.size+sum(x.size for x in param.values()),'storage')
                if tag=='bilinear':
                    A=param['A'][a]
                    x=param['bias']+(A*param['B'][b])@param['C']+A@param['D']
                else:
                    p=param
                    x=p['bias']+(p['s'][a]*p['s'][b])[:,None]*p['w']+np.einsum('nij,kij->nk',p['R'][a]@p['R'][b],p['M'])
                    u=np.array(model['orthogonal'])
                    check(np.max(abs(u.transpose(0,2,1)@u-np.eye(u.shape[-1])))<1e-8,'polar')
                    check(sum(np.linalg.det(u)>0)==model['proper'],'rotation count')
                    g=np.array(model['signs'])
                    check(sum(g[a]*g[b]==g[y])==model['sign_hits'],'sign score')
                    for field,method in [('orthogonal','polar'),('weyl','raw')]:
                        H=np.array(model[field])
                        X=(H[a]@H[b]).reshape(576,-1)
                        Y=H[y].reshape(576,-1)
                        cos=(X*Y).sum(1)/(np.linalg.norm(X,axis=1)*np.linalg.norm(Y,axis=1))
                        check(np.isclose(cos.mean(),model[method]['all']) and np.isclose(cos[U].mean(),model[method]['held']),'multiplication')
                pred=x@Q.T
                check((pred[U].argmax(1)==y[U]).sum()==model['hits'],'prediction '+k+' '+ep+' '+tag)
                check(np.isclose(np.sum((pred[U]-z[U])**2)/np.sum(z[U]**2),model['residual'],rtol=1e-5),'energy')
            check(c['fits']['3']['scalars']==c['fits']['bilinear']['scalars'],'matched size')
        last=s['checkpoints'][str(s['curve'][-1][0])]
        m=last['fits']['3']
        if j<6:
            t=trace['S4_group'][j]
            check(t['model']==m and t['Q']==last['Q'] and t['train']==T and t['test']==U,'trace group')
        else:
            check(trace['continuation44']==m and last['at3250']==data['literal44']['result']['checkpoints']['3250']['sha256'],'continuation')
        outcomes[k]=dict(net=s['curve'][-1][2],fit=m['hits'],rank=last['rank'],cliff=last['cliff'],energy=m['residual'],polar=m['polar']['all'])
    n,g=result('neck'),result('gqa')
    for s,size,k in [(n,124439808,'GPT2_neck'),(g,134515008,'SmolLM2_GQA')]:
        check(len(s['proposal'])==40 and len(s['held'])==80 and s['parameters']==size,'subjects')
        check(s['sha_before']==s['sha_after'] and s['drift']==0 and s==trace[k],'probe restoration')
    for arm in (n['full'],n['late'],g['stages']):
        for i,t in enumerate(arm):
            z=np.array(t['outcomes'])
            check(len(z)==80 and np.isclose(z.mean(),t['ld'][0]) and (z>0).mean()==t['accuracy'][0],'accuracy')
            if 'next' in t:
                d=t['proposal_effects']
                check(all(d[h]>0 for h in t['next']) and arm[i+1]['cut']==t['cut']+t['next'],'recursive')
                check(sorted(d.values(),reverse=True)[:len(t['next'])]==[d[h] for h in t['next']],'proposal rank')
            if 'roster' in t:
                old=arm[i-1]['proposal_effects']
                check({h for h in d if d[h]-old[h]>.015}=={v['head'] for v in t['roster']},'conditional effects')
                check(t['confirmed']==sum(np.mean(np.array(v['after_values'])-v['before_values'])>.015 for v in t['roster']),'held confirmation')
    A=np.array(n['tangent']['masks'])
    for r in n['tangent']['curve']:
        J=np.array(r['single'])
        c=J.mean(1)
        z=np.array(r['observed']).mean(1)
        rho=np.linalg.norm(z-A@c)/np.linalg.norm(A@c)
        w=np.linalg.solve(A.T@A+1e-4*np.eye(8),A.T@z)
        matched=set(np.argsort(abs(w))[-3:])==set(np.argsort(abs(c))[-3:])
        check(np.isclose(rho,r['ratio']) and matched==r['match'] and not r['hankel_safe'],'linear boundary')
        check(np.isclose(-20*np.log10(rho),r['snr']) and np.isclose(np.linalg.norm(w-c)/np.linalg.norm(c),r['recovery']),'SNR')
        check(np.isclose(np.linalg.norm(np.array(r['pool'])-J.sum(0))/np.linalg.norm(J.sum(0)),r['pooled_ratio']),'pool')
    check(len(g['all_proposal'])==270 and len(n['full'][0]['proposal_effects'])==144,'coverage')
    check(g['rank'][:3]==[r['layer'] for r in g['tests']],'layer ranking')
    for t in g['tests']:
        C=np.array(t['contrasts'])
        check(C.shape==(36,80),'joint effects')
        rms=np.sqrt((C**2).mean(1))
        M=np.array([a//3==b//3 for a,b in t['pairs']])
        check(M.sum()==9 and np.isclose(t['ratio'],rms[~M].mean()/rms[M].mean()),'GQA contrast')
        def statistic(S):
            return abs(rms[~S].mean()-rms[S].mean())
        hits=0
        for pair in itertools.combinations(range(1,9),2):
            c=set(range(1,9))-set(pair)
            for pair2 in itertools.combinations(sorted(c)[1:],2):
                sets=[{0,*pair},{min(c),*pair2},c-{min(c),*pair2}]
                W=np.array([any(a in s and b in s for s in sets) for a,b in t['pairs']])
                hits+=int(statistic(W)>=statistic(M)-1e-14)
        check(hits/280==t['exact_p'],'label exact test')
    return dict(group=outcomes,checkpoints=total,fits=models,pretrained_heads=414,held_pair_tests=108,parameter_drifts=[n['drift'],g['drift']],
        signed_ratios=[r['ratio'] for r in n['tangent']['curve']],gqa_ratios=[r['ratio'] for r in g['tests']])
