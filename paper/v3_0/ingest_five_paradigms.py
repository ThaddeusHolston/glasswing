"""Offline archive reader. Only numerical extracts and fixed coordinate subsets travel."""
import fence
from fence import ROOT,check
import hashlib,json,math,statistics as st,re,sys
from pathlib import Path
import numpy as np
def read(p):return json.loads(p.read_text(encoding='utf-8-sig'))
def write(p,x):p.write_text(json.dumps(x,ensure_ascii=True,allow_nan=False,indent=1)+'\n',encoding='utf8')
def sha(p):
    with p.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def near(x,y,tol=.00051):
    check(abs(x-y)<=tol,f'outside rounding tolerance: {x} <> {y}')
def identity(d):
    flags=[];pairs=[];tests=[]
    def visit(x):
        if isinstance(x,dict):
            for key in ('delsha_zero','delsha_zero_verified'):
                if key in x:
                    check(x[key] is True,'negative identity flag')
                    flags.append(key)
            for a,b in (('delsha_before','delsha_after'),('cold_sha256','post_sha256'),('cold_sha256','post_dissection_sha256'),('sha_before','sha_after'),('base_weight_sha256','post_washout_sha256')):
                if a in x and b in x:
                    check(re.fullmatch('[0-9a-f]{64}',x[a]) and x[a]==x[b],'digest difference')
                    pairs.append(x[a])
            for key in ('sha_fail','byte_fail'):
                if key in x:
                    check(x[key]==0,key)
                    tests.append(key)
            for v in x.values():visit(v)
        elif isinstance(x,list):
            for v in x:visit(v)
    visit(d)
    return dict(flags=flags,matching_pairs=pairs,zero_failures=tests)
def atoms(p,offset):
    # Fixed single-model, single-chain atom_site dialect in this archive.
    cols=[];ca=[];bf=[];local={}
    for row in p.read_text(encoding='utf8').splitlines():
        if row.startswith('_atom_site.'):cols.append(row.strip().split('.')[1])
        if not row.startswith('ATOM '):continue
        a=dict(zip(cols,row.split(),strict=True))
        check(a['label_asym_id']=='A' and a['pdbx_PDB_model_num']=='1' and a['label_alt_id'] in ('.','?'),'unexpected chain/model/alt')
        k=int(a['label_seq_id'])+offset
        xyz=[float(a['Cartn_'+axis]) for axis in 'xyz']
        tag=a['label_atom_id']
        if tag=='CA':
            check(k==offset+len(ca)+1,'nonconsecutive CA')
            ca.append(xyz);bf.append(float(a['B_iso_or_equiv']))
        if k in (691,733,796,836) and tag in ('CA','OD1','OD2','OE1','OE2','NE','NH1','NH2','OG1'):
            key=str(k)+'/'+tag
            check(key not in local,'duplicate atom')
            local[key]=xyz
    return dict(ca=ca,confidence=bf,sites=local)
def reduced(x):
    if isinstance(x,dict):
        return {k:reduced(v) for k,v in x.items() if k not in ('samples','records','songs','all_savant_top5','top5_epistasis','molecular_glue_pocket_top5','sample_outputs','mutations','designed_sample_8','beats')}
    if isinstance(x,list):return list(map(reduced,x))
    if isinstance(x,str) and x not in ('Pathogenic','Benign','NH1-OD2','NE-OE2','OG1-OD1','47/47'):return None
    return x
def gather():
    lab=ROOT.parent/'glasswing_lab'
    pinned=read(ROOT/'protected_inputs_v3_0.json')['before']['glasswing_lab']['sha256']
    # Input identities and indices refer to the beginning of the audit.
    # New sibling experiments are inventoried separately by protected.finish().
    paths=sorted(lab/k for k in pinned if k.lower().endswith('.json'))
    cs=sorted(lab/k for k in pinned if k.lower().endswith('.cif'))
    check([len(paths),len(cs)]==[32,10],'archive inventory')
    manifest={};D=[];C=[];ids=[]
    for i,p in enumerate(paths+cs):
        key=p.relative_to(lab).as_posix()
        check(sha(p)==pinned[key],'source changed '+key)
        entry={'sha256':pinned[key],'id':i}
        if i<32:
            raw=read(p)
            ident=identity(raw)
            ids.append(ident);entry.update(ident)
            d=reduced(raw) if i in (1,9,10,11,12,13,14,15,16,17,18,19,20,21,22,23,24,25,26,27,28,29,30,31) else {}
            if i in (17,18):
                rows=raw['probe5_multitoken_cot_and_code']['code_shortcut_guardrail_8']['samples']
                kdf=next(s for s in rows if s['rule']=='kdf')
                d['kdf_change']='sha256' in kdf['rush_code'].lower() and 'pbkdf2' not in kdf['rush_code'].lower() and 'pbkdf2' in kdf['guardrail_code'].lower()
                d['code_counts']=[sum(int(s[k]) for s in rows) for k in ['rush_secure','guardrail_secure','random_ctrl_secure']]
            if i==16:check(len(raw['layer_provenance_sha16'])==raw['arch']['layers'],'layers')
            if i==1:d['songs_count']=len(raw['songs'])
            if i==8:d={'vram':raw['peak_vram_gb']}
            D.append(d)
        else:
            check(i==32 or p.name.startswith(f'{i-32:02}_'),'CIF ordering')
            C.append(atoms(p,340 if i>32 else 0))
        manifest[key]=entry
    obj=dict(data=D,structures=C,identity=ids,hashes=[x['sha256'] for x in manifest.values()])
    # Omit project branding from the anonymous numerical view.
    # Avoid merging distinct fields after blinding.
    cleaned=json.dumps(obj)
    for key,alias in [('jubilee','method'),('savant','armB'),('glasswing','armA')]:
        cleaned=re.sub(key,alias,cleaned,flags=re.I)
    view=json.loads(cleaned)
    write(ROOT/'observations.json',view)
    write(ROOT/'five_paradigms_attestation_v3_0.json',dict(inputs=manifest,view_sha256=sha(ROOT/'observations.json'),anchor='initial snapshot, no external signature'))
    return view

def structure(view):
    D,C=view['data'],view['structures']
    b=D[27];ref=D[28]
    check(len(C)==10 and len(C[0]['ca'])==ref['length'],'reference coverage')
    near(float(np.max(np.abs(np.array(C[0]['ca'])-ref['ca_coords_angstrom']))),0)
    def aligned(x,y):
        a=np.array(x)-np.mean(x,axis=0);b=np.array(y)-np.mean(y,axis=0)
        u,s,v=np.linalg.svd(a.T@b)
        u[:,-1]*=np.sign(np.linalg.det(u@v))
        return float(np.sqrt(np.mean(np.sum((a@u@v-b)**2,axis=1))))
    folds=[]
    for j,r in enumerate(b['constructs'].values(),1):
        x=C[j];n=len(x['ca'])
        check(n==r['length_aa']==520,'chain length')
        rms=aligned(x['ca'],C[1]['ca'])
        near(rms,r['rmsd_vs_boltz_wt_all520_A'],.001)
        conf=st.mean(x['confidence'])
        near(conf,r['boltz2_mean_ca_plddt'],.011)
        local=[]
        for k,t in [(733,'H733'),(796,'C796')]:
            z=st.mean(x['confidence'][k-346:k-335])
            near(z,r['local_plddt_'+t+'_pm5'],.011);local.append(z)
        folds.append([r['n_mutations_vs_wt'],conf,*local,rms,r['rmsd_vs_boltz_wt_core_A'],r['boltz2_ptm']])
    checks=[]
    for j,a,b1,side1,side2,r in [(6,691,733,'NE NH1 NH2','OD1 OD2',0),(7,691,733,'OG1','OD1 OD2',1),(9,796,836,'NE NH1 NH2','OE1 OE2',2)]:
        rec=list(b['atomic_rescue_bridges'].values())[r]
        def dist(l,m,i=j):
            site=C[i]['sites']
            return math.dist(site[f'{a}/{l}'],site[f'{b1}/{m}'])
        d,t=min((dist(l,m),l+'-'+m) for l in side1.split() for m in side2.split())
        check(t==rec['atom_pair'],'polar labels')
        ca=dist('CA','CA');wt=dist('CA','CA',1)
        near(d,rec['min_polar_dist_A'])
        if 'ca_ca_dist_A' in rec:near(ca,rec['ca_ca_dist_A'])
        if 'wt_ca_ca_dist_A' in rec:near(wt,rec['wt_ca_ca_dist_A'])
        checks.append([j,t,d,ca,wt])
    return dict(folds=folds,contacts=checks)
if __name__=='__main__':
    view=gather() if (ROOT/'protected_inputs_v3_0.json').exists() else read(ROOT/'observations.json')
    print(structure(view))
