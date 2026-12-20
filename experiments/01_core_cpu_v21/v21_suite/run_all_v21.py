"""Local-only experiment driver. The output argument must be a child of the bundle."""
import fence
from common import *
import argparse,subprocess
from concurrent.futures import ThreadPoolExecutor

def read(path):
    return json.loads(Path(path).read_text(encoding='utf8'))
def aggregate(base):
    all=read(base/'results_v2_summary.json')
    for a in ('readout_audit','head_audit'):
        all[a]=read(base/(a+'.json'))
    for name in ['neck','gqa']+[mode+str(j) for mode in ('group','literal') for j in range(42,45)]:
        all[name]=read(base/'runs'/(name+'.json'))
    all['extension44']=read(base/'runs'/'extension44.json')
    check(all['extension44']['result']['checkpoints']['5000']['at3250']==all['literal44']['result']['checkpoints']['3250']['sha256'],'seed-44 continuation')
    traces=read(base/'glasswing_trace_v1.json')
    group=[]
    for name in ['group','literal']:
        for j in range(42,45):
            s=all[name+str(j)]['result']
            ep='5000' if name=='group' else '3250'
            m=s['checkpoints'][ep]
            group.append(dict(arm=name,seed=j,epoch=int(ep),train=s['train'],test=s['test'],curve=s['curve'],
                Q=m['Q'],identity=m['identity'],rank=m['rank'],cliff=m['cliff'],model=m['fits']['3']))
    trace=dict(continuation44=all['extension44']['result']['checkpoints']['5000']['fits']['3'],schema='anonymous.glasswing_trace.v2.1',reference=traces,S4_group=group,
        GPT2_neck=all['neck']['result'],SmolLM2_GQA=all['gqa']['result'])
    dump(base/'glasswing_trace_v2_1.json',trace)
    dump(base/'results_v2_1_summary.json',all)
    return all

def run(base):
    start=time.perf_counter()
    env=os.environ.copy()
    env['RUN_DIR']=str(base/'runs')
    def execute(script,*args):
        subprocess.run([sys.executable,'-O','-B',str(ROOT/script),*args],cwd=ROOT,check=True,env=env)
    def reference():
        execute('run_all_experiments.py')
        execute('head_audit.py',str(base/'head_audit.json'))
        execute('readout_audit.py',str(base/'readout_audit.json'))
        execute('ablate.py')
    def groups():
        with ThreadPoolExecutor(3) as pool:
            list(pool.map(lambda j:execute('group.py',str(j)),range(42,45)))
        execute('group.py','--both')
        execute('group.py','--both','--extend','44')
    with ThreadPoolExecutor(2) as pool:
        a=pool.submit(reference)
        b=pool.submit(groups)
        a.result()
        b.result()
    dump(base/'timing.json',dict(wall_seconds=time.perf_counter()-start))
if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--output',default='.')
    parser.add_argument('--assemble',action='store_true')
    q=parser.parse_args()
    base=(ROOT/q.output).resolve()
    fence.permit(base)
    (base/'runs').mkdir(exist_ok=True,parents=True)
    if not q.assemble:
        run(base)
    aggregate(base)
    print('assembled all studies',flush=True)
