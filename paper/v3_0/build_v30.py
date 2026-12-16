"""Cache-only XeTeX and Poppler. Compare each page to the saved review digest."""
import fence
from build_paper import binary,command,pdfdata,linenumbers,extract,render
from fence import ROOT,check
from pathlib import Path
import os,sys,hashlib,json,re,subprocess as sp
from PIL import Image,ImageDraw
names={'neurips':'glasswing_v3_0_neurips_anonymous','preprint':'glasswing_v3_0_preprint'}
def sheets(paths,ed):
    hashes={}
    for j in range(0,len(paths),4):
        sheet=Image.new('RGB',(1000,1300),'#becad3')
        for i,p in enumerate(paths[j:j+4]):
            im=Image.open(p).convert('RGB')
            hashes[p.name]=hashlib.sha256(im.tobytes()).hexdigest()
            im.thumbnail((496,646))
            sheet.paste(im,((i%2)*500+2,(i//2)*650+2))
        sheet.save(ROOT/('renders_'+ed)/('sheet-%02d.png'%(j//4+1)))
    (ROOT/('renders_'+ed)/'pixels.json').write_text(json.dumps(hashes,indent=1))
def build(ed,quick=False):
    name=names[ed]
    cmd=[binary('tectonic'),'-C','-Z','search-path='+str(Path(os.environ['WINDIR'])/'Fonts').replace(os.sep,'/'),'--keep-logs','--reruns','1' if quick else '2',name+'.tex']
    line=ROOT/'numbers.tex'
    if ed=='neurips':line.write_text('')
    os.environ['FONTCONFIG_FILE']=str(ROOT/'fonts.conf')
    os.environ['XDG_CACHE_HOME']=str(ROOT/'compiler_cache')
    pdf=ROOT/(name+'.pdf')
    def compile_tex():
        p=sp.run(cmd,cwd=ROOT,stdout=sp.PIPE,stderr=sp.STDOUT)
        s=p.stdout.decode('utf8','replace')
        (ROOT/(name+'.build.txt')).write_text(s,encoding='utf8')
        check(p.returncode==0,s[-1500:])
        return s
    log=compile_tex()
    if ed=='neurips' and not quick:
        line.write_text(linenumbers(pdf),encoding='utf8')
        log=compile_tex()
    pages,info=extract(pdf)
    for j,p in enumerate(pages):
        rows=[' '.join(z.split()) for z in p.splitlines() if z.strip()]
        print(ed[:1],j+1,len(rows),rows[0][:52],'/ ',rows[-2][:35] if len(rows)>1 else '',flush=True)
    print([s for s in log.splitlines() if 'warning:' in s][:8])
    if not quick:
        counts=len(pages)
        folder=ROOT/('renders_'+ed)
        render(pdf,folder,120)
        paths=[folder/('page-'+str(j+1).zfill(len(str(counts)))+'.png') for j in range(counts)]
        sheets(paths,ed)
        print(ed,'rendered',counts,flush=True)
if __name__=='__main__':
    sys.stdout.reconfigure(encoding='utf8')
    for ed in names:
        if ed in sys.argv or not set(sys.argv)&set(names):build(ed,'--quick' in sys.argv)
