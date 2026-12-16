"""Run with python -O -B verify_bundle_v3_0.py in the master release directory."""
import fence
from check_review import *
from cold_cpu import drivers
import protected,zipfile,tempfile
from datetime import datetime,timezone
def scrub(blob,where):
    pat=r'(?i)holston|thaddeus|jellyball|jubilee|thadh|dp-cocl|[a-z]:\\users\\|(?:^|\W)[a-z]:[/\\]|/home/[a-z0-9]|/Users/[a-z0-9]|file://[a-z]|@(?:gmail|outlook)\.'
    s=blob.decode('latin1').replace('\x00','')
    hit=re.search(pat,s)
    check(not hit,'identifying string '+where+' '+str(hit))
def review_file(n):
    data=(ROOT/n).read_bytes()
    if n=='ingest_five_paradigms.py':
        a=data.index(b'def gather():');b=data.index(b'def structure(')
        data=data[:a]+b"def gather():return read(ROOT/'observations.json')\n"+data[b:]
    if n=='main.tex':
        data=re.sub(rb'\\extra\{\w+\}',b'',data)
        data=re.sub(rb'\\ifextended\\par.*?\\fi\r?\n',b'\n',data)
    if n=='build_v30.py':
        data=data.replace(b",'preprint':'glasswing_v3_0_preprint'",b"")
        data=data.replace(b"os.environ['FONTCONFIG_FILE']=str(ROOT/'fonts.conf')",b"""fontcfg=(ROOT/'fonts.conf').read_text().replace('SYSTEM_FONT_DIRECTORY',(Path(os.environ['WINDIR'])/'Fonts').as_posix())
    (ROOT/'local_fonts.conf').write_text(fontcfg,encoding='utf8')
    os.environ['FONTCONFIG_FILE']=str(ROOT/'local_fonts.conf')""")
    if n=='fonts.conf':
        data=data.replace(b'C:/Windows/Fonts',b'SYSTEM_FONT_DIRECTORY')
    if n=='run_all_v30.py':
        # The review package uses the blinded numerical archive only.
        data=data.replace(b"live=(ROOT/'protected_inputs_v3_0.json').exists()",b'live=False')
    if n.endswith('.pdf'):
        p=ROOT/n
        pages,info=extract(p)
        scrub(('\n'.join(pages)+info).encode('utf8')+pdfdata(p)[2],n)
    else:scrub(data,n)
    return data
def package():
    include=[n+'.py' for n in drivers]+'''build_paper.py build_v30.py run_all_v30.py check_review.py metrics.py ingest_five_paradigms.py
    GlasswingCoreV3.lean lean_check_v3_0.log cpu_reference.json observations.json results_v3_0_summary.json
    fonts.tex fonts.conf compat.tex neurips_2026.sty numbers_v3_0.tex shared.tex main.tex references.tex
    appendices.tex evidence.tex proof1.tex proof2.tex review_checklist.tex fig1.tex fig2.tex fig3.tex fig4.tex
    glasswing_v3_0_neurips_anonymous.tex glasswing_v3_0_neurips_anonymous.pdf README_REVIEW.md'''.split()
    files={n:review_file(n) for n in sorted(include)}
    dig={k:hashlib.sha256(v).hexdigest() for k,v in files.items()}
    files['manifest.json']=json.dumps(dig,indent=1).encode()
    zpath=ROOT/'anonymous_supplement_v3_0.zip'
    with zipfile.ZipFile(zpath,'w') as z:
        for name,b in files.items():
            info=zipfile.ZipInfo(name,(1980,1,1,0,0,0))
            z.writestr(info,b,compress_type=zipfile.ZIP_DEFLATED,compresslevel=7)
    work=Path(tempfile.mkdtemp(prefix='verified_',dir=ROOT))
    with zipfile.ZipFile(zpath) as z:
        check(z.testzip() is None and z.namelist()==list(files),'archive CRC or inventory')
        check(all(Path(k).name==k and ':' not in k for k in z.namelist()),'path component')
        z.extractall(work)
    # Couple an independent driver extraction to the final ZIP by exact source hashes.
    cold=ROOT/'clean_cpu'
    seal=read(cold/'seal.json')
    replay=cold/'replay/results_v2_1_summary.json'
    check(seal['summary']==sha(replay),'second run receipt')
    for module in drivers:
        name=module+'.py'
        check(sha(work/name)==sha(cold/name)==seal[name]==sha(ROOT/name),'driver changed '+name)
    numbers(read(replay))
    with (work/'clean_build.log').open('w',encoding='utf8') as log:
        p=sp.run([sys.executable,'-O','-B','check_review.py'],cwd=work,stdout=log,stderr=sp.STDOUT)
    check(p.returncode==0,(work/'clean_build.log').read_text(encoding='utf8',errors='replace')[-1800:])
    receipt=read(work/'checked.json')
    check(receipt['exit']==0,'clean execution')
    check(read(work/'renders_neurips/pixels.json')==read(ROOT/'renders_neurips/pixels.json'),'clean render mismatch')
    return dict(zip_sha256=sha(zpath),entries=len(files),clean_folder=work.name,exit=0,identical_review_pixels=True,matched_cpu_driver_files=len(drivers),clean_summary_sha256=sha(replay),cold_seconds=read(cold/'replay/timing.json')['wall_seconds'])
def audit():
    os.chdir(ROOT)
    result={'started_utc':datetime.now(timezone.utc).isoformat()}
    check((ROOT/'GlasswingCoreV3.lean').read_bytes().startswith((protected.old/'GlasswingCoreV21.lean').read_bytes()),'prefix comparison')
    for k in ('neurips_2026.sty','fonts.tex','compat.tex',*[s+'.py' for s in drivers]):
        check(sha(ROOT/k)==sha(protected.old/k),'immutable dependency '+k)
    result.update(lean=lean(),tex=bindings())
    print('Lean and source checks passed',flush=True)
    data=read(ROOT/'results_v3_0_summary.json')
    cold=read(ROOT/'replay/results_v2_1_summary.json')
    check(data['cpu']==cold and data['scientific']==signatures(read(protected.old/'results_v2_1_summary.json')),'CPU baseline')
    prior=read(ROOT/'five_paradigms_attestation_v3_0.json')
    check(prior['view_sha256']==sha(ROOT/'observations.json'),'view digest')
    fresh=gather()
    check(prior==read(ROOT/'five_paradigms_attestation_v3_0.json'),'re-ingestion mismatch')
    check(numbers(cold)==data,'numeric reconstruction')
    result.update(cpu_studies=len(data['scientific'])-1,scientific_hashes=data['scientific'],local_seconds=read(ROOT/'replay/timing.json')['wall_seconds'],source_digests=len(fresh['hashes']),atomic=data['atomic']['contacts'])
    print('Source data and macros matched',flush=True)
    result['pdf']={ed:pdfcheck(ed) for ed in names}
    pages,info=extract(ROOT/(names['preprint']+'.pdf'))
    check('Thaddeus Holston' in pages[0] and 'Jellyball LLC d/b/a Jubilee Cert' in pages[0],'missing credit')
    check('Thaddeus Holston' in info,'signed metadata')
    visual=read(ROOT/'visual_review.json')
    for ed in names:
        check(read(ROOT/('renders_'+ed)/'pixels.json')==visual[ed],'new pages require review')
        check(sha(ROOT/(names[ed]+'.pdf'))==visual['pdf'][ed],'PDF after inspection')
    result['visual_pages']=sum(len(visual[ed]) for ed in names)
    print('Both PDFs passed',flush=True)
    result['supplement']=package()
    print('Extracted supplement passed, checking source trees',flush=True)
    diff=protected.finish()
    tree=read(protected.record)
    result['protected_files']=sum(x.get('files',0) for x in tree['before'].values())+len(tree['before']['reference'])
    result.update(exit=0,protected_unchanged=diff['original_hashes_unchanged'],full_inventory_identical=tree['unchanged'],tree_difference=diff,finished_utc=datetime.now(timezone.utc).isoformat())
    write(ROOT/'verification_v3_0.json',result)
    print('PASS',result['visual_pages'],'pages',result['protected_files'],'original hashes. Full inventory identical:',tree['unchanged'])
if __name__=='__main__':audit()
