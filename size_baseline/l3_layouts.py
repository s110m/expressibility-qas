"""Noise-aware Qiskit level-3 initial layouts, computed with the paper's own functions
(examples/compiler_layout_baselines.py, also on branch es_expressibility_mapping).
  l3_layouts.py            -> size_baseline/l3_layouts.json for the 45 pairs
  l3_layouts.py --check DIR -> recompute the published layouts in a checkout of that
                              branch at DIR and compare"""
import sys, os, json, glob, importlib.util
R=os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
W=os.path.abspath(sys.argv[sys.argv.index('--check')+1]).replace('\\','/') if '--check' in sys.argv else R
os.chdir(R); sys.path[:0]=[R+'/examples',R+'/size_baseline']
sp=importlib.util.spec_from_file_location('clb',W+'/examples/compiler_layout_baselines.py')
clb=importlib.util.module_from_spec(sp); sp.loader.exec_module(clb)
from pairs import pairs
def l3(run,cfg):
    clb.configs.clear()
    circ,sol,q=clb.build_circuit(run,cfg)
    lay,_,info=clb.qiskit_layout(circ,clb.get_backend(q['backend_name']),3,q.get('seed_transpiler',42))
    return lay,q['backend_name'],sol,info
CFG='examples/configs/mnist/four0123/eval/%s/noise/opt2/all.yml'
if '--check' in sys.argv:
    fs=[f for f in glob.glob(W+'/runs/*/compiler_baselines/*.json') if not f.endswith('.full.json')]
    ok=0
    for f in fs:
        j=json.load(open(f)); lay=l3(W+'/'+j['run_dir'],j['eval_config'])[0]; want=j['tools']['qiskit_l3']['layout']
        ok+=lay==want; print(lay==want,lay,want,j['backend'],j['run_dir'][-30:],flush=True)
    print(f'{ok}/{len(fs)} published layouts reproduced')
else:
    out={}
    for t,d,run in pairs():
        lay,b,sol,info=l3(run,CFG%d); out[f'{t}|{d}']={'layout':lay,'backend':b,'arch':list(sol['arch']),'run_dir':run,**info}
        print(t,d,lay,flush=True)
    json.dump(out,open('size_baseline/l3_layouts.json','w'),indent=1); print(len(out),'saved')
