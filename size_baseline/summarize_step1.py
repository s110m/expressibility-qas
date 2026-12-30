"""Summarize the default-mapping (r2_default) evaluations: size-matched random vs searched circuits."""
import glob, json, re, statistics as st, itertools
R={}
for f in glob.glob('runs/*/eval_results/*opt2.all.qiskit_layout.r2_default.json'):
    j=json.load(open(f)); assert j['n_samples']==4157 and j['layout'] is None and '_nopool' not in f, f
    dev=re.search(r'eval\.(\w+)\.',f.replace('\\','/').split('/')[-1]).group(1)
    d=j['run_dir']
    m=re.search(r'sizerand_p(\d+)_d(\d)|from-search(\d+)|(largest)',d)
    tag='rand_%s_%s'%m.group(1,2) if m.group(1) else ('largest' if m.group(4) else ('express_' if m.group(3)[0]=='2' else 'super_')+m.group(3))
    R[tag,dev]=(j['accuracy_percent'],j['n_sampled_params'],j['loss'])
D=['athens','belem','quito']; print(len(R),'results')
tags=sorted({t for t,_ in R})
acc=lambda t,d:R[t,d][0]
print('%-14s %-12s'%('circuit','params'),*['%7s'%d for d in D],'   mean')
for t in tags:
    v=[acc(t,d) for d in D]; print('%-14s %-12s'%(t,'/'.join(str(x) for x in dict.fromkeys(R[t,d][1] for d in D))),*['%7.2f'%x for x in v],'%7.2f'%st.mean(v))
print('\narm mean (sd over circuits)')
for a in ['rand','express','super','largest']:
    T=[t for t in tags if t.startswith(a)]
    pm=[st.mean(acc(t,d) for d in D) for t in T]
    print('%-8s'%a,*['%s %.2f (%.2f)'%(d,st.mean(acc(t,d) for t in T),st.stdev([acc(t,d) for t in T]) if len(T)>1 else 0) for d in D],'| all %.2f (%.2f)'%(st.mean(pm),st.stdev(pm) if len(pm)>1 else 0))
print('\nsame size: expressibility minus mean of its 3 random circuits; rank of 4 (1=best)')
M={t:st.mean(acc(t,d) for d in D) for t in tags}
diffs=[]
for s in ['200','201','202']:
    e='express_'+s; n=R[e,'athens'][1]; rs=[t for t in tags if t.startswith('rand') and R[t,'athens'][1]==n]
    assert len(rs)==3,(n,rs)
    row=[acc(e,d)-st.mean(acc(r,d) for r in rs) for d in D]; diffs.append(M[e]-st.mean(M[r] for r in rs))
    print(n,*['%s %+.2f'%x for x in zip(D,row)],'mean %+.2f'%diffs[-1],'rank',1+sum(M[r]>M[e] for r in rs))
print('overall %+.2f'%st.mean(diffs))
# exact within-size permutation test on device-averaged accuracy (4^3=64 relabelings)
G=[[M['express_'+s]]+[M[t] for t in tags if t.startswith('rand') and R[t,'athens'][1]==R['express_'+s,'athens'][1]] for s in ['200','201','202']]
stat=lambda c:st.mean(g[i]-(sum(g)-g[i])/3 for g,i in zip(G,c))
o=stat((0,0,0)); P=[stat(c) for c in itertools.product(range(4),repeat=3)]
print('permutation p (two-sided) %.3f, one-sided better %.3f'%(sum(abs(x)>=abs(o)-1e-9 for x in P)/64,sum(x>=o-1e-9 for x in P)/64))
