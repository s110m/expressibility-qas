"""Combined table: circuit choice x mapping choice (45 circuit-device pairs, n=4157)."""
import json, sys, itertools, statistics as st
sys.path.insert(0,'size_baseline')
from pairs import pairs, BACK
L=json.load(open('size_baseline/l3_layouts.json')); M=['default','l3','enum']; D=['athens','belem','quito']
A={}; same=0
for t,d,r in pairs():
    p=f'{r}/eval_results/mnist.four0123.eval.{d}.noise.opt2.all.'
    e=json.load(open(f'{r}/layout_selection/{BACK[d]}.json'))['selected_layout']; q=L[f'{t}|{d}']['layout']
    s=q==e; same+=s
    for m,f,lay in (('default','qiskit_layout.r2_default',None),('enum','r2_enum',e),('l3','r2_enum' if s else 'r2_l3',q)):
        j=json.load(open(p+f+'.json')); assert j['n_samples']==4157 and j['layout']==lay and j['backend_name']==BACK[d],(t,d,m)
        A[t,d,m]=j['accuracy_percent']
tags=list(dict.fromkeys(t for t,_,_ in A)); arm=lambda a:[t for t in tags if t.startswith(a)]
mean=lambda T,d,m:st.mean(A[t,d,m] for t in T)
print('pairs',len(A)//3,'same mapping L3/enum',same)
for a in ('super','sizerand','express'):
    print(a); [print('  %-7s'%d,*['%s %.2f'%(m,mean(arm(a),d,m)) for m in M]) for d in D]
    print('  ALL    ',*['%s %.2f'%(m,st.mean(mean(arm(a),d,m) for d in D)) for m in M])
print('\nper circuit, device mean',M)
for t in tags: print('  %-16s'%t,*['%.2f'%st.mean(A[t,d,m] for d in D) for m in M])
def signflip(x):
    o=abs(sum(x)); n=len(x); c=[abs(sum(a*b for a,b in zip(x,s)))>=o-1e-9 for s in itertools.product((1,-1),repeat=n)]; return sum(c)/len(c)
print('\npaired, by circuit (device mean; sign-flip p). SuperCircuit has a different circuit per device')
for a,b in (('enum','default'),('enum','l3'),('l3','default')):
    for name,T in (('all',tags),('sizerand',arm('sizerand')),('express',arm('express')),('super',arm('super'))):
        x=[st.mean(A[t,d,a]-A[t,d,b] for d in D) for t in T]
        print(f'  {a}-{b} {name}: {st.mean(x):+.2f} p={signflip(x):.4f} n={len(T)}', *['%s %+.2f'%(d,st.mean(A[t,d,a]-A[t,d,b] for t in T)) for d in D])
print('\nexpress minus same-size random; within-size permutation p')
size=dict(zip(('200','201','202'),('057','084','099')))
for m in M:
    v={t:st.mean(A[t,d,m] for d in D) for t in tags}
    G=[[v['express_'+s]]+[v[t] for t in arm('sizerand_p'+p)] for s,p in size.items()]
    f=lambda c:st.mean(g[i]-(sum(g)-g[i])/3 for g,i in zip(G,c)); o=f((0,0,0))
    P=[f(c) for c in itertools.product(range(4),repeat=3)]
    print('  %-8s'%m,*['%s %+.2f'%(p,g[0]-st.mean(g[1:])) for p,g in zip(size.values(),G)],'overall %+.2f p=%.3f'%(o,sum(abs(x)>=abs(o)-1e-9 for x in P)/64))
