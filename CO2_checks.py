from pathlib import Path
import csv
from itertools import combinations,permutations
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from scipy.spatial import ConvexHull
from CO2_experiments import random_model
import json
import hashlib
import platform
import scipy
from tempfile import TemporaryDirectory
from zipfile import ZipFile,ZIP_DEFLATED
root=Path(__file__).resolve().parent
source=next((p for p in [root/'CO2_results',root] if (p/'synthetic_cases.csv').is_file()),None)
if source is None:
    raise FileNotFoundError('Place synthetic_cases.csv in CO2_results next to this script or beside this script.')
with (source/'synthetic_cases.csv').open(encoding='utf-8-sig',newline='') as f:
    rows=list(csv.DictReader(f))
manifest=source/'manifest.json'
meta=json.loads(manifest.read_text(encoding='utf-8-sig')) if manifest.exists() else {}
seed=int(meta.get('arguments',{}).get('seed',20261012))
if len(rows)!=1500:
    raise ValueError(f'Expected 1500 cases, found {len(rows)}')
tmp=TemporaryDirectory(dir=root)
base=Path(tmp.name)
rng=np.random.default_rng(seed)
labels=['budget','cap','participation','incentive','cap_and_budget']
bad=[]
for i,r in enumerate(rows):
    a,k,t=[int(rng.integers(lo,hi)) for lo,hi in [(2,5),(2,6),(1,4)]]
    q=rng.uniform(.12,.92)
    model=random_model(rng,a,k,t,i%5==0,quality=q)
    assert r['id']==f'random_{i:04d}' and np.allclose([model.budget,model.payment_cap],[float(r['budget']),float(r['cap'])],rtol=0,atol=1e-9)
    r['quality']=q
    if r['status']=='infeasible':
        if any(r['relax_'+key] not in ('True','False') for key in labels):
            raise ValueError(f'Missing relaxation result at row {i}')
        r['tests']=[j for j,name in enumerate(labels) if r['relax_'+name]=='True']
        r['group']=min(r['tests'],default=5)
        assert r['diagnostic']==([x+'_critical' for x in labels]+['joint_constraints_or_audit_structure'])[r['group']]
        bad.append(r)
assert len(bad)==844
with (base/'diagnostic_stability.csv').open('w',newline='') as f:
    out=csv.writer(f)
    out.writerow(['variable','lower','upper','all','constrained',*labels,'other'])
    for key,lo,hi in [('quality',.12,.92),('budget',45,370),('cap',60,370)]:
        edges=np.linspace(lo,hi,4)
        for l,u in zip(edges,edges[1:]):
            sub=[r for r in rows if l<=float(r[key])<u]
            counts=[sum(r.get('group')==j for r in sub) for j in range(6)]
            out.writerow([key,l,u,len(sub),sum(counts),*counts])
with (base/'diagnostic_order.csv').open('w',newline='') as f:
    out=csv.writer(f)
    out.writerow(['order',*labels,'other','changed'])
    for seq in permutations(range(4)):
        group=[next((j for j in (*seq,4) if j in r['tests']),5) for r in bad]
        out.writerow([' '.join(labels[i] for i in seq),*[group.count(i) for i in range(6)],sum(x!=r['group'] for x,r in zip(group,bad))])
fig,ax=plt.subplots(figsize=(6.2,2.55))
ax.set_aspect('equal')
ax.fill_between([0,8],0,8,color='#f1f3f6',edgecolor='#666',ls='--')
ax.fill_between([0,6],0,6,color='#dee4ea',edgecolor='#667788')
for g,color,hatch in [(0,'#18658e','////'),(1,'#ad4e12','....')]:
    p=np.eye(2)[g]
    A=np.vstack((-np.eye(2),np.eye(2),np.eye(2),np.array([.5,.5])-p,-p))
    b=np.array([0,0,8,8,6,6,-1.5,-1.5])
    pts=[]
    for pair in combinations(range(len(A)),2):
        j=list(pair)
        if abs(np.linalg.det(A[j]))<1e-9:continue
        v=np.linalg.solve(A[j],b[j])
        if np.all(A@v<=b+1e-9):pts.append(v)
    pts=np.unique(pts,axis=0)
    poly=pts[ConvexHull(pts).vertices]
    ax.fill(*poly.T,fc='white',ec=color,hatch=hatch,label=rf'$P_{{g_{g+1}}}$')
ax.plot([0,6],[6,0],'k--',lw=.8)
ax.scatter([0,6,3],[6,0,3],c='black',s=11,clip_on=False,zorder=5)
ax.annotate('(3, 3)',(3,3),xytext=(3,5),textcoords='offset points',fontsize=11)
ax.set(xticks=[0,3,6,8],yticks=[0,3,6,8],xlim=(0,8.1),ylim=(0,8.1),xlabel='$w_1$',ylabel='$w_2$')
ax.tick_params(labelsize=11)
ax.spines[['right','top']].set_visible(False)
ax.legend(loc='center left',bbox_to_anchor=(1.05,.73),frameon=False,fontsize=12)
ax.text(1.1,.35,'Payment cap  8\nFunding limit  6\nMidpoint infeasible',transform=ax.transAxes,fontsize=12,va='top')
fig.savefig(base/'union.pdf',bbox_inches='tight',pad_inches=.04)
with (base/'diagnostic_stability.csv').open() as f:
    items=list(csv.DictReader(f))
with (base/'counts.tex').open('w') as f:
    for i,r in enumerate(items):
        heading=['Audit quality','Budget','Payment cap'][i//3] if i%3==0 else ''
        fields=[heading,['Low','Middle','High'][i%3]]+[r[k] for k in ['all','constrained',*labels,'other']]
        print(' & '.join(fields)+r'\\',file=f)

plt.close(fig)
with (base/'diagnostic_order.csv').open() as f:
    orders=list(csv.DictReader(f))
def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()
summary=dict(seed=seed,python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,matplotlib=matplotlib.__version__,
    cases=len(rows),constrained=len(bad),orders=len(orders),max_changed=max(int(r['changed']) for r in orders),
    ranges={key:[min(int(r[key]) for r in orders),max(int(r[key]) for r in orders)] for key in labels+['other']},
    quality_bands=[dict(total=int(r['all']),constrained=int(r['constrained']),incentive=int(r['incentive']),percent=100*int(r['incentive'])/int(r['constrained'])) for r in items if r['variable']=='quality'],
    code_sha256=digest(root/'CO2_experiments.py'),manifest_code_sha256=meta.get('code_sha256'),cases_sha256=digest(source/'synthetic_cases.csv'))
(base/'summary.json').write_text(json.dumps(summary,indent=2),encoding='utf-8')
dest=root/'CO2_checks.zip'
i=1
while dest.exists():
    dest=root/f'CO2_checks_{i}.zip'
    i+=1
with ZipFile(dest,'x',compression=ZIP_DEFLATED) as z:
    for path in sorted(base.iterdir()):
        z.write(path,path.name)
tmp.cleanup()
print('Completed:',dest)
