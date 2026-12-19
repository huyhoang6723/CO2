import argparse
import csv
import gzip
import hashlib
import json
import math
import platform
import time
from collections import Counter
from dataclasses import asdict, dataclass, replace
from itertools import product
from pathlib import Path
from statistics import NormalDist

import numpy as np
import scipy
from scipy.optimize import Bounds, LinearConstraint, linprog, milp
from scipy.sparse import csr_matrix
from scipy.stats import norm

TOL = 2e-6
LEX = 1e-7
LP_OPTIONS = dict(primal_feasibility_tolerance=1e-9, dual_feasibility_tolerance=1e-9)


@dataclass(frozen=True)
class Model:
    utility: np.ndarray
    audit: np.ndarray
    emissions_without: np.ndarray
    emissions_with: np.ndarray
    reporting_cost: np.ndarray
    payoff: np.ndarray
    price: np.ndarray
    signal_index: np.ndarray
    gross_return: float
    payment_cap: float
    audit_cost: float
    budget: float
    reduction_target: float
    incentive_margin: float
    reference_law: np.ndarray
    participation_margin: float = 0.5
    reduction_haircut: float = 0.0


def financial_model(signals, gross, audit_security=False):
    carbon = np.array([30.,50.,70.])
    state_price = np.repeat(carbon,signals)
    state_signal = np.tile(np.arange(signals),len(carbon))
    payoff = state_price[:,None]
    prices = [50.]
    if audit_security:
        proxy = 20. * state_signal / (signals-1)
        payoff = np.column_stack((payoff,proxy))
        prices.append(float(proxy.mean()/gross))
    return payoff,np.array(prices),state_signal


def named_model(name='base', audit_security=False):
    t,a,k = 2,3,3
    gross = float(np.exp(.04))
    payoff,price,signal_index = financial_model(k,gross,audit_security)
    v = np.array([[0.,-40.,-74.],[0.,-43.,-69.]])
    audits = np.array([[[.82,.12,.06],[.35,.45,.20],[.10,.18,.72]],[[.80,.14,.06],[.33,.48,.19],[.11,.20,.69]]])
    emissions = np.array([[100.,85.,64.],[100.,84.,63.]])
    h = np.array([4.,6.])
    cap=350.
    budget=270.
    target=12.
    margin=.5
    if name=='low_budget':budget=30.
    elif name=='low_cap':cap=15.
    elif name=='weak_audit':audits[:] = 1./k
    elif name=='baseline_green':v[:,2]=15.
    elif name=='high_target':target=60.
    elif name=='high_cost':v[:,1:]-=160.
    elif name=='baseline_tie':v[:,1]=0.
    elif name=='no_informative_eligible_action':
        target=30.
        audits[:,2,:] = audits[:,0,:]
    elif name=='high_budget':budget=600.
    elif name=='expensive_participation':h[:] = 140.
    elif name=='no_report_cost':h[:] = 0.
    elif name=='single_eligible':target=30.
    elif name=='audit_proxy': pass
    elif name != 'base':raise ValueError(f'Unknown case {name}')
    return Model(v,audits,emissions.copy(),emissions.copy(),h,payoff,price,signal_index,gross,cap,7.,budget,target,margin,audits[:,2,:].mean(axis=0))


def random_model(rng, actions=3, signals=3, types=2, audit_security=False, quality=None, budget=None):
    if quality is None: quality = float(rng.uniform(.12,.92))
    gross = float(np.exp(.04))
    payoff,price,signal_index = financial_model(signals,gross,audit_security)
    v = np.empty((types,actions))
    emission = np.empty((types,actions))
    p = np.empty((types,actions,signals))
    for t in range(types):
        v[t] = np.linspace(0.,-90.*rng.uniform(.5,1.6),actions)+rng.normal(0,6,actions)
        v[t,0]=0.
        emission[t]=np.linspace(100.,62.,actions)+rng.normal(0,1.5,actions)
        for a in range(actions):
            landmark = min(round(a*(signals-1)/max(actions-1,1)),signals-1)
            center=(1-quality)/signals*np.ones(signals)+quality*np.eye(signals)[landmark]
            p[t,a]=rng.dirichlet(np.maximum(center*30,.2))
    baseline = v.max(axis=1)
    reward_ref = p[:,actions-1].mean(axis=0)
    return Model(v,p,emission.copy(),emission.copy(),rng.uniform(0,10,types),payoff,price,signal_index,gross,float(rng.uniform(60,370)),7.,float(rng.uniform(45,370)) if budget is None else float(budget),float(rng.uniform(5,40)),.5,reward_ref)


def lp(c, A=None, b=None, bounds=None, eq=None, rhs=None):
    return linprog(c, A_ub=A, b_ub=b, A_eq=eq, b_eq=rhs, bounds=bounds, method='highs', options=LP_OPTIONS)


def eligibility(m):
    top = m.utility.max(axis=1)
    baseline = np.min(np.where(m.utility >= top[:, None]-1e-10, m.emissions_without, np.inf), axis=1)
    reduction = baseline[:, None]-m.emissions_with
    lower = reduction-m.reduction_haircut*np.maximum(reduction, 0)
    return tuple(tuple(np.flatnonzero(r >= m.reduction_target-1e-10)) for r in lower), lower


def reference(m):
    good, _ = eligibility(m)
    if all(good):
        return replace(m, reference_law=np.mean([m.audit[t,list(g)].mean(axis=0) for t,g in enumerate(good)], axis=0))
    return m


def market_check(m):
    t,a,k = m.audit.shape
    assert m.utility.shape == (t,a) and m.emissions_without.shape == m.emissions_with.shape == (t,a)
    assert np.all(np.isfinite(m.utility)) and np.all(np.isfinite(m.payoff))
    assert np.min(m.audit) >= 0 and np.allclose(m.audit.sum(axis=2),1,atol=1e-10,rtol=0)
    assert np.min(m.reference_law)>=0 and np.isclose(m.reference_law.sum(),1)
    assert m.payment_cap>=0 and m.gross_return>0 and m.budget>=0 and m.audit_cost>=0
    assert m.incentive_margin>=0 and m.participation_margin>=0 and 0<=m.reduction_haircut<=1
    assert set(m.signal_index)==set(range(k))
    assert m.payoff.shape==(len(m.signal_index),len(m.price))
    assert m.reporting_cost.shape==(t,) and np.min(m.reporting_cost)>=0
    assert lp(np.zeros(len(m.signal_index)),bounds=[(1e-9,None)]*len(m.signal_index),
              eq=np.vstack((np.ones(len(m.signal_index)),m.payoff.T)),rhs=np.r_[1,m.gross_return*m.price]).success


def support(p,w,rho,upper=False):
    if rho<=0:
        return float(p@w)
    if upper:
        return -support(p,-w,rho)
    order = np.argsort(w,kind='stable')
    q=p.copy()
    lo=0
    hi=len(w)-1
    left=rho
    while lo<hi and left>1e-14:
        i,j=order[lo],order[hi]
        if w[j]-w[i]<=1e-14:
            break
        delta=min(left,1-q[i],q[j])
        q[i]+=delta
        q[j]-=delta
        left-=delta
        if q[i]>=1-1e-14:
            lo+=1
        if q[j]<=1e-14:
            hi-=1
    return float(q@w)


def hedge(m,w):
    w=np.atleast_2d(w)
    liability=w[:,m.signal_index].max(axis=0)
    mat=np.column_stack((m.payoff,np.full(len(liability),m.gross_return)))
    c=np.r_[m.price,1.]
    primal=lp(c,-mat,-liability,[(None,None)]*len(c))
    dual=lp(-liability/m.gross_return,bounds=(0,None),
            eq=np.vstack((np.ones(len(liability)),m.payoff.T)),rhs=np.r_[1,m.gross_return*m.price])
    if not primal.success or not dual.success or abs(primal.fun+dual.fun)>TOL:
        raise RuntimeError('Superhedging primal-dual verification failed')
    return float(m.audit_cost+primal.fun),primal.x,float(abs(primal.fun+dual.fun))


class Spec:
    def __init__(self,m,rho=0.,menu=False,budget=True,cap=None,participation=True,incentive=True,expected_cap=None):
        self.m=m
        self.rho=rho
        self.menu=menu
        self.t,self.a,self.k=m.audit.shape
        self.good,self.lower=eligibility(m)
        self.cap=float(m.payment_cap if cap is None else cap)
        self.reports=self.t if menu else 1
        self.nw=self.k*self.reports
        self.nf=len(m.price)+1
        self.dim=self.nw+self.nf
        self.bounds=[(0,self.cap)]*self.nw+[(None,None)]*self.nf
        self.base=[]
        self.choice={}
        self.supports={}
        self.support_rows=[]
        self.fin_rows=[]
        self.budget=budget
        self.participation=participation
        self.incentive=incentive
        self.expected_cap=expected_cap
        if rho>0 and menu:
            raise ValueError('TV menu is not implemented')
        if rho<0 or rho>1:
            raise ValueError('TV radius must be in [0,1]')
        if rho>0:
            for t in range(self.t):
                for a in range(self.a):
                    if a in self.good[t] or incentive:
                        self.add_support(t,a,a not in self.good[t])
        for report in range(self.reports):
            for i,k in enumerate(m.signal_index):
                row={report*self.k+int(k):1.}
                row.update({self.nw+j:-v for j,v in enumerate(m.payoff[i])})
                row[self.nw+self.nf-1]=-m.gross_return
                self.base.append((row,0.))
                self.fin_rows.append((row,0.))
        f={self.nw+j:v for j,v in enumerate(np.r_[m.price,1.])}
        if budget:
            self.base.append((f,m.budget-m.audit_cost))
        if expected_cap is not None:
            self.base.append(({j:v for j,v in enumerate(m.reference_law)},expected_cap))
        self.cf=self.vector(f)
        self.ce=self.vector({j:v for j,v in enumerate(m.reference_law)})
        for t,glist in enumerate(self.good):
            for g in glist:
                self.choice[t,g]=self.constraints(t,g)

    def new(self,bounds):
        start=self.dim
        self.bounds+=bounds
        self.dim+=len(bounds)
        return start

    def add_support(self,t,a,upper):
        k=self.k
        p=self.m.audit[t,a]
        j=self.new([(0,self.cap)]+[(0,None)]*(2*k+1)+[(None,None)])
        d=j+1
        e=d+k
        z=e+k
        gamma=z+1
        s=1. if upper else -1.
        for i in range(k):
            self.base.append(({i:s,d+i:-1.,e+i:1.,gamma:-1.},0.))
            self.base.append(({d+i:1.,e+i:1.,z:-1.},0.))
        row={j:-s,z:2*self.rho,gamma:1.}
        row.update({d+i:float(p[i]) for i in range(k)})
        row.update({e+i:-float(p[i]) for i in range(k)})
        self.base.append((row,0.))
        self.supports[t,a]=j

    def vector(self,d,n=None):
        row=np.zeros(self.dim if n is None else n)
        for i,v in d.items():
            row[i]+=v
        return row

    def constraints(self,t,g):
        m=self.m
        rows=[]
        p=m.audit[t,g]
        own=t*self.k if self.menu else 0
        for r in range(self.reports):
            for a in range(self.a):
                bad=a not in self.good[t]
                if not bad and not self.menu:
                    continue
                if bad and not self.incentive:
                    continue
                if self.menu and r==t and a==g:
                    continue
                if self.rho>0:
                    d={self.supports[t,a]:1.,self.supports[t,g]:-1.}
                else:
                    d={own+i:-float(p[i]) for i in range(self.k)}
                    for i,v in enumerate(m.audit[t,a]):
                        j=r*self.k+i
                        d[j]=d.get(j,0.)+float(v)
                rows.append((d,float(m.utility[t,g]-m.utility[t,a]-(m.incentive_margin if bad else 0))))
        if self.participation:
            d={self.supports[t,g]:-1.} if self.rho>0 else {own+i:-float(p[i]) for i in range(self.k)}
            rows.append((d,float(m.utility[t,g]-m.utility[t].max()-m.reporting_cost[t]-m.participation_margin)))
        return rows

    def matrices(self,rows,n=None):
        n=self.dim if n is None else n
        A=np.zeros((len(rows),n))
        b=np.empty(len(rows))
        for u,(d,rhs) in enumerate(rows):
            for j,v in d.items():
                A[u,j]=v
            b[u]=rhs
        return A,b

    def witness_rows(self,w):
        return self.base+[row for t,g in enumerate(w) for row in self.choice[t,g]]

    def objective(self,kind):
        return self.cf if kind=='funding' else self.ce

    def extract(self,x,w=None):
        payments=x[:self.nw].reshape(self.reports,self.k)
        return dict(payment=payments[0] if not self.menu else payments,
                    portfolio=x[self.nw:self.nw+self.nf],funding=float(self.m.audit_cost+self.cf@x[:self.dim]),
                    expected=float(self.ce@x[:self.dim]),witness=w)

    def prune(self):
        eligible=[]
        for t,gs in enumerate(self.good):
            kept=[]
            for g in gs:
                A,b=self.matrices(self.base+self.choice[t,g])
                r=lp(np.zeros(self.dim),A,b,self.bounds)
                if r.success:
                    kept.append(g)
                elif r.status!=2:
                    raise RuntimeError(r.message)
            eligible.append(tuple(kept))
        return tuple(eligible)


def solve(m,rho=0.,kind='funding',method='enum',menu=False,prune=False,limit=30.,witness_limit=None,**kwargs):
    start=time.perf_counter()
    spec=Spec(m,rho,menu,**kwargs)
    info=dict(status='environmental_infeasible',witnesses=0,full_witnesses=math.prod(map(len,spec.good)),
              runtime_seconds=0.,milp_gap=None,milp_nodes=None,big_m_rows=0,big_m_active_selected=0,big_m_binding_inactive=0)
    if not all(spec.good):
        info['runtime_seconds']=time.perf_counter()-start
        return info
    gs=spec.prune() if prune else spec.good
    info['pruned_witnesses']=info['full_witnesses']-math.prod(map(len,gs))
    if not all(gs):
        info.update(status='infeasible',runtime_seconds=time.perf_counter()-start)
        return info
    c=spec.objective(kind)
    if method=='enum':
        best=None
        best_w=None
        unresolved=False
        for w in product(*gs):
            if (witness_limit is not None and info['witnesses']>=witness_limit) or time.perf_counter()-start>limit:
                unresolved=True
                break
            A,b=spec.matrices(spec.witness_rows(w))
            r=lp(c,A,b,spec.bounds)
            info['witnesses']+=1
            if r.success:
                if best is None or r.fun<best.fun-1e-10:
                    best,best_w=r,w
            elif r.status!=2:
                raise RuntimeError(r.message)
        info.update(status='unresolved' if unresolved else ('optimal' if best is not None else 'infeasible'))
        if best is not None:
            info.update(spec.extract(best.x,best_w))
            info['lp_duality_gap']=float(abs(best.fun-(best.ineqlin.marginals@spec.matrices(spec.witness_rows(best_w))[1]+
                sum(mu*bd[0] for mu,bd in zip(best.lower.marginals,spec.bounds) if bd[0] is not None)+
                sum(mu*bd[1] for mu,bd in zip(best.upper.marginals,spec.bounds) if bd[1] is not None))))
    elif method=='milp':
        n=spec.dim
        choices=[(t,g) for t,x in enumerate(gs) for g in x]
        ids={tg:n+i for i,tg in enumerate(choices)}
        dim=n+len(choices)
        rows=list(spec.base)
        big=[]
        for t,g in choices:
            j=ids[t,g]
            for d,b in spec.choice[t,g]:
                mx=sum(v*(spec.bounds[i][1] if v>0 else spec.bounds[i][0]) for i,v in d.items() if v!=0)
                M=max(0.,mx-b)
                row=dict(d)
                row[j]=M
                rows.append((row,b+M))
                big.append((len(rows)-1,j,M))
        A,b=spec.matrices(rows,dim)
        eq=np.zeros((spec.t,dim))
        for (t,g),idx in ids.items():
            eq[t,idx]=1.
        lo=np.array([-np.inf if x[0] is None else x[0] for x in spec.bounds]+[0.]*len(choices))
        hi=np.array([np.inf if x[1] is None else x[1] for x in spec.bounds]+[1.]*len(choices))
        r=milp(np.r_[c,np.zeros(len(choices))],integrality=np.r_[np.zeros(n),np.ones(len(choices))],
               bounds=Bounds(lo,hi),constraints=[LinearConstraint(csr_matrix(A),-np.inf,b),LinearConstraint(csr_matrix(eq),1.,1.)],
               options=dict(time_limit=max(.01,limit),mip_rel_gap=1e-9))
        info.update(status='optimal' if r.status==0 else ('infeasible' if r.status==2 else 'unresolved'),
                    milp_gap=getattr(r,'mip_gap',None),milp_nodes=getattr(r,'mip_node_count',None),big_m_rows=len(big))
        if r.x is not None:
            w=tuple(max(gs[t],key=lambda g:r.x[ids[t,g]]) for t in range(spec.t))
            info.update(spec.extract(r.x,w))
            slack=b-A@r.x
            info['big_m_active_selected']=sum(M>0 and r.x[j]>.5 and slack[i]<=TOL for i,j,M in big)
            info['big_m_binding_inactive']=sum(M>0 and r.x[j]<.5 and slack[i]<=TOL for i,j,M in big)
            info['constraint_violation']=float(max(0,-slack.min(),np.abs(eq@r.x-1).max()))
    else:
        raise ValueError(method)
    info['runtime_seconds']=time.perf_counter()-start
    return info


def verify(m,sol,rho=0.,menu=False,budget=True,cap=None,participation=True,incentive=True):
    if sol['status']!='optimal':
        return {}
    good,lower=eligibility(m)
    w=np.atleast_2d(sol['payment'])
    F,portfolio,gap=hedge(m,w)
    nominal_min=[]
    nominal_max=[]
    certified=[]
    actual=[]
    ic=[]
    ir=[]
    worst=[]
    for t,g in enumerate(sol['witness']):
        own=w[t if menu else 0]
        assert g in good[t]
        lower_g=support(m.audit[t,g],own,rho)
        u=m.utility[t,g]+lower_g-m.reporting_cost[t]
        ir.append(u-m.utility[t].max())
        bad=[a for a in range(m.utility.shape[1]) if a not in good[t]]
        ic.extend(u-(m.utility[t,a]+support(m.audit[t,a],p,rho,True)-m.reporting_cost[t]) for p in w for a in bad)
        values=m.utility[t][None,:]+w@m.audit[t].T-m.reporting_cost[t]
        ties=np.argwhere(values>=values.max()-TOL)
        if incentive:
            assert all(a in good[t] for _,a in ties), (t,values,good[t])
        if menu:
            assert values[t,g]>=values.max()-TOL
        pays=[float(m.audit[t,a]@w[r]) for r,a in ties]
        nominal_min.append(min(pays))
        nominal_max.append(max(pays))
        certified.append(min(lower[t,a] for _,a in ties))
        actual.append([int(a) for _,a in ties])
        worst.append(max(support(m.audit[t,a],own,rho,True) for a in good[t]))
    if incentive and ic:
        assert min(ic)>=m.incentive_margin-TOL,(ic,m.incentive_margin)
    if participation:
        assert min(ir)>=m.participation_margin-TOL,(ir,m.participation_margin)
    assert w.min()>=-TOL and w.max()<=(m.payment_cap if cap is None else cap)+TOL
    if budget:
        assert F<=m.budget+TOL
    assert F<=sol['funding']+TOL
    return dict(funding=F,hedge_gap=gap,portfolio=portfolio,expected=float(m.reference_law@w[0]),
                min_ic=min(ic,default=None),min_ir=min(ir),actual_expected_min=min(nominal_min),
                actual_expected_max=max(nominal_max),equal_type_expected_lower=float(np.mean(nominal_min)),
                equal_type_expected_upper=float(np.mean(nominal_max)),worst_eligible_type_transfer=max(worst),
                certified_reduction_min=min(certified),actual_actions=actual,cap_slack=float((m.payment_cap if cap is None else cap)-w.max()),
                budget_slack=float(m.budget-F))


def lex(m,rho=0.,kind='funding',**kwargs):
    s=solve(m,rho,kind,**kwargs)
    if s['status']!='optimal':
        return s
    if kind=='funding':
        F=s['funding']
        r=solve(replace(m,budget=min(m.budget,F+LEX)),rho,'expected',**kwargs)
        assert r['status']=='optimal'
        r.update(stage1_value=F)
    else:
        E=s['expected']
        r=solve(m,rho,'funding',expected_cap=E+LEX,**kwargs)
        assert r['status']=='optimal'
        r.update(stage1_value=E)
    r.update(verify(m,r,rho))
    r['runtime_seconds']+=s['runtime_seconds']
    r['witnesses']+=s['witnesses']
    assert (r['funding'] if kind=='funding' else r['expected']) <= r['stage1_value']+TOL
    return r


def certificate(spec,w):
    A,b=spec.matrices(spec.witness_rows(w))
    rows=[A]
    rhs=[b]
    for i,(lo,hi) in enumerate(spec.bounds):
        if lo is not None:
            v=np.zeros(spec.dim);v[i]=-1
            rows.append(v[None,:]);rhs.append(np.array([-lo]))
        if hi is not None:
            v=np.zeros(spec.dim);v[i]=1
            rows.append(v[None,:]);rhs.append(np.array([hi]))
    A=np.vstack(rows)
    b=np.concatenate(rhs)
    r=lp(b,bounds=(0,None),eq=np.vstack((A.T,np.ones(len(b)))),rhs=np.r_[np.zeros(spec.dim),1.])
    if not r.success:
        raise RuntimeError('Farkas search failed: '+r.message)
    margin=float(-b@r.x)
    residual=float(np.max(abs(A.T@r.x)))
    assert margin>1e-10 and residual<TOL and abs(r.x.sum()-1)<TOL
    return dict(witness=w,normalized_margin=margin,residual=residual,normalization_residual=float(abs(r.x.sum()-1)),multipliers=r.x)


def diagnostics(m,rho=0.):
    cap=max(100000.,m.payment_cap*1000)
    settings=[('budget',dict(budget=False)),('cap',dict(cap=cap)),('participation',dict(participation=False)),
              ('incentive',dict(incentive=False)),('cap_and_budget',dict(cap=cap,budget=False))]
    tests={name:solve(m,rho,**kw)['status']=='optimal' for name,kw in settings}
    category=next((name+'_critical' for name,_ in settings if tests[name]),'joint_constraints_or_audit_structure')
    return dict(diagnostic=category,**{'relax_'+k:v for k,v in tests.items()})


def native(x):
    if isinstance(x,np.ndarray):return x.tolist()
    if isinstance(x,np.generic):return x.item()
    if isinstance(x,Path):return str(x)
    raise TypeError(type(x).__name__)


def dump(path,data):
    path.write_text(json.dumps(data,default=native,indent=2,allow_nan=False),encoding='utf-8')


def csvfile(path,rows):
    rows=list(rows)
    fields=list(dict.fromkeys(k for row in rows for k in row))
    with path.open('w',newline='',encoding='utf-8') as f:
        dw=csv.DictWriter(f,fields)
        dw.writeheader()
        for row in rows:
            dw.writerow({k:json.dumps(v,default=native) if isinstance(v,(list,tuple,dict,np.ndarray)) else native(v) if isinstance(v,np.generic) else v for k,v in row.items()})


def record(m):
    return asdict(m)


def row_solution(s):
    keys=('status','funding','expected','payment','portfolio','witness','witnesses','full_witnesses','pruned_witnesses','runtime_seconds',
          'lp_duality_gap','hedge_gap','min_ic','min_ir','actual_expected_min','actual_expected_max','equal_type_expected_lower',
          'equal_type_expected_upper','worst_eligible_type_transfer','certified_reduction_min','cap_slack','budget_slack','stage1_value',
          'milp_gap','milp_nodes','big_m_rows','big_m_active_selected','big_m_binding_inactive','constraint_violation')
    return {k:s[k] for k in keys if k in s}


def matched(m,proxy):
    k=m.audit.shape[2]
    payoff=m.payoff[:,:1]
    prices=m.price[:1]
    if proxy:
        q=20*m.signal_index/(k-1)
        payoff=np.column_stack((payoff,q))
        prices=np.r_[prices,q.mean()/m.gross_return]
    return replace(m,payoff=payoff,price=prices)


def bootstrap(x,rng,reps):
    x=np.asarray(x,dtype=float)
    if len(x)==0:
        return dict(n=0)
    means=np.mean(rng.choice(x,size=(reps,len(x)),replace=True),axis=1)
    return dict(n=len(x),mean=float(x.mean()),median=float(np.median(x)),std=float(x.std()),
                ci95_percentile=np.quantile(means,[.025,.975]),zero_fraction=float(np.mean(abs(x)<=TOL)),replicates=reps)


def binary_formula(m,rho):
    C=m.utility[:,0]-m.utility[:,1]
    g=np.maximum(0,m.audit[:,1,1]-rho)
    f=np.minimum(1,m.audit[:,0,1]+rho)
    if np.min(g-f)<=1e-10 or np.min(C+m.incentive_margin)<=0:
        return None
    spread=float(max((C+m.incentive_margin)/(g-f)))
    low=float(max(0,max(m.utility.max(axis=1)-m.utility[:,1]+m.reporting_cost+m.participation_margin-g*spread)))
    w=np.array([low,low+spread])
    F,_,_=hedge(m,w)
    return w,F


def generated(n,seed):
    rng=np.random.default_rng(seed)
    for i in range(n):
        a=int(rng.integers(2,5))
        k=int(rng.integers(2,6))
        t=int(rng.integers(1,4))
        yield reference(random_model(rng,a,k,t,i%5==0))


def compare(m,a,b):
    assert a['status']==b['status'] or 'unresolved' in (a['status'],b['status']), (a,b)
    gap=None
    if a['status']==b['status']=='optimal':
        gap=abs(a['funding']-b['funding'])
        assert gap<=TOL,(gap,a,b)
    return dict(enum_status=a['status'],milp_status=b['status'],enum_funding=a.get('funding'),milp_funding=b.get('funding'),
                absolute_gap=gap,relative_gap=gap/max(abs(a['funding']),1e-12) if gap is not None else None,
                matched=None if 'unresolved' in (a['status'],b['status']) else True,
                enum_seconds=a['runtime_seconds'],milp_seconds=b['runtime_seconds'],
                witness_count=a['full_witnesses'],enumerated=a['witnesses'],
                pruned_witnesses=a.get('pruned_witnesses',0),milp_nodes=b.get('milp_nodes'),milp_gap=b.get('milp_gap'),
                big_m_rows=b.get('big_m_rows'),big_m_active_selected=b.get('big_m_active_selected'),
                big_m_binding_inactive=b.get('big_m_binding_inactive'))


def binary_model(rng):
    t=int(rng.integers(1,5))
    g=rng.uniform(.65,.98,t)
    f=rng.uniform(.02,.35,t)
    p=np.stack((np.column_stack((1-f,f)),np.column_stack((1-g,g))),axis=1)
    C=rng.uniform(3,60,t)
    v=np.column_stack((np.zeros(t),-C))
    e=np.tile([100.,50.],(t,1))
    X,pi,si=financial_model(2,1.04,False)
    return reference(Model(v,p,e,e,rng.uniform(0,8,t),X,pi,si,1.04,1e4,3.,1e4,10.,.5,np.ones(2)/2))


def analytical(out,seed):
    rng=np.random.default_rng(seed+1)
    tv=[]
    for i in range(100):
        k=int(rng.integers(2,9))
        p=rng.dirichlet(np.ones(k))
        w=rng.uniform(0,200,k)
        rho=float(rng.uniform(0,1))
        I=np.eye(k)
        A=np.vstack((np.c_[I,-I],np.c_[-I,-I],np.r_[np.zeros(k),np.ones(k)]))
        b=np.r_[p,-p,2*rho]
        bounds=[(0,None)]*(2*k)
        low=lp(np.r_[w,np.zeros(k)],A,b,bounds,np.r_[np.ones(k),np.zeros(k)][None,:],[1.])
        high=lp(-np.r_[w,np.zeros(k)],A,b,bounds,np.r_[np.ones(k),np.zeros(k)][None,:],[1.])
        assert low.success and high.success
        gap=max(abs(low.fun-support(p,w,rho)),abs(-high.fun-support(p,w,rho,True)))
        assert gap<TOL
        tv.append(dict(case=i,signals=k,rho=rho,absolute_gap=gap))
    csvfile(out/'validation_tv_support.csv',tv)
    binary=[]
    for i in range(60):
        m=binary_model(rng)
        rho=float(rng.uniform(0,.1))
        w,F=binary_formula(m,rho)
        s=solve(m,rho)
        s.update(verify(m,s,rho))
        err=max(abs(s['funding']-F),np.max(abs(w-s['payment'])))
        assert err<TOL
        if i<20:
            ms=solve(m,rho,method='milp')
            ms.update(verify(m,ms,rho))
            compare(m,s,ms)
        binary.append(dict(case=i,types=m.utility.shape[0],rho=rho,formula_funding=F,lp_funding=s['funding'],absolute_error=err))
    csvfile(out/'validation_binary_threshold.csv',binary)
    menu_checks=[]
    for i in range(12):
        m=binary_model(rng)
        a=solve(m)
        b=solve(m,menu=True)
        b.update(verify(m,b,menu=True))
        assert a['status']==b['status']=='optimal' and b['funding']<=a['funding']+TOL
        menu_checks.append(dict(case=i,single_funding=a['funding'],menu_funding=b['funding']))
    csvfile(out/'validation_menu_embedding.csv',menu_checks)
    mixtures=[]
    for i in range(75):
        n=int(rng.integers(2,12))
        k=int(rng.integers(2,9))
        positive=rng.dirichlet(np.ones(k),size=n)
        negative=rng.dirichlet(np.ones(k),size=n)
        D=positive-negative
        costs=rng.uniform(0,40,n)
        cap=float(rng.uniform(20,150))
        p=lp(np.r_[np.zeros(k),-1.],np.c_[-D,np.ones(n)],-costs,[(0,cap)]*k+[(None,None)])
        dual=lp(np.r_[-costs,np.full(k,cap)],np.c_[D.T,-np.eye(k)],np.zeros(k),[(0,None)]*(n+k),
                np.r_[np.ones(n),np.zeros(k)][None,:],[1.])
        assert p.success and dual.success
        gap=abs(-p.fun-dual.fun)
        assert gap<TOL
        mixtures.append(dict(case=i,comparisons=n,signals=k,primal_margin=-p.fun,dual_margin=dual.fun,absolute_gap=gap))
    csvfile(out/'validation_mixture_bound.csv',mixtures)
    gaussian=[]
    for separation in [.25,.5,1.,2.,4.]:
        theoretical=2*norm.cdf(separation/2)-1
        for k in [2,4,8,16,32]:
            bins=np.linspace(-4,4,k+1)
            bins[0]=-np.inf
            bins[-1]=np.inf
            g=np.diff(norm.cdf(bins-separation/2))
            b=np.diff(norm.cdf(bins+separation/2))
            tvd=.5*abs(g-b).sum()
            assert tvd<=theoretical+TOL
            gaussian.append(dict(mean_separation_in_sd=separation,bins=k,continuous_tv=theoretical,discrete_tv=tvd,
                                 pass_probability=norm.cdf(separation/2),false_pass_probability=norm.cdf(-separation/2),threshold=0.))
    csvfile(out/'gaussian_audit_discretization.csv',gaussian)
    return dict(tv_checks=len(tv),max_tv_gap=max(r['absolute_gap'] for r in tv),binary_checks=len(binary),
                max_binary_error=max(r['absolute_error'] for r in binary),mixture_checks=len(mixtures),
                max_mixture_gap=max(r['absolute_gap'] for r in mixtures),gaussian_checks=len(gaussian),menu_embedding_checks=len(menu_checks))


def run_synthetic(out,models,seed,reps,milp_count):
    rows=[]
    allsol=[]
    menurows=[]
    legacy=[]
    rng=np.random.default_rng(seed+2)
    chosen=set(rng.choice(len(models),size=min(milp_count,len(models)),replace=False).tolist())
    checks=[]
    with gzip.open(out/'synthetic_models.jsonl.gz','wt',encoding='utf-8') as mf,gzip.open(out/'farkas_certificates.jsonl.gz','wt',encoding='utf-8') as ff:
        for i,m in enumerate(models):
            ident=f'random_{i:04d}'
            market_check(m)
            mf.write(json.dumps(dict(id=ident,**record(m)),default=native)+'\n')
            base=lex(m)
            row=dict(id=ident,types=m.utility.shape[0],actions=m.utility.shape[1],signals=m.audit.shape[2],
                     states=len(m.signal_index),assets=len(m.price),cap=m.payment_cap,budget=m.budget,incentive_margin=m.incentive_margin,
                     participation_margin=m.participation_margin,reference_law=m.reference_law,**row_solution(base))
            old=solve(replace(m,participation_margin=0.))
            legacy.append(dict(id=ident,status=old['status'],funding=old.get('funding')))
            if base['status']=='optimal':
                bench=lex(m,kind='expected')
                assert bench['status']=='optimal'
                gap=bench['funding']-base['funding']
                premium=base['expected']-bench['expected']
                assert gap>=-TOL and premium>=-TOL
                row.update(diagnostic='optimal',benchmark_funding=bench['funding'],benchmark_expected=bench['expected'],
                           benchmark_payment=bench['payment'],funding_saving=max(0.,gap),
                           funding_saving_percent=100*max(0.,gap)/bench['funding'] if bench['funding']>TOL else None,
                           expected_payment_increase=max(0.,premium),
                           expected_payment_increase_percent=100*max(0.,premium)/bench['expected'] if bench['expected']>TOL else None)
            elif base['status']=='infeasible':
                spec=Spec(m)
                certs=[]
                for witness in product(*spec.good):
                    c=certificate(spec,witness)
                    ff.write(json.dumps(dict(id=ident,**c),default=native)+'\n')
                    certs.append(c)
                row.update(certified_witnesses=len(certs),min_farkas_margin=min(c['normalized_margin'] for c in certs),
                           max_farkas_residual=max(c['residual'] for c in certs),**diagnostics(m))
                menu=solve(m,menu=True)
                if menu['status']=='optimal':
                    menu.update(verify(m,menu,menu=True))
                menurows.append(dict(id=ident,types=m.utility.shape[0],single_status=base['status'],**row_solution(menu)))
            elif base['status']=='environmental_infeasible':
                row['diagnostic']='environmental_infeasible'
            else:
                raise RuntimeError('Unresolved synthetic enumeration')
            if i in chosen:
                msol=solve(m,method='milp',prune=False)
                enum=solve(m)
                if msol['status']=='optimal':
                    msol.update(verify(m,msol))
                checks.append(dict(id=ident,types=m.utility.shape[0],actions=m.utility.shape[1],signals=m.audit.shape[2],
                                   states=len(m.signal_index),**compare(m,enum,msol)))
            rows.append(row)
            allsol.append(base)
            if (i+1)%100==0 or i+1==len(models):
                print(f'Synthetic: {i+1}/{len(models)}',flush=True)
    csvfile(out/'synthetic_cases.csv',rows)
    csvfile(out/'legacy_zero_participation_margin.csv',legacy)
    csvfile(out/'menu_recovery.csv',menurows)
    csvfile(out/'milp_uniform_sample.csv',checks)
    feasible=[r for r in rows if r['status']=='optimal']
    brng=np.random.default_rng(seed+3)
    summary=dict(status_counts=dict(Counter(r['status'] for r in rows)),legacy_status_counts=dict(Counter(r['status'] for r in legacy)),
                 diagnostic_counts=dict(Counter(r['diagnostic'] for r in rows)),diagnostic_priority=['budget','cap','participation','incentive','cap_and_budget','joint_constraints_or_audit_structure'],
                 total_certified_witnesses=sum(r.get('certified_witnesses',0) for r in rows),
                 fully_certified_instances=sum('certified_witnesses' in r for r in rows),
                 smallest_normalized_farkas_margin=min((r['min_farkas_margin'] for r in rows if 'min_farkas_margin' in r),default=None),
                 max_farkas_residual=max((r['max_farkas_residual'] for r in rows if 'max_farkas_residual' in r),default=None),
                 menu_status_counts=dict(Counter(r['status'] for r in menurows)),menu_attempts=len(menurows),
                 uniform_sample_seed=seed+2,uniform_sample_indices=sorted(chosen),milp_status_counts=dict(Counter(r['milp_status'] for r in checks)),
                 milp_matches=sum(r['matched'] is True for r in checks),
                 max_milp_absolute_gap=max((r['absolute_gap'] for r in checks if r['absolute_gap'] is not None),default=None),
                 max_hedge_duality_gap=max((r['hedge_gap'] for r in feasible),default=None),
                 max_lp_duality_gap=max((r['lp_duality_gap'] for r in feasible),default=None),
                 bootstrap_type='nonparametric percentile interval for synthetic generator mean, conditional on feasibility',
                 funding_relative_denominator='funding of lexicographic expected-payment minimizer',
                 expected_relative_denominator='expected payment of lexicographic expected-payment minimizer')
    for k in ['funding_saving','funding_saving_percent','expected_payment_increase','expected_payment_increase_percent']:
        summary[k]=bootstrap([r[k] for r in feasible if r[k] is not None],brng,reps)
    summary['by_market']={str(a):bootstrap([r['funding_saving_percent'] for r in feasible if r['assets']==a and r['funding_saving_percent'] is not None],brng,reps) for a in (1,2)}
    csvfile(out/'diagnostic_counts.csv',[dict(category=k,count=v) for k,v in summary['diagnostic_counts'].items()])
    dump(out/'synthetic_summary.json',summary)
    return rows,allsol,summary


def stress(m,nominal,rho):
    if nominal['status']!='optimal':
        return {}
    w=nominal['payment']
    good,_=eligibility(m)
    lower_ic=[]
    lower_ir=[]
    for t,gs in enumerate(good):
        val=max(m.utility[t,g]+support(m.audit[t,g],w,rho) for g in gs)
        bad=[m.utility[t,b]+support(m.audit[t,b],w,rho,True) for b in range(m.utility.shape[1]) if b not in gs]
        if bad:
            lower_ic.append(val-max(bad))
        lower_ir.append(val-m.reporting_cost[t]-m.utility[t].max())
    ic=min(lower_ic,default=None)
    ir=min(lower_ir)
    return dict(fixed_ic=ic,fixed_ir=ir,fixed_ic_pass=ic is None or ic>=m.incentive_margin-TOL,
                fixed_ir_pass=ir>=m.participation_margin-TOL,
                fixed_robust_pass=(ic is None or ic>=m.incentive_margin-TOL) and ir>=m.participation_margin-TOL)


def named_experiments(out):
    names=['base','low_budget','low_cap','weak_audit','baseline_green','high_target','high_cost','baseline_tie',
           'no_informative_eligible_action','high_budget','expensive_participation','no_report_cost','single_eligible','audit_proxy']
    models={name:reference(named_model(name,name=='audit_proxy')) for name in names}
    dump(out/'named_models.json',{k:record(v) for k,v in models.items()})
    rows=[]
    for name,m in models.items():
        market_check(m)
        s=lex(m)
        r=dict(case=name,**row_solution(s))
        if s['status']=='infeasible':
            r.update(diagnostics(m))
        rows.append(r)
    csvfile(out/'named_cases.csv',rows)
    m=models['base']
    nominal=lex(m)
    stressrows=[]
    for intensity in np.linspace(0,1,21):
        for label,p in [('uniform_noise',(1-intensity)*m.audit+intensity/m.audit.shape[-1]),
                        ('reversed_signal',(1-intensity)*m.audit+intensity*m.audit[...,::-1])]:
            changed=replace(m,audit=p)
            s=lex(changed)
            stressrows.append(dict(perturbation=label,intensity=float(intensity),**stress(changed,nominal,0.),**row_solution(s)))
    csvfile(out/'fixed_vs_reoptimized_audit.csv',stressrows)
    robust=[]
    for rho in [0,.01,.025,.05,.075,.1,.15,.2,.25,.3,.4,.5]:
        s=lex(m,rho)
        r=dict(rho=rho,**stress(m,nominal,rho),**row_solution(s))
        ms=solve(m,rho,method='milp')
        if ms['status']=='optimal':
            ms.update(verify(m,ms,rho))
        r.update({k:v for k,v in compare(m,solve(m,rho),ms).items() if k not in r})
        robust.append(r)
    csvfile(out/'named_tv_robustness.csv',robust)
    sensitivity=[]
    for name,values in [('budget',np.linspace(40,350,22)),('payment_cap',np.linspace(20,400,22)),
                        ('reduction_target',np.linspace(5,45,21)),('audit_cost',np.linspace(0,100,21)),
                        ('incentive_margin',np.linspace(.1,30,20)),('participation_margin',np.linspace(0.1,30,20))]:
        for v in values:
            s=lex(reference(replace(m,**{name:float(v)})))
            sensitivity.append(dict(parameter=name,value=float(v),**row_solution(s)))
    for v in np.linspace(0,1,21):
        p=(1-v)/m.audit.shape[-1]+v*m.audit
        s=lex(replace(m,audit=p))
        sensitivity.append(dict(parameter='audit_quality',value=float(v),**row_solution(s)))
    csvfile(out/'parameter_sensitivity.csv',sensitivity)
    pareto=[]
    for proxy in [False,True]:
        a=matched(m,proxy)
        F,E=lex(a),lex(a,kind='expected')
        if F['status']==E['status']=='optimal':
            for b in np.linspace(F['funding']+LEX,E['funding']+LEX,21):
                s=lex(replace(a,budget=min(a.budget,float(b))),kind='expected')
                pareto.append(dict(case='base',audit_claim=proxy,funding_limit=float(b),**row_solution(s)))
    csvfile(out/'pareto_frontier.csv',pareto)
    return m


def paired_experiments(out,models,sols,seed,sample):
    rng=np.random.default_rng(seed+4)
    indices=rng.choice(len(models),size=min(sample,len(models)),replace=False)
    robust=[]
    market=[]
    epsilon=[]
    reference_rows=[]
    for i in indices:
        m=models[i]
        for rho in [0,.025,.05,.1,.2]:
            s=lex(m,rho)
            robust.append(dict(id=f'random_{i:04d}',rho=rho,**stress(m,sols[i],rho),**row_solution(s)))
        for proxy in [False,True]:
            mm=matched(m,proxy)
            s=lex(mm)
            market.append(dict(id=f'random_{i:04d}',audit_claim=proxy,**row_solution(s)))
        if sols[i]['status']=='optimal':
            refs={'equal_type_eligible_actions':m.reference_law,'uniform_signals':np.ones(m.audit.shape[2])/m.audit.shape[2],
                  'last_action_equal_types':m.audit[:,-1,:].mean(axis=0)}
            for label,r in refs.items():
                mm=replace(m,reference_law=r)
                a=lex(mm)
                b=lex(mm,kind='expected')
                assert a['status']==b['status']=='optimal' and abs(a['funding']-sols[i]['funding'])<TOL
                reference_rows.append(dict(id=f'random_{i:04d}',reference=label,reference_law=r,
                    funding_optimum=a['funding'],funding_optimum_expected=a['expected'],expected_optimum_funding=b['funding'],
                    expected_optimum=b['expected'],funding_saving=max(0.,b['funding']-a['funding']),
                    expected_payment_increase=max(0.,a['expected']-b['expected'])))
        for frac in [0.001,0.005,0.01]:
            mm=replace(m,incentive_margin=frac*m.payment_cap)
            s=solve(mm)
            if s['status']=='optimal':
                s.update(verify(mm,s))
            epsilon.append(dict(id=f'random_{i:04d}',margin_over_cap=frac,margin=mm.incentive_margin,**row_solution(s)))
    for a,b in zip(market[::2],market[1::2]):
        if a['status']=='optimal':
            assert b['status']=='optimal' and b['funding']<=a['funding']+TOL
            b['matched_funding_saving']=max(0.,a['funding']-b['funding'])
        b['feasibility_recovery']=a['status']!='optimal' and b['status']=='optimal'
    csvfile(out/'random_tv_robustness.csv',robust)
    csvfile(out/'matched_audit_claim.csv',market)
    csvfile(out/'scaled_incentive_margin.csv',epsilon)
    csvfile(out/'reference_law_sensitivity.csv',reference_rows)
    return dict(sample_size=len(indices),seed=seed+4,indices=indices,claim_recoveries=sum(r.get('feasibility_recovery',False) for r in market))


def scaling(out,seed,repeats):
    rng=np.random.default_rng(seed+5)
    rows=[]
    inputs=[]
    for axis,values in [('types',[1,2,4,6,8]),('actions',[2,3,4,5,7]),('signals',[2,3,5,8,12]),('price_states',[2,3,5,10,20])]:
        for value in values:
            for rep in range(repeats):
                t,a,k,p=3,4,4,3
                if axis=='types':t=value
                if axis=='actions':a=value
                if axis=='signals':k=value
                if axis=='price_states':p=value
                m=random_model(rng,a,k,t,False,quality=.85,budget=500.)
                state=np.linspace(30,70,p)
                X=np.repeat(state,k)[:,None]
                si=np.tile(np.arange(k),p)
                m=reference(replace(m,payoff=X,price=np.array([state.mean()/m.gross_return]),signal_index=si,
                                    reduction_target=5.,payment_cap=700.))
                market_check(m)
                inputs.append(dict(axis=axis,value=value,replicate=rep,**record(m)))
                e=solve(m,prune=True,witness_limit=2500,limit=8.)
                b=solve(m,method='milp',prune=True,limit=15.)
                if e['status']=='optimal':
                    e.update(verify(m,e))
                if b['status']=='optimal':
                    b.update(verify(m,b))
                rows.append(dict(axis=axis,value=value,replicate=rep,types=t,actions=a,signals=k,price_states=p,states=len(si),
                                 **compare(m,e,b)))
    csvfile(out/'scaling.csv',rows)
    with gzip.open(out/'scaling_models.jsonl.gz','wt',encoding='utf-8') as f:
        for r in inputs:f.write(json.dumps(r,default=native)+'\n')
    return rows


def economy(out,data):
    assert data['schema_version']=='1.0' and data['country']=='DE' and data['reference_year']==2025
    prices=data['observed_energy_prices']
    def price(energy,band,tax,period='2025-S2'):
        found=[r for r in prices if (r['energy'],r['band'],r['tax_code'],r['period'])==(energy,band,tax,period)]
        assert len(found)==1
        return found[0]
    def val(energy,band,tax,period='2025-S2'):
        return price(energy,band,tax,period)['price_EUR_per_MWh']
    gas0=val('natural_gas','I3','X_TAX')
    gas_upper=val('natural_gas','I3','X_VAT')
    electricity={b:val('electricity',b,'X_VAT') for b in ['IC','ID','IE','TOTAL']}
    auctions=[r for r in data['observed_eua_auctions'] if r['date'].startswith('2025')]
    ap=np.array([r['price_EUR_per_tCO2'] for r in auctions])
    av=np.array([r['volume_tCO2'] for r in auctions])
    S=float(np.average(ap,weights=av))
    assert abs(S-next(r['volume_weighted_mean_EUR_per_tCO2'] for r in data['derived_eua_annual'] if r['year']=='2025'))<1e-10
    states=np.array([next(r['volume_weighted_mean_EUR_per_tCO2'] for r in data['derived_eua_historical_states'] if r['period']=='2025' and r['state']==s) for s in ['low','middle','high']])
    q=np.array([next(r['empirical_volume_share'] for r in data['derived_eua_historical_states'] if r['period']=='2025' and r['state']==s) for s in ['low','middle','high']])
    assert np.isclose(q.sum(),1) and abs(q@states-S)<1e-8
    technical=data['technical_references']
    lhv=technical['gas_calorific_conversion']['LHV_over_HHV']
    ef=technical['natural_gas_IPCC_default']['tCO2_per_MWh_LHV']
    grids={r['metric']:r['tCO2_per_MWh'] for r in technical['electricity_emission_factors'] if r['year']==2025}
    grid=grids['electricity_mix']
    Q=4000.
    eff=.9
    e=Q/eff*lhv*ef
    d=.9*e
    cop=np.array([3.5,3.2,3.])
    capex=np.array([1250.,1350.,1450.])
    crf=.08/(1-1.08**-20)
    R=1.04
    baseline_g=np.array([.9,.85,.8])
    designs={'standard':(baseline_g,5.),'enhanced':(np.array([.98,.95,.9]),12.)}
    refs=[]
    for r in [price('natural_gas','I3','X_TAX'),price('natural_gas','I3','X_VAT')]+[price('electricity',b,'X_VAT') for b in electricity]:
        refs.append(dict(parameter=r['energy']+'_'+r['band']+'_'+r['tax_code'],value=r['price_EUR_per_MWh'],unit='EUR/MWh',origin='observed',source=r['source_file'],source_index=r['source_index']))
    for key,v,unit in [('EUA_2025_weighted_mean',S,'EUR/tCO2'),('natural_gas_LHV_factor',ef,'tCO2/MWh_LHV'),('LHV_over_HHV',lhv,'ratio'),('electricity_grid_mix',grid,'tCO2/MWh')]:
        refs.append(dict(parameter=key,value=v,unit=unit,origin='observed_or_published_default'))
    for key,v,unit in [('useful_heat',Q,'MWh/year'),('gas_efficiency_HHV',eff,'ratio'),('noncarbon_tariff_proxy',10,'EUR/MWh'),
                       ('COP',cop,'ratio'),('CAPEX',capex,'kEUR'),('WACC',.08,'ratio'),('lifetime',20,'years'),
                       ('gas_O&M',10,'kEUR/year'),('HP_O&M_rate',.02,'ratio'),('abatement_haircut',.1,'ratio'),
                       ('target',500,'tCO2'),('gross_return',R,'ratio'),('budget',190,'kEUR'),('cap',200,'kEUR'),
                       ('standard_audit_cost',5,'kEUR'),('enhanced_audit_cost',12,'kEUR'),('reporting_cost',3,'kEUR'),
                       ('incentive_margin',1,'kEUR'),('participation_margin',1,'kEUR'),('standard_pass',baseline_g,'probability'),
                       ('enhanced_pass',designs['enhanced'][0],'probability'),('pricing_weights',q,'assumed_proxy_not_calibrated')]:
        refs.append(dict(parameter=key,value=v,unit=unit,origin='scenario_assumption'))
    csvfile(out/'economic_parameter_provenance.csv',refs)
    def model(band='ID',carbon=S,mult=1.,gp=gas0+10,design='standard',proxy=False,B=190.,M=200.,ep=None):
        ep=electricity[band] if ep is None else ep
        g,kappa=designs[design]
        cf=Q/eff*gp/1000+10+e*carbon/1000
        cg=Q/cop*ep/1000+(crf+.02)*capex*mult
        u=np.column_stack((np.full(3,-cf),-cg))
        em=np.tile([e,0.],(3,1))
        p=np.stack((np.column_stack((g,1-g)),np.column_stack((1-g,g))),axis=1)
        terminal=states*carbon/S
        X=np.repeat(terminal,2)[:,None]
        si=np.tile([0,1],3)
        pi=np.array([q@terminal/R])
        if proxy:
            X=np.column_stack((X,si.astype(float)))
            pi=np.r_[pi,.5/R]
        m=reference(Model(u,p,em,em,np.full(3,3.),X,pi,si,R,M,kappa,B,500.,1.,np.array([.5,.5]),1.,.1))
        return m,cf,cg,ep
    type_rows=[]
    case_rows=[]
    model_records={}
    nominal_solutions={}
    for band in ['IC','ID','IE','TOTAL']:
        m,cf,cg,ep=model(band)
        good,_=eligibility(m)
        for i in range(3):
            type_rows.append(dict(band=band,type=chr(65+i),electricity_price_EUR_MWh=ep,gas_price_EUR_MWh=gas0+10.,EUA_EUR_t=S,
                                  COP=cop[i],CAPEX_kEUR=capex[i],gas_cost_kEUR=cf,heat_pump_cost_kEUR=cg[i],incremental_cost_kEUR=cg[i]-cf,
                                  carbon_crossover_EUR_t=(cg[i]-(Q/eff*(gas0+10.)/1000+10))*1000/e,
                                  direct_abatement_t=e,certified_lower_t=d,eligible_green=1 in good[i],
                                  grid_inventory_difference_t=e-Q/cop[i]*grid,
                                  grid_trade_adjusted_inventory_difference_t=e-Q/cop[i]*grids['domestic_consumption_trade_adjusted'],
                                  grid_break_even_t_MWh=e/(Q/cop[i])))
    def run(label,band='ID',rho=0.,**kwargs):
        m,cf,cg,ep=model(band,**kwargs)
        market_check(m)
        good,_=eligibility(m)
        s=lex(m,rho)
        loose=replace(m,budget=1e5,payment_cap=1e5)
        threshold=solve(loose,rho)
        if threshold['status']=='optimal':
            threshold.update(verify(loose,threshold,rho))
        formula=binary_formula(loose,rho) if all(1 in g for g in good) else None
        if formula is not None:
            assert threshold['status']=='optimal' and abs(formula[1]-threshold['funding'])<TOL, (label, formula, threshold)
        r=dict(case=label,band=band,rho=rho,design=kwargs.get('design','standard'),hypothetical_audit_claim=kwargs.get('proxy',False),
               electricity_price_EUR_MWh=ep,gas_price_EUR_MWh=kwargs.get('gp',gas0+10),EUA_EUR_t=kwargs.get('carbon',S),
               cap_kEUR=m.payment_cap,budget_kEUR=m.budget,incremental_audit_cost_kEUR=m.audit_cost,
               money_unit='kEUR',types_with_eligible_action=sum(bool(g) for g in good),**row_solution(s))
        if threshold['status']=='optimal':
            w=threshold['payment']
            r.update(required_funding_kEUR=threshold['funding'],required_fail_payment_kEUR=w[0],required_pass_payment_kEUR=w[1],
                     cap_shortfall_kEUR=max(0.,w.max()-m.payment_cap),budget_shortfall_kEUR=max(0.,threshold['funding']-m.budget),
                     required_capital_EUR_per_certified_t=threshold['funding']*1000/d,
                     conservative_terminal_WTP_EUR_per_certified_t=(R*m.audit_cost+threshold['worst_eligible_type_transfer'])*1000/d,
                     conservative_discounted_fiscal_cost_EUR_per_certified_t=(m.audit_cost+threshold['worst_eligible_type_transfer']/R)*1000/d,
                     nominal_expected_payment_min_kEUR=threshold['actual_expected_min'],nominal_expected_payment_max_kEUR=threshold['actual_expected_max'],
                     robust_worst_type_payment_kEUR=threshold['worst_eligible_type_transfer'])
        if s['status']=='infeasible':
            r.update(diagnostics(m,rho))
        if band not in nominal_solutions and rho==0 and not kwargs:
            nominal_solutions[band]=s
        if band in nominal_solutions and kwargs=={}:
            r.update(stress(m,nominal_solutions[band],rho))
        case_rows.append(r)
        model_records[label]=dict(rho=rho,**record(m))
    for band in ['IC','ID','IE','TOTAL']:
        for rho in [0,.025,.05,.1,.2,.3]:
            run(f'{band}_standard_{rho}',band,rho)
            run(f'{band}_enhanced_{rho}',band,rho,design='enhanced')
            run(f'{band}_claim_{rho}',band,rho,proxy=True)
    for carbon in [40.,60.,S,90.,120.,150.]:
        run(f'EUA_{carbon:.4f}',carbon=carbon)
    for mult in [.75,1.25,1.5]:
        run(f'CAPEX_{mult}',mult=mult)
    for gp in [gas0,gas_upper]:
        run(f'gas_tariff_{gp}',gp=gp)
    for B,M in [(400.,200.),(190.,400.),(400.,400.)]:
        run(f'recovery_B{B}_M{M}',rho=.2,B=B,M=M)
    for year in range(2021,2026):
        carbon=next(r['volume_weighted_mean_EUR_per_tCO2'] for r in data['derived_eua_annual'] if r['year']==str(year))
        for half in ['S1','S2']:
            period=f'{year}-{half}'
            run(f'historical_{period}',carbon=carbon,gp=val('natural_gas','I3','X_TAX',period)+10,ep=val('electricity','ID','X_VAT',period))
    csvfile(out/'economic_type_costs.csv',type_rows)
    csvfile(out/'economic_contract_cases.csv',case_rows)
    dump(out/'economic_models.json',model_records)
    grid_rows=[dict(type=chr(65+i),grid_factor=f,inventory_change_t=e-Q/cop[i]*f)
               for i in range(3) for f in sorted(set([0.,.2,.344,.5,.7,.9]+list(grids.values())))]
    csvfile(out/'economic_grid_sensitivity.csv',grid_rows)
    signed=[r for r in data['observed_if25_projects'] if r['status']=='signed' and r['bid_EUR_per_tCO2e'] is not None]
    bids=np.array([r['bid_EUR_per_tCO2e'] for r in signed])
    summary=dict(source='Germany 2025 observed price benchmarks, illustrative industrial heat case, not site-level calibration',
                 annual_EUA_weighted_mean=S,historical_price_states=states,assumed_pricing_weights=q,
                 useful_heat_MWh=Q,gas_direct_emissions_t=e,certified_lower_reduction_t=d,CRF=crf,
                 electricity_bands=electricity,gas_X_TAX=gas0,gas_X_VAT=gas_upper,
                 grid_factors=grids,observed_IF25_signed_count=len(bids),IF25_signed_bid_range=[float(bids.min()),float(bids.max())],
                 IF25_signed_bid_median=float(np.median(bids)),IF25_caveat='Auction bids EUR/tCO2e are not sponsor WTP or directly comparable to site Scope 1 reductions.',
                 status_counts=dict(Counter(r['status'] for r in case_rows)),missing_site_parameters=data['missing_site_parameters'],
                 money_unit='kEUR; per-ton amounts are EUR/tCO2',price_market_caveat='Historical terciles are scenarios, not future distribution; assumed pricing weights and audit claim are illustrative.',
                 WTP_caveat='Cost break-even threshold, not observed sponsor willingness-to-pay; worst eligible action/type law, conditional on signing, discounted audit cost.',
                 observed_data_records=dict(energy=len(prices),EUA=len(data['observed_eua_auctions']),IF25=len(data['observed_if25_projects'])))
    dump(out/'economic_summary.json',summary)
    return case_rows,summary


def figures(out,rows,summary,econ):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.size':11,'axes.spines.top':False,'axes.spines.right':False,'figure.dpi':150})
    def save(fig,name):
        fig.tight_layout()
        fig.savefig(out/(name+'.png'),dpi=220,bbox_inches='tight')
        fig.savefig(out/(name+'.pdf'),bbox_inches='tight')
        plt.close(fig)
    colors=['#31688e','#35b779','#d95f02','#7570b3','#666666','#aaa444','#888888']
    cats=summary['diagnostic_counts']
    fig,ax=plt.subplots(figsize=(8,4.8))
    labels=list(cats)
    ax.barh([k.replace('_',' ') for k in labels],[cats[k] for k in labels],color=colors[:len(labels)])
    ax.set_xlabel('Synthetic instances')
    ax.bar_label(ax.containers[0],padding=3)
    save(fig,'classification')
    good=[r for r in rows if r['status']=='optimal']
    if good:
        fig,axs=plt.subplots(1,2,figsize=(10,4))
        a=np.array([r['benchmark_funding'] for r in good])
        b=np.array([r['funding'] for r in good])
        axs[0].scatter(a,b,s=10,alpha=.5,color=colors[0])
        z=[min(a.min(),b.min()),max(a.max(),b.max())]
        axs[0].plot(z,z,'--',color='#777777')
        axs[0].set(xlabel='Expected-payment optimum: funding',ylabel='Funding optimum: funding')
        axs[1].hist([r['funding_saving_percent'] for r in good if r['funding_saving_percent'] is not None],bins=25,color=colors[0])
        axs[1].set(xlabel='Funding saving (%)',ylabel='Instances')
        save(fig,'objective_comparison')
    def read(name):
        with (out/name).open(encoding='utf-8') as f:return list(csv.DictReader(f))
    def xy(rs,x,y):
        return [float(r[x]) for r in rs],[float(r[y]) if r.get(y) not in ('',None) else np.nan for r in rs]
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    sr=read('fixed_vs_reoptimized_audit.csv')
    for p,label in [('uniform_noise','Uniform noise'),('reversed_signal','Reversed signal')]:
        rr=[r for r in sr if r['perturbation']==p]
        axs[0].plot(*xy(rr,'intensity','funding'),marker='o',ms=3,label=label)
        axs[1].plot(*xy(rr,'intensity','fixed_ic'),marker='o',ms=3,label=label)
    axs[1].axhline(.5,color='gray',ls='--',label='IC threshold')
    axs[0].set(xlabel='Perturbation intensity',ylabel='Re-optimized funding')
    axs[1].set(xlabel='Perturbation intensity',ylabel='Frozen contract: minimum IC margin')
    axs[0].legend();axs[1].legend()
    save(fig,'audit_misspecification')
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    rr=read('named_tv_robustness.csv')
    axs[0].plot(*xy(rr,'rho','funding'),'o-',color=colors[0])
    x,y=xy(rr,'rho','funding')
    bad=[v for v,r in zip(x,rr) if r['status']!='optimal']
    if bad:
        axs[0].scatter(bad,[.06]*len(bad),transform=axs[0].get_xaxis_transform(),marker='x',color='#c25a39',label='Infeasible')
        axs[0].legend()
    axs[0].set(xlabel='TV ambiguity radius',ylabel='Robust minimum funding',xlim=(-.01,max(x)+.01))
    for k,l in [('fixed_ic','Incentive margin'),('fixed_ir','Participation surplus')]:
        axs[1].plot(*xy(rr,'rho',k),'o-',label=l)
    axs[1].axhline(.5,color='gray',ls='--')
    axs[1].set(xlabel='TV ambiguity radius',ylabel='Frozen contract: worst-case margin')
    axs[1].legend()
    save(fig,'tv_robustness')
    fig,ax=plt.subplots(figsize=(6,4))
    rr=read('pareto_frontier.csv')
    for p,l in [('False','Carbon claim only'),('True','With audit-linked claim')]:
        ss=[r for r in rr if r['audit_claim']==p and r['status']=='optimal']
        if ss:ax.scatter(*xy(ss,'funding','expected'),s=22,label=l)
    ax.set(xlabel='Guaranteed funding',ylabel='Reference expected payment',title='Sampled nondominated objective pairs')
    if ax.collections:ax.legend()
    save(fig,'pareto')
    sr=read('parameter_sensitivity.csv')
    fig,axs=plt.subplots(2,3,figsize=(12,7))
    for ax,p in zip(axs.ravel(),['budget','payment_cap','reduction_target','audit_cost','incentive_margin','audit_quality']):
        rr=[r for r in sr if r['parameter']==p]
        x,y=xy(rr,'value','funding')
        ax.plot(x,y,'o-',ms=3)
        bad=[v for v,r in zip(x,rr) if r['status']!='optimal']
        if bad:
            ax.scatter(bad,[.06]*len(bad),transform=ax.get_xaxis_transform(),marker='x',s=18,color='#c25a39',label='Infeasible')
            ax.legend(loc='best',fontsize=8)
        ax.set(xlabel=p.replace('_',' ').capitalize(),ylabel='Minimum funding',xlim=(min(x)-.02*(max(x)-min(x)),max(x)+.02*(max(x)-min(x))))
    save(fig,'parameter_sensitivity')
    rr=read('scaling.csv')
    fig,axs=plt.subplots(2,2,figsize=(9,7))
    for ax,axis in zip(axs.ravel(),['types','actions','signals','price_states']):
        rs=[r for r in rr if r['axis']==axis]
        xx=sorted(set(int(r['value']) for r in rs))
        for k,l in [('enum_seconds','Enumeration'),('milp_seconds','MILP')]:
            yy=[np.median([float(r[k]) for r in rs if int(r['value'])==v]) for v in xx]
            ax.plot(xx,yy,'o-',label=l)
            if k=='enum_seconds':
                for v,y in zip(xx,yy):
                    if any(r['enum_status']=='unresolved' for r in rs if int(r['value'])==v):
                        ax.scatter(v,y,facecolors='white',edgecolors='#31688e',s=85,zorder=4,label='Enumeration cutoff' if v==min(int(r['value']) for r in rs if r['enum_status']=='unresolved') else None)
        ax.set(xlabel=axis.replace('_',' ').capitalize(),ylabel='Median seconds',yscale='log')
        ax.legend()
    save(fig,'scaling')
    fig,axs=plt.subplots(1,2,figsize=(10,4))
    for design,label,claim in [('standard','Standard audit',False),('enhanced','Enhanced audit',False),('standard','Audit-linked claim',True)]:
        rr=[r for r in econ if r['band']=='ID' and r['design']==design and r['hypothetical_audit_claim']==claim and
            r['case'].startswith('ID_')]
        axs[0].plot(*xy(rr,'rho','required_funding_kEUR'),'o-',label=label)
        axs[1].plot(*xy(rr,'rho','conservative_terminal_WTP_EUR_per_certified_t'),'o-',label=label)
    axs[0].axhline(190,color='gray',ls='--',label='Budget')
    axs[0].set(xlabel='TV ambiguity radius',ylabel='Required funding (kEUR)')
    axs[1].set(xlabel='TV ambiguity radius',ylabel='Break-even value (EUR/tCO2)')
    for ax in axs:ax.legend(fontsize=9)
    save(fig,'economic_application')


def main():
    parser=argparse.ArgumentParser(description='Reproducible carbon contract optimization and numerical experiments')
    parser.add_argument('--data',type=Path,default=Path(__file__).resolve().with_name('CO2_selected_data.json'))
    parser.add_argument('--out',type=Path,default=Path('CO2_results'))
    parser.add_argument('--samples',type=int,default=1500)
    parser.add_argument('--seed',type=int,default=20261012)
    parser.add_argument('--milp-cases',type=int,default=80)
    parser.add_argument('--robust-sample',type=int,default=80)
    parser.add_argument('--bootstrap',type=int,default=1000)
    parser.add_argument('--scaling-repeats',type=int,default=3)
    parser.add_argument('--no-plots',action='store_true')
    args=parser.parse_args()
    if min(args.samples,args.milp_cases,args.robust_sample,args.bootstrap,args.scaling_repeats)<1:
        parser.error('Positive sample counts required')
    if not args.data.is_file():
        parser.error('Data file not found; specify --data CO2_selected_data.json')
    start=time.perf_counter()
    out=args.out
    out.mkdir(parents=True,exist_ok=True)
    data=json.loads(args.data.read_text(encoding='utf-8'))
    print('Independent mathematical checks',flush=True)
    analytical_summary=analytical(out,args.seed)
    print('Named cases and sensitivities',flush=True)
    named_experiments(out)
    print('Economic application',flush=True)
    econ,es=economy(out,data)
    models=list(generated(args.samples,args.seed))
    print('Synthetic enumeration, lexicographic comparison, certificates and menu',flush=True)
    rows,sols,summary=run_synthetic(out,models,args.seed,args.bootstrap,args.milp_cases)
    print('Matched audits and robust sample',flush=True)
    pair=paired_experiments(out,models,sols,args.seed,args.robust_sample)
    print('Scaling experiments',flush=True)
    sc=scaling(out,args.seed,args.scaling_repeats)
    if not args.no_plots:
        figures(out,rows,summary,econ)
    elapsed=time.perf_counter()-start
    manifest=dict(status='completed',python=platform.python_version(),numpy=np.__version__,scipy=scipy.__version__,
                  platform=platform.platform(),arguments=vars(args),data_sha256=hashlib.sha256(args.data.read_bytes()).hexdigest(),
                  code_sha256=hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),elapsed_seconds=elapsed,
                  LP_solver='SciPy HiGHS',LP_tolerances=LP_OPTIONS,verification_tolerance=TOL,lex_tolerance=LEX,
                  analytical_validation=analytical_summary,synthetic=summary,economic=es,paired_experiments=pair,
                  scaling=dict(rows=len(sc),unresolved=sum(r['matched'] is None for r in sc),
                               max_matched_gap=max((r['absolute_gap'] for r in sc if r['absolute_gap'] is not None),default=None),
                               enum_time_limit_seconds=8.,enum_witness_limit=2500,milp_time_limit_seconds=15.),
                  generator=dict(types='uniform integer 1-3',actions='uniform integer 2-4',signals='uniform integer 2-5',
                    audit_quality='uniform 0.12-0.92',dirichlet_concentration='max(30*((1-quality)/signals + quality*one_hot(landmark)),0.2)',
                    utility='linear 0 to -90*U(0.5,1.6) plus N(0,6), first action set to zero',
                    emissions='linear 100 to 62 plus N(0,1.5), same with/without contract',reporting_cost='U(0,10)',
                    cap='U(60,370)',budget='U(45,370)',target='U(5,40)',audit_cost=7.,incentive_margin=.5,
                    participation_margin=.5,gross_return=float(np.exp(.04)),carbon_payoffs=[30.,50.,70.],carbon_price=50.,
                    audit_claim_payoff='20*signal_index/(signals-1)',audit_claim_price='mean of state payoff / R',
                    audit_claim_share='every fifth generated instance',reference_law='equal average across types, within each type equal average across eligible actions',
                    baseline='minimum emissions among all no-contract utility maximizers',physical_vs_pricing='separated'),
                  limitations=['Synthetic generator is not a population estimate.','Menu is nominal and weakly truthful under one common ex-ante hedge.',
                    'Economic case uses public price benchmarks and explicit site assumptions, not observed contracts.',
                    'No calibrated SDE or traded audit-linked claim is inferred from historical price scenarios.'])
    dump(out/'manifest.json',manifest)
    dump(out/'SHA256.json',{str(p.name):hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(out.iterdir()) if p.is_file() and p.name!='SHA256.json'})
    print(json.dumps(dict(status='completed',elapsed_seconds=elapsed,synthetic=summary['status_counts'],milp_matches=summary['milp_matches'],
                          certificates=summary['total_certified_witnesses'],menu=summary['menu_status_counts'],economic=es['status_counts']),indent=2),flush=True)


if __name__=='__main__':
    main()
