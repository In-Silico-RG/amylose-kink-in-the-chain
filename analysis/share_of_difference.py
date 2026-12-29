#!/usr/bin/env python3
"""Share of the CHARMM36 - GLYCAM06 difference in ln C_inf assigned to the anti-psi population, exchanging one
factor at a time. Variants: rigid-residue or simulated (flexible) rotations and virtual bonds; conformations kept
or exchanged with the population; observations pooled or each trajectory weighted equally. The order-averaged
(Shapley) contribution of each of these three choices is printed.
Input : ../data/linkages/{SC,GLY}{6,12,18}_r*.npz, rigid_RV_grid_1deg.npz.
Output: printed and results/share_of_difference.json.      python share_of_difference.py
"""
from pathlib import Path
import numpy as np, json, itertools
HERE=Path(__file__).resolve().parent
REP=HERE.parent/'data'/'linkages'
g=np.load(HERE/'rigid_RV_grid_1deg.npz');GR,GV=g['R'],g['V']
wrap=lambda x:(x+180)%360-180
M={}
for ff,p,ks in (('C','SC',(2,4,6,8,10)),('G','GLY',(1,2,3,4,5))):
  for n in (6,12,18):
    for k in ks:
      z=np.load(REP/f'{p}{n}_r{k}.npz');m=z['t']>=2000-1e-6
      pp=z['phipsi'][m].reshape(-1,2).astype(float);R=z['R'][m].reshape(-1,3,3).astype(float);v=z['v'][m].reshape(-1,3).astype(float)
      a=np.abs(wrap(pp[:,1]+117.8))>90
      i=(np.round(wrap(pp[:,0])).astype(int)+180)%360;j=(np.round(wrap(pp[:,1])).astype(int)+180)%360
      f={}
      for cl,s in (('S',~a),('A',a)):
        H=np.zeros((360,360));np.add.at(H,(i[s],j[s]),1.0)
        rig=[np.einsum('ab,abxy->xy',H,GR),np.einsum('ab,abx->x',H,GV),float(np.einsum('ab,ab->',H,(GV**2).sum(-1)))]
        flx=[R[s].sum(0),v[s].sum(0),float((v[s]**2).sum()),np.einsum('nab,nb->a',R[s],v[s])]
        f[cl]=(int(s.sum()),rig,flx)
      M.setdefault(ff,[]).append(f)
def mom(ff,cl,kind,eq):
  n=0;acc=None
  for f in M[ff]:
    c,rig,flx=f[cl];x=rig if kind=='rig' else flx
    w=1/(f["S"][0]+f["A"][0]) if eq else 1.0   # eq: each trajectory weighs the same as a whole
    y=[w*q for q in x]; acc=y if acc is None else [a+b for a,b in zip(acc,y)]; n+=w*c
  return [a/n for a in acc]
def pop(ff,eq):
  if eq: return float(np.mean([f['A'][0]/(f['A'][0]+f['S'][0]) for f in M[ff]]))
  return sum(f['A'][0] for f in M[ff])/sum(f['A'][0]+f['S'][0] for f in M[ff])
def cinf(s,a,p,kind):
  m=[(1-p)*x+p*y for x,y in zip(s,a)]
  R,v,l2=m[:3];I=np.eye(3)
  w=m[3] if kind=='joint' else R@v
  return float(1+2*(v@np.linalg.inv(I-R)@w)/l2)
def run(kind,anti,eq):
  S={f:mom(f,'S','rig' if kind=='rig' else 'flx',eq) for f in 'CG'};A={f:mom(f,'A','rig' if kind=='rig' else 'flx',eq) for f in 'CG'}
  P={f:pop(f,eq) for f in 'CG'}
  C={(s,d):cinf(S[s],A[s if anti=='recv' else d],P[d],kind) for s in 'CG' for d in 'CG'}
  L=lambda x,y:np.log(C[x]/C[y]); t=L(('G','G'),('C','C'))
  a=L(('C','G'),('C','C'))/t;b=L(('G','G'),('G','C'))/t
  return dict(CC=C['C','C'],CG=C['C','G'],GC=C['G','C'],GG=C['G','G'],onC=100*a,onG=100*b,share=50*(a+b),ln=float(t),pC=P['C'],pG=P['G'])
for kind,anti,eq in itertools.product(('rig','flexfac','joint'),('recv','donor'),(False,True)):
  r=run(kind,anti,eq)
  print(f"{kind:8s} {anti:5s} {'file-eq' if eq else 'pooled ':7s} CC {r['CC']:.3f} CG {r['CG']:.3f} GC {r['GC']:.3f} GG {r['GG']:.3f} ln {r['ln']:.3f} onC {r['onC']:.1f} onG {r['onG']:.1f} share {r['share']:.1f}",flush=True)
# order-averaged (Shapley) contribution of each switch between rigid/recv/pooled and joint/donor/file-eq
import math
names=['flex','donor','eq'];V={}
for s in itertools.product((0,1),repeat=3): V[s]=run('joint' if s[0] else 'rig','donor' if s[1] else 'recv',bool(s[2]))['share']
for i,n in enumerate(names):
  tot=0
  for s in V:
    if s[i]==0:
      k=sum(s);t=list(s);t[i]=1;tot+=math.factorial(k)*math.factorial(2-k)/6*(V[tuple(t)]-V[s])
  print('shapley',n,round(tot,2))
# per-trajectory anti-psi counts and file population
for ff in M:
  c=[f['A'][0] for f in M[ff]];N=[f['A'][0]+f['S'][0] for f in M[ff]];print(ff,'anti',sum(c),'of',sum(N),'min/max per traj',min(c),max(c),'N per traj 6/18',N[0],N[-1])
json.dump({f"{k}|{a}|{'fileeq' if e else 'pooled'}":run(k,a,e) for k,a,e in itertools.product(('rig','flexfac','joint'),('recv','donor'),(False,True))},open(HERE/'results'/'share_of_difference.json','w'),indent=1)
