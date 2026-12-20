#!/usr/bin/env python3
"""Optional fixed-cell seed relaxation; explicit separate action, no silent coordinate update."""
import argparse,sys
from pathlib import Path
import numpy as np
from . import phase as Q
from . import stock
def solve(t,raw,out):
    E=stock.Engine(t,raw);X=E.orig.copy();A=E.a;inv=np.linalg.inv(A);u=np.eye(3)
    masses=np.sqrt(Q.arr(t["mass_amu"]));w=masses/np.linalg.norm(masses)
    T=np.vstack((-w[1]*u,w[0]*u))*np.repeat(1/masses,3)[:,None]
    T,_=np.linalg.qr(T,mode="reduced")
    r,root=E.point("prepare_initial",X,False,True)
    x=X.copy();P=np.eye(3);v=Q.gradient(r);g=T.T@v
    steps=[];attempt=0
    while not (Q.mx(v)<=2e-5 and Q.mx(g)<=1.4e-5 and Q.mx(v.reshape(2,3).sum(axis=0))<=3e-5):
        Q.ck(len(steps)<12 and attempt<24,"fixed-cell near-initial geometry did not reach full raw-force stationarity budget")
        p=-P@g
        p*=min(1.,.035/max(np.linalg.norm((T@p).reshape(2,3),axis=1)))
        Q.ck(float(g@p)<0,"stationary optimizer tangent ceased to descend")
        good=False
        for j in range(6):
            attempt+=1;d=p*.5**j;y=x+(T@d).reshape(2,3)
            Q.ck(attempt<=24 and np.linalg.norm(y-X,axis=1).max()<.20,"out of local geometry relaxation box")
            z,ar=E.point(f"prepare_trial_{attempt:02d}",y,False,True,root)
            if Q.ener(z)>Q.ener(r)+1e-4*float(g@d):continue
            vn=Q.gradient(z);gn=T.T@vn;dY=gn-g;c=float(d@dY)
            Q.ck(c>1e-14,"insufficient positive tangent curvature for this basic local branch")
            I=np.eye(3);M=I-np.outer(d,dY)/c
            P=M@P@M.T+np.outer(d,d)/c
            x,r,root,v,g=y,z,ar,vn,gn
            steps.append(dict(idx=attempt,primitive_total_energy_Ha=Q.ener(r),raw_full_force_max=Q.mx(v)))
            good=True;break
        Q.ck(good,"fixed-cell seed relaxation rejected by bounded line search")
    f=(x@inv)%1
    new=dict(t);new["atoms"]=[dict(symbol=r["symbol"],fractional=z.tolist()) for r,z in zip(t["atoms"],f)]
    Q.model(new)
    E.write("prepare_delivered",dict(attempts=attempt,accepted_steps=steps,unwrapped_X_bohr=x.tolist(),final_full_gradient=Q.gradient(r).tolist(),
        final_force_max=Q.mx(v),tangent_gradient_max=Q.mx(g),true_geometry_not_silently_used=True,input_task_sha256=Q.dig(Q.norm(t)),
        output_task_sha256=Q.dig(Q.norm(new)),max_displacement_bohr=float(np.linalg.norm(x-X,axis=1).max())))
    Q.ck(not Path(out).exists(),"separate output geometry already exists; no overwrite","E_USAGE")
    Q.write(out,new)
    return new
