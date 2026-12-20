#!/usr/bin/env python3
"""Actual stock Linux commensurate-phase producer: user inputs are never changed."""
import argparse,sys,os
from pathlib import Path
import numpy as np
from . import phase as Q
from . import stock
def baseline(p,g,s):
    prim=Q.arr(p["orbital_eigenvalues_Ha"])
    sigp=max(Q.mx(np.sort(Q.arr(v["undistorted_sector_bands"]),axis=1)-np.sort(prim,axis=1)) for v in (g,s))
    sec=max(Q.mx(Q.arr(v["undistorted_sector_charge"])-p["ne"]) for v in (g,s))
    diff=max(abs(Q.ener(g)-3*Q.ener(p)),abs(Q.ener(s)-3*Q.ener(p)))
    force=Q.mx(Q.gradient(g).reshape(3,6)-Q.gradient(p))
    mats=np.max(Q.arr([g["undistorted_folded_fock_and_overlap_copy_delta"],s["undistorted_folded_fock_and_overlap_copy_delta"]]),axis=0)
    Q.ck(sigp<=8e-7 and sec<=3e-7 and diff<=7e-8 and force<=5e-7 and mats[0]<=3e-7 and mats[1]<=1e-8
       and max(g["max_density_copy_change"],s["max_density_copy_change"])<=3e-7,
       f"native/matched triple main centre failed: E {diff:.7g}, G {force:.7g}, bands {sigp:.7g}, sectors {sec:.7g}, AO {mats.tolist()}")
    mz=Q.mx(Q.gradient(g))
    Q.ck(mz<=2e-5,"tripled centre not physically stationary under selected finite electronic sample: "+str(mz))
    return dict(primitive_to_tripled_total_E_Ha=diff,primitive_force_copy_Ha_per_bohr=force,sorted_band_per_sector_Ha=sigp,
        sector_electrons=sec,full_raw_cartesian_gradient_Ha_per_bohr=mz,center_AO_copy_deltas=mats.tolist())
def go(t,d,kind):
    E=stock.Engine(t,d)
    sg=E.sg;a=E.a;x=E.orig
    X=Q.superpos(x,a,E.ax)
    C,S,N,T=Q.pairbases(sg)
    p,ancp=E.point("primitive0",x,False,True)
    n,a0=E.point("native0",X,True,True,sectors=True)
    r,r0=E.point("scalar0",X,True,False,sectors=True)
    base=baseline(p,n,r)
    E.write("preflight",dict(scope=kind,original_task_sha256=Q.dig(Q.norm(t)),actual_k_and_threefold_checks=base))
    def point(v,label,h,native,an):
        up,_=E.point(label+"p",X+h*v.reshape(6,3),True,native,an)
        dn,_=E.point(label+"m",X-h*v.reshape(6,3),True,native,an)
        if native:return (Q.gradient(up)-Q.gradient(dn))/(2*h)
        k=(Q.ener(up)+Q.ener(dn)-2*Q.ener(r))/h**2
        f=(Q.ener(up)-Q.ener(dn))/(2*h)
        return k,f
    if kind=="screen":
        # A distinct real material check: fixed two probes, not a completed spectrum.
        x0=C[:,0];y0=S[:,0]
        f=point(x0,"screen_c0",Q.H,True,a0)
        g=point(y0,"screen_s0",Q.H,True,a0)
        e0,s0=point(x0,"screen_ec0",Q.SE,False,r0)
        vv=np.cos(2*np.pi*sg/3)*f+np.sin(2*np.pi*sg/3)*g
        rec=Q.mx(vv-f[T])
        err=abs(e0-float(x0@f)); co=Q.mx(S.T@f)
        Q.ck(rec<=4e-4 and err<=4e-4 and max(Q.mx(N.T@f),Q.mx(N.T@g))<=2e-4 and e0*float(x0@f)>0,
          f"heldout actual signed subset failed: {rec} {err} {co}")
        E.write("screen_result",dict(status="SCREEN_ONLY_NO_SPECTRUM",no_full_spectrum=True,
             signed_sine_translation_covariance_error_Ha_per_bohr2=rec,independent_scalar_one_probe_error_Ha_per_bohr2=err,
             actual_imag_column_Ha_per_bohr2=co,analytic_probe_Ha_per_bohr2=float(x0@f),scalar_probe_Ha_per_bohr2=e0,
             scalar_signed_slope_coarse_Ha_per_bohr=s0,task=t,matched_base=base))
        return
    F=np.column_stack([point(C[:,i],f"c{i}",Q.H,True,a0) for i in range(6)])
    aa=C.T@F;bb=S.T@F
    z=Q.phase_algebra(aa,bb,t["mass_amu"],C,S)
    diag=Q.mx(aa-aa.T);ad=Q.mx(bb+bb.T);leak=Q.mx(N.T@F)
    Q.ck(max(diag,ad,leak)<=2e-4,"raw block reciprocity or uniform-sector leakage: "+str([diag,ad,leak]))
    sins={}
    for i in (0,2,5):
        v=point(S[:,i],f"s{i}",Q.H,True,a0)
        err=Q.mx(v-(-C@bb[:,i]+S@aa[:,i]));cov=Q.mx(F[:,i][T]-np.cos(2*np.pi*sg/3)*F[:,i]-np.sin(2*np.pi*sg/3)*v)
        Q.ck(max(err,cov,Q.mx(N.T@v))<=4e-4,f"actual sine cross-check not in same cyclic phase pair: i={i}, {err},{cov}")
        sins[i]=[err,cov]
    half={}
    for i in (0,5):
        f=point(C[:,i],f"r{i}",Q.H/2.,True,a0)
        half[i]=Q.mx(f-F[:,i])
        Q.ck(half[i]<=4e-4,f"half-step force drift at Cartesian cosine direction {i}: {half[i]}")
    dirs={f"x{i}":z["c0"][:,i] for i in range(6)}
    for i in (0,5):dirs[f"y{i}"]=z["c1"][:,i]
    m=z["c0"][:,0]+z["c1"][:,3];dirs["v03"]=m/np.linalg.norm(m)
    E.write("dirs",dict({k:v.tolist() for k,v in dirs.items()}))
    hsr=[]
    for k,v in dirs.items():
        curv,slope=point(v,"e"+k,Q.SE,False,r0)
        qt=C.T@v;st=S.T@v
        pred=float(qt@z["A"]@qt+st@z["A"]@st+2*st@z["B"]@qt)
        f0=float(v@Q.gradient(n))
        finest=slope
        if abs(slope-f0)>2e-6:
            _,fmid=point(v,"j"+k,.005,False,r0)
            _,finest=point(v,"l"+k,.0025,False,r0)
            E.write("signed_refinement_"+k,dict(coarse_0p010_Ha_per_bohr=slope,mid_0p005_Ha_per_bohr=fmid,
                fine_0p0025_Ha_per_bohr=finest,analytic_Ha_per_bohr=f0))
        err=abs(curv-pred)
        Q.ck(err<=4e-4 and abs(finest-f0)<=2e-6 and (k.startswith("v") or curv*pred>0),
             f"independent scalar and full complex-pair force check failed {k}: curvature delta {err}, slope delta {abs(finest-f0)}")
        hsr.append(err)
    E.write("worker_completed",dict(ok=True,mode="full",native_signed_columns=6,independent_sine_columns=3,independent_scalar_directions=9,
              production_ready_for_separate_raw_verifier=True,scalar_max_curvature_discrepancy_Ha_per_bohr2=max(hsr)))
