"""Pinned live PySCF finite periodic engine; no product source is loaded."""
import math,os,shutil,time
from pathlib import Path
import numpy as np
import pyscf
from pyscf.pbc import df,dft,gto
from pyscf.pbc.dft.gen_grid import UniformGrids
from pyscf.pbc.grad.krks import Gradients
from . import phase as Q
for k in ("OPENBLAS_NUM_THREADS","OMP_NUM_THREADS","MKL_NUM_THREADS","NUMEXPR_NUM_THREADS"):
    Q.ck(os.environ.get(k)=="1","use the declared one-BLAS thread policy","E_USAGE")
Q.ck(pyscf.__version__=="2.15.1","exact pinned stock periodic PySCF 2.15.1 required","E_ENGINE_MISSING")
pyscf.lib.num_threads(1)
def bands(ks,m,n,ne):
    N=len(ks);lev=np.asarray(m.mo_energy).reshape(N,n);occ=np.asarray(m.mo_occ).reshape(N,n)
    Q.ck(np.isfinite(lev).all() and np.isin(occ,[0,2]).all() and np.all(occ.sum(axis=1)==ne),
        "unsupported nonpaired or missing sampled band population")
    o=occ==2
    v=np.asarray(m.mo_coeff).reshape(N,n,n)
    Q.ck(np.isfinite(v).all() and Q.mx(v[0].imag)<1e-9,"non-finite/unexpected complex Gamma representative")
    occupied=np.stack([w[:,u] for w,u in zip(v,o)])
    gap=float(lev[~o].min()-lev[o].max())
    return occ,lev,occupied,gap
class Engine:
    def __init__(self,t,raw):
        self.a,self.orig,self.ax,self.sg,self.s,self.ne=Q.model(t)
        self.t=t;self.raw=Path(raw);self.raw.mkdir(parents=True,exist_ok=True)
        self.prim_mesh=np.array(t["mesh"])
        self.bt={k:gto.basis.load(t["basis"][k],k) for k in set(self.s)}
        self.pt={k:gto.pseudo.load(t["pseudopotentials"][k],k) for k in set(self.s)}
        Q.ck(all(sum(self.pt[k][0])==Q.CORE[k] for k in self.pt),"fixed valence table mismatch","E_ENGINE_MISSING")
    def write(self,n,r): Q.write(self.raw/(n+".json"),r)
    def point(self,n,x,tripled,native,anchor=None,sectors=False):
        Q.ck(shutil.disk_usage(self.raw).free>=95*2**20,"less than 95MiB available for bundled stock calculation","E_RESOURCE")
        start=time.monotonic()
        R=3 if tripled else 1
        a=self.a.copy();m=self.prim_mesh.copy();a[self.ax]*=R;m[self.ax]*=R
        p=(x@np.linalg.inv(a))%1
        c=gto.Cell()
        c.unit="bohr";c.a=a;c.atom=[(s,u.tolist()) for s,u in zip(self.s*R,p@a)]
        c.dimension=3;c.charge=c.spin=0;c.symmetry=c.cart=False;c.basis=self.bt;c.pseudo=self.pt
        c.mesh=m;c.precision=1e-8;c.exp_to_discard=None;c.max_memory=205;c.verbose=0;c.build()
        d=c.nao_nr();ne=R*self.ne
        Q.ck(c.natm==2*R and c.nelectron==ne and ne//2<d<=36 and np.prod(m)*d<=650000
           and np.array_equal(c.mesh,m),"task exceeds supported stock finite model AO/FFT dimensions","E_USAGE")
        km=[1]*3
        if not tripled:km[self.ax]=3
        k=c.make_kpts(km,wrap_around=True,with_gamma_point=True,space_group_symmetry=False,time_reversal_symmetry=False)
        ks=c.get_scaled_kpts(k);nK=len(k); exp=np.zeros((math.prod(km),3))
        if not tripled:exp[:,self.ax]=[0.,1/3,-1/3]
        Q.ck(Q.close(ks,exp,1e-12) and (native or tripled),"actual electronic sampling is not expected matched reduction","E_COMPUTE")
        mf=dft.KRKS(c,kpts=k,xc="PBE",exxdiv=None) if native else dft.RKS(c,kpt=k[0],xc="PBE",exxdiv=None)
        Q.ck(type(mf) is (dft.krks.KRKS if native else dft.rks.RKS),"unapproved electronic symmetry or backend","E_ENGINE_MISSING")
        mf.with_df=df.FFTDF(c,kpts=k);mf.with_df.mesh=m.copy();mf.grids=UniformGrids(c);mf.grids.mesh=m.copy()
        mf.conv_tol=5e-14;mf.conv_tol_grad=3e-9;mf.max_cycle=130;mf.small_rho_cutoff=0.;mf.nlc="";mf.chkfile=None
        mf.init_guess="minao" if native else "1e"
        overlap=None;guess=None
        if anchor is not None:
            c0,ref=anchor
            ov=np.asarray(c.pbc_intor("int1e_ovlp",kpts=k)).reshape(nK,d,d)
            overlap=np.asarray(gto.intor_cross("int1e_ovlp",c0,c,kpts=k)).reshape(nK,d,d)
            if native:
                gg=[]
                for s,xo,o in zip(ov,overlap,ref):
                    z=np.linalg.solve(s,xo.T.conj()@o)
                    w,u=np.linalg.eigh(z.T.conj()@s@z)
                    Q.ck(w.min()>.95,"occupied subspace transport lost rank")
                    z=z@(u/np.sqrt(w))@u.T.conj()
                    gg.append(2*z@z.T.conj())
                guess=np.asarray(gg)
        E=float(mf.kernel(dm0=guess))
        Q.ck(mf.converged and np.isfinite(E) and np.array_equal(mf.with_df.mesh,m) and np.array_equal(mf.grids.mesh,m),
             f"{n}: stock exact-grid SCF did not converge")
        occ,lev,o,gap=bands(k,mf,d,ne)
        ds=np.asarray(mf.make_rdm1()).reshape(nK,d,d);ov=np.asarray(mf.get_ovlp()).reshape(nK,d,d)
        Q.ck(max(Q.mx(v-v.swapaxes(-1,-2).conj()) for v in (ds,ov))<1e-8 and np.linalg.eigvalsh(ov).min()>1e-8,"rank-losing or non-Hermitian AO state")
        charges=[float(np.trace(D@S).real) for D,S in zip(ds,ov)]
        rho=mf.get_rho(dm=ds if native else ds[0]);quad=float(np.dot(rho,mf.grids.weights).real)
        residual=float(np.linalg.norm(mf.get_grad(mf.mo_coeff,mf.mo_occ)))
        trk=[1.]*nK if anchor is None else [float(np.linalg.svd(u.T.conj()@q@v,compute_uv=False).min()) for u,q,v in zip(anchor[1],overlap,o)]
        Q.ck(Q.mx(np.array(charges)-ne)<=4e-7 and abs(quad-ne)<=.002*ne and 0<=residual<=1.2e-7
           and .995<=min(trk) and max(trk)<=1+1e-8 and gap>=.025,
           f"{n}: finite branch/gap/charge refused (sampled gap={gap:.9g}, residual={residual:.9g}, overlap={min(trk):.9g})")
        grad=None
        if native:
            g=mf.nuc_grad_method()
            Q.ck(type(g) is Gradients and g.grid_response is False and g.grids is None,"not stock true fixed-mesh analytic KRKS nuclear gradient","E_ENGINE_MISSING")
            G=np.asarray(g.kernel())
            Q.ck(G.shape==(2*R,3) and not np.iscomplexobj(G) and np.isfinite(G).all(),"invalid analytic force")
            grad=G.tolist()
        jj=None;copy_delta=None;pro=None;phase_charge=None;M2=None
        if tripled:
            u=np.eye(d//3)
            jj=np.r_[np.arange(2*d//3,d),np.arange(2*d//3)]
            copy_delta=Q.mx(ds[0]-ds[0][np.ix_(jj,jj)])
            if sectors:
                F=np.asarray(mf.get_fock()).reshape(d,d)
                M=ov[0];pro=[];phase_charge=[]
                for j in (0,1,-1):
                    V=np.vstack([u*np.exp(2j*np.pi*j*n/3) for n in range(3)])/math.sqrt(3)
                    h=V.T.conj()@F@V;S=V.T.conj()@M@V
                    l,w=np.linalg.eigh(S);Q.ck(l.min()>1e-8,"folded translational electronic sector overlap lost positive definiteness")
                    V0=w/np.sqrt(l)
                    pro.append(np.linalg.eigvalsh(V0.T.conj()@h@V0).tolist())
                    phase_charge.append(float(np.trace(V.T.conj()@ds[0]@M@V).real))
                M2=[Q.mx(F-F[np.ix_(jj,jj)]),Q.mx(M-M[np.ix_(jj,jj)])]
        r=dict(engine="stock-KRKS-analytic" if native else "stock-RKS-scalar",actual_cell_bohr=c.a.tolist(),actual_mesh=c.mesh.tolist(),
               unwrapped_X_bohr=x.tolist(),wrapped_X_bohr=c.atom_coords().tolist(),actual_scaled_k=ks.tolist(),uniform_weights=[1/nK]*nK,
               basis=self.t["basis"],pseudopotential=self.t["pseudopotentials"],nao=d,ne=ne,total_cell_energy_Ha=E,
               occupation=occ.tolist(),orbital_eigenvalues_Ha=lev.tolist(),gap_Ha=gap,residual=residual,charges=charges,grid_charge=quad,
               followed_occupancy=trk,gradient_Ha_per_bohr=grad,max_density_copy_change=copy_delta,
               undistorted_sector_bands=pro,undistorted_sector_charge=phase_charge,undistorted_folded_fock_and_overlap_copy_delta=M2,
               wall_seconds=time.monotonic()-start)
        self.write(n,r)
        print(f"{n} E={E:.12f} gap={gap:.6g} overlap={min(trk):.9f} seconds={r['wall_seconds']:.2f}",flush=True)
        return r,(c,o)
