"""Full-internal, guarded descent steps for exact two-electron singlet EOM-CCSD."""
from pathlib import Path
from tempfile import TemporaryDirectory
import math,os,sys,json,subprocess
import numpy as np
from . import eom_cartesian as old
from . import eom_two_electron_gaussian as affine

INPUT="molviz.rhf-eom-two-electron-geometry-steps/1"
RESULT="molviz.rhf-eom-two-electron-geometry-steps-result/1"
Error=old.EOMCartesianError
NEED=old._need
Z={"H":1,"He":2}
DIST=.55/old.BOHR_ANG
DERIV=5.e-7
ARM=1.e-4
TARGET_FLOAT=2.e-10

def refuse(text):raise Error("E_NOCONV",text)

def task(t):
    if isinstance(t,(str,os.PathLike)):
        try:t=old._read(t)
        except (OSError,UnicodeError,ValueError,RecursionError):raise Error("E_INPUT","Cannot read strict finite EOM path JSON") from None
    keys={"schema","method","basis","charge","multiplicity","atoms","root","maximum_cartesian_atom_step_bohr","accepted_step_limit"}
    NEED(sys.platform.startswith("linux") and type(t) is dict and set(t)==keys and t["schema"]==INPUT and t["method"]==old.METHOD,
         "Expected explicit Linux two-electron all-coordinate EOM path schema","E_USAGE")
    NEED(t["basis"] in ("STO-3G","6-31G") and type(t["charge"]) is int and type(t["multiplicity"]) is int and t["multiplicity"]==1
         and type(t["root"]) is int and 1<=t["root"]<=5 and type(t["accepted_step_limit"]) is int and 1<=t["accepted_step_limit"]<=3
         and old._number(t["maximum_cartesian_atom_step_bohr"]) and .012<=t["maximum_cartesian_atom_step_bohr"]<=.09,
         "Supported bases STO-3G/6-31G, singlet roots 1–5, 1–3 steps, atom trust .012–.09 Bohr","E_USAGE")
    A=t["atoms"]
    NEED(type(A) is list and 3<=len(A)<=4,"Full-coordinate route requires three or four nonlinear centers","E_USAGE")
    core=[]
    for a in A:
        NEED(type(a) is dict and set(a)=={"symbol","xyz_angstrom"} and type(a["symbol"]) is str and a["symbol"] in Z
             and old._list(a["xyz_angstrom"],3) and max(abs(q) for q in a["xyz_angstrom"])<100,
             "Expected H/He and three explicit finite Å coordinates","E_USAGE")
        core.append(dict(symbol=a["symbol"],xyz_angstrom=list(map(float,a["xyz_angstrom"]))))
    NEED(sum(Z[r["symbol"]] for r in A)-t["charge"]==2,
         "The complete EOM equivalence route strictly requires two total electrons","E_USAGE")
    return dict(t,atoms=core)

def matrix_root(J,j,do_exact_check=True):
    from scipy.linalg import eig
    e,L,R=eig(J,left=True,right=True)
    q=np.argsort(e.real)
    e,L,R=e[q],L[:,q],R[:,q]
    cx=float(np.linalg.cond(R))
    defect=float(np.linalg.norm(np.linalg.solve(R,J@R-R*e),ord=np.inf))
    NEED(np.max(abs(e.imag))<1.e-9 and cx<=old.MAX_EIGEN_CONDITION and defect<1.e-8
         and min(e.real)>=old.MIN_EOM_GAP,
         "Native EOM Jacobian failed real/positive resolved full-spectrum checks","E_NOCONV")
    def realvec(Q):
        k=Q[np.argmax(abs(Q),axis=0),np.arange(Q.shape[1])]
        U=Q*np.conj(k/abs(k))
        NEED(np.max(abs(U.imag))<1.e-8,"Unresolved imaginary native root-vector phase","E_NOCONV")
        return U.real
    L,R=map(realvec,(L,R));e=e.real
    r,l=R[:,j],L[:,j]
    rr=float(np.linalg.norm(J@r-e[j]*r));rl=float(np.linalg.norm(J.T@l-e[j]*l))
    lr=float(abs(l@r)/(np.linalg.norm(l)*np.linalg.norm(r)))
    sep=float(min(abs(np.delete(e,j)-e[j])))
    NEED(rr<=1.e-8 and rl<=1.e-8 and lr>=old.MIN_LEFT_RIGHT and sep>=old.MIN_EOM_SEPARATION,
          "Native EOM right/left residual, biorthogonality or simple-root separation failed","E_NOCONV")
    return e,L,R,dict(condition=cx,similarity_residual=defect,right_residual=rr,left_residual=rl,
          normalized_left_right=lr,nearest_root_gap_hartree=sep)

def stock_pencil(mol,C,T):
    from pyscf import ao2mo
    n=C.shape[1]
    S=mol.intor("int1e_ovlp")
    H=mol.intor("int1e_kin")+mol.intor("int1e_nuc")
    u=C.T@H@C
    g=ao2mo.kernel(mol,C,compact=False).reshape(n,n,n,n)
    J=np.kron(u,np.eye(n))+np.kron(np.eye(n),u)+g.transpose(0,2,1,3).reshape(n*n,n*n)
    return T@J@T.T,np.max(abs(C.T@S@C-np.eye(n)))

def pack_map(eom,n):
    d=eom.vector_size();eye=np.eye(d);a,b=np.triu_indices(n-1)
    out=[]
    for v in eye:
        r1,r2=eom.vector_to_amplitudes(v)
        out.append(np.r_[math.sqrt(2.)*r1[0],r2[0,0,a,b]*np.where(a==b,1.,math.sqrt(2.))])
    return np.column_stack(out)

def similarity(H,T,t1,t2,P,E0,J):
    n=t1.shape[1]+1
    tau=np.zeros((n,n));tau[1:,0]=t1[0]
    K=T@(np.kron(tau,np.eye(n))+np.kron(np.eye(n),tau))@T.T
    a,b=np.triu_indices(n-1)
    K[n:,0]=t2[0,0,a,b]*np.where(a==b,1.,math.sqrt(2.))
    U=np.eye(len(K))+K+.5*(K@K)
    bar=np.linalg.solve(U,H@U)
    dev=float(np.max(abs(np.linalg.solve(P,(bar[1:,1:]-E0*np.eye(len(P)))@P)-J)))
    ref=float(max(abs(bar[1:,0]).max(),abs(bar[0,0]-E0)))
    NEED(dev<2.e-8 and ref<2.e-8,
         "Native EOM Jacobian is not the actual complete two-electron projected similarity matrix","E_NOCONV")
    return U,bar,dev,ref

class Engine:
    def __init__(self,t):
        import pyscf
        from pyscf import gto
        NEED(pyscf.__version__==old.PYSCF_VERSION,"Conventional PySCF 2.15.1 backend required","E_ENGINE_MISSING")
        self.t=t
        self.xyz=np.array([[q/old.BOHR_ANG for q in r["xyz_angstrom"]] for r in t["atoms"]])
        self.el=[r["symbol"] for r in t["atoms"]]
        self.mol=gto.M(atom=list(zip(self.el,self.xyz)),charge=t["charge"],spin=0,basis=t["basis"],unit="Bohr",
                       cart=False,verbose=0,symmetry=False,max_memory=512)
        self.gauss=affine.Gaussian(self.mol)
        self.i=t["root"]-1
        nv=self.mol.nao_nr()-1
        full=nv+nv*(nv+1)//2
        NEED(nv<=min(7,old.MAX_PAIR) and full>=2 and t["root"]<=full,
              "Requested EOM rank is outside the finite full singlet excitation space","E_USAGE")
        self.cache={}

    def point(self,x):
        from pyscf import scf,cc
        from pyscf.cc import eom_rccsd
        q=tuple(x.ravel())
        if q in self.cache:return self.cache[q]
        if len(self.cache)>380:refuse("Native EOM sample budget exhausted")
        self.geometry(x,x)
        m=self.mol.copy();m.set_geom_(x,unit="Bohr")
        f=scf.RHF(m);f.chkfile=None
        f.conv_tol=1e-12;f.conv_tol_grad=1e-9;f.max_cycle=100;f.level_shift=0.
        eh=float(f.kernel())
        C=np.asarray(f.mo_coeff)
        rg=float(np.linalg.norm(f.get_grad(C,f.mo_occ)))
        gap=float(min(f.mo_energy[1:])-f.mo_energy[0])
        NEED(f.converged and np.isfinite(eh) and rg<=old.SCF_ORBITAL_GRADIENT and gap>=old.MIN_SCF_GAP
             and np.isrealobj(C) and np.array_equal(f.mo_occ,np.r_[2,np.zeros(C.shape[1]-1)]),
             "RHF fixed-point residual, occupation or orbital gap outside inherited EOM bounds","E_NOCONV")
        _,_,si,se=f.stability(internal=True,external=True,return_status=True)
        NEED(bool(si) and bool(se),"RHF orbital instability at a physical EOM sample","E_NOCONV")
        c=cc.RCCSD(f,frozen=0);c.diis_file=None;c.chkfile=None
        c.conv_tol=1e-12;c.conv_tol_normt=2e-10;c.max_cycle=80;c.level_shift=0.
        er=c.ao2mo()
        cv,t1,t2=c.kernel(eris=er)
        Eg=float(c.e_tot)
        ar=float(np.linalg.norm(c.amplitudes_to_vector(*c.update_amps(t1,t2,er))-c.amplitudes_to_vector(t1,t2)))
        n1,n2=float(np.linalg.norm(t1)),float(np.linalg.norm(t2))
        NEED(c.converged and c.nocc==1 and c.nmo==C.shape[1] and ar<=old.CCSD_AMPLITUDE_RESIDUAL
             and n1<.22 and n2<.80 and cv<=1.e-8 and abs(Eg-eh-cv)<1.e-9,
             "RCCSD lost its inherited amplitude convergence or trust bounds","E_NOCONV")
        e=eom_rccsd.EOMEESinglet(c);e.partition=None
        im=e.make_imds(er)
        J=np.column_stack([e.matvec(v.copy(),im) for v in np.eye(e.vector_size())])
        k=self.i
        E,L,R,jc=matrix_root(J,k)
        NEED(np.linalg.norm(e.matvec(R[:,k].copy(),im)-E[k]*R[:,k])<=1.e-8,
             "Independent native EOM matvec residual failed","E_NOCONV")
        o=self.gauss
        T=o.T
        H,orth=stock_pencil(m,C,T)
        en,cs=np.linalg.eigh(H)
        V,bar,defect,ref=similarity(H,T,t1,t2,pack_map(e,C.shape[1]),en[0],J)
        P=pack_map(e,C.shape[1])
        n0=float(m.energy_nuc())
        xp=P@R[:,k]
        u=V@np.r_[(bar[0,1:]@xp)/E[k],xp]
        left=np.linalg.solve(V.T,np.r_[0.,np.linalg.solve(P.T,L[:,k])])
        # Q space is a spin-adapted symmetric spatial two-electron sector;
        # multiplying by the antisymmetric spin singlet gives S²=0.
        rs=min(abs(u@cs[:,k+1])/np.linalg.norm(u),abs(left@cs[:,k+1])/np.linalg.norm(left))
        error=float(max(abs(en[0]+n0-Eg),np.max(abs(en[1:]-en[0]-E))))
        NEED(orth<1.e-8 and error<2.e-8 and rs>1.-1.e-9,
             "The native target cannot be reconstructed as the isolated exact two-electron singlet","E_NOCONV")
        # Change only the representation, from orthonormal MO products to
        # actual normalized moving AO products, for the physical overlap test.
        toAO=T@np.kron(C,C)@T.T
        p=toAO@cs
        energy=float(Eg+E[k])
        row=dict(spin_sector="spatially symmetric two-electron state times the antisymmetric spin singlet",
             native_RHF_internal_and_external_stable=True,geometry_bohr=x.tolist(),excited_total_hartree=energy,
             native_RHF_orbital_residual=rg,native_RHF_occupation_gap_hartree=gap,native_CCSD_fixed_point_residual=ar,
             native_CCSD_T1_norm=n1,native_CCSD_T2_norm=n2,ground_hartree=Eg,requested_native_excitation_hartree=float(E[k]),
             max_explicit_singlet_FCI_spectrum_difference_hartree=error,physical_left_right_state_agreement=float(rs),
             max_exact_projected_similarity_J_defect_hartree=defect,exact_reference_decoupling_defect_hartree=ref,
             determinant_reference_weight_at_native_RHF=float(cs[0,0]**2),**jc)
        obj=dict(row=row,x=x.copy(),xE=energy,E=E,e0=E[k],sep=jc["nearest_root_gap_hartree"],
                 C=C.copy(),physical=p,e=e,R=R,L=L,P=P)
        self.cache[q]=obj
        return obj

    def geometry(self,L,R):
        rows,cols=np.triu_indices(len(L),k=1)
        a=L[rows]-L[cols];b=(R-L)[rows]-(R-L)[cols]
        t=np.clip(-np.sum(a*b,axis=1)/np.maximum(np.sum(b*b,axis=1),1e-30),0.,1.)
        if np.min(np.linalg.norm(a+t[:,None]*b,axis=1))<=DIST or max(np.max(np.linalg.norm(a,axis=1)),
                    np.max(np.linalg.norm(a+b,axis=1)))>=12/old.BOHR_ANG:
            refuse("Continuous Cartesian interval leaves inherited pair-distance range")
        t0=max(((np.linalg.norm(np.cross(L[j]-L[i],L[k]-L[i])),i,j,k) for i in range(len(L))
                    for j in range(i+1,len(L)) for k in range(j+1,len(L))))
        _,i,j,k=t0
        C=((L+R)*.5)[[j,k]]-((L+R)*.5)[i]
        D=((R-L)*.5)[[j,k]]-((R-L)*.5)[i]
        lo=np.linalg.norm(np.cross(*C))-np.linalg.norm(np.cross(C[0],D[1])+np.cross(D[0],C[1]))-np.linalg.norm(np.cross(*D))-1.e-11
        hi=np.prod(np.maximum(np.linalg.norm(L[[j,k]]-L[i],axis=1),np.linalg.norm(R[[j,k]]-R[i],axis=1)))
        if lo<=.08*hi:refuse("Cartesian interval is linear or insufficiently separated from the rigid-rank boundary")

    def connect(self,A,B):
        S=self.gauss.cross_ao(A["x"],B["x"])
        c=A["C"].T@S@B["C"]
        x,s0=old._frame(c[:1,:1]);y,s1=old._frame(c[1:,1:])
        NEED(min(s0,s1)>=old.MIN_MO_TRANSPORT,"Occupied/virtual polar transport left inherited neighborhood","E_NOCONV")
        p=np.zeros_like(c);p[:1,:1]=x;p[1:,1:]=y
        T=self.gauss.T
        m=(T@np.kron(p,p)@T.T)[1:,1:]
        Q=np.linalg.solve(A["P"],m@B["P"])
        u=A["R"][:,self.i]
        r=Q@B["R"]
        full=lambda e,q:old._full_amplitudes(q,e)
        U=full(A["e"],u);Rc=[full(A["e"],v) for v in r.T]
        scores=np.array([abs(U@v)/(np.linalg.norm(v)*np.linalg.norm(U)) for v in Rc])
        lv=np.linalg.solve(Q.T,B["L"][:,self.i]);la=A["L"][:,self.i]
        co=float(abs(lv@la)/(np.linalg.norm(lv)*np.linalg.norm(la)))
        NEED(int(np.argmax(scores))==self.i and scores[self.i]>=old.MIN_ROOT_OVERLAP and
             scores[self.i]-max(np.delete(scores,self.i))>=old.MIN_ROOT_MARGIN and co>=old.MIN_ROOT_OVERLAP and
             abs(A["e0"]-B["e0"])<=old.MAX_ROOT_WINDOW_FRACTION*A["sep"],
             "Native transported EOM left/right pair or isolated energy window lost continuation","E_NOCONV")
        X=T@np.kron(S,S)@T.T
        P=A["physical"][:,self.i+1].T@X@B["physical"]
        K=self.i+1
        NEED(abs(P[K])>=.98 and abs(P[K])-max(abs(np.delete(P,K)))>=.08,
             "Exact physical singlet overlap did not retain target across sampled geometries","E_NOCONV")
        return dict(occupied_subspace_min_singular=s0,virtual_subspace_min_singular=s1,
             native_right_root_overlap=float(scores[self.i]),native_left_covector_overlap=co,
             physical_exact_spin_singlet_overlap=float(abs(P[K])),
             physical_competing_max_overlap=float(max(abs(np.delete(P,K)))))

    def nuclear_derivative(self,x,d):
        z=self.gauss.Z
        val=0.
        for i in range(len(x)):
            for j in range(i):
                P=x[i]-x[j];Q=d[i]-d[j]
                val-=z[i]*z[j]*(P@Q)/np.linalg.norm(P)**3
        return float(val)

    def exact_derivative(self,x,d):
        e,U,A,B,S=self.gauss.point(x,d)
        k=self.i+1;v=U[:,k];g=U[:,0]
        n=self.nuclear_derivative(x,d)
        return np.array([g@(A.g-e[0]*B.g)@g+n, v@(A.g-e[k]*B.g)@v+n])

    def gradient(self,obj):
        x=obj["x"];Z=np.eye(x.size).reshape((x.size,*x.shape))
        num=[];transport=[]
        for h in old.STEPS:
            grads=[]
            for d in Z:
                out=[]
                for s in (-1,1):
                    q=x+s*h*d
                    native=self.point(q)
                    transport.append(self.connect(obj,native))
                    out.append([native["row"]["ground_hartree"],native["xE"]])
                grads.append((np.array(out[1])-out[0])/(2*h))
            num.append(np.array(grads).T)
        drift=float(np.max(abs(num[0]-num[1])))
        NEED(drift<=old.MAX_SIGNED_STEP_DRIFT,"Native two-step Cartesian gradient did not resolve","E_NOCONV")
        G=(4*num[1]-num[0])/3
        ref=np.array([self.exact_derivative(x,d) for d in Z]).T
        err=float(np.max(abs(G-ref)))
        NEED(err<DERIV,"Independent analytic AO/Pulay gradient does not reproduce native EOM finite differences","E_NOCONV")
        g=G[1].reshape(x.shape)
        rigid=np.r_[g.sum(axis=0),np.cross(x-x.mean(axis=0),g).sum(axis=0)]
        NEED(np.max(abs(rigid))<=old.MAX_RIGID_RESIDUAL,"Unprojected native Cartesian EOM gradient violates rigid/Ward checks","E_NOCONV")
        return g,dict(cartesian_gradient_hartree_per_bohr=g.tolist(),independent_analytic_AO_Pulay_gradient_hartree_per_bohr=ref[1].reshape(x.shape).tolist(),
           signed_steps_bohr=list(old.STEPS),signed_step_drift_hartree_per_bohr=drift,analytic_reference_max_disagreement=err,
           net_and_torque_before_any_projection=rigid.tolist(),
           stencil_min_native_right_overlap=float(min(q["native_right_root_overlap"] for q in transport)),
           stencil_min_native_left_covector_overlap=float(min(q["native_left_covector_overlap"] for q in transport)),
           analytic_gradient_claim="analytic exact two-electron Gaussian singlet reference, checked against sampled true native EOM numerical gradient")

    def step(self,o,g,trust):
        x=o["x"]
        nudges=np.column_stack((np.tile(np.eye(3),(len(x),1)),np.stack([np.cross(a,x-x.mean(axis=0)).ravel() for a in np.eye(3)],axis=1)))
        V,s,_=np.linalg.svd(nudges,full_matrices=True)
        NEED(s[-1]/s[0]>.06,"Geometry too close to a rigid-rank boundary for all-coordinate descent","E_NOCONV")
        Q=V[:,6:]
        z=(Q@(Q.T@g.ravel())).reshape(x.shape)
        proj=float(np.linalg.norm(z))
        NEED(proj>3.e-6,"Interior native gradient already too small to qualify a new descent step; no minimum claimed","E_NOCONV")
        direction=-z/np.max(np.linalg.norm(z,axis=1))*trust
        rejected=[]
        for b in range(7):
            W=direction*(.5**b)
            y=x+W
            try:
                self.geometry(x,y)
                chord=self.gauss.whole(x,y,self.i+1,o["C"][:,0])
                # Keep the analytic intervals and the sampled stationarity
                # checks conceptually separate; neither substitutes the other.
                ts=np.linspace(0.,1.,7)
                frames=[self.point(x+t*W) for t in ts]
                bridges=[self.connect(a,b) for a,b in zip(frames[:-1],frames[1:])]
                energies=[f["xE"] for f in frames]
                s0=float(np.sum(g*W));s1=float(self.exact_derivative(y,W)[1])
                s2=[float(self.exact_derivative(f["x"],W)[1]) for f in frames]
                margin=o["xE"]+ARM*s0-frames[-1]["xE"]
                if s0>=0 or s1>=0 or max(s2)>=0 or margin<=TARGET_FLOAT:
                    refuse("Trial did not pass Armijo and independently sampled directional descent")
                return frames[-1],dict(old_geometry_bohr=x.tolist(),new_geometry_bohr=y.tolist(),
                       displacement_bohr=W.tolist(),all_internal_dimensions=int(Q.shape[1]),rigid_projection_only=True,
                       continuum_electronic_chart=chord,checked_native_frames=[
                         dict(segment_parameter=float(t),**p["row"]) for t,p in zip(ts,frames)],
                       sampled_left_right_physical_overlap=bridges,pointwise_independent_exact_directional_derivatives_hartree=s2,
                       slope_initial_native_hartree=s0,slope_final_exact_reference_hartree=s1,armijo_c=ARM,armijo_margin_hartree=float(margin),
                       actual_excited_energy_change_hartree=float(energies[-1]-energies[0]),rejected_smaller_trial_predecessors=rejected)
            except Error as exc:
                if exc.code!="E_NOCONV":raise
                rejected.append(dict(fraction=.5**b,reason=str(exc)))
        refuse("Could not admit an entire scoped EOM geometry step: "+rejected[-1]["reason"])

    def compute(self):
        q=self.point(self.xyz)
        grad=[]
        steps=[]
        for i in range(self.t["accepted_step_limit"]):
            g,d=self.gradient(q)
            n,s=self.step(q,g,self.t["maximum_cartesian_atom_step_bohr"])
            grad.append(d);steps.append(s);q=n
        g,d=self.gradient(q)
        grad.append(d)
        return dict(ok=True,schema=RESULT,request=self.t,request_sha256=old._digest(self.t),
             geometry_outcome="qualified full-internal descent steps, not an optimized minimum",
             per_landing_cartesian_gradients=grad,accepted_steps=steps,final_geometry_bohr=q["x"].tolist(),
             final_native_excited_energy_hartree=q["xE"],native_evaluated_geometry_count=len(self.cache),
             spin_sector_proof="complete two-electron symmetric spatial singlet; native RCCSD/EOM Jacobian checked against full projected similarity determinant matrix",
             scope="Nonlinear H/He two-electron all-electron STO-3G or 6-31G, 1–3 full-internal descent steps",
             limits="Whole-step exact EOM in a transported determinant chart; finite-sampled converged PySCF RHF references only. No general N-electron proof, no stationary-point claim, no relaxed inherited root thresholds.")

def worker(inp,out):
    try:r=Engine(task(inp)).compute()
    except ImportError:r=dict(ok=False,code="E_ENGINE_MISSING",message="Python backend needs PySCF 2.15.1/NumPy/SciPy")
    except Error as e:r=dict(ok=False,code=e.code,message=str(e))
    except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as e:
        r=dict(ok=False,code="E_NOCONV",message="EOM physical/numerical guard failed: "+str(e))
    Path(out).write_text(json.dumps(r,allow_nan=False,separators=(",",":")),encoding="utf-8")

BOOT="import sys;sys.path.insert(0,sys.argv[1]);from molviz.eom_two_electron_geometry import worker;worker(*sys.argv[2:])"

def verify(req,r):
    NEED(type(r) is dict and r.get("schema")==RESULT and r.get("ok") is True
         and r.get("request")==req and r.get("request_sha256")==old._digest(req),
         "Native EOM result does not bind the exact normalized request")
    S=r.get("accepted_steps");G=r.get("per_landing_cartesian_gradients")
    NEED(type(S) is list and len(S)==req["accepted_step_limit"] and len(G)==len(S)+1,"Missing accepted-step or endpoint gradient evidence")
    y=None
    for w,d in zip(S,G):
        a=np.array(w["old_geometry_bohr"]);b=np.array(w["new_geometry_bohr"]);p=np.array(w["displacement_bohr"])
        g=np.array(d["cartesian_gradient_hartree_per_bohr"])
        v=w["continuum_electronic_chart"]
        NEED((y is None or np.array_equal(a,y)) and np.max(abs((b-a)-p))<1.e-12 and
             np.max(np.linalg.norm(p,axis=1))<=req["maximum_cartesian_atom_step_bohr"]+1.e-12 and
             w["all_internal_dimensions"]==3*len(a)-6 and v["analytic_continuum_not_grid_samples"]
             and v["ground_nearest_gap_lower_hartree"]>=old.MIN_EOM_SEPARATION
             and v["target_nearest_gap_lower_hartree"]>=old.MIN_EOM_SEPARATION
             and v["exact_transport_reference_weight_lower"]>.81 and v["exact_normalized_left_right_overlap_lower"]>=old.MIN_LEFT_RIGHT
             and v["exact_excited_total_energy_derivative_continuum_upper_hartree_per_step_parameter"]<0,
             "Native Cartesian geometry result omits a justified continuous two-electron step")
        F=w["checked_native_frames"]
        NEED(len(F)==7 and all(np.max(abs(np.array(f["geometry_bohr"])-(a+f["segment_parameter"]*p)))<1.e-12 for f in F)
             and abs(w["armijo_margin_hartree"]-(F[0]["excited_total_hartree"]+ARM*np.sum(g*p)-F[-1]["excited_total_hartree"]))<1.e-12
             and w["armijo_margin_hartree"]>TARGET_FLOAT,"Unbound signed-step Armijo evidence")
        y=b
    NEED(np.array_equal(y,r["final_geometry_bohr"]),"Native final EOM geometry not bound to passed trajectory")
    return r

def run(t,*,pyscf_python=None,timeout=240):
    t=task(t)
    NEED(type(timeout) is int and 5<=timeout<=480,"EOM worker timeout must be integer 5–480 seconds","E_USAGE")
    backend=os.fspath(pyscf_python) if pyscf_python is not None else sys.executable
    NEED(os.path.isabs(backend) and Path(backend).is_file(),"Use the absolute pinned PySCF Python executable path","E_ENGINE_MISSING")
    path=Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix="molviz-eom-two-e-") as tmp:
        inp,out=[Path(tmp)/p for p in ("input.json","result.json")]
        inp.write_bytes(old._canonical(t))
        env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="1",MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1",
                 PYTHONDONTWRITEBYTECODE="1",TMPDIR=tmp)
        try:
            p=subprocess.run([backend,"-I","-c",BOOT,str(path),str(inp),str(out)],cwd=tmp,env=env,
                             stdin=subprocess.DEVNULL,capture_output=True,timeout=timeout)
        except subprocess.TimeoutExpired:raise Error("E_TIMEOUT","No complete verified EOM path before worker timeout") from None
        except (OSError,ValueError):raise Error("E_ENGINE_MISSING","Pinned EOM backend unavailable") from None
        NEED(p.returncode==0 and out.is_file() and out.stat().st_size<=2**22,"Native EOM worker did not return a bounded complete record","E_COMPUTE")
        try:r=json.loads(out.read_text(encoding="utf-8"))
        except (UnicodeError,ValueError):raise Error("E_COMPUTE","Native EOM worker returned invalid data") from None
    if not r.get("ok"):raise Error(r["code"],r["message"])
    return verify(t,r)
