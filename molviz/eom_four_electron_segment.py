"""Length-bounded exact four-electron closed-shell, stationary-RHF CCSD/EOM continuation."""
import math
import numpy as np
from . import eom_cartesian as old
from .eom_four_electron_interval import B, SLACK, Gaussian, ao_jets, base_ao, fock_eval, mo_transform, norm2, ei
from .eom_four_electron_determinants import Determinants, contract, certify_root, eigen_info

Error=old.EOMCartesianError

class Model:
    def __init__(self,labels,charge,p0,p1,root):
        import pyscf
        from pyscf import scf
        if pyscf.__version__!=old.PYSCF_VERSION:raise Error('E_ENGINE_MISSING','Expected pinned PySCF 2.15.1 basis/reference provider')
        self.labels,self.charge=labels,charge
        self.p0,self.p1=p0,p1;self.delta=p1-p0
        self.root=root-1
        mid=.5*(p0+p1)
        self.mol=self.molecule(mid)
        f=scf.RHF(self.mol);f.conv_tol=2.e-13;f.max_cycle=100;f.kernel()
        if not f.converged:raise Error('E_NOCONV','Midpoint RHF did not converge; there is no admitted stationary reference chart')
        if f.mo_energy[2]-f.mo_energy[1]<=.015:raise Error('E_NOCONV','Midpoint occupied–virtual stationary reference gap below floor')
        _,_,i,e=f.stability(internal=True,external=True,return_status=True)
        if not i or not e:raise Error('E_NOCONV','Actual RHF midpoint failed stock internal/external stability')
        self.gauss=Gaussian(self.mol)
        self.C0=f.mo_coeff
        self.det=Determinants()
        self.cache={}
    def molecule(self,x):
        from pyscf import gto
        return gto.M(atom=list(zip(self.labels,x)),charge=self.charge,spin=0,basis='STO-3G',unit='Bohr',
                     cart=False,verbose=0,symmetry=False,max_memory=256)
    def point(self,s):
        from scipy.optimize import root
        if s in self.cache:return self.cache[s]
        A=ao_jets(self.gauss,self.p0+s*self.delta,self.delta)
        P=base_ao(self,self.p0+s*self.delta,self.delta,0.)
        if P is None:raise Error('E_NOCONV','Point moving AO metric could not be bounded positive')
        h,g=[B(v.m) for v in P]
        v=min(self.cache,key=lambda t:abs(s-t)) if self.cache else None
        X,T=(self.cache[v]['x'],self.cache[v]['t']) if v is not None else (np.zeros(4),np.zeros(14))
        def rf(x):
            f,J,*_=fock_eval(h,g,x)
            return f.m,J.m
        A1=root(rf,X,jac=True,tol=1.e-12)
        X=A1.x
        G,J,u,z,Q=fock_eval(h,g,X)
        if max(abs(G.m))>2.e-10:raise Error('E_NOCONV','Stationary real RHF graph residual did not converge')
        H0=self.det.H(u,z)
        H=self.det.shift(H0)
        def rc(t):
            a,b=self.det.eval(H,t)
            return a.m,b.m
        A2=root(rc,T,jac=True,tol=1.e-12)
        T=A2.x
        R,Jc=self.det.eval(H,T)
        if max(abs(R.m))>2.e-10:raise Error('E_NOCONV','Projected four-electron CCSD residual did not converge')
        J1=self.det.project(self.det.state(H,T),False).m
        P1=eigen_info(J1,self.root)
        if P1 is None:raise Error('E_NOCONV','Cell-center CCSD singlet roots failed real/positive spectral checks')
        if P1[2]<=old.MIN_EOM_SEPARATION:raise Error('E_NOCONV','Cell-center target singlet gap below 0.0005 Ha; not a crossing proof')
        self.cache[s]=out=dict(x=X,t=T,H0=H0,Q=Q.m,J=J.m,Jc=Jc.m,J1=J1,eigen=P1,raw=A)
        return out
    def cell(self,a,b):
        s=.5*(a+b)
        P=self.point(s)
        AO=base_ao(self,self.p0+s*self.delta,self.delta,(b-a)*.5)
        if AO is None:return None
        h,g=AO
        X,T=P['x'],P['t']
        dv=self.derivative(s)
        xp,tp=dv['xp']*(b-a)*.5,dv['tp']*(b-a)*.5
        F=fock_eval(h,g,B(X,0.,xp))
        eta,_=contract(X,F[0],P['J'],F[1])
        # Small fixed safety floor is numerical slack, not a convergence substitute.
        for f in (1.7,3.):
            rx=max(f*eta,2.e-9)
            if rx>.025:return None
            W=fock_eval(h,g,B(X,rx,xp))
            if W is None:return None
            _,J,u,z,_=W
            _,q=contract(X,F[0],P['J'],J)
            if q<.85 and eta+q*rx<rx:break
        else:return None
        H0=self.det.H(u,z)
        lower=self.det.triplet_screen(H0)
        if min(lower)<=.025:return None
        H=self.det.shift(H0)
        C,_=self.det.eval(H,B(T,0.,tp))
        et,_=contract(T,C,P['Jc'],P['Jc'])
        for f in (1.7,3.):
            rt=max(f*et,2.e-9)
            if rt>.06:return None
            U=self.det.state(H,B(T,rt,tp))
            _,J=self.det.project(U)
            _,qt=contract(T,C,P['Jc'],J)
            if qt<.85 and et+qt*rt<rt:break
        else:return None
        Ee=certify_root(self.det.project(U,False),P['J1'],self.root)
        if Ee is None:return None
        return dict(t0=a,t1=b,x_radius=rx,t_radius=rt,hf_q=q,hf_eta=eta,cc_q=qt,cc_eta=et,cell=P,x_pred=xp,t_pred=tp,
                    real_collinear_orbital_hessian_min_lower=lower[0],imag_collinear_orbital_hessian_min_lower=lower[1],**Ee)
    def witness(self,s,neighbors):
        E=self.cell(s,s)
        if E is None:return None
        detail=[]
        for a,sign in neighbors:
            margins={}
            for j,r in (('x','x_radius'),('t','t_radius')):
                d=a[j+'_pred']*sign
                margins[j]=float(a[r]-(max(abs(a['cell'][j]+d-E['cell'][j]))+E[r]+1.e-11))
                if margins[j]<=0.:return None
            margins['eom']=float(a['exclusion_radius']-(abs(a['center']-E['center'])+E['radius']+1.e-10))
            if margins['eom']<=0.:return None
            detail.append(margins)
        W=E['cell']
        return dict(s=s,rhf_radius=E['x_radius'],cc_radius=E['t_radius'],root_center=E['center'],root_radius=E['radius'],
                    rhf_state=W['x'].tolist(),cc_state=W['t'].tolist(),
                    hf_eta=E['hf_eta'],cc_eta=E['cc_eta'],hf_q=E['hf_q'],cc_q=E['cc_q'],intersection_margins=detail)
    def whole(self):
        stack=[(0.,1.,0)]
        runs=[];seen=0
        while stack:
            a,b,n=stack.pop();seen+=1
            if n>12 or seen>1535:raise Error('E_NOCONV','Fixed whole-path subdivision budget did not close RHF/CCSD stability and simple root; no crossing inferred')
            C=self.cell(a,b)
            if C is None:
                m=.5*(a+b)
                stack.extend([(m,b,n+1),(a,m,n+1)])
                continue
            runs.append(C)
        links=[self.witness(0.,[(runs[0],-1.)])]
        links.extend(self.witness(a['t1'],[(a,1.),(b,-1.)]) for a,b in zip(runs,runs[1:]))
        links.append(self.witness(1.,[(runs[-1],1.)]))
        if any(a is None for a in links):
            raise Error('E_NOCONV','Endpoints or adjoining charts were not proven to select one common stationary/CCSD/EOM branch')
        return seen,runs,links
    def nuclear(self,s):
        E,d=0.,0.;x=self.p0+s*self.delta
        z=self.gauss.Z
        for i in range(len(z)):
            for j in range(i):
                r=x[i]-x[j];v=np.linalg.norm(r);dr=self.delta[i]-self.delta[j]
                E+=z[i]*z[j]/v;d-=z[i]*z[j]*(dr@r)/v**3
        return E,d
    def derivative(self,s):
        from scipy.linalg import solve_sylvester,eig
        v=self.point(s)
        if 'derivative' in v:return v['derivative']
        A=v['raw'];C=self.C0
        S=C.T@A[0].v@C;Sd=C.T@A[0].g@C
        vals,Q=np.linalg.eigh(S);W=(Q*np.sqrt(vals))@Q.T;P=(Q/np.sqrt(vals))@Q.T
        Wd=solve_sylvester(W,W,Sd);Pd=-P@Wd@P
        def transform(U,D):
            h=B(A[1].v);g=B(A[2].v)
            a,z=mo_transform(h,g,B(U));a1,z1=mo_transform(B(A[1].g),B(A[2].g),B(U))
            a1=a1+B(D.T)@h@U+B(U.T)@h@D
            orb='pqrs,pa,qb,rc,sd->abcd'
            z1=z1+ei(orb,g,D,U,U,U)+ei(orb,g,U,D,U,U)+ei(orb,g,U,U,D,U)+ei(orb,g,U,U,U,D)
            return a,z,a1,z1
        x,t=v['x'],v['t'];V=v['Q']
        U=C@P@V;D=C@Pd@V
        _,_,a1,z1=transform(U,D)
        from .eom_four_electron_interval import fock,cayley
        xp=np.linalg.solve(v['J'],-fock(a1,z1).m.ravel())
        X=np.zeros((4,4));X[2:,:2]=xp.reshape(2,2);X[:2,2:]=-X[2:,:2].T
        _,L,_=cayley(x)
        D=D+C@P@(2.*L.m@X@L.m)
        a,z,a1,z1=transform(U,D)
        H=self.det.H(a,z);Hd=self.det.H(a1,z1)
        A=self.det.state(H,t)
        Rp,_=self.det.direction(H,Hd,t,np.zeros_like(t))
        td=np.linalg.solve(v['Jc'],-Rp.m)
        Kd=self.det.K(td)
        Ap=self.det.state(Hd,t)+A@Kd-Kd@A
        Jd=self.det.project(Ap,False).m
        J=self.det.project(A,False).m
        vals,l,r=eig(J,left=True,right=True)
        q=np.argsort(vals.real)[self.root];lam=float(vals[q].real);l,r=l[:,q].real,r[:,q].real
        ov=float(l@r);ld=float(l@(Jd@r)/ov)
        Enum,dEnum=self.nuclear(s);j=self.det.i
        v['derivative']=out=dict(parameter=s,cc_total_hartree=float(A.m[j,j]+Enum),excitation_hartree=lam,
                    excited_total_hartree=float(A.m[j,j]+Enum+lam),cc_total_derivative_hartree=float(Ap.m[j,j]+dEnum),
                    excitation_derivative_hartree=ld,excited_total_derivative_hartree=float(Ap.m[j,j]+dEnum+ld),
                    relative_left_right=float(abs(ov)/np.linalg.norm(l)/np.linalg.norm(r)),
                    rhs_cc_residual=float(max(abs(self.det.project(A)[0].m))),max_amplitude_derivative=float(max(abs(td))),
                    spin_square_matrix_residual=float(np.max(abs(self.det.S2@(self.det.W@r)))),
                    p=t,rhf_C=U,xp=xp,tp=td)
        return out

INPUT='molviz.rhf-eom-four-electron-segment/1'
RESULT='molviz.rhf-eom-four-electron-segment-result/1'
NEED=old._need
KEYS={'schema','method','basis','charge','multiplicity','atoms','initial_singlet_rank'}

def task(t):
    import os,sys
    if isinstance(t,(str,os.PathLike)):
        try:t=old._read(t)
        except (OSError,UnicodeError,ValueError,RecursionError):raise Error('E_INPUT','Cannot read finite four-electron path JSON') from None
    NEED(sys.platform.startswith('linux') and type(t) is dict and set(t)==KEYS and t['schema']==INPUT
         and t['method']==old.METHOD and t['basis']=='STO-3G' and type(t['charge']) is int
         and type(t['multiplicity']) is int and t['multiplicity']==1
         and type(t['initial_singlet_rank']) is int and 1<=t['initial_singlet_rank']<=14,
         'Expected Linux conventional RHF singlet EOM-CCSD/STO-3G path schema, rank 1–14','E_USAGE')
    v=t['atoms']
    NEED(type(v) is list and len(v)==4,'Exactly four ordered one-s-orbital H/He centers required','E_USAGE')
    a=[]
    for u in v:
        NEED(type(u) is dict and set(u)=={'symbol','start_xyz_angstrom','end_xyz_angstrom'}
             and type(u['symbol']) is str and u['symbol'] in ('H','He') and
             all(old._list(u[k],3) and max(abs(x) for x in u[k])<80 for k in ('start_xyz_angstrom','end_xyz_angstrom')),
             'Expected H/He and two explicit labeled Cartesian positions in Å','E_USAGE')
        a.append(dict(symbol=u['symbol'],start_xyz_angstrom=list(map(float,u['start_xyz_angstrom'])),
                      end_xyz_angstrom=list(map(float,u['end_xyz_angstrom']))))
    NEED(sum(1+(u['symbol']=='He') for u in a)-t['charge']==4,
         'Four total electrons required, with no frozen core, option overrides or spin reinterpretation','E_USAGE')
    return dict(t,atoms=a)

def chord(t):
    atoms=t['atoms']
    a,b=(np.array([u[k] for u in atoms])/old.BOHR_ANG for k in ('start_xyz_angstrom','end_xyz_angstrom'))
    T=b-a
    step=float(max(np.linalg.norm(T,axis=1)))
    NEED(.008<=step<=.065,'Four-electron segment maximum Cartesian displacement must be .008–.065 bohr','E_USAGE')
    rng=range(len(a))
    radii=[];bondchg=[]
    for i in rng:
        for j in range(i):
            r=a[i]-a[j];d=T[i]-T[j]
            s=float(np.clip(-r@d/max(1.e-60,d@d),0.,1.))
            radii.append(float(np.linalg.norm(r+s*d))-2.e-11)
            bondchg.append(float(np.linalg.norm(r+d)-np.linalg.norm(r)))
    NEED(min(radii)>.80 and max(abs(x) for x in bondchg)>.002,
         'Whole segment must stay noncolliding and involve actual internal motion','E_USAGE')
    m=.5*(a+b);allow=0.
    for i in rng:
        for j in range(i):
            for k in range(j):
                x,y=m[j]-m[i],m[k]-m[i];u,v=.5*(T[j]-T[i]),.5*(T[k]-T[i])
                lo=np.linalg.norm(np.cross(x,y))-np.linalg.norm(np.cross(x,v)+np.cross(u,y))-np.linalg.norm(np.cross(u,v))-2.e-11
                hi=(np.linalg.norm(x)+np.linalg.norm(u))*(np.linalg.norm(y)+np.linalg.norm(v))
                allow=max(allow,lo/hi)
    NEED(allow>.08,'Whole segment must retain at least one resolved noncollinear chart','E_USAGE')
    return a,b,min(radii),bondchg,float(allow)

def calculate(t):
    a,b,sep,changes,triangle=chord(t)
    E=Model([u['symbol'] for u in t['atoms']],t['charge'],a,b,t['initial_singlet_rank'])
    visited,cells,witnesses=E.whole()
    samples=[]
    for s in np.linspace(0.,1.,7):
        p=E.derivative(float(s))
        samples.append({k:v for k,v in p.items() if k not in ('p','rhf_C','xp','tp')})
    rows=[]
    for v in cells:
        P=v['cell']
        rows.append({**{k:w for k,w in v.items() if k not in ('cell','x_pred','t_pred')},
                     'rhf_predictor_center':P['x'].tolist(),'rhf_predictor_normalized_slope':v['x_pred'].tolist(),
                     'ccsd_predictor_center':P['t'].tolist(),'ccsd_predictor_normalized_slope':v['t_pred'].tolist()})
    return dict(ok=True,schema=RESULT,request=t,request_sha256=old._digest(t),
        certified_interval=[0.,1.],analytic_continuum_not_sampled_crosscheck=True,
        stationary_RHF_CCSD_EOM_branch=True,projected_CCSD_not_FCI=True,total_Ms0_determinants=36,
        singlet_SD_dimension=14,path_cells_visited=visited,path_cells_accepted=len(rows),validated_common_boundaries=len(rows)-1,
        cells=rows,boundary_witnesses=witnesses,whole_target_separation_lower_hartree=min(q['separated_by'] for q in rows),
        whole_normalized_left_right_lower=min(q['normalized_left_right_lower'] for q in rows),
        whole_RHF_real_collinear_curvature_lower_hartree=min(q['real_collinear_orbital_hessian_min_lower'] for q in rows),
        whole_RHF_imaginary_collinear_curvature_lower_hartree=min(q['imag_collinear_orbital_hessian_min_lower'] for q in rows),
        minimum_pair_distance_lower_bohr=sep,signed_end_pair_distance_changes_bohr=changes,
        noncollinear_sine_lower=triangle,pointwise_implicit_directional_samples=samples,
        initial_to_final_excited_total_change_hartree=samples[-1]['excited_total_hartree']-samples[0]['excited_total_hartree'],
        scope='Four total electrons on four H/He single-s STO-3G centers; nonlinear line segment, local stationary RHF, CCSD and singlet EOM branch',
        limits='A carried gauge, not a whole-configuration or other-spin spectral statement. Local RHF minimum in spin-collinear real and imaginary rotations, not global. Not an optimizer, trajectory, minimum, or proof of derivative sign along the whole chord. No LiH/p orbitals, frozen core, larger spin/determinant spaces, Windows, or relaxation of branch gates.',
        arithmetic='Real-arithmetic Taylor, contraction and Rouché inequalities evaluated in binary64 with conservative padding; not outward-rounded interval arithmetic.')

def verify(t,r):
    NEED(type(r) is dict and r.get('schema')==RESULT and r.get('ok') is True and
         r.get('request')==t and r.get('request_sha256')==old._digest(t)
         and r.get('analytic_continuum_not_sampled_crosscheck') is True and r.get('certified_interval')==[0.,1.],
         'Four-electron worker record not bound to the exact request','E_COMPUTE')
    rows=r['cells'];ss=r['pointwise_implicit_directional_samples'];ws=r['boundary_witnesses']
    NEED(type(rows) is list and 1<=len(rows)<=768 and r['path_cells_accepted']==len(rows)
         and r['validated_common_boundaries']==len(rows)-1 and rows[0]['t0']==0. and rows[-1]['t1']==1.
         and len(ws)==len(rows)+1 and [w['s'] for w in ws]==[0.]+[w['t1'] for w in rows]
         and len(ss)==7 and [q['parameter'] for q in ss]==list(np.linspace(0.,1.,7)),
         'Incomplete local cover or derivative record','E_COMPUTE')
    s=0.
    for q in rows:
        NEED(q['t0']==s and q['t1']>s and 0.<q['radius']<q['exclusion_radius']
             and q['separated_by']==q['exclusion_radius']-q['radius'] and q['separated_by']>=old.MIN_EOM_SEPARATION
             and q['center']-q['radius']>.015
             and q['normalized_left_right_lower']>=old.MIN_LEFT_RIGHT
             and min(q['real_collinear_orbital_hessian_min_lower'],q['imag_collinear_orbital_hessian_min_lower'])>=.025
             and all(0.<q[r]+q[b]*q[y]<q[y] and 0.<=q[b]<.85 for r,b,y in
                     (('hf_eta','hf_q','x_radius'),('cc_eta','cc_q','t_radius')))
             and all(old._list(q[n],d) for n,d in
                     [('rhf_predictor_center',4),('rhf_predictor_normalized_slope',4),('ccsd_predictor_center',14),('ccsd_predictor_normalized_slope',14)]),
             'Incompatible scope, non-passing contraction/root margins, or broken path cover','E_COMPUTE')
        s=q['t1']
    for i,w in enumerate(ws):
        neighbors=([(rows[i-1],1.)] if i else [])+([(rows[i],-1.)] if i<len(rows) else [])
        NEED(len(w['intersection_margins'])==len(neighbors)
             and old._list(w['rhf_state'],4) and old._list(w['cc_state'],14)
             and all(0.<w[r]+w[b]*w[y]<w[y] and 0.<=w[b]<.85 for r,b,y in
                (('hf_eta','hf_q','rhf_radius'),('cc_eta','cc_q','cc_radius'))),
             'Tampered or noncontracting common endpoint evidence','E_COMPUTE')
        for k,(a,sign) in enumerate(neighbors):
            d=w['intersection_margins'][k]
            for j,n in (('x','rhf'),('t','cc')):
                tag='rhf' if j=='x' else 'ccsd'
                C=np.array(a[tag+'_predictor_center']);V=np.array(a[tag+'_predictor_normalized_slope'])
                margin=float(a[j+'_radius']-(max(abs(C+sign*V-np.array(w[n+'_state'])))+w[n+'_radius']+1.e-11))
                NEED(margin>0. and d[j]==margin,'Broken common endpoint predictor intersection','E_COMPUTE')
            margin=float(a['exclusion_radius']-(abs(a['center']-w['root_center'])+w['root_radius']+1.e-10))
            NEED(margin>0. and d['eom']==margin,'No common EOM endpoint in adjacent unique-root domains','E_COMPUTE')
    NEED(r['whole_target_separation_lower_hartree']==min(x['separated_by'] for x in rows)
         and r['whole_normalized_left_right_lower']==min(x['normalized_left_right_lower'] for x in rows)
         and r['initial_to_final_excited_total_change_hartree']==ss[-1]['excited_total_hartree']-ss[0]['excited_total_hartree'],
         'Four-electron worker aggregate does not match the complete path evidence','E_COMPUTE')
    return r

def worker(inp,out):
    import json
    from pathlib import Path
    try:r=calculate(task(inp))
    except ImportError:r=dict(ok=False,code='E_ENGINE_MISSING',message='Pinned backend needs PySCF 2.15.1/NumPy/SciPy')
    except Error as e:r=dict(ok=False,code=e.code,message=str(e))
    except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as e:
        r=dict(ok=False,code='E_NOCONV',message='Scoped CCSD/EOM continuation could not be established: '+str(e))
    Path(out).write_text(json.dumps(r,allow_nan=False,separators=(',',':')),encoding='utf-8')

BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.eom_four_electron_segment import worker;worker(*sys.argv[2:])'

def run(t,*,pyscf_python=None,timeout=240):
    import os,sys,json,subprocess
    from pathlib import Path
    from tempfile import TemporaryDirectory
    t=task(t)
    chord(t)
    NEED(type(timeout) is int and 5<=timeout<=480,'Worker timeout must be 5–480 seconds','E_USAGE')
    backend=os.fspath(pyscf_python) if pyscf_python is not None else sys.executable
    NEED(os.path.isabs(backend) and Path(backend).is_file(),'Use absolute pinned backend Python executable','E_ENGINE_MISSING')
    base=Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix='molviz-eom-four-e-') as tmp:
        inp,out=[Path(tmp)/p for p in ('input.json','result.json')]
        inp.write_bytes(old._canonical(t))
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',
                 NUMEXPR_NUM_THREADS='1',PYTHONDONTWRITEBYTECODE='1',TMPDIR=tmp,PYSCF_TMPDIR=tmp)
        try:
            P=subprocess.run([backend,'-I','-c',BOOT,str(base),str(inp),str(out)],cwd=tmp,env=env,
                             stdin=subprocess.DEVNULL,capture_output=True,timeout=timeout)
        except subprocess.TimeoutExpired:raise Error('E_TIMEOUT','No complete admitted four-electron path before worker timeout') from None
        except (OSError,ValueError):raise Error('E_ENGINE_MISSING','Pinned backend unavailable') from None
        NEED(P.returncode==0 and out.is_file() and out.stat().st_size<=2**22,'Worker returned no complete bounded receipt','E_COMPUTE')
        try:r=json.loads(out.read_text(encoding='utf-8'))
        except (UnicodeError,ValueError):raise Error('E_COMPUTE','Invalid worker result') from None
    if not r.get('ok'):raise Error(r['code'],r['message'])
    return verify(t,r)
