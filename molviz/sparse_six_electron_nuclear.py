"""Analytic six-electron sparse EOM Cartesian gradient at one admitted geometry."""
from pathlib import Path
from tempfile import TemporaryDirectory
import json,os,subprocess,sys
import numpy as np
from . import sparse_six_electron_public as fixed
from .cartesian_sp_integrals import NAMES,SPError
from .eom_four_electron_adjoint import nuclear
from .sparse_six_electron_cc import ClosedShellGraph,ClosedShellState,exp_action

old=fixed.old
Error=fixed.Error
need=fixed.need
mx=fixed.supabs
INPUT='molviz.sparse-six-electron-eom-nuclear/1'
RESULT='molviz.sparse-six-electron-eom-nuclear-result/1'
KEYS=fixed.KEYS-{'fixed_mo_one_body_probe'}

def coordinates(t):
    return np.array([a['xyz_bohr'] for a in t['atoms']])

def rigid_basis(x):
    c=x-x.mean(axis=0)
    R=np.column_stack((np.tile(np.eye(3),(len(x),1)),np.stack([np.cross(a,c).ravel() for a in np.eye(3)],axis=1)))
    U,s,_=np.linalg.svd(R,full_matrices=False)
    need(s[-1]>.025*s[0],
         'Current six-electron analytic gradient requires a resolved non-collinear six-rigid-direction model')
    return U,s

def task(t):
    if isinstance(t,(str,os.PathLike)):
        try:t=old._read(t)
        except (OSError,UnicodeError,ValueError,RecursionError):raise Error('E_INPUT','Cannot decode fixed six-electron nuclear input') from None
    need(type(t) is dict and set(t)==KEYS and t['schema']==INPUT,'Expected exact native six-electron nuclear schema (no submitted fixed-MO probe)')
    u=fixed.task(dict(t,schema=fixed.INPUT,fixed_mo_one_body_probe=None))
    u.pop('fixed_mo_one_body_probe')
    u['schema']=INPUT;rigid_basis(coordinates(u));return u

def fock(h,g):
    return h+2.*np.einsum('pqjj->pq',g[:,:,:3,:3])-np.einsum('pjjq->pq',g[:,:3,:3,:])
def occ_res(h,g):
    return fock(h,g)[3:,:3].ravel()
def mo(h,g,C):
    return C.T@h@C,np.einsum('pqrs,pa,qb,rc,sd->abcd',g,C,C,C,C,optimize=True)
def rotate(h,g,k):
    c=np.einsum
    dh=k.T@h+h@k
    dg=c('pa,pbcd->abcd',k,g)+c('pb,apcd->abcd',k,g)+c('pc,abpd->abcd',k,g)+c('pd,abcp->abcd',k,g)
    return dh,dg

def dual(P,slot):
    # Adjoint of the exact signed Slater-Condon gather into CSR slots.
    return np.bincount(P.source,weights=P.signs*slot[P.target],minlength=P.n**2+P.n**4)
def pairfield(h,g):
    return np.r_[h.ravel(),g.ravel()]

def calculate(t):
    from pyscf import gto
    x=coordinates(t);rigid,singvals=rigid_basis(x)
    p=fixed.calculate(dict(t,schema=fixed.INPUT,fixed_mo_one_body_probe=None))
    C=np.array(p['rhf_mo_frame_coefficients'])
    m=gto.M(atom=[(a['symbol'],a['xyz_bohr']) for a in t['atoms']],basis='STO-3G',unit='Bohr',cart=True,
            spin=0,charge=t['charge'],symmetry=False,max_memory=256,verbose=0)
    G=ClosedShellGraph(6,3);Q=fixed.SixS.from_mol(m)
    a=Q.evaluate(x);S,K,V,G0=[a[k][0] for k in NAMES]
    ortho=mx(C.T@S@C-np.eye(6))
    need(ortho<2.e-11,'Admitted RHF frame is not sufficiently orthonormal for the actual moving metric law','E_NOCONV')
    h,g=mo(K+V,G0,C)
    H=G.hamiltonian(h,g);W=ClosedShellState(G,H,np.array(p['amplitudes_singlet_SD']))
    J=W.jac();A,omega,l,r,den,gap=W.pair(t['singlet_rank']-1)
    need(mx(W.residual)<3.e-12 and mx(occ_res(h,g))<1.e-7 and
         abs(omega-p['singlet_root_hartree'])<5.e-12 and
         min(abs(l@p['eom_left']),abs(r@p['eom_right']))>1.-1.e-10,
         'The fixed-point six-electron state does not bind to the reconstructed analytic gradient branch','E_NOCONV')
    zt,partials=W.eom_adjoint(l,r,den)
    # Hbar directional matrix element and amplitude residual dual on native
    # signed Slater-Condon slots. No density modeled as a normalized 1RDM.
    d=G.degree
    b=exp_action(W.T,G.lift(r),1.,d);a=exp_action(W.T.T,G.lift(l/den),-1.,d)
    y=exp_action(W.T,G.e0,1.,d);z=exp_action(W.T.T,G.lift(zt),-1.,d)
    P=G.hg;rr=np.repeat(np.arange(G.nd),np.diff(P.ptr));cc=P.cols
    F=dual(P,a[rr]*b[cc]);Z=dual(P,z[rr]*y[cc])
    U=F-Z
    orbital_fields=[];S0=[];rel=[];K1=[]
    for j in range(9):
        k=np.zeros((6,6));q,v=divmod(j,3);k[3+q,v]=1.;k[v,3+q]=-1.
        u,w=rotate(h,g,k)
        orbital_fields.append(pairfield(u,w));S0.append(occ_res(u,w))
        rel.append(float(U@orbital_fields[-1]));K1.append((u,w))
    K0=np.column_stack(S0)
    lam=np.linalg.eigvalsh(.5*(K0+K0.T))
    anti=mx(K0-K0.T)
    need(min(lam)>.012 and anti<2.e-8,'Admitted spin-collinear real stationary RHF response is not resolved','E_NOCONV')
    zk=np.linalg.solve(K0.T,np.array(rel));check_t=mx(J.T@zt-partials);check_k=mx(K0.T@zk-rel)
    need(max(check_t,check_k)<2.e-9 and max(np.linalg.norm(zk),np.linalg.norm(zt))<1.e3,
         'One of the two coupled transpose responses is numerically unresolved','E_NOCONV')
    en,nuc=nuclear(x,Q.Z)
    Fd=[]; raw=[]; metric=[]; amp=[]; orb=[]
    Nu=[]
    for direction in np.eye(x.size).reshape(x.size,*x.shape):
        v=Q.evaluate(x,direction)
        s1,t1,v1,g1=[v[k][1] for k in NAMES]
        hp,gp=mo(t1+v1,g1,C)
        # Derivative of C(C^T S(R) C)^(-1/2) at the admitted point, where the
        # metric is the identity, at fixed independent vo orbital rotations.
        mk,gk=rotate(h,g,-.5*(C.T@s1@C))
        q=pairfield(hp,gp);j=pairfield(mk,gk);ff=occ_res(hp+mk,gp+gk)
        raw.append(float(F@q));metric.append(float(F@j));amp.append(float(-Z@(q+j)));orb.append(float(-zk@ff))
        Fd.append(ff);Nu.append((hp+mk,gp+gk))
    fl=nuc.ravel()+np.array(raw)+metric+amp+orb
    # Independent primal linear response evaluation for all Cartesian
    # directions: solve the same physical residual equations with RHS,
    # construct H' explicitly in CSR, and apply the commutator at dT.
    Fd=np.column_stack(Fd)
    kp=np.linalg.solve(K0,-Fd)
    RH=[]; Hs=[]
    def fixed_diff(HP,v):return exp_action(W.T,HP@exp_action(W.T,v,1.,d),-1.,d)
    for col,(hn,gn) in enumerate(Nu):
        for q,(i,j) in zip(kp[:,col],K1):
            hn=hn+q*i;gn=gn+q*j
        L=G.hamiltonian(hn,gn);Hs.append(L)
        RH.append(G.drop(fixed_diff(L,G.e0)))
    Rp=np.column_stack(RH);tp=np.linalg.solve(J,-Rp)
    ve=G.lift(r);le=G.lift(l/den)
    direct=np.array([float(le@(fixed_diff(HP,ve)+W.dapply(ve,tp[:,k]))) for k,HP in enumerate(Hs)])+nuc.ravel()
    orbp=mx(K0@kp+Fd);amp_p=mx(J@tp+Rp);cross=mx(direct-fl)
    need(max(orbp,amp_p)<2.e-9 and cross<3.e-8,'Independent forward coupled RHF/CCSD and signed transpose gradient disagree','E_NOCONV')
    f=fl.reshape(x.shape);net=f.sum(axis=0);torque=np.cross(x-x.mean(axis=0),f).sum(axis=0)
    null=mx(rigid.T@fl)
    need(max(mx(net),mx(torque),null)<3.e-8,'Unprojected nuclear gradient violates rigid translation or rotational covariance','E_NOCONV')
    ec=W.energy+en
    need(abs(ec-p['ccsd_total_hartree'])<3.e-10,'Nuclear Coulomb energy/analytic-reference total discrepancy','E_NOCONV')
    return dict(ok=True,schema=RESULT,request=t,request_sha256=old._digest(t),nuclear_geometry_bohr=x.tolist(),
      electron_count=6,cartesian_AO_dimension=6,determinant_dimension_ms0=400,singlet_SD_dimension=54,
      cartesian_components=18,rigid_dimension=6,internal_dimension=12,
      gradient_hartree_per_bohr=f.tolist(),independent_forward_gradient_hartree_per_bohr=direct.reshape(x.shape).tolist(),
      decomposition_hartree_per_bohr=dict(**{k:np.array(v).reshape(x.shape).tolist() for k,v in (
          ('nuclei_Coulomb',nuc),('bare_electronic_integral',raw),('moving_AO_metric',metric),
          ('CC_amplitude_relaxation_at_fixed_orbital_chart',amp),('stationary_RHF_orbital_relaxation',orb))}),
      ccsd_total_hartree=ec,singlet_excitation_hartree=omega,excited_total_hartree=ec+omega,
      parent_fixed_request_sha256=p['request_sha256'],parent_sparse_CCSD_bound_root=True, # independent local root check above
      RHF_stock_stability_pass=True,eom_selected_rank=t['singlet_rank'],EOM_isolated_gap_hartree=gap,
      normalized_eom_biorthogonal_overlap=float(abs(den)),orbital_response_hessian_smallest_over4=float(min(lam)),
      orbital_response_hessian_antisymmetry=anti,minimum_ccsd_J_singular_value=p['amplitude_J_smallest_singular_value'],
      stationary_RHF_occ_vir_residual=mx(occ_res(h,g)),stationary_CCSD_SD_residual=mx(W.residual),
      metric_orthonormality_residual=ortho,net_gradient_hartree_per_bohr=net.tolist(),gradient_torque_hartree=torque.tolist(),
      six_unprojected_rigid_direction_residual_hartree_per_bohr=null,
      CC_transposed_residual=check_t,RHF_transposed_residual=check_k,CC_forward_residual=amp_p,RHF_forward_residual=orbp,
      maximum_forward_vs_adjoint_gradient_error=cross,linear_response_dimensions=[9,54],
      limits='One non-collinear fixed H/He six-site six-electron STO-3G geometry. Analytic local electronic+nuclide derivative at stable isolated singlet; no branch interval, Hessian, optimization, p orbitals, other basis or Windows.')

def verify(t,r):
    need(type(r) is dict and r.get('ok') is True and r.get('schema')==RESULT and old._same(r.get('request'),t)
        and r.get('request_sha256')==old._digest(t),'Six-electron analytic nuclear receipt not bound to the input','E_COMPUTE')
    need([r[k] for k in ('electron_count','cartesian_AO_dimension','determinant_dimension_ms0','singlet_SD_dimension','cartesian_components','rigid_dimension','internal_dimension')]
        ==[6,6,400,54,18,6,12] and r['linear_response_dimensions']==[9,54] and r['nuclear_geometry_bohr']==coordinates(t).tolist()
        and r['RHF_stock_stability_pass'] is True and r['parent_sparse_CCSD_bound_root'] is True
        and r['parent_fixed_request_sha256']==old._digest(fixed.task(dict(t,schema=fixed.INPUT,fixed_mo_one_body_probe=None)))
        and r['eom_selected_rank']==t['singlet_rank'] and r['EOM_isolated_gap_hartree']>.0005
        and r['normalized_eom_biorthogonal_overlap']>.12 and r['minimum_ccsd_J_singular_value']>1.e-3
        and r['orbital_response_hessian_smallest_over4']>.012 and r['metric_orthonormality_residual']<2.e-11
        and r['stationary_RHF_occ_vir_residual']<1.e-7 and r['stationary_CCSD_SD_residual']<3.e-12
        and all(0.<=r[k]<2.e-9 for k in ('CC_transposed_residual','RHF_transposed_residual','CC_forward_residual','RHF_forward_residual'))
        and abs(r['excited_total_hartree']-r['ccsd_total_hartree']-r['singlet_excitation_hartree'])<2.e-12,
        'Invalid admitted stationary isolated six-electron nuclear state','E_COMPUTE')
    f,q=[np.array(r[k]) for k in ('gradient_hartree_per_bohr','independent_forward_gradient_hartree_per_bohr')]
    x=coordinates(t);R,_=rigid_basis(x)
    k=r['decomposition_hartree_per_bohr']
    fields=('nuclei_Coulomb','bare_electronic_integral','moving_AO_metric','CC_amplitude_relaxation_at_fixed_orbital_chart','stationary_RHF_orbital_relaxation')
    axs=[np.array(k[a]) for a in fields]
    n=nuclear(x,[fixed.Z[a['symbol']] for a in t['atoms']])[1]
    rho=float(mx(R.T@f.ravel()))
    v=np.cross(x-x.mean(axis=0),f).sum(axis=0)
    need(set(k)==set(fields) and all(a.shape==(6,3) and np.isfinite(a).all() for a in (f,q,*axs))
         and mx(axs[0]-n)<2.e-12 and mx(sum(axs)-f)<2.e-12 and rho<3.e-8
         and abs(r['six_unprojected_rigid_direction_residual_hartree_per_bohr']-rho)<2.e-12
         and mx(f.sum(axis=0)-r['net_gradient_hartree_per_bohr'])<2.e-12 and mx(v-r['gradient_torque_hartree'])<2.e-12
         and max(mx(f.sum(axis=0)),mx(v))<3.e-8 and mx(f-q)<3.e-8
         and abs(mx(f-q)-r['maximum_forward_vs_adjoint_gradient_error'])<2.e-12,
         'Invalid Cartesian energy derivative algebra, rigid sums or response binding','E_COMPUTE')
    return r

def worker(inp,out):
    try:r=calculate(task(inp))
    except ImportError:r=dict(ok=False,code='E_ENGINE_MISSING',message='Pinned backend needs PySCF 2.15.1, NumPy and SciPy')
    except (Error,SPError) as e:r=dict(ok=False,code=e.code,message=str(e))
    except (ArithmeticError,ValueError,RuntimeError,np.linalg.LinAlgError) as e:
        r=dict(ok=False,code='E_NOCONV',message='Analytic six-electron nuclear response could not close: '+str(e))
    Path(out).write_bytes(old._canonical(r))

BOOT='import sys;sys.path.insert(0,sys.argv[1]);from molviz.sparse_six_electron_nuclear import worker;worker(*sys.argv[2:])'

def run(t,*,pyscf_python=None,timeout=180):
    t=task(t)
    need(type(timeout) is int and 5<=timeout<=300,'Analytic six-electron nuclear worker timeout must be 5–300 seconds')
    backend=os.fspath(pyscf_python) if pyscf_python is not None else sys.executable
    need(os.path.isabs(backend) and Path(backend).is_file(),'Use the absolute pinned backend Python executable','E_ENGINE_MISSING')
    base=Path(__file__).resolve().parents[1]
    with TemporaryDirectory(prefix='molviz-six-eom-nuc-') as tmp:
        inp,out=[Path(tmp)/p for p in ('input.json','result.json')]
        inp.write_bytes(old._canonical(t))
        env=dict(os.environ,OPENBLAS_NUM_THREADS='1',OMP_NUM_THREADS='1',MKL_NUM_THREADS='1',NUMEXPR_NUM_THREADS='1',
            PYTHONDONTWRITEBYTECODE='1',TMPDIR=tmp,PYSCF_TMPDIR=tmp)
        try:p=subprocess.run([backend,'-I','-c',BOOT,str(base),str(inp),str(out)],cwd=tmp,stdin=subprocess.DEVNULL,
                             env=env,capture_output=True,timeout=timeout)
        except subprocess.TimeoutExpired:raise Error('E_TIMEOUT','Analytic six-electron nuclear worker exceeded its budget') from None
        except (OSError,ValueError):raise Error('E_ENGINE_MISSING','Pinned backend unavailable') from None
        need(p.returncode==0 and out.is_file() and out.stat().st_size<=2**21,'Missing or excessive analytic six-electron nuclear receipt','E_COMPUTE')
        try:r=json.loads(out.read_bytes(),object_pairs_hook=old._pairs)
        except (ValueError,UnicodeError,RecursionError):raise Error('E_COMPUTE','Malformed analytic six-electron nuclear receipt') from None
    if not r.get('ok'):raise Error(r['code'],r['message'])
    try:return verify(t,r)
    except (KeyError,TypeError,IndexError,ArithmeticError) as e:raise Error('E_COMPUTE','Incomplete coupled nuclear gradient receipt: '+str(e)) from None
