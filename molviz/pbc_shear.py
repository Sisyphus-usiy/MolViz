"""One explicit off-diagonal engineering-shear derivative on a fixed Γ model."""
from __future__ import annotations

from itertools import combinations
import math
from pathlib import Path
import sys

if __package__:
    from . import pbc_stress as S
else:
    from importlib.util import module_from_spec, spec_from_file_location
    _s = spec_from_file_location('_molviz_pbc_stress', Path(__file__).with_name('pbc_stress.py'))
    S = module_from_spec(_s)
    _s.loader.exec_module(S)

K, C = S.K, S.C
PBCError = C.PBCError
_need = S._need
INPUT = 'molviz.pbc-pbe-shear-stress/1'
RESULT = 'molviz.pbc-pbe-shear-stress-result/1'
AXES = {'xy': (0, 1), 'xz': (0, 2), 'yz': (1, 2)}
STEPS = (.004, .002)
# The same sub-grid translate in each axis commutes with axis permutation.
GRID_PHASES = (0., .5)
STEP_GATE = 2e-7              # Ha/bohr^3
ORIGIN_GATE = 2e-7            # Ha/bohr^3
SIGN_FLOOR = 2e-9             # reporting convention, not a numerical error bound
MAX_AO = 26
MAX_GRID = 150_000
MAX_ATOMS = 3
MAX_RESIDUAL = 8e-8
ROWS = {'origin','gamma','lattice_angstrom','actual_fractional_sites','volume_bohr3',
        'cell_fft_xc_mesh','gamma_kpts','grid_reduced_match','grid_reduced_residual','num_ao',
        'valence_electrons','energy_hartree','energy_parts','orbital_residual','frontier_gap',
        'ao_overlap_min','ao_charge','xc_quadrature_charge','xc_occupied_gram_defect','branch_overlap'}
MODEL = dict(xc='PBE',solver='unreduced single Gamma KRKS',df='FFTDF',xc_grid='UniformGrids',
             device='cpu',dimension=3,charge=0,spin=0,pyscf=C.PYSCF_VERSION,
             cell_precision=C.PRECISION,scf_tolerance=S.SCF_TOL,scf_grad_tolerance=S.SCF_GRAD_TOL)


def normalize(req):
    _need(type(req) is dict and set(req)==set(C._ARGB)|{'component'} and req.get('schema')==INPUT,
          'one declared Gamma shear component and exact model fields required','E_USAGE')
    d=req['component']
    _need(type(d) is str and d in AXES,'component must be exactly xy, xz, or yz','E_USAGE')
    base=C.normalize(dict({k:v for k,v in req.items() if k!='component'},schema=C.INPUT_SCHEMA))
    _need(len(base['atoms'])<=MAX_ATOMS and math.prod(base['mesh'])<=MAX_GRID,
          'shear allows 1..3 atoms and at most 150000 fixed FFT/XC samples','E_USAGE')
    lengths=base['cell_angstrom']
    # s_min(exp(gamma T)) = exp(-|gamma|/2); every center image pair
    # maps by that same matrix. Check all nodes without rounding a skew image.
    margin=math.exp(max(STEPS)/2)*.5
    for a,b in combinations(base['atoms'],2):
        dd=[min(abs(x-y),1-abs(x-y))*v for x,y,v in zip(a['fractional'],b['fractional'],lengths)]
        _need(math.hypot(*dd)>=margin,'strain envelope might put a periodic pair within 0.5 angstrom','E_USAGE')
    return dict(base,schema=INPUT,component=d)


def _pair(req):
    return AXES[req['component']]


def _plan():
    for i in range(2):
        yield i,0.
        for h in STEPS:
            yield i,-h
            yield i,h


def _geometry(req,origin,gamma):
    # Row lattice A = diag(L) exp(gamma * (e_i e_j^T+e_j e_i^T)/2)^T.
    # The active plane has stretches exp(±gamma/2): det deformation = 1.
    A=[[length if i==j else 0. for j in range(3)] for i,length in enumerate(req['cell_angstrom'])]
    i,j=_pair(req)
    c,s=math.cosh(gamma*.5),math.sinh(gamma*.5)
    A[i][j]=A[i][i]*s; A[j][i]=A[j][j]*s
    A[i][i]*=c; A[j][j]*=c
    shift=[GRID_PHASES[origin]/n for n in req['mesh']]
    f=[[(x+y)%1. for x,y in zip(a['fractional'],shift)] for a in req['atoms']]
    return A,f


def _tables(raw,req):
    symbols=[a['symbol'] for a in req['atoms']]
    _need(type(raw) is dict and set(raw)==set(symbols),'missing exact shear GTH tables')
    ao={}
    for k,t in raw.items():
        _need(type(t) is dict and set(t)=={'basis','pseudo','shells','parameters','digest'} and
              t['basis']==req['basis'][k] and t['pseudo']==req['pseudopotentials'][k],
              'resolved shear model differs from declared GTH tables')
        ao[k]=C._table_ao_count(t['shells'])
        p=t['parameters']
        _need(type(p) is list and len(p)>=5 and type(p[0]) is list and bool(p[0]) and
              all(type(x) is int and x>=0 for x in p[0]) and sum(p[0])==C.CORE[k] and
              t['digest']==C._digest([t['shells'],p]),'invalid shear table digest or valence')
    n,ne=sum(ao[k] for k in symbols),sum(C.CORE[k] for k in symbols)
    _need(0<ne//2<n<=MAX_AO,'periodic shear requires occupied and virtual space and at most 26 spherical AOs','E_USAGE')
    return n,ne


def _same_rows(x,w,tol):
    return type(x) is list and len(x)==len(w) and all(C._numbers(a,3) and
                    all(abs(x-y)<=tol for x,y in zip(a,b)) for a,b in zip(x,w))


def _derive(req,ev):
    _need(type(ev) is dict and set(ev)=={'model','gth_tables','samples','translated_center_overlap'} and ev['model']==MODEL,
          'changed or missing fixed-Gamma shear model witness')
    nao,ne=_tables(ev['gth_tables'],req)
    translated=ev['translated_center_overlap']
    _need(C._finite(translated) and S.MIN_GRID_OVERLAP<=translated<=1.00000001,
          'shifted grid left the transported orbital branch','E_NOCONV')
    pts=ev['samples']; plan=list(_plan()); mesh=req['mesh']
    V=math.prod(x/C.BOHR_ANGSTROM for x in req['cell_angstrom'])
    _need(type(pts) is list and len(pts)==len(plan),'incomplete two-origin signed shear stencil')
    energies={}; minimum=translated; maximum=0.
    for node,(o,g) in zip(pts,plan):
        Ang,F=_geometry(req,o,g)
        _need(type(node) is dict and set(node)==ROWS and type(node['origin']) is int and node['origin']==o
              and type(node['gamma']) is float and node['gamma']==g and _same_rows(node['lattice_angstrom'],Ang,4e-11)
              and _same_rows(node['actual_fractional_sites'],F,4e-11)
              and C._finite(node['volume_bohr3']) and math.isclose(node['volume_bohr3'],V,rel_tol=4e-14,abs_tol=2e-11)
              and type(node['cell_fft_xc_mesh']) is list and len(node['cell_fft_xc_mesh'])==3
              and all(type(m) is list and m==mesh and all(type(n) is int for n in m) for m in node['cell_fft_xc_mesh'])
              and _same_rows(node['gamma_kpts'],[[0.,0.,0.]],0.)
              and node['grid_reduced_match'] is True and C._finite(node['grid_reduced_residual'])
              and 0<=node['grid_reduced_residual']<=5e-11
              and type(node['num_ao']) is int and node['num_ao']==nao
              and type(node['valence_electrons']) is int and node['valence_electrons']==ne,
              'signed sample did not preserve declared model, volume, mesh or reduced coordinates')
        e=node['energy_hartree']; ep=node['energy_parts']
        _need(type(ep) is dict and set(ep)=={'one_electron','hartree','pbe_xc','ionic_ewald'} and
              all(C._finite(v) for v in ep.values()) and C._finite(e) and abs(math.fsum(ep.values())-e)<=2e-9,
              'signed shear energy/term closure is not valid')
        keys=('orbital_residual','frontier_gap','ao_overlap_min','ao_charge','xc_quadrature_charge',
              'xc_occupied_gram_defect','branch_overlap')
        _need(all(C._finite(node[k]) for k in keys) and 0<=node['orbital_residual']<=MAX_RESIDUAL and
              node['frontier_gap']>=S.MIN_GAP and node['ao_overlap_min']>=1e-7 and
              abs(node['ao_charge']-ne)<=2e-8 and abs(node['xc_quadrature_charge']-ne)<=2e-3*ne and
              0<=node['xc_occupied_gram_defect']<=S.GRID_GRAM_TOL and
              S.MIN_GRID_OVERLAP<=node['branch_overlap']<=1.00000001,
              'signed strain failed insulating branch, grid integration or electronic convergence','E_NOCONV')
        minimum=min(minimum,node['branch_overlap']); maximum=max(maximum,node['orbital_residual'])
        energies[o,g]=e
    differences=[[math.fsum((energies[o,h],-energies[o,-h]))/(2*h*V) for h in STEPS] for o in range(2)]
    drift=max(abs(b-a) for a,b in differences)
    _need(drift<=STEP_GATE,f'shear finite derivative changes with step ({drift:.6g} Ha/bohr^3)','E_NOCONV')
    estimates=[(4*b-a)/3 for a,b in differences]
    alias=abs(estimates[0]-estimates[1]); raw, alternate=estimates
    _need(alias<=ORIGIN_GATE,f'shear changes with translated grid origin ({alias:.6g} Ha/bohr^3); refine mesh','E_NOCONV')
    sign_resolved=min(abs(raw),abs(alternate))>max(alias,drift,SIGN_FLOOR) and raw*alternate>0.
    return dict(scope='one numerical off-diagonal shear component of the declared finite Γ grid',
                component=req['component'], engineering_shear='epsilon_ij=epsilon_ji=gamma/2 at gamma=0',
                stress_convention='sigma_ij=(1/V0)dE/dgamma; sign follows the declared Cartesian axes',
                shear_hartree_per_bohr3=raw,shear_gpa=raw*S.HA_BOHR3_TO_GPA,
                conversion_gpa_per_hartree_per_bohr3=S.HA_BOHR3_TO_GPA,undeformed_volume_bohr3=V,
                shifted_origin_shear_hartree_per_bohr3=alternate,
                observed_grid_origin_delta_hartree_per_bohr3=alias,observed_step_delta_hartree_per_bohr3=drift,
                signed_center_differences_coarse_then_fine_hartree_per_bohr3=differences,
                engineering_shear_absolute_steps=list(STEPS),diagnostic_translation_mesh_phase=[GRID_PHASES[1]]*3,
                absolute_test_gates_hartree_per_bohr3={'step_delta':STEP_GATE,'origin_delta':ORIGIN_GATE},
                nonzero_sign_resolved_under_tested_diagnostics=sign_resolved,
                minimum_occupied_subspace_overlap=minimum,maximum_orbital_residual_hartree=maximum,
                fixed_fractional_sites_in_each_stencil=True,sample_count=len(plan),
                original_grid_estimate_not_averaged_or_corrected=True,full_stress_tensor=False,
                normal_stresses_cell_relaxation_or_elasticity=False,mesh_basis_k_convergence_certified=False)


def verify(req,out):
    _need(type(out) is dict and set(out)=={'schema','ok','request','request_sha256','evidence','summary'} and
          out['schema']==RESULT and out['ok'] is True and out['request']==req and out['request_sha256']==C._digest(req),
          'periodic shear receipt and requested finite model do not match')
    _need(C._canonical(_derive(req,out['evidence']))==C._canonical(out['summary']),
          'reported shear does not reproduce the signed sampled energies')
    return out


def _physical(req):
    import numpy as np
    import pyscf
    from pyscf.pbc import df,dft,gto
    from pyscf.pbc.dft.gen_grid import UniformGrids
    from pyscf.pbc.dft.krks import KRKS

    _need(pyscf.__version__==C.PYSCF_VERSION,'shear requires pinned PySCF '+C.PYSCF_VERSION,'E_ENGINE_MISSING')
    pyscf.lib.num_threads(1)
    symbols=[x['symbol'] for x in req['atoms']]
    sy=sorted(set(symbols)); mesh=np.asarray(req['mesh'],dtype=int); N=math.prod(mesh)
    b={k:gto.basis.load(req['basis'][k],k) for k in sy}; ps={k:gto.pseudo.load(req['pseudopotentials'][k],k) for k in sy}
    tables={k:dict(basis=req['basis'][k],pseudo=req['pseudopotentials'][k],shells=C._plain(b[k]),
                   parameters=C._plain(ps[k]),digest=C._digest([C._plain(b[k]),C._plain(ps[k])])) for k in sy}
    nao,ne=_tables(tables,req); points=[]; anchors={}; translated=None

    def subspace(cell,coords,co):
        x=(cell.eval_gto('PBCGTOval_sph',coords,kpt=np.zeros(3))@co)*math.sqrt(cell.vol/N)
        gram=x.T.conj()@x; lam,u=np.linalg.eigh(gram); defect=float(np.max(np.abs(lam-1)))
        _need(lam[0]>0 and defect<=S.GRID_GRAM_TOL,'shear XC grid did not integrate the occupied Gram; refine mesh','E_NOCONV')
        return (x@u/np.sqrt(lam))@u.T.conj(),defect,2*float(np.trace(gram).real)

    for origin,gamma in _plan():
        ang,f=_geometry(req,origin,gamma); A=np.asarray(ang)/C.BOHR_ANGSTROM; ff=np.asarray(f)
        cell=gto.Cell(); cell.a=A; cell.unit='Bohr'; cell.atom=list(zip(symbols,(ff@A).tolist()))
        cell.basis,cell.pseudo=b,ps; cell.dimension,cell.charge,cell.spin=3,0,0
        cell.cart=cell.symmetry=False; cell.exp_to_discard=None
        cell.mesh=mesh.copy();cell.precision=C.PRECISION;cell.max_memory=550;cell.verbose=0;cell.build()
        _need(cell.nao_nr()==nao and cell.nelectron==ne and np.array_equal(cell.mesh,mesh) and
              all(C._digest([C._plain(cell._basis[k]),C._plain(cell._pseudo[k])])==tables[k]['digest'] for k in b),
              'actual skew basis, valence or mesh changed')
        k=cell.make_kpts([1,1,1],wrap_around=True,with_gamma_point=True,
                         space_group_symmetry=False,time_reversal_symmetry=False)
        _need(k.shape==(1,3) and not np.any(k),'one unreduced Γ point required')
        m=dft.KRKS(cell,kpts=k,xc='PBE',exxdiv=None)
        _need(type(m) is KRKS,'did not get actual unreduced periodic KRKS')
        m.with_df=df.FFTDF(cell,kpts=k);m.with_df.mesh=mesh.copy()
        m.grids=UniformGrids(cell);m.grids.mesh=mesh.copy()
        m.small_rho_cutoff=0.;m.nlc='';m.chkfile=None
        m.init_guess='1e';m.max_cycle=150;m.conv_tol=S.SCF_TOL;m.conv_tol_grad=S.SCF_GRAD_TOL
        e=float(m.kernel())
        _need(m.converged and math.isfinite(e) and not np.any(np.asarray(m.kpts)) and
              np.array_equal(m.grids.mesh,mesh) and np.array_equal(m.with_df.mesh,mesh),
              'skew-cell Gamma KRKS SCF/grid not converged','E_NOCONV')
        occ=np.asarray(m.mo_occ)[0]; eps=np.asarray(m.mo_energy)[0]; co=np.asarray(m.mo_coeff)[0]
        _need(occ.shape==(nao,) and np.isin(occ,[0,2]).all() and int(occ.sum())==ne and eps.shape==(nao,) and
              np.isrealobj(eps) and np.isfinite(eps).all() and co.shape==(nao,nao) and np.isfinite(co).all(),
              'shear requires finite insulating two-electron occupations','E_NOCONV')
        Aactual=np.asarray(cell.lattice_vectors()); inv=np.linalg.inv(Aactual)
        coords=np.asarray(m.grids.coords); grid=coords@inv
        frac=cell.atom_coords()@inv
        _need(coords.shape==(N,3) and np.max(np.abs(Aactual-A))<=5e-12 and np.max(np.abs(frac-ff))<=5e-12,
              'actual skew lattice, fixed sites or XC sampling do not match')
        rounded=np.rint(grid*mesh); rr=float(np.max(np.abs(grid*mesh-rounded)))
        _need(rr<=5e-11,'actual XC points are not the declared reduced grid')
        wrapped=np.mod(rounded.astype(np.int64),mesh)
        _need(np.unique(np.ravel_multi_index(wrapped.T,tuple(mesh))).size==N,'duplicated or missing actual skew XC nodes')
        q,gram,qe=subspace(cell,coords,co[:,occ==2]);
        def overlap(a,v): return float(np.linalg.svd(a.T.conj()@v,compute_uv=False)[-1])
        if gamma==0:
            anchors[origin]=(q,grid.copy())
            if origin==1:
                translation=(GRID_PHASES[1]/mesh)@Aactual
                back,_,_=subspace(cell,coords+translation,co[:,occ==2])
                translated=overlap(anchors[0][0],back)
        ref,g0=anchors[origin]; delta=float(np.max(np.abs(grid-g0)))
        _need(delta<=5e-13,'actual reduced XC grid changed with engineering strain')
        ov=overlap(ref,q); Sao=np.asarray(m.get_ovlp())[0]; density=np.asarray(m.make_rdm1())[0]
        tracer=np.trace(density@Sao); _need(abs(tracer.imag)<1e-9,'AO count not real')
        scf=m.scf_summary
        row=dict(origin=origin,gamma=gamma,lattice_angstrom=(Aactual*C.BOHR_ANGSTROM).tolist(),actual_fractional_sites=frac.tolist(),
                 volume_bohr3=float(cell.vol),cell_fft_xc_mesh=[np.asarray(v).tolist() for v in (cell.mesh,m.with_df.mesh,m.grids.mesh)],
                 gamma_kpts=np.asarray(m.kpts).tolist(),grid_reduced_match=True,grid_reduced_residual=max(delta,rr),
                 num_ao=int(cell.nao_nr()),valence_electrons=int(cell.nelectron),energy_hartree=e,
                 energy_parts=dict(one_electron=float(scf['e1']),hartree=float(scf['coul']),pbe_xc=float(scf['exc']),ionic_ewald=float(scf['nuc'])),
                 orbital_residual=float(np.linalg.norm(m.get_grad(m.mo_coeff,m.mo_occ))),frontier_gap=float(eps[occ==0].min()-eps[occ==2].max()),
                 ao_overlap_min=float(np.linalg.eigvalsh(Sao).min()),ao_charge=float(tracer.real),xc_quadrature_charge=qe,
                 xc_occupied_gram_defect=gram,branch_overlap=ov)
        points.append(row)
    ev=dict(model=dict(MODEL),gth_tables=tables,samples=points,translated_center_overlap=translated)
    data=dict(schema=RESULT,ok=True,request=req,request_sha256=C._digest(req),evidence=ev,summary=_derive(req,ev))
    return data


def _worker(src,dst):
    try:
        result={'ok':True,'data':_physical(normalize(S._read(src)))}
    except ImportError:
        result={'ok':False,'error':{'code':'E_ENGINE_MISSING','message':'selected Python lacks pinned periodic dependencies'}}
    except PBCError as exc:
        result={'ok':False,'error':{'code':exc.code,'message':str(exc)}}
    except Exception as exc:
        result={'ok':False,'error':{'code':'E_COMPUTE','message':('periodic shear worker: '+type(exc).__name__+': '+str(exc))[:480]}}
    Path(dst).write_bytes(C._canonical(result));return int(not result['ok'])


def run(task,*,pyscf_python=None,timeout=480):
    _need(sys.platform.startswith(("linux", "win")) and C._finite(timeout) and 1<=timeout<=900,
          'numerical Γ shear is Linux/Windows CPU only; timeout must be 1..900 s','E_USAGE')
    return K._launch(normalize(S._read(task)),pyscf_python,timeout,__file__,verify)


if __name__=='__main__':
    if len(sys.argv)!=4 or sys.argv[1]!='--worker':
        raise SystemExit('internal periodic shear worker requires --worker INPUT OUTPUT')
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))
