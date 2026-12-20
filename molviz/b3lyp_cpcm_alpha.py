"""Static solute dipole response for a pinned B3LYP/SWIG C-PCM continuum.

No direct field on the apparent surface charges; no macroscopic response.
This opt-in is independent of ordinary SP, solvent, and gas-response paths.
"""
from __future__ import annotations

import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if not __package__:
    sys.path.insert(0,str(Path(__file__).resolve().parent.parent))
    from molviz import cpcm_alpha as common, pcm_fixed_cavity as base
else:
    from . import cpcm_alpha as common, pcm_fixed_cavity as base

INPUT="molviz.b3lyp-cpcm-solute-static-polarizability-task/1"
OUTPUT="molviz.b3lyp-cpcm-solute-static-polarizability-result/1"
ERROR=common.CpcmPolarizabilityError
need=common.need
json_bytes=common._json
sha=common._sha
num=common._num
keys=common._keys
PIN="2.15.1"
LIBXC="7.1.2"
GRID=4
SCF_TOL=1e-13
SCF_GRAD=2e-9
MAX_ORBITAL_RESIDUAL=4e-8
MIN_GAP=.02
MIN_CENTER_OVERLAP=.98
CURVATURE_MIN=1e-4
CURVATURE_COND=1e6
BOUNDARY_COND=1e9
REPLAY_TOL=5e-8
ENERGY_TOL=2e-9
IDENTITY_TOL=5e-8
HESS_SECTORS=("singlet","triplet","real_to_complex")
RESULT_CAP=4*1024**2


def normalize(raw):
    need(type(raw) is dict and raw.get("schema")==INPUT,
         "expected the B3LYP fixed-cavity solute static-response task schema","E_USAGE")
    # The older normalizer checks only the neutral geometry/basis/cavity domain.
    # Its RHF solve/verification are deliberately not invoked.
    shape,want=common.normalize(dict(raw,schema=common.INPUT))
    shape["schema"]=INPUT
    return shape,want


def _array(obj,shape,label):
    import numpy as np
    a=np.asarray(obj)
    need(a.shape==shape and a.dtype.kind in "fui" and np.isfinite(a).all(),
         "invalid real "+label)
    return np.asarray(a,dtype=float)


def _max(x):
    import numpy as np
    return float(np.max(np.abs(x),initial=0.))


def _diag_spectrum(A,low,condition,label):
    import numpy as np
    need(_max(A-A.T)<=REPLAY_TOL,"asymmetric "+label,"E_NOCONV")
    ev=np.linalg.eigvalsh((A+A.T)*.5)
    need(ev[0]>=low and ev[-1]/ev[0]<=condition,
         f"{label} unstable or ill-conditioned (min {ev[0]:.8g})","E_NOCONV")
    return [float(ev[0]),float(ev[-1])]


def _surface_matrix(surface,want):
    """Replay symmetric Gaussian charge matrix using only the archived surface."""
    import numpy as np
    kinds=("coordinates_bohr","normals","patch_area_bohr2","angular_weight_sr",
           "gaussian_width_inv_bohr","swig_switch","atom_indices")
    need(keys(surface,kinds) and type(surface["atom_indices"]) is list,"missing fixed SWIG surface")
    M=len(surface["atom_indices"]);Na=len(want["symbols"]);ng=want["cavity"]["lebedev_points"]
    rows=surface["atom_indices"]
    need(1<=M<=Na*ng<=common.MAX_UNPRUNED
         and all(type(i) is int and 0<=i<Na for i in rows)
         and rows==sorted(rows) and all(0<rows.count(i)<=ng for i in range(Na)),
         "invalid SWIG atom/patch count")
    xyz=_array(surface["coordinates_bohr"],(M,3),"surface coordinates")
    normal=_array(surface["normals"],(M,3),"surface normals")
    area,w,xi,g=(_array(surface[k],(M,),k) for k in kinds[2:6])
    centers=np.asarray(want["coordinates_angstrom"])/base.BOHR_A
    radii=np.array([want["cavity"]["radii_angstrom"][s] for s in want["symbols"]])/base.BOHR_A
    R=radii[rows]
    need(_max(np.linalg.norm(normal,axis=1)-1)<=1e-10
         and _max(xyz-centers[rows]-R[:,None]*normal)<=1e-8
         and np.all((area>0)&(w>0)&(w<=4*math.pi)&(xi>0)&(g>0)&(g<=1+1e-12))
         and _max(area-w*R**2*g)<=1e-9
         and _max(xi*R*np.sqrt(w)-base.WIDTH_FACTOR[ng])<=2e-10,
         "SWIG quadrature does not match supplied geometry, radii, or Gaussian widths")
    expected_switch=np.ones(M)
    for i in range(Na):
        width=radii[i]*math.sqrt(14/ng)
        inside=radii[i]-(.5+radii[i]/width-math.sqrt((radii[i]/width)**2-1/28))*width
        u=(np.linalg.norm(xyz-centers[i],axis=1)-inside)/width
        u=np.where(u<1e-8,0.,np.minimum(u,1.))
        term=(u**3)*(10.-15.*u+6.*u**2)
        term[np.asarray(rows)==i]=1.
        expected_switch*=term
    need(_max(g-expected_switch)<=2e-9,"SWIG switch values differ from cavity coordinates")
    i,j=np.triu_indices(M,1)
    dist=np.linalg.norm(xyz[i]-xyz[j],axis=1)
    need(np.all(dist>1e-10),"duplicate surface points","E_NOCONV")
    t=(xi[i]*xi[j]/np.hypot(xi[i],xi[j]))*dist
    S=np.empty((M,M))
    S[i,j]=S[j,i]=np.fromiter(map(math.erf,t),dtype=float,count=len(t))/dist
    np.fill_diagonal(S,xi*math.sqrt(2/math.pi)/g)
    return S


def _boundary(surface,want):
    import numpy as np
    S=_surface_matrix(surface,want)
    z=np.diag(S)**-.5
    Y=z[:,None]*S*z[None,:]
    spectrum=_diag_spectrum(Y,1e-10,BOUNDARY_COND,"equilibrated C-PCM boundary")
    ch=np.linalg.cholesky((Y+Y.T)*.5)
    def solve(A):
        return z[:,None]*np.linalg.solve(ch.T,np.linalg.solve(ch,z[:,None]*A))
    return S,solve,spectrum


def _header(spec,want):
    return dict(schema=OUTPUT,ok=True,request=spec,request_sha256=sha(spec),
       pyscf_version=PIN,libxc_version=LIBXC,device="cpu",quadrature_level=GRID,
       method="conventional-B3LYP-RKS-C-PCM-spherical",
       response="analytic-static-symmetric-occupied-virtual",
       field_coupling="solute-only: electronic +F.r; nuclear -F.R; no direct surface field",
       fixed_quadrature=True,density_pruning=False,surface_model="equilibrium-SWIG-C-PCM",
       nuclei_clamped=True,electrostatic_only=True,includes_apparent_charge_dipole=False,
       coordinate_origin_bohr=[math.fsum(a["position_angstrom"][i] for a in spec["atoms"])
                              /len(spec["atoms"])/base.BOHR_A for i in range(3)],
       tensor_units="e^2*bohr^2/hartree",scf_conv_tol_hartree=SCF_TOL,scf_conv_tol_grad=SCF_GRAD,
       native_field_scf_count=0,nao=want["nao"],electrons=want["nelec"],
       occupied_virtual_dimension=(want["nelec"]//2)*(want["nao"]-want["nelec"]//2))


def _tensor(point,d,grid,kernel,expected_energy=None):
    import numpy as np
    required=("energy_hartree","dipole_e_bohr","canonical_gap_hartree","orbital_residual_hartree",
              "metric_orthogonality_max","scf_cycles","grid_sha256","gas_functional_energy_hartree",
              "orbital_hessians_without_pcm","operator_spectra_hartree","plus_field_rhs_mo",
              "minus_orbital_field_derivative","alpha_au","mean_alpha_au")
    need(keys(point,required) and point["grid_sha256"]==grid and
         all(num(point[k]) for k in ("energy_hartree","gas_functional_energy_hartree","canonical_gap_hartree",
                                    "orbital_residual_hartree","metric_orthogonality_max","mean_alpha_au"))
         and point["canonical_gap_hartree"]>=MIN_GAP
         and 0<=point["orbital_residual_hartree"]<=MAX_ORBITAL_RESIDUAL
         and 0<=point["metric_orthogonality_max"]<=2e-8
         and type(point["scf_cycles"]) is int and 1<=point["scf_cycles"]<=base.MAX_CYCLE+1
         and (expected_energy is None or abs(point["energy_hartree"]-expected_energy)<=ENERGY_TOL)
         and keys(point["operator_spectra_hartree"],HESS_SECTORS)
         and keys(point["orbital_hessians_without_pcm"],HESS_SECTORS),
         "invalid RKS reference/response provenance")
    _array(point["dipole_e_bohr"],(3,),"fixed-origin dipole")
    H=None
    for sector in HESS_SECTORS:
        A=_array(point["orbital_hessians_without_pcm"][sector],(d,d),sector+" operator")
        if sector=="singlet":
            A=A+kernel
            H=(A+A.T)*.5
        span=_diag_spectrum(A,CURVATURE_MIN,CURVATURE_COND,sector)
        expected=_array(point["operator_spectra_hartree"][sector],(2,),sector+" eigenvalues")
        need(_max(expected-span)<=REPLAY_TOL,"orbital spectrum does not match replay")
    B=_array(point["plus_field_rhs_mo"],(d,3),"electric field RHS")
    X=_array(point["minus_orbital_field_derivative"],(d,3),"relaxed orbitals")
    A=_array(point["alpha_au"],(3,3),"polarizability")
    need(_max(H@X-B)<=REPLAY_TOL and _max(A-A.T)<=REPLAY_TOL and
         _max(A-4*B.T@X)<=REPLAY_TOL and abs(np.trace(A)/3.-point["mean_alpha_au"])<=REPLAY_TOL,
         "static field linear residual or Cartesian tensor replay failed")
    return A


def verify(spec,data):
    import numpy as np
    from molviz import rks_static_alpha
    spec,w=normalize(spec)
    h=_header(spec,w)
    extr=("quadrature","gas","equilibrium","cavity","equilibrium_minus_gas_au",
          "dielectric_one_tensor_max_difference_au","vacuum_cpcm_occupied_overlap_min")
    need(keys(data,tuple(h)+extr) and all(json_bytes(data[k])==json_bytes(v) for k,v in h.items()),
         "response receipt does not bind exact task, solver, and units")
    grid=rks_static_alpha.verify_grid(data["quadrature"],GRID)
    need(num(data["vacuum_cpcm_occupied_overlap_min"]) and
         MIN_CENTER_OVERLAP<=data["vacuum_cpcm_occupied_overlap_min"]<=1+1e-8,
         "ground-state occupied branch mismatch")
    d=h["occupied_virtual_dimension"]; c=data["cavity"]
    need(keys(c,("surface","surface_sha256","equilibrated_boundary_eigenvalues","screening_factor",
                 "solute_potential_au","apparent_charges_e","reaction_energy_hartree","projected_surface_map_vo",
                 "native_equilibrium_action_error_hartree","surface_field_directly_coupled"))
         and c["surface_sha256"]==sha(c["surface"]) and c["surface_field_directly_coupled"] is False
         and c["screening_factor"]==1.-1./w["dielectric"]
         and num(c["native_equilibrium_action_error_hartree"])
         and 0<=c["native_equilibrium_action_error_hartree"]<=REPLAY_TOL,
         "invalid equilibrium surface or field coupling")
    S,solve,eig=_boundary(c["surface"],w)
    m=len(S)
    need(_max(_array(c["equilibrated_boundary_eigenvalues"],(2,),"boundary eigenvalues")-eig)<=REPLAY_TOL,
         "boundary evidence did not reproduce")
    P=_array(c["projected_surface_map_vo"],(m,d),"AO surface potential projections")
    v=_array(c["solute_potential_au"],(m,),"surface potential")
    q=_array(c["apparent_charges_e"],(m,),"apparent charges")
    f=c["screening_factor"]
    reaction=.5*float(q@v)
    need(_max(S@q+f*v)<=1e-9 and num(c["reaction_energy_hartree"])
         and abs(c["reaction_energy_hartree"]-reaction)<=ENERGY_TOL and reaction<=ENERGY_TOL,
         "screening or half-interaction energy identity failed")
    if f==0:
        need(_max(q)<=1e-9,"nonzero dielectric-one apparent charge")
    K=-4*f*(P.T@solve(P))
    need(_max(K-K.T)<=REPLAY_TOL and np.linalg.eigvalsh((K+K.T)*.5)[-1]<=REPLAY_TOL,
         "equilibrium C-PCM response kernel has wrong sign or is not reciprocal")
    gas=_tensor(data["gas"],d,grid,np.zeros((d,d)),
        expected_energy=data["gas"]["gas_functional_energy_hartree"])
    eq=_tensor(data["equilibrium"],d,grid,K,
        expected_energy=data["equilibrium"]["gas_functional_energy_hartree"]+reaction)
    delta=_array(data["equilibrium_minus_gas_au"],(3,3),"solute response difference")
    need(_max(delta-(eq-gas))<=REPLAY_TOL,"inconsistent equilibrium-minus-gas tensor")
    identity=data["dielectric_one_tensor_max_difference_au"]
    need((f!=0. and identity is None) or
         (f==0. and num(identity) and 0<=identity<=IDENTITY_TOL and abs(identity-_max(delta))<1e-10),
         "dielectric-one limit did not recover the same frozen vacuum quadrature/tensor")
    return data


def _solve(spec,want):
    import numpy as np
    import pyscf
    from pyscf import df,dft,gto,lib
    from pyscf.dft import libxc
    from pyscf.scf import _response_functions
    from pyscf.solvent import pcm,_attach_solvent
    from molviz.rks_alpha_grid import FrozenGrid
    need(pyscf.__version__==PIN and libxc.__version__==LIBXC,
         "B3LYP C-PCM requires pinned PySCF 2.15.1/LibXC 7.1.2","E_ENGINE_MISSING")
    for mod, digest in (
        (pcm,common.PCM_SHA),
        (_attach_solvent,"62bccb0155efd8c6f9260fcca3d003e36ac88662a1ed020ba21e6ff4af8f0c67"),
        (_response_functions,"e107dd58965fd1d182414339c95cd33f0e2d4e23d6e8e63aa08b0c301f395edb"),
        (dft.rks,"879e9737126afd1b322b5b681e210431a54b2b4a3efe473c5e4dc0addd74dde3"),
        (dft.numint,"495e90f0b88260bac1c2bd47601edd06d83fe3d1afb9d077488ce048839beb29"),
        (libxc,"2433cad151b6f10f0682a22c34476b9cb3a7e3747724b4f00cf647a9305629b1"),
    ):
        common._pin(mod,digest)
    import hashlib
    need(hashlib.sha256(Path(libxc._itrf._name).read_bytes()).hexdigest()==
         "cd0689eaf1599001c92274da19c972c31cd35c95c72737e8a60d4b8a3b29bfd1",
         "wrong LibXC interface binary","E_ENGINE_MISSING")
    n=want["nao"];o=want["nelec"]//2;p=n-o;d=o*p
    lib.num_threads(1)
    mol=gto.M(atom=list(zip(want["symbols"],want["coordinates_angstrom"])),basis=spec["basis"],
        charge=0,spin=0,symmetry=False,cart=False,verbose=0,parse_arg=False,max_memory=400)
    need(mol.nao_nr()==n and mol.nelectron==2*o and not mol.has_ecp() and not mol._pseudo,
         "actual molecule is outside the all-electron spherical scope","E_USAGE")
    z=dft.RKS(mol,xc="b3lyp")
    frozen=FrozenGrid(z,mol,GRID)
    g0=frozen.bind(z)
    raw,g1=frozen.new_solver()
    for k in (z,raw):
        k.conv_tol=SCF_TOL
        k.conv_tol_grad=SCF_GRAD
        k.max_cycle=base.MAX_CYCLE
        k.chkfile=None
    cpcm=pcm.pcm_for_scf(raw)
    w=cpcm.with_solvent
    w.method="C-PCM";w.eps=spec["dielectric"];w.frozen=False
    w.equilibrium_solvation=True;w.surface_discretization_method="SWIG"
    r=pcm.modified_Bondi.copy()
    for sym,radius in spec["radii_angstrom"].items():
        r[base.Z[sym]]=radius/base.BOHR_A
    w.radii_table=r
    w.lebedev_order=base.RULES[spec["lebedev_points"]]
    w.build()
    surface=base._surface(w)
    S,solve,sb=_boundary(surface,want)
    inter=w._intermediates
    f=1.-1./w.eps
    m=len(S)
    need(type(w) is pcm.PCM and _max(S-inter["S"])<=1e-10 and _max(S-inter["K"])<=1e-10
         and _max(inter["R"]+f*np.eye(m))<=1e-10,
         "native boundary does not equal the explicitly reconstructed C-PCM kernel")
    qs=gto.fakemol_for_charges(w.surface["grid_coords"],expnt=w.surface["charge_exp"]**2)
    T=df.incore.aux_e2(mol,qs,intor="int3c2e_sph",aosym="s1").reshape(n,n,m)
    need(np.isfinite(T).all() and _max(T-T.transpose(1,0,2))<=1e-10,
         "invalid Gaussian charge potential integral")
    z.kernel()
    need(z.converged,"vacuum RKS did not converge","E_NOCONV")
    D0=z.make_rdm1()
    cpcm.kernel(dm0=D0.copy())
    need(cpcm.converged and type(cpcm.with_solvent) is pcm.PCM and cpcm.with_solvent is w
         and cpcm.grids is g1 and cpcm._numint is raw._numint
         and w.equilibrium_solvation is True and w.frozen is False
         and w.method=="C-PCM" and w.eps==spec["dielectric"] and base._surface(w)==surface
         and cpcm.conv_tol==SCF_TOL and cpcm.conv_tol_grad==SCF_GRAD,
         "immersed RKS did not converge on the exact fixed grid and cavity","E_NOCONV")
    grid=frozen.check(z,g0)
    need(frozen.check(raw,g1)==grid,"B3LYP quadrature mismatch")
    O=z.get_ovlp()
    need(np.linalg.eigvalsh(O)[0]>=1e-6,"singular AO overlap","E_NOCONV")
    # Constant origin shifts do not couple occupied to virtual orbitals.
    origin=mol.atom_coords().mean(axis=0)
    with mol.with_common_orig(origin):
        rpos=mol.intor_symmetric("int1e_r",comp=3)
    geometr=mol.atom_coords()-origin
    nuc=mol.atom_charges()@geometr
    boundary={}

    def point(mf, stock, immersed):
        c=np.asarray(mf.mo_coeff); occ=np.asarray(mf.mo_occ); eps=np.asarray(mf.mo_energy)
        need(c.shape==(n,n) and c.dtype==np.float64 and np.isfinite(c).all()
             and np.array_equal(occ,np.r_[[2.]*o,[0.]*p])
             and eps.shape==(n,) and np.isrealobj(eps) and np.isfinite(eps).all(),
             "invalid RKS integer occupation","E_NOCONV")
        D=mf.make_rdm1()
        F=mf.get_fock(dm=D)
        cc=c.T@F@c
        resid=_max(cc-np.diag(eps))
        orth=_max(c.T@O@c-np.eye(n))
        gap=(eps[o:,None]-eps[None,:o])
        need(resid<=MAX_ORBITAL_RESIDUAL and orth<=2e-8 and np.min(gap)>=MIN_GAP
             and abs(float(np.einsum("ij,ji->",D,O))-2*o)<=2e-8,
             "RKS stationarity or electronic gap failed","E_NOCONV")
        co,cv=c[:,:o],c[:,o:]
        B=np.einsum("pa,xpq,qi->aix",cv,rpos,co).reshape(d,3)
        operators={}
        for name, singlet, hermi in (("singlet",None,1),("triplet",False,1),("real_to_complex",None,2)):
            vind=stock.gen_response(mo_coeff=c,mo_occ=occ,singlet=singlet,hermi=hermi,grids=stock.grids)
            H=np.diag(gap.ravel())
            for i in range(0,d,8):
                j=min(i+8,d)
                U=np.eye(d)[i:j].reshape(-1,p,o)
                D1=2*(cv@U@co.T)
                D1=D1+(1 if hermi==1 else -1)*D1.transpose(0,2,1)
                H[:,i:j]+=(cv.T@vind(D1)@co).reshape(j-i,d).T
            operators[name]=H
        gas_en=float(stock.energy_tot(dm=D))
        K=np.zeros((d,d))
        native=None
        if immersed:
            P=np.einsum("pa,pqg,qi->gai",cv,T,co,optimize=True).reshape(m,d)
            K=-4*f*(P.T@solve(P))
            ep,_=w.kernel(D)
            v=w._intermediates["v_grids"]
            q=w._intermediates["q_sym"]
            need(abs(.5*float(q@v)-float(ep))<=ENERGY_TOL and _max(S@q+f*v)<=1e-9
                 and abs(gas_en+ep-mf.e_tot)<=ENERGY_TOL and base._surface(w)==surface,
                 "equilibrated C-PCM state loses its boundary or energy identity")
            native=mf.gen_response(mo_coeff=c,mo_occ=occ,hermi=1,grids=stock.grids)
            boundary.update(surface=surface,surface_sha256=sha(surface),
              equilibrated_boundary_eigenvalues=sb,screening_factor=f,
              solute_potential_au=v.tolist(),apparent_charges_e=q.tolist(),
              reaction_energy_hartree=float(ep),projected_surface_map_vo=P.tolist(),
              surface_field_directly_coupled=False)
        spectra={}
        for name,A in operators.items():
            spectra[name]=_diag_spectrum(A+(K if name=="singlet" else 0),
                 CURVATURE_MIN,CURVATURE_COND,("C-PCM " if immersed else "vacuum ")+name)
        H=operators["singlet"]+K
        X=np.linalg.solve((H+H.T)*.5,B)
        if native is not None:
            xa=X.T.reshape(3,p,o)
            a=2*(cv@xa@co.T)
            test=(gap*xa+cv.T@native(a+a.transpose(0,2,1))@co).reshape(3,d).T
            err=max(_max(test-B),_max(test-H@X))
            need(err<=REPLAY_TOL,"native equilibrium RKS field action disagrees with explicit C-PCM kernel")
            boundary["native_equilibrium_action_error_hartree"]=err
        A=4*B.T@X
        return dict(energy_hartree=float(mf.e_tot),gas_functional_energy_hartree=gas_en,
            dipole_e_bohr=(nuc-np.einsum("xij,ji->x",rpos,D)).tolist(),canonical_gap_hartree=float(np.min(gap)),
            orbital_residual_hartree=resid,metric_orthogonality_max=orth,grid_sha256=grid,
            scf_cycles=int(mf.cycles),orbital_hessians_without_pcm={name:v.tolist() for name,v in operators.items()},
            operator_spectra_hartree=spectra,plus_field_rhs_mo=B.tolist(),minus_orbital_field_derivative=X.tolist(),
            alpha_au=((A+A.T)*.5).tolist(),mean_alpha_au=float(np.trace(A)/3)),co
    G,vo=point(z,z,False)
    E,so=point(cpcm,raw,True)
    overlaps=np.linalg.svd(vo.T@O@so,compute_uv=False)
    delta=np.asarray(E["alpha_au"])-np.asarray(G["alpha_au"])
    need(frozen.check(z,g0)==frozen.check(raw,g1)==grid
         and cpcm.grids is g1 and base._surface(w)==surface,"response changed quadrature or cavity")
    return verify(spec,dict(_header(spec,want),quadrature=frozen.receipt,gas=G,equilibrium=E,
         cavity=boundary,vacuum_cpcm_occupied_overlap_min=float(min(overlaps)),
         equilibrium_minus_gas_au=delta.tolist(),
         dielectric_one_tensor_max_difference_au=_max(delta) if f==0. else None))


def _worker(inp,out):
    try:
        result=dict(ok=True,data=_solve(*normalize(common._read(inp,32*1024))))
    except ERROR as exc:
        result=dict(ok=False,error=dict(code=exc.code,message=str(exc)[:500]))
    except ImportError:
        result=dict(ok=False,error=dict(code="E_ENGINE_MISSING",message="pinned CPU PySCF/NumPy backend unavailable"))
    except (ValueError,TypeError,ArithmeticError,RuntimeError,IndexError,KeyError,OSError,MemoryError) as exc:
        result=dict(ok=False,error=dict(code="E_COMPUTE",message=("B3LYP C-PCM refused: "+str(exc))[:500]))
    Path(out).write_bytes(json_bytes(result))
    return 0 if result["ok"] else 1


def run(task,*,pyscf_python=None,timeout=120):
    from .standalone_backend import pyscf_executable
    need(sys.platform.startswith(("linux", "win")) and num(timeout) and 1<=timeout<=180,
         "B3LYP C-PCM response needs Linux/Windows CPU and a 1–180 s timeout","E_USAGE")
    try:
        spec,_=normalize(common._read(task,32*1024) if isinstance(task,(os.PathLike,str)) else task)
    except ERROR:
        raise
    except (ValueError,OSError,TypeError,RecursionError) as exc:
        raise ERROR("E_INPUT",str(exc)[:500]) from None
    try:
        py=pyscf_executable(pyscf_python)
    except (OSError,ValueError,TypeError):
        raise ERROR("E_ENGINE_MISSING","cannot find pinned PySCF interpreter") from None
    with tempfile.TemporaryDirectory(prefix="molviz-b3lyp-cpcm-") as buf:
        p=Path(buf)
        inp,out,conf=(p/x for x in ("input.json","output.json","pyscf_config.py"))
        inp.write_bytes(json_bytes(spec));conf.write_text("# stock PySCF",encoding="ascii")
        env=dict(PATH=os.environ.get("PATH",os.defpath),HOME=buf,TMPDIR=buf,PYSCF_TMPDIR=buf,
                 PYSCF_CONFIG_FILE=str(conf),OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",
                 MKL_NUM_THREADS="1",NUMEXPR_NUM_THREADS="1")
        try:
            proc=subprocess.run([py,"-I","-B",str(Path(__file__).resolve()),str(inp),str(out)],
                cwd=p,env=env,timeout=timeout,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,stderr=subprocess.DEVNULL)
        except subprocess.TimeoutExpired:
            raise ERROR("E_TIMEOUT","B3LYP C-PCM response worker timed out") from None
        except OSError:
            raise ERROR("E_ENGINE_MISSING","B3LYP C-PCM response worker cannot launch") from None
        try:
            data=common._read(out,RESULT_CAP,private=True)
            if proc.returncode==0 and keys(data,("ok","data")) and data["ok"] is True:
                return verify(spec,data["data"])
            need(proc.returncode==1 and keys(data,("ok","error")) and data["ok"] is False
                 and keys(data["error"],("code","message")) and data["error"]["code"] in common.ERR
                 and type(data["error"]["message"]) is str and len(data["error"]["message"])<=500,
                 "no committed, verified B3LYP C-PCM response")
            raise ERROR(data["error"]["code"],data["error"]["message"])
        except ERROR:
            raise
        except (ValueError,OSError,TypeError,KeyError,IndexError,ArithmeticError,ImportError,RecursionError):
            raise ERROR("E_COMPUTE","malformed or unverified B3LYP C-PCM result") from None


if __name__=="__main__":
    if len(sys.argv)!=3:
        raise SystemExit("Use molviz b3lyp-cpcm-polarizability")
    raise SystemExit(_worker(sys.argv[1],sys.argv[2]))
