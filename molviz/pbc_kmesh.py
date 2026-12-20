"""Small explicit half-open Gamma-centered periodic PBE KRKS, separate from pbc-sp."""
from __future__ import annotations

from itertools import product
import math
import os
from pathlib import Path
import subprocess
import sys
import tempfile

if __package__:
    from . import pbc_sp as common
else:
    # -I excludes the script directory from sys.path. The external PySCF
    # interpreter need not have MolViz installed; load only our known sibling.
    from importlib.util import spec_from_file_location, module_from_spec
    _spec = spec_from_file_location("_molviz_pbc_sp",Path(__file__).with_name("pbc_sp.py"))
    common = module_from_spec(_spec)
    _spec.loader.exec_module(common)

INPUT = "molviz.pbc-pbe-kmesh-sp/1"
RESULT = "molviz.pbc-pbe-kmesh-sp-result/1"
PBCError = common.PBCError
MAX_ATOMS = 6
MAX_AO = 40
MAX_GRID_TIMES_K = 600_000
MAX_GRID_TIMES_K_TIMES_AO = 20_000_000
MIN_GAP = 1e-5


def normalize(raw):
    keys = (set(common._ARGB)-{"kpoint"})|{"kmesh"}
    if not isinstance(raw,dict) or set(raw)!=keys or raw["schema"]!=INPUT:
        raise PBCError("E_USAGE","k-mesh request requires "+INPUT+" with keys: "+", ".join(sorted(keys)))
    k=raw["kmesh"]
    if not isinstance(k,list) or len(k)!=3 or any(type(n) is not int or n not in (1,2) for n in k):
        raise PBCError("E_USAGE","kmesh requires exactly three explicit integers in 1..2")
    gamma={name:v for name,v in raw.items() if name!="kmesh"}
    gamma=common.normalize(dict(gamma,schema=common.INPUT_SCHEMA,kpoint=[0,0,0]))
    if len(gamma["atoms"])>MAX_ATOMS or math.prod(gamma["mesh"])*math.prod(k)>MAX_GRID_TIMES_K:
        raise PBCError("E_USAGE","k-mesh model exceeds six atoms or 600000 grid points times k-points")
    gamma.pop("kpoint")
    return dict(gamma,schema=INPUT,kmesh=list(k))


def scaled_points(kmesh):
    """Gamma comes first; negative boundary is retained and positive +1/2 excluded."""
    # The public single-point request still accepts only 1 or 2. The
    # independent coupled sampling workflow uses thirds as well.
    axes={1:[0.],2:[0.,-.5],3:[0.,1/3,-1/3]}
    return [list(row) for row in product(*(axes[n] for n in kmesh))]


def _finite(x):
    return common._finite(x)


def _near(a,b,tol=1e-9):
    return _finite(a) and math.isclose(a,b,rel_tol=0.,abs_tol=tol)


def _vec_equal(a,b,tol=1e-10):
    return common._numbers(a,3) and all(_near(x,y,tol) for x,y in zip(a,b))


def verify(spec,data, *, result_schema=RESULT, scf_tol=common.SCF_TOL):
    nk=math.prod(spec["kmesh"])
    require=dict(schema=result_schema,ok=True,request=spec,request_sha256=common._digest(spec),
                 pyscf_version=common.PYSCF_VERSION,converged=True,device="cpu",
                 solver="periodic-unreduced-KRKS",xc="PBE",df="FFTDF",xc_grid="UniformGrids",
                 cell_dimension=3,cell_charge=0,cell_spin=0,angular_representation="spherical",
                 kmesh=spec["kmesh"],nkpoints=nk,nominal_scaled_kpoints=scaled_points(spec["kmesh"]),
                 kmesh_convention="Gamma-first [-1/2,1/2) reciprocal-lattice coordinates",
                 kpoint_weighting="uniform-unreduced-1/Nk",smearing=False,
                 cell_precision=common.PRECISION,scf_conv_tol=scf_tol,
                 cell_mesh=spec["mesh"],fft_mesh=spec["mesh"],xc_mesh=spec["mesh"])
    if not isinstance(data,dict) or any(data.get(k)!=v for k,v in require.items()):
        raise ValueError("missing or incompatible KRKS k-mesh model provenance")
    abc=spec["cell_angstrom"]; geo=data.get("cell_vectors_angstrom")
    atoms=data.get("atom_positions_angstrom")
    symbols=[a["symbol"] for a in spec["atoms"]]
    if (not isinstance(geo,list) or len(geo)!=3
            or any(not _vec_equal(row,[abc[i] if j==i else 0. for j in range(3)],2e-8)
                   for i,row in enumerate(geo))
            or data.get("atom_symbols")!=symbols or not isinstance(atoms,list) or len(atoms)!=len(symbols)
            or any(not _vec_equal(row,[a*x for a,x in zip(abc,spec_row["fractional"])],2e-8)
                   for row,spec_row in zip(atoms,spec["atoms"]))):
        raise ValueError("actual KRKS primitive-cell geometry differs from request")
    tables=data.get("resolved_gth_tables")
    if not isinstance(tables,dict) or set(tables)!=set(symbols):
        raise ValueError("missing actual GTH basis or pseudo receipt")
    nbas={}
    for sym,row in tables.items():
        if (not isinstance(row,dict) or row.get("basis_name")!=common.BASIS
                or row.get("pseudo_name")!=spec["pseudopotentials"][sym]):
            raise ValueError("wrong GTH basis or pseudo label")
        shells,pp=row.get("basis_shells"),row.get("pseudo_parameters")
        nbas[sym]=common._table_ao_count(shells)
        if (not isinstance(pp,list) or len(pp)<5 or not isinstance(pp[0],list) or not pp[0]
                or any(type(x) is not int or x<0 for x in pp[0]) or sum(pp[0])!=common.CORE[sym]
                or row.get("table_sha256")!=common._digest([shells,pp])):
            raise ValueError("incompatible GTH pseudo valence or table digest")
    valence=[common.CORE[sym] for sym in symbols]
    ne=sum(valence)
    nao=data.get("nao")
    if (type(nao) is not int or not ne//2<nao<=MAX_AO or nao!=sum(nbas[sym] for sym in symbols)
            or math.prod(spec["mesh"])*nk*nao>MAX_GRID_TIMES_K_TIMES_AO
            or data.get("valence_electrons_per_cell")!=ne or data.get("ionic_valence_charges")!=valence):
        raise ValueError("wrong KRKS AO count, resource scope or cell electron count")
    rows=data.get("kpoint_checks")
    if not isinstance(rows,list) or len(rows)!=nk or nk!=len(require["nominal_scaled_kpoints"]):
        raise ValueError("missing unreduced k-point receipts")
    for row,nominal in zip(rows,require["nominal_scaled_kpoints"]):
        occupations=row.get("mo_occupations") if isinstance(row,dict) else None
        absolute=[2*math.pi*common.BOHR_ANGSTROM*x/a for x,a in zip(nominal,abc)]
        if (not isinstance(row,dict) or not _vec_equal(row.get("scaled"),nominal)
                or not _vec_equal(row.get("reciprocal_cartesian_inv_bohr"),absolute)
                or not _near(row.get("weight"),1/nk,1e-15)
                or row.get("occupied_electrons")!=ne
                or not isinstance(occupations,list) or len(occupations)!=nao
                or any(type(x) not in (int,float) or x not in (0,2) for x in occupations)
                or sum(occupations)!=ne
                or not _near(row.get("ao_density_electrons"),ne,1e-6)
                or not all(_finite(row.get(k)) for k in
                           ("occupied_frontier_hartree","virtual_frontier_hartree","one_electron_expectation_hartree",
                            "ao_overlap_min_eigenvalue"))
                or row["occupied_frontier_hartree"]>=row["virtual_frontier_hartree"]
                or row["ao_overlap_min_eigenvalue"]<=1e-8):
            raise ValueError("wrong k-point, weight, integral occupation, overlap or frontier receipt")
    occ=max(x["occupied_frontier_hartree"] for x in rows)
    vir=min(x["virtual_frontier_hartree"] for x in rows)
    gap=vir-occ
    grad=data.get("orbital_gradient_norm_per_sqrt_k")
    if (gap<=MIN_GAP or not _near(data.get("sampled_global_frontier_gap_hartree"),gap)
            or not _near(data.get("uniform_grid_electrons_per_cell"),ne,2e-3*max(1,ne))
            or not _finite(grad) or not 0<=grad<=1e-5
            or not _near(data.get("ao_density_electrons_per_cell"),ne,1e-6)
            or not _near(data.get("ao_density_electrons_per_cell"),
                         math.fsum(x["ao_density_electrons"] for x in rows)/nk)):
        raise ValueError("KRKS sampled global gap, SCF residual, or averaged charge rejected")
    comp=data.get("energy_components_hartree_per_cell")
    if (not isinstance(comp,dict) or set(comp)!={"one_electron","hartree_coulomb","pbe_xc","ionic_ewald"}
            or not all(_finite(x) for x in comp.values())
            or not _near(comp["one_electron"],math.fsum(x["one_electron_expectation_hartree"] for x in rows)/nk,2e-8)
            or not _finite(data.get("primitive_cell_ewald_hartree"))
            or not _near(comp["ionic_ewald"],data["primitive_cell_ewald_hartree"],2e-8)
            or not _near(data.get("energy_hartree_per_cell"),math.fsum(comp.values()),2e-8)):
        raise ValueError("averaged one-electron and primitive-cell energy terms do not reconstruct result")
    return data


def _physical(spec, *, after_reference=None, after_grid=None, result_schema=RESULT,
              scf_tol=common.SCF_TOL, scf_grad_tol=common.SCF_GRAD_TOL):
    import numpy as np
    import pyscf
    from pyscf.lib import param
    from pyscf.pbc import df,dft,gto
    from pyscf.pbc.dft.gen_grid import UniformGrids
    from pyscf.pbc.dft.krks import KRKS
    from pyscf.pbc.gto import basis,pseudo

    if pyscf.__version__!=common.PYSCF_VERSION:
        raise PBCError("E_ENGINE_MISSING","this KRKS candidate requires PySCF "+common.PYSCF_VERSION)
    pyscf.lib.num_threads(1)
    lattice=np.diag(spec["cell_angstrom"])
    symbols=[r["symbol"] for r in spec["atoms"]]
    pos=np.array([r["fractional"] for r in spec["atoms"]])@lattice
    shells,ion={},{}
    for s in sorted(set(symbols)):
        shells[s]=basis.load(spec["basis"][s],s)
        ion[s]=pseudo.load(spec["pseudopotentials"][s],s)
        if sum(ion[s][0])!=common.CORE[s]:
            raise PBCError("E_INPUT","incompatible GTH pseudopotential valence for "+s)
    cell=gto.Cell()
    cell.unit="Angstrom"
    cell.a=lattice
    cell.atom=[(s,r.tolist()) for s,r in zip(symbols,pos)]
    cell.basis,cell.pseudo=shells,ion
    cell.dimension,cell.charge,cell.spin=3,0,0
    cell.cart=cell.symmetry=False
    cell.mesh=np.array(spec["mesh"],dtype=int)
    cell.exp_to_discard=None
    cell.precision,cell.max_memory,cell.verbose=common.PRECISION,550,0
    cell.build()
    nk=math.prod(spec["kmesh"])
    ne,nao=int(cell.nelectron),int(cell.nao_nr())
    if (cell.cart is not False or not ne//2<nao<=MAX_AO
            or math.prod(spec["mesh"])*nk*nao>MAX_GRID_TIMES_K_TIMES_AO):
        raise PBCError("E_USAGE","KRKS AO model or grid-times-k-times-AO resource cap rejected")
    kpts=cell.make_kpts(spec["kmesh"],wrap_around=True,with_gamma_point=True,
                       space_group_symmetry=False,time_reversal_symmetry=False)
    nominal=scaled_points(spec["kmesh"])
    if (type(kpts) is not np.ndarray or kpts.shape!=(nk,3)
            or not np.allclose(cell.get_scaled_kpts(kpts),nominal,rtol=0.,atol=1e-12)):
        raise PBCError("E_COMPUTE","unexpected native unreduced Gamma-centered k-point construction")
    mf=dft.KRKS(cell,kpts=kpts,xc="PBE",exxdiv=None)
    if type(mf) is not KRKS:
        raise PBCError("E_COMPUTE","stock unsmeared unreduced KRKS model was not selected")
    mf.with_df=df.FFTDF(cell,kpts=kpts)
    mf.with_df.mesh=cell.mesh.copy()
    mf.grids=UniformGrids(cell)
    mf.grids.mesh=cell.mesh.copy()
    mf.small_rho_cutoff=0.
    mf.nlc=""
    mf.chkfile=None
    mf.max_cycle=100
    mf.conv_tol,mf.conv_tol_grad=scf_tol,scf_grad_tol
    e=mf.kernel()
    if not mf.converged or not np.isfinite(e):
        raise PBCError("E_NOCONV","periodic KRKS failed to converge")
    occ,eps=np.asarray(mf.mo_occ),np.asarray(mf.mo_energy)
    if (occ.shape!=(nk,nao) or eps.shape!=(nk,nao) or np.iscomplexobj(eps)
            or not np.isfinite(eps).all() or not np.isin(occ,[0,2]).all() or not (occ.sum(axis=1)==ne).all()):
        raise PBCError("E_NOCONV","no full integer occupied shell of equal electron count on every k-point")
    dm=np.asarray(mf.make_rdm1()); ovlp=np.asarray(mf.get_ovlp())
    h0=np.asarray(mf.get_hcore())
    if (any(x.shape!=(nk,nao,nao) or not np.isfinite(x).all() for x in (dm,ovlp,h0))
            or max(float(np.max(abs(x-x.swapaxes(-1,-2).conj()))) for x in (dm,ovlp,h0))>1e-9):
        raise PBCError("E_COMPUTE","KRKS density, overlap or one-body matrix is not finite Hermitian")
    actual=np.asarray(mf.kpts)
    scaled=cell.get_scaled_kpts(actual)
    rows=[]
    for i in range(nk):
        trace=np.trace(dm[i]@ovlp[i]); one=np.trace(dm[i]@h0[i])
        if max(abs(trace.imag),abs(one.imag))>1e-8:
            raise PBCError("E_COMPUTE","complex residual in Hermitian KRKS expectation")
        rows.append(dict(scaled=scaled[i].tolist(),reciprocal_cartesian_inv_bohr=actual[i].tolist(),
                         weight=1/nk,occupied_electrons=int(occ[i].sum()),
                         mo_occupations=occ[i].tolist(),
                         ao_density_electrons=float(trace.real),one_electron_expectation_hartree=float(one.real),
                         ao_overlap_min_eigenvalue=float(np.linalg.eigvalsh(ovlp[i]).min()),
                         occupied_frontier_hartree=float(eps[i][occ[i]==2].max()),
                         virtual_frontier_hartree=float(eps[i][occ[i]==0].min())))
    field=np.asarray(mf.get_rho(dm=dm))
    if field.shape!=(math.prod(spec["mesh"]),) or not np.isfinite(field).all():
        raise PBCError("E_COMPUTE","KRKS real-space density does not match explicit XC grid")
    integrated=np.dot(field,mf.grids.weights)
    if abs(integrated.imag)>1e-9:
        raise PBCError("E_COMPUTE","complex integrated KRKS charge")
    summary=mf.scf_summary
    comp=dict(one_electron=float(summary["e1"]),hartree_coulomb=float(summary["coul"]),
              pbe_xc=float(summary["exc"]),ionic_ewald=float(summary["nuc"]))
    tables={}
    for s in sorted(set(symbols)):
        b=common._plain(cell._basis[s]); p=common._plain(cell._pseudo[s])
        tables[s]=dict(basis_name=spec["basis"][s],pseudo_name=spec["pseudopotentials"][s],
                       basis_shells=b,pseudo_parameters=p,table_sha256=common._digest([b,p]))
    out=dict(schema=result_schema,ok=True,request=spec,request_sha256=common._digest(spec),
             pyscf_version=pyscf.__version__,converged=bool(mf.converged),device="cpu",
             solver="periodic-unreduced-KRKS",xc=mf.xc,df=type(mf.with_df).__name__,
             xc_grid=type(mf.grids).__name__,cell_dimension=int(cell.dimension),
             cell_charge=int(cell.charge),cell_spin=int(cell.spin),
             angular_representation="spherical",kmesh=spec["kmesh"],nkpoints=nk,
             nominal_scaled_kpoints=nominal,kmesh_convention="Gamma-first [-1/2,1/2) reciprocal-lattice coordinates",
             kpoint_weighting="uniform-unreduced-1/Nk",smearing=False,kpoint_checks=rows,
             cell_mesh=cell.mesh.tolist(),fft_mesh=mf.with_df.mesh.tolist(),xc_mesh=mf.grids.mesh.tolist(),
             cell_precision=float(cell.precision),scf_conv_tol=float(mf.conv_tol),
             cell_vectors_angstrom=(cell.lattice_vectors()*param.BOHR).tolist(),
             atom_positions_angstrom=(cell.atom_coords()*param.BOHR).tolist(),
             atom_symbols=[cell.atom_pure_symbol(i) for i in range(cell.natm)],
             resolved_gth_tables=tables,ionic_valence_charges=cell.atom_charges().astype(int).tolist(),
             nao=nao,valence_electrons_per_cell=ne,
             ao_density_electrons_per_cell=math.fsum(r["ao_density_electrons"] for r in rows)/nk,
             uniform_grid_electrons_per_cell=float(integrated.real),
             orbital_gradient_norm_per_sqrt_k=float(np.linalg.norm(mf.get_grad(mf.mo_coeff,mf.mo_occ)))/math.sqrt(nk),
             sampled_global_frontier_gap_hartree=(min(r["virtual_frontier_hartree"] for r in rows)
                                                 -max(r["occupied_frontier_hartree"] for r in rows)),
             energy_hartree_per_cell=float(e),energy_components_hartree_per_cell=comp,
             primitive_cell_ewald_hartree=float(cell.energy_nuc()))
    try:
        verified=verify(spec,out,result_schema=result_schema,scf_tol=scf_tol)
        if after_grid is not None:
            return after_grid(verified,cell,mf,dm,field)
        if after_reference is None:
            return verified
        return after_reference(verified,cell,mf,dm)
    except ValueError as exc:
        raise PBCError("E_COMPUTE",str(exc)) from exc


def _worker(source,result):
    try:
        reply={"ok":True,"data":_physical(normalize(common._read_json(source)))}
    except ImportError:
        reply={"ok":False,"error":{"code":"E_ENGINE_MISSING","message":"selected Python lacks PySCF periodic KRKS dependencies"}}
    except PBCError as exc:
        reply={"ok":False,"error":{"code":exc.code,"message":str(exc)}}
    except Exception as exc:
        reply={"ok":False,"error":{"code":"E_COMPUTE","message":("KRKS worker failed: "+type(exc).__name__+": "+str(exc))[:500]}}
    Path(result).write_bytes(common._canonical(reply))
    return 0 if reply["ok"] else 1


def run(task, *, pyscf_python=None, timeout=120):
    if not sys.platform.startswith(("linux", "win")) or not _finite(timeout) or not 1<=timeout<=180:
        raise PBCError("E_USAGE","KRKS supports CPU with timeout 1..180 seconds")
    try:
        spec=normalize(common._read_json(task) if isinstance(task,(str,os.PathLike)) else task)
    except PBCError:
        raise
    except (OSError,UnicodeError,ValueError) as exc:
        raise PBCError("E_INPUT",str(exc)) from exc
    return _launch(spec,pyscf_python,timeout,__file__,verify)


def _launch(spec,pyscf_python,timeout,worker_path,validate):
    """Isolated one-shot worker and receipt checks for the two KRKS workflows."""
    backend=os.path.abspath(os.path.expanduser(os.fspath(
        pyscf_python or os.environ.get("MOLVIZ_PYSCF_PYTHON") or sys.executable)))
    with tempfile.TemporaryDirectory(prefix="molviz-pbc-kmesh-") as folder:
        source,result,conf=(Path(folder)/p for p in ("input.json","output.json","pyscf_config.py"))
        source.write_bytes(common._canonical(spec))
        conf.write_text("# use stock PySCF settings\n",encoding="utf-8")
        env=dict(os.environ,PYSCF_CONFIG_FILE=str(conf),PYSCF_TMPDIR=folder,TMPDIR=folder,
                 OMP_NUM_THREADS="1",OPENBLAS_NUM_THREADS="1",MKL_NUM_THREADS="1")
        try:
            process=subprocess.run([backend,"-I","-B",str(Path(worker_path).absolute()),
                                    "--worker",str(source),str(result)],cwd=folder,env=env,
                                    capture_output=True,check=False,timeout=timeout)
        except subprocess.TimeoutExpired as exc:
            raise PBCError("E_TIMEOUT","KRKS worker exceeded timeout") from exc
        except OSError as exc:
            raise PBCError("E_ENGINE_MISSING","cannot execute selected PySCF Python") from exc
        try:
            reply=common._read_json(result)
            if (not isinstance(reply,dict) or type(reply.get("ok")) is not bool
                    or (process.returncode==0) is not reply["ok"]):
                raise ValueError("KRKS worker success receipt mismatched")
            if reply["ok"]:
                return validate(spec,reply.get("data"))
            err=reply.get("error")
            if not isinstance(err,dict) or not isinstance(err.get("message"),str):
                raise ValueError("invalid KRKS worker error receipt")
            code=err.get("code")
            raise PBCError(code if code in ("E_USAGE","E_INPUT","E_ENGINE_MISSING","E_NOCONV","E_COMPUTE")
                           else "E_COMPUTE",err["message"][:500])
        except PBCError:
            raise
        except (OSError,UnicodeError,ValueError,TypeError,OverflowError,KeyError,RecursionError) as exc:
            raise PBCError("E_COMPUTE","KRKS worker receipt refused: "+str(exc)) from exc


if __name__=="__main__":
    if len(sys.argv)!=4 or sys.argv[1]!="--worker":
        raise SystemExit("internal KRKS worker requires --worker INPUT OUTPUT")
    raise SystemExit(_worker(sys.argv[2],sys.argv[3]))
