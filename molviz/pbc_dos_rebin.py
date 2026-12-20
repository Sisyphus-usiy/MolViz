"""Verified arithmetic for replotting an imported finite-grid DOS receipt.

This is not a calculation endpoint. The supplied digest identifies exact input
bytes, not the person or engine that created them. The output must remain a
distinct, untrusted-source visualization even when every check passes.
"""
from __future__ import annotations

import hashlib
import json
import math
import os
import re
import stat
import sys

from . import pbc_dos as dos

PBCError = dos.PBCError
RESULT = "molviz.pbc-pbe-dos-rebin-result/1"
_MAX_BYTES = 2*1024*1024


def _read(path,expected):
    if (not isinstance(path,(str,os.PathLike)) or not isinstance(expected,str)
            or not re.fullmatch("[0-9a-fA-F]{64}",expected)):
        raise PBCError("E_USAGE","supply a DOS JSON file and the expected SHA-256 of its original bytes")
    fd = os.open(path,os.O_RDONLY | getattr(os,"O_BINARY",0)
                 | getattr(os,"O_NONBLOCK",0) | getattr(os,"O_NOFOLLOW",0))
    with os.fdopen(fd,"rb") as stream:
        info = os.fstat(stream.fileno())
        if not stat.S_ISREG(info.st_mode) or not 1<=info.st_size<=_MAX_BYTES:
            raise ValueError("expected a regular DOS JSON file of at most 2 MiB")
        body = stream.read(_MAX_BYTES+1)
    if len(body)!=info.st_size or hashlib.sha256(body).hexdigest()!=expected.lower():
        raise ValueError("source file does not match expected size or SHA-256")
    data = json.loads(body.decode("utf-8"),object_pairs_hook=dos.common._unique_pairs)
    if not isinstance(data,dict) or data.get("schema")!=dos.RESULT or data.get("ok") is not True:
        raise ValueError("only a complete original pbc-dos JSON is accepted")
    return data


def _match(a,b):
    # Called with the rebuilt value first. Reject additions, truncation, bool
    # masquerading as 1 and nonfinite values, even inside nested arrays.
    if type(a) is not type(b):
        return False
    if isinstance(a,dict):
        return a.keys()==b.keys() and all(_match(a[k],b[k]) for k in a)
    if isinstance(a,list):
        return len(a)==len(b) and all(_match(x,y) for x,y in zip(a,b))
    if isinstance(a,float):
        return math.isfinite(b) and math.isclose(a,b,abs_tol=1e-10,rel_tol=1e-13)
    return a==b


def _crosscheck(source):
    """Check the Löwdin projection independently via a triangular whitening."""
    import numpy as np
    payload=source["evidence"]
    ref=payload["reference"]
    n,nk=ref["nao"],ref["nkpoints"]
    nocc=ref["valence_electrons_per_cell"]//2
    slices=payload["atom_ao_slices"]
    f,s,d=[dos._unpack(payload[key],nk,n) for key in ("fock","overlap","density")]
    pairs=list(dos.sampling._partners(ref["kmesh"]))
    eps=np.asarray(payload["scf_eps_hartree"])
    if (abs(np.max(abs(d[pairs]-d.conj()))-ref["time_reversal_dm_residual"])>1e-12
            or abs(np.max(abs(eps[pairs]-eps))-ref["time_reversal_eigenvalues_residual_hartree"])>1e-12
            or any(abs(np.trace(q@m)-row["ao_density_electrons"])>1e-9
                   for q,m,row in zip(d,s,ref["kpoint_checks"]))):
        raise ValueError("imported charge or time reversal receipt is inconsistent")
    weights=[]
    populations=[]
    spectra=[]
    for h,m,rho in zip(f,s,d):
        # S = L L*, so C = L^(-*) U for eigenvectors U of L^-1 F L^(-*).
        L=np.linalg.cholesky(m)
        x=np.linalg.solve(L.conj().T,np.eye(n))
        e,u=np.linalg.eigh(x.conj().T@h@x)
        c=x@u
        # The polar factor of L is S^(1/2) L^(-*). SVD gives it directly,
        # without relying on the old Löwdin eigensolver's eigenvector gauges.
        left,_,right=np.linalg.svd(L)
        polar=left@right
        v=polar@u
        p=L.conj().T@rho@L
        pe=np.linalg.eigvalsh(p)
        pa=polar@p@polar.conj().T
        if (not np.allclose(pe,[0.]*(n-nocc)+[2.]*nocc,rtol=0.,atol=dos.DENSITY_TOL)
                or not np.linalg.norm(p/2-u[:,:nocc]@u[:,:nocc].conj().T,ord=2)<=dos.DENSITY_TOL
                or not np.max(abs(h@c-(m@c)*e))<=dos.SOLVE_TOL
                or not np.max(abs(v.conj().T@v-np.eye(n)))<=dos.SOLVE_TOL):
            raise ValueError("imported occupied subspace, PSD or AO residual mismatch")
        weights.append([np.sum(abs(v[a:b])**2,axis=0) for a,b in slices])
        populations.append([float(np.trace(pa[a:b,a:b]).real) for a,b in slices])
        spectra.append(e)
    w=np.array(weights)
    # Compare populations from the actual imported density, not only from
    # the rebuilt Fock eigenstates; no atomic interpretation is assumed.
    if (not np.allclose(w.sum(axis=1),1.,rtol=0,atol=1e-10)
            or not np.allclose(w.sum(axis=2),[b-a for a,b in slices],rtol=0,atol=1e-10)
            or not np.allclose(np.mean(populations,axis=0),
                               [a["occupied_population_electrons"] for a in source["atoms"]],rtol=0,atol=5e-6)
            or not np.allclose(spectra,source["eigenvalues_hartree"],rtol=0,atol=1e-8)):
        raise ValueError("imported weights, populations or spectrum mismatch")
    return np.array(spectra),w,nocc,slices


def _areas(report,spec,levels,weights,nocc):
    """Re-integrate all bins and tails with an independent erf CDF form."""
    import numpy as np
    edges=np.linspace(*spec["window_ev"],spec["bins"]+1)
    centers=(levels-levels[:,nocc-1].max()).ravel()*dos.HA_TO_EV
    scale=math.sqrt(2)*spec["sigma_ev"]
    cdf=np.array([[.5*(1+math.erf((x-c)/scale)) for x in edges] for c in centers])
    intervals=np.column_stack([cdf[:,0],np.diff(cdf,axis=1),1-cdf[:,-1]])
    nk,n=levels.shape
    blocks=weights.transpose(1,0,2).reshape(-1,nk*n)
    expected=np.vstack([np.ones(nk*n),blocks])@intervals*(2/nk)
    curves=[report["total"]]+report["atoms"]
    area=np.array([[r["below_states"],*(np.asarray(r["states_per_ev"])*np.diff(edges)),r["above_states"]]
                   for r in curves])
    if (not np.all(area>=0) or not np.allclose(area,expected,rtol=0,atol=5e-8)
            or not np.allclose(area[0],area[1:].sum(axis=0),rtol=0,atol=1e-9)
            or not np.allclose(area.sum(axis=1),[r["all_states"] for r in curves],rtol=0,atol=1e-9)
            or not np.allclose(area[:,1:-1].sum(axis=1),[r["window_states"] for r in curves],rtol=0,atol=1e-9)):
        raise ValueError("independent DOS area and tail check failed")
    return float(np.max(abs(area-expected)))


def run(path,*,source_sha256,sigma_ev,window_ev,bins):
    if not sys.platform.startswith(("linux", "win")):
        raise PBCError("E_USAGE","CPU only")
    try:
        source=_read(path,source_sha256)
        old=dos.normalize(source["request"])
        new=dos.normalize(dict(old,sigma_ev=sigma_ev,window_ev=window_ev,bins=bins))
        # Never manufacture a new self-certified electronic receipt or change
        # the physical request hash. Only postprocess a validated original.
        if not _match(dos.verify(old,source["evidence"]),source):
            raise ValueError("saved DOS does not reproduce from its own matrix evidence")
        levels,w,nocc,slices=_crosscheck(source)
        before=_areas(source,old,levels,w,nocc)
        curves=dos._integrate(new,levels,w,nocc,slices)
        after=_areas(curves,new,levels,w,nocc)
        return dict(schema=RESULT,ok=True,request=new,source_sha256=source_sha256.lower(),
                    source_request_sha256=source["evidence"]["request_sha256"],
                    source_payload_sha256=source["evidence"]["payload_sha256"],
                    source_origin_authenticated=False,new_scf=False,
                    status="imported visualization only; arithmetic rechecked, file authorship and SCF origin unverified",
                    original_max_area_residual_states=before,new_max_area_residual_states=after,
                    convention=source["convention"],zero=source["zero"],projection=source["projection"],
                    scope=source["scope"],hartree_to_ev=dos.HA_TO_EV,**curves)
    except PBCError:
        raise
    except (OSError,ValueError,TypeError,KeyError,IndexError,OverflowError,RecursionError) as exc:
        raise PBCError("E_INPUT","imported periodic DOS refused: "+str(exc)[:250]) from exc
