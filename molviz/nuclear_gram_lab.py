"""Lab-only substitution for one pinned stock PySCF implementation. No global patch."""
from pathlib import Path
import hashlib
import inspect
import numpy as np
import pyscf
from pyscf.hessian import rks
from pyscf.dft import rks as scf_rks,numint

try:
    from .pyscf_source_id import source_sha256
except ImportError:
    from pyscf_source_id import source_sha256

PIN="e7f67adf496ca29df93c46b1f805ed6edc669dde7bc3244a6434999a889aed64"

def changed(s,a,b):
    if s.count(a)!=1: raise ValueError("source anchor changed")
    return s.replace(a,b)

def build():
    if pyscf.__version__!="2.15.1" or source_sha256(inspect.getfile(rks))!=PIN:
        raise ValueError("stock PySCF source changed")
    scope=dict(vars(rks))
    s=inspect.getsource(rks._get_vxc_deriv2)
    s=s[:s.index("    if xctype == 'LDA':")]+s[s.index("    elif xctype == 'GGA':"):s.index("    elif xctype == 'MGGA':")]+"    return vmat, gram.reshape(mol.natm,3,mol.natm,3).transpose(0,2,1,3)\n"
    s=changed(s,"    elif xctype == 'GGA':", "    if xctype == 'GGA':\n        gram = numpy.zeros((3*mol.natm,3*mol.natm))")
    s=changed(s,"    dm0 = mf.make_rdm1(mo_coeff, mo_occ)", "    dm0 = mf.make_rdm1(mo_coeff, mo_occ)\n    co=mo_coeff[:,mo_occ>0]\n    trace_dm=(numpy.dot(co,co.T)*2).T")
    a=s.index("            for ia in range(mol.natm):")
    b=s.index("            ao_dm0 = aow = None",a)
    s=s[:a]+'''            md = None
            if not numpy.array_equal(trace_dm,dm0):
                md = [numint._dot_ao_dm(mol,ao[k],trace_dm,mask,shls_slice,ao_loc)
                      for k in range(4)]
            for start in range(0,len(weight),2048):
                q=slice(start,start+2048)
                ap=ao[:,q,:]
                d = numpy.stack([_make_dR_rho1(ap,[x[q] for x in ao_dm0],ia,aoslices,xctype)
                                  for ia in range(mol.natm)]).reshape(3*mol.natm,4,-1)
                u = numpy.einsum('xyg,sxg->syg',wf[:,:,q],d,order='C')
                traced = (d if md is None else numpy.stack(
                    [_make_dR_rho1(ap,[x[q] for x in md],ia,aoslices,xctype)
                     for ia in range(mol.natm)]).reshape(3*mol.natm,4,-1))
                gram += u.reshape(3*mol.natm,-1) @ traced.reshape(3*mol.natm,-1).T
'''+s[b:]
    exec(compile(s,"<pinned-nuclear-gram-d2>","exec"),scope)
    s=inspect.getsource(rks.partial_hess_elec)
    s=changed(s,"    vxc = _get_vxc_deriv2(hessobj, mo_coeff, mo_occ, max_memory)","    vxc, gram = _get_vxc_deriv2(hessobj, mo_coeff, mo_occ, max_memory)")
    a="            de2[i0,j0] += numpy.einsum('xypq,pq->xy', veff[:,:,q0:q1], dm0[q0:q1])*2"
    s=changed(s,a,a+"\n            de2[i0,j0] += gram[ia,ja]")
    exec(compile(s,"<pinned-nuclear-gram-partial>","exec"),scope)
    return scope["partial_hess_elec"]

def guarded(h,partial):
    def call(mo_energy=None,mo_coeff=None,mo_occ=None,atmlst=None,max_memory=4000,verbose=None):
        mf=h.base; mol=h.mol; c=mf.mo_coeff if mo_coeff is None else mo_coeff
        occ=mf.mo_occ if mo_occ is None else mo_occ
        p=(type(h) is rks.Hessian and type(mf) is scf_rks.RKS and type(mf._numint) is numint.NumInt
           and mf.mol is mol and not h.grid_response and h.grids is None
           and str(mf.xc).lower()=="b3lyp" and not mf.do_nlc() and not mol.has_ecp()
           and getattr(mf,"with_df",None) is None and getattr(mf,"with_solvent",None) is None
           and not mol.spin and mol.charge==0 and c.shape[0]<=24 and mol.natm<=6
           and c.dtype==np.float64 and np.isfinite(c).all() and np.isin(occ,[0,2]).all()
           and mol.nao<numint.SWITCH_SIZE
           and (atmlst is None or tuple(atmlst)==tuple(range(mol.natm)))
           and mf._numint.rsh_and_hybrid_coeff(mf.xc,spin=mol.spin)[0]==0)
        if not p: raise ValueError("outside lab scope")
        out=partial(h,mo_energy,mo_coeff,mo_occ,atmlst,max_memory,verbose)
        if not np.isfinite(out).all(): raise ValueError("nonfinite gram Hessian")
        return out
    return call
