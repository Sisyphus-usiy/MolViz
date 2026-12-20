"""The signed full-cell stationary-orbital mean-value proof (new path only)."""
import numpy as np
from .eom_six_electron_sp_triatomic_model import SixSP
from .eom_six_electron_path_core import Enclosure,orb_response,min_aufbau,rhf_stability,fock_eval,sparse_h,box_ao
from .eom_six_electron_sp_bounds import root_box
from .eom_four_electron_interval import B
from .eom_four_electron_determinants import contract

class WholeCoherent(SixSP):
    """Alternative a!=b proof only; exact local/certificate code path is inherited."""
    def cell(self,a,b):
        if a==b:return super().cell(a,b)
        self.last_cell_failure=None
        if hasattr(self,'_coherent_ledger'):
            qlog=self._coherent_ledger
            qlog['attempt_count']+=1
        else:qlog=None
        s=.5*(a+b);w=.5*(b-a);raw=self.raw(s,w);P=self.point(s,raw);V=box_ao(self,raw,w)
        if V is None:return self.fail('coherent-whole-native-AO-metric')
        h,g=V;X,T=P['x'],P['t']
        u=self.derivative(s);xp,tp=u['xp']*w,u['tp']*w
        v=fock_eval(h,g,B(X,0.,xp))
        if v is None:return self.fail('coherent-whole-RHF-predictor')
        eta,_=contract(X,v[0],P['J'],v[1])
        for fac in (1.03,1.2,1.7,3.):
            rx=max(fac*eta,2.e-9)
            if rx>.023:return self.fail('coherent-whole-RHF-radius-ceiling')
            O=fock_eval(h,g,B(X,rx,xp))
            if O is None:return self.fail('coherent-whole-RHF-Cayley')
            _,R,H,U,_=O
            _,q=contract(X,v[0],P['J'],R)
            if q<.85 and eta+q*rx<rx:break
        else:return self.fail('coherent-whole-RHF-contraction',eta=eta,q=q)
        G=self.det
        lowest=rhf_stability(self,sparse_h(G,H,U,False));gap=float(min_aufbau(H,U))
        if min(lowest)<=.025 or gap<=.015:
            return self.fail('coherent-whole-RHF-stability-or-Aufbau',lower=lowest,aufbau=gap)
        # Common normalized cell coordinate throughout. Use a signed
        # time-dependent orbital and CC predictor. The independent unknown
        # orbit ball is then enclosed by all 12 partials, supported on the
        # entire cell, while retaining every independently bounded error.
        C=B(np.linalg.inv(P['Jc']));tpred=B(T,0.,tp)
        R0=C@Enclosure(G,sparse_h(G,v[2],v[3]),tpred).residual()
        Ds=[C@Enclosure(G,sparse_h(G,p,z),tpred).residual()
            for p,z in orb_response(H,U,B(X,rx,xp))]
        b0=R0.a;d0=rx*np.sum([x.a for x in Ds],axis=0)
        pad=3.e-10
        eb=float(np.max(b0+d0)+pad)
        HH=sparse_h(G,H,U)
        for fac in (1.08,1.2,1.45,1.7,3.):
            rt=max(2.e-9,fac*eb)
            if rt>.055:return self.fail('coherent-whole-CC-radius-ceiling',eta=eb)
            E=Enclosure(G,HH,B(T,rt,tp))
            _,qt=contract(T,B(np.zeros_like(T)),P['Jc'],E.J('residual'))
            if qt<.85 and eb+qt*rt<rt:break
        else:return self.fail('coherent-whole-CC-contraction',cc_eta=eb,cc_q=qt)
        X=root_box(E.J('eom'),P['J1'],self.root)
        if X is None:return self.fail('coherent-whole-nonnormal-Schur-root',cc_radius=rt,central_gap=P['eigen'][2])
        result=dict(t0=a,t1=b,x_radius=rx,t_radius=rt,hf_q=q,hf_eta=eta,cc_q=qt,cc_eta=eb,cell=P,x_pred=xp,t_pred=tp,
          real_collinear_orbital_hessian_min_lower=lowest[0],imag_collinear_orbital_hessian_min_lower=lowest[1],
          aufbau_gap_lower_hartree=gap,cc_coherent_bounds=dict(base_preconditioned_radius_abs=b0.tolist(),
              whole_orbit_remainder_abs=d0.tolist(),shared_binary64_pad=pad),**X)
        if qlog is not None:
            qlog['passing_cells'][(a,b)]=dict(cc_coherent_bounds=result['cc_coherent_bounds'],cc_eta=eb)
        return result
