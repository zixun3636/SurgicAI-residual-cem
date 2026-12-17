"""Observation-only online bias calibration; never reads disturbance schedules.

DirectionCEM adapts the teammate's commanded-sample/windowed sign selection.
AxisCompensator is an extension: fits clip(command+bias) separately per axis.
All bias/command values here are normalized action units, NOT degrees.
"""
from collections import deque
import numpy as np


class DirectionCEM:
    def __init__(self,positive,negative,noise_deg=0.,seed=0,axes=(3,4,5),noise_mm=0.):
        self.positive=np.asarray(positive,dtype=float);self.negative=np.asarray(negative,dtype=float)
        if self.positive.shape!=(6,) or self.negative.shape!=(6,):raise ValueError('Expected rotation scale3/bias3')
        self.axes=tuple(axes)
        if len(self.axes)!=3 or len(set(self.axes))!=3 or any(i<0 or i>5 for i in self.axes):raise ValueError('Expected three distinct axes')
        self.noise_deg=noise_deg;self.noise_mm=noise_mm;self.seed=seed;self.reset()

    def reset(self):
        self.samples=deque(maxlen=10);self.direction=0;self.steps=0;self.changes=0
        self.rng=np.random.default_rng(self.seed)

    def transform(self,command,residual,gain):
        out=np.asarray(command,dtype=float).copy()
        theta=self.positive if self.direction>0 else self.negative if self.direction<0 else None
        if theta is not None:
            indices=list(self.axes)
            out[indices]+=gain*(theta[:3]-1)*residual[indices]+theta[3:]
        return out

    def observe(self,before,after,command,step_size,lower,upper):
        before=np.asarray(before,dtype=float).copy();after=np.asarray(after,dtype=float).copy()
        # Boundary-limited pose differences cannot identify action bias.
        valid=(before>lower+1e-6)&(before<upper-1e-6)&(after>lower+1e-6)&(after<upper-1e-6)
        if self.noise_deg:
            before[3:6]+=self.rng.normal(0,np.deg2rad(self.noise_deg),3)
            after[3:6]+=self.rng.normal(0,np.deg2rad(self.noise_deg),3)
        if self.noise_mm:
            before[:3]+=self.rng.normal(0,self.noise_mm/1000,3)
            after[:3]+=self.rng.normal(0,self.noise_mm/1000,3)
        delta=(after-before)/step_size
        for i in self.axes:
            if valid[i] and abs(command[i])<.98:self.samples.append(float(delta[i]-command[i]))
        self.steps+=1
        if len(self.samples)>=10:
            values=np.asarray(self.samples);mean=values.mean();se=max(values.std(ddof=1)/np.sqrt(len(values)),.02)
            if abs(mean)>.03 and abs(mean/se)>=3:
                direction=int(np.sign(mean))
                if direction!=self.direction:self.changes+=1;self.direction=direction

    def diagnostics(self):return dict(direction=self.direction,samples=len(self.samples),changes=self.changes)


class AxisCompensator:
    """Censored-response magnitude fit, with explicitly logged identification probes.

    Command envelope may exceed [-1,1] BEFORE bias injection, as with additive
    CEM. The existing final actuator clip is never changed. Probes are optional
    and only used for axes with unidentifiable bias, not based on true bias.
    """
    def __init__(self,noise_deg=0.,noise_mm=0.,seed=0,probes=True,max_bias=2.5,probe_values=(2.25,),fit_window=12,probe_budget=6):
        self.noise_deg=noise_deg;self.noise_mm=noise_mm;self.seed=seed;self.probes=probes
        if not np.isfinite(max_bias) or not 0<max_bias<=10:raise ValueError('Invalid bias search range')
        if fit_window<4 or probe_budget<0 or not probe_values or any(not np.isfinite(v) or v<=0 for v in probe_values):
            raise ValueError('Invalid estimator/probe configuration')
        self.fit_window=fit_window;self.probe_budget=probe_budget;self.probe_values=tuple(probe_values)
        self.grid=np.linspace(-max_bias,max_bias,int(round(max_bias*80))+1);self.reset()

    def reset(self):
        self.samples=[deque(maxlen=self.fit_window) for _ in range(6)]
        self.estimate=np.zeros(6);self.trusted=np.zeros(6,dtype=bool)
        self.probe_count=np.zeros(6,dtype=int)
        self.steps=0;self.probe_steps=0;self.changes=0;self.rng=np.random.default_rng(self.seed)

    def transform(self,command,residual,gain):
        # Preserve a valid desired action, then compensate estimated actuator bias.
        result=np.asarray(command,dtype=float).copy()
        result[:6]=np.clip(result[:6],-1,1)-np.where(self.trusted,self.estimate,0)
        eligible=(~self.trusted)&(self.probe_count<self.probe_budget)
        if self.probes and self.steps%8 in [6,7] and np.any(eligible):
            magnitudes=np.asarray(self.probe_values)[(self.probe_count//2)%len(self.probe_values)]
            value=magnitudes*(-1 if self.steps%8==6 else 1)
            result[:6]=np.where(eligible,value,result[:6]);self.probe_steps+=1;self.probe_count[eligible]+=1
        return result

    def observe(self,before,after,command,step_size,lower,upper):
        before=np.asarray(before,dtype=float);after=np.asarray(after,dtype=float)
        valid=(before>lower+1e-6)&(before<upper-1e-6)&(after>lower+1e-6)&(after<upper-1e-6)
        std=np.r_[np.full(3,self.noise_mm/1000),np.full(3,np.deg2rad(self.noise_deg))]
        observed=(after+self.rng.normal(0,std)-before-self.rng.normal(0,std))/step_size
        sigma=np.sqrt(2)*std/step_size
        for i in range(6):
            if not valid[i]:continue
            if self.trusted[i] and abs(observed[i]-np.clip(command[i]+self.estimate[i],-1,1))>max(.3,4*sigma[i]):
                self.samples[i].clear();self.trusted[i]=False;self.estimate[i]=0;self.probe_count[i]=0;self.changes+=1
            self.samples[i].append((float(command[i]),float(observed[i])))
            if len(self.samples[i])<4:continue
            samples=np.asarray(self.samples[i]);prediction=np.clip(samples[:,0,None]+self.grid[None,:],-1,1)
            loss=np.sum((prediction-samples[:,1,None])**2,axis=0)
            best=int(np.argmin(loss));support=self.grid[loss<=loss[best]+max(.0004,3.84*sigma[i]**2)]
            if support[-1]-support[0]<=.4:
                self.trusted[i]=True
                self.estimate[i]=0 if abs(self.grid[best])<.04 else self.grid[best]
        self.steps+=1

    def diagnostics(self):return dict(estimate=self.estimate.tolist(),trusted=self.trusted.tolist(),
        probe_steps=self.probe_steps,changes=self.changes)


class HybridCompensator:
    """Use CEM during uncertainty, then magnitude compensation without double bias."""
    def __init__(self,positive,negative,noise_deg=0.,seed=0,noise_mm=0.,translation_params=None,axis_options=None):
        self.direction=DirectionCEM(positive,negative,noise_deg,seed)
        self.translation=None if translation_params is None else DirectionCEM(
            translation_params['positive'],translation_params['negative'],noise_deg,seed,axes=(0,1,2),noise_mm=noise_mm)
        self.axis=AxisCompensator(noise_deg,noise_mm,seed,True,**(axis_options or {}))

    def reset(self):
        self.direction.reset();self.axis.reset()
        if self.translation is not None:self.translation.reset()

    def transform(self,command,residual,gain):
        cem=self.direction.transform(command,residual,gain)
        if self.translation is not None:cem=self.translation.transform(cem,residual,gain)
        # Deliberately do NOT stack CEM's additive bias with -estimated_bias.
        compensated=self.axis.transform(command,residual,gain)
        probing=self.axis.probes and self.axis.steps%8 in [6,7]
        result=cem.copy()
        use=self.axis.trusted | (np.full(6,probing)&~self.axis.trusted)
        result[:6]=np.where(use,compensated[:6],result[:6])
        return result

    def observe(self,*args):
        self.direction.observe(*args);self.axis.observe(*args)
        if self.translation is not None:self.translation.observe(*args)

    def diagnostics(self):return dict(direction=self.direction.diagnostics(),axis=self.axis.diagnostics(),
        translation_direction=None if self.translation is None else self.translation.diagnostics())
