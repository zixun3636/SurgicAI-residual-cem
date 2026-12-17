"""Ideal pose feedback with hidden six-axis jumps and time-varying command bias.

Pose jumps update the simulator's commanded state; these are not applied forces.
Only observed state and pre-disturbance commands enter the policy history.
"""
from collections import deque
import copy
import numpy as np
import gymnasium as gym

LEVELS={
    'low':dict(translation_mm=.02,rotation_deg=.2,jump_mm=.2,jump_deg=2.),
    'medium':dict(translation_mm=.05,rotation_deg=.5,jump_mm=.5,jump_deg=5.),
    'high':dict(translation_mm=.1,rotation_deg=1.,jump_mm=1.,jump_deg=10.),
    'stress':dict(translation_mm=.15,rotation_deg=1.5,jump_mm=1.5,jump_deg=15.)}
KINDS=['impulse','persistent','switch','drift','pulse']
MODES=['translation','rotation','mixed']


def make_schedule(kind,mode,level,seed,horizon=434,onset=None,interval=(40,120),strength=1.,levels=None):
    rng=np.random.default_rng(seed)
    onset=int(onset if onset is not None else rng.integers(0,min(120,horizon)))
    if not 0<=onset<horizon:raise ValueError('Disturbance onset outside episode horizon')
    caps=(levels if levels is not None else LEVELS)[level]
    continuous=np.array([caps['translation_mm']]*3+[caps['rotation_deg']]*3)*strength
    jump=np.array([caps['jump_mm']]*3+[caps['jump_deg']]*3)*strength
    if mode=='translation':continuous[3:]=0;jump[3:]=0
    elif mode=='rotation':continuous[:3]=0;jump[:3]=0
    elif mode!='mixed':raise ValueError(mode)
    vector=lambda bounds:rng.uniform(-1,1,6)*bounds
    bias=np.zeros((horizon,6));jumps=np.zeros((horizon,6));events=[]
    if kind=='clean':return dict(bias=bias.tolist(),jumps=jumps.tolist(),events=[])
    if kind not in KINDS:raise ValueError(kind)
    if kind=='impulse':
        jumps[onset]=vector(jump);events=[onset]
    elif kind=='persistent':
        bias[onset:]=vector(continuous);events=[onset]
    elif kind=='pulse':
        t=onset
        while t<horizon:
            duration=int(rng.integers(4,21))
            bias[t:min(t+duration,horizon)]=vector(continuous)
            events.append(t)
            if t+duration<horizon:events.append(t+duration)
            t+=duration+int(rng.integers(*interval))
    elif kind=='switch':
        t=onset;value=vector(continuous)
        while t<horizon:
            end=min(horizon,t+int(rng.integers(*interval)))
            bias[t:end]=value;events.append(t)
            value=-value*rng.uniform(.5,1.) if rng.random()<.5 else vector(continuous)
            t=end
    else:
        t=onset;value=np.zeros(6)
        while t<horizon:
            end=min(horizon,t+int(rng.integers(*interval)))
            target=vector(continuous)
            bias[t:end]=np.linspace(value,target,end-t,endpoint=False)
            events.append(t);value=target;t=end
    return dict(bias=bias.tolist(),jumps=jumps.tolist(),events=events)


class SixAxisResidual(gym.Wrapper):
    def __init__(self,env,base,history=4,seed=0,gamma=.995,penalty=.001,progress_weight=.1,levels=None,clean_probability=.2,residual_action_scale=1.):
        super().__init__(env)
        if history not in [4,16]:raise ValueError('History must be 4 or 16')
        self.base=base;self.history_length=history;self.gamma=gamma
        self.penalty=penalty;self.progress_weight=progress_weight
        self.levels=copy.deepcopy(levels if levels is not None else LEVELS)
        if not 0<=clean_probability<=1:raise ValueError('Invalid clean probability')
        self.clean_probability=clean_probability
        if not 0<residual_action_scale<=1:raise ValueError('Residual action scale must be in (0,1]')
        self.residual_action_scale=float(residual_action_scale)
        self.rng=np.random.default_rng(seed);self.records=deque(maxlen=history)
        self.width=sum(int(np.prod(env.observation_space[k].shape)) for k in ['observation','achieved_goal','desired_goal'])
        self.observation_space=gym.spaces.Dict({
            'current':gym.spaces.Box(-np.inf,np.inf,(self.width,),dtype=np.float32),
            'base_action':gym.spaces.Box(-1,1,(7,),dtype=np.float32),
            'history':gym.spaces.Box(-np.inf,np.inf,(history*(self.width+8),),dtype=np.float32)})
        self.stage=None;self.scenario=None;self.theta=np.r_[np.ones(6),np.zeros(6)]
        self.last_diagnostics={}
        self.bias_controller=None

    @staticmethod
    def flatten(obs):return np.concatenate([np.asarray(obs[k],dtype=np.float32).ravel() for k in ['observation','achieved_goal','desired_goal']])

    @staticmethod
    def errors(obs):
        delta=np.asarray(obs['achieved_goal'])-np.asarray(obs['desired_goal'])
        return float(np.linalg.norm(delta[:3])*10),float(np.rad2deg(np.linalg.norm(delta[3:6])))

    @classmethod
    def potential(cls,obs):
        position,angle=cls.errors(obs)
        return -min(10.,position/10+angle/30)

    def configure(self,stage=None,scenario=None,theta=None):
        self.stage=copy.deepcopy(stage);self.scenario=copy.deepcopy(scenario)
        self.theta=np.asarray(theta if theta is not None else np.r_[np.ones(6),np.zeros(6)],dtype=float)
        if self.theta.shape!=(12,) or not np.isfinite(self.theta).all():raise ValueError('Expected 12 finite calibration parameters')

    def observation(self):
        self.base_action=np.asarray(self.base.predict(self.obs,deterministic=True)[0],dtype=np.float32).reshape(7).copy()
        self.base_action[-1]=0
        history=np.zeros((self.history_length,self.width+8),dtype=np.float32)
        if self.records:history[-len(self.records):]=list(self.records)
        return dict(current=self.flatten(self.obs),base_action=self.base_action.copy(),history=history.ravel())

    def reset(self,*,seed=None,options=None):
        self.obs,info=self.env.reset(seed=seed,options=options)
        if self.bias_controller is not None:self.bias_controller.reset()
        self.records.clear();self.t=0;self.exposed=False;self.event_count=0
        horizon=int(self.env.spec.max_episode_steps) if self.env.spec and self.env.spec.max_episode_steps else getattr(self.env,'_max_episode_steps',434)
        if self.scenario is not None:
            case=self.scenario
        else:
            if self.stage is None:raise ValueError('Training stage or evaluation scenario required')
            stage=self.stage
            clean=self.rng.random()<self.clean_probability
            case=dict(kind='clean' if clean else str(self.rng.choice(stage['kinds'])),
                mode=str(self.rng.choice(MODES)),level=str(self.rng.choice(stage['levels'])),
                seed=int(self.rng.integers(2**32-1)),onset=None,
                interval=stage['interval'],strength=float(self.rng.uniform(.25,1.)))
        self.schedule=make_schedule(case['kind'],case['mode'],case['level'],case['seed'],horizon,
            case.get('onset'),tuple(case.get('interval',(40,120))),case.get('strength',1.),self.levels)
        if 'fixed_bias' in case:
            fixed=np.asarray(case['fixed_bias'],dtype=float)
            if case['kind']!='persistent' or fixed.shape!=(6,) or not np.isfinite(fixed).all():
                raise ValueError('fixed_bias requires a finite six-axis persistent bias')
            onset=int(case.get('onset',10))
            if not 0<=onset<horizon:raise ValueError('Invalid fixed bias onset')
            self.schedule['bias'][onset:]=np.tile(fixed,(horizon-onset,1)).tolist()
            self.schedule['events']=[onset]
        self.last_diagnostics={}
        return self.observation(),{'is_success':bool(info.get('is_success',False))}

    def step(self,action):
        residual=np.asarray(action,dtype=np.float32).reshape(7).copy()
        if not np.isfinite(residual).all():raise ValueError('Nonfinite residual')
        residual=np.clip(residual,-1,1);residual[-1]=0
        command=self.base_action.copy();command[:6]+=self.residual_action_scale*(self.theta[:6]*residual[:6]+self.theta[6:])
        command[-1]=0
        policy_command=command.copy()
        measured_before=np.asarray(self.obs['achieved_goal'][:6],dtype=float)*np.r_[np.full(3,.01),np.ones(3)]
        if self.bias_controller is not None:
            command=self.bias_controller.transform(command,residual,self.residual_action_scale)
            command[-1]=0
        bias=np.asarray(self.schedule['bias'][self.t]);jump=np.asarray(self.schedule['jumps'][self.t])
        before=self.flatten(self.obs);potential_before=self.potential(self.obs)
        raw_env=self.env.unwrapped
        jump_native=np.r_[jump[:3]/1000,np.deg2rad(jump[3:]),0.]
        applied=np.zeros(7)
        if np.any(jump_native):
            # Ideal pose displacement before this action; the next observation includes its effect.
            index=raw_env.psm_idx-1
            previous=np.asarray(raw_env.psm_goal_list[index]).copy()
            shifted=np.clip(previous+jump_native,raw_env.action_lims_low,raw_env.action_lims_high)
            raw_env.psm_goal_list[index]=shifted
            applied=shifted-previous
        disturbance=np.r_[bias[:3]/1000/raw_env.step_size[:3],np.deg2rad(bias[3:])/raw_env.step_size[3:6],0.]
        preclip=command+disturbance;executed=np.clip(preclip,-1,1);executed[-1]=0
        obs,reward,terminated,truncated,info=self.env.step(executed.copy())
        if info.get('control_error'):raise RuntimeError(info['control_error'])
        if self.bias_controller is not None:
            measured_after=np.asarray(obs['achieved_goal'][:6],dtype=float)*np.r_[np.full(3,.01),np.ones(3)]
            self.bias_controller.observe(measured_before,measured_after,command[:6],
                raw_env.step_size[:6],raw_env.action_lims_low[:6],raw_env.action_lims_high[:6])
        event=self.t in self.schedule['events']
        self.event_count+=int(event)
        self.exposed=self.exposed or bool(np.any(bias) or np.any(jump))
        # Policy history describes the policy's proposed command, not the online
        # actuator adapter's correction. The estimator still observes actual command.
        self.records.append(np.r_[before,policy_command,1.].astype(np.float32))
        position,angle=self.errors(obs)
        self.last_diagnostics=dict(step=self.t,exposed=self.exposed,event=event,event_count=self.event_count,
            bias=bias.tolist(),jump_requested=jump.tolist(),jump_applied_native=applied.tolist(),
            command=command.tolist(),policy_command=policy_command.tolist(),executed=executed.tolist(),
            saturation=(np.abs(preclip[:6])>=1).astype(int).tolist(),position_error_mm=position,angle_error_deg=angle)
        self.t+=1;self.obs=obs
        next_potential=0. if terminated else self.potential(obs)
        shaped=float(reward)+self.progress_weight*(self.gamma*next_potential-potential_before)-self.penalty*float(np.mean(residual[:6]**2))
        return self.observation(),shaped,terminated,truncated,{'is_success':bool(info.get('is_success',False)),'task_reward':float(reward)}
