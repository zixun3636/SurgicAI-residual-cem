"""ROS-free command-state replica for diagnostics, NOT a physics simulator.

Mirrors Insert_env command clipping, observation scaling, sparse reward and
terminal alignment. It cannot reproduce grasp/contact/slip/IK failures or reset
physics. Reset poses must come from recorded simulator observations.
"""
import gymnasium as gym
import numpy as np


class CommandInsert(gym.Env):
    metadata={}

    def __init__(self,records,parameters,hard_sampling_probability=None):
        super().__init__()
        if not records:raise ValueError('Recorded reset poses required')
        self.records=records;self.parameters=dict(parameters);self.psm_idx=2
        self.sample_probabilities=None
        if hard_sampling_probability is not None:
            if not 0<=hard_sampling_probability<=1:raise ValueError('Invalid hard sampling probability')
            flags=np.array([np.rad2deg(np.linalg.norm(np.asarray(r['initial']['achieved_goal'])[3:6]-
                np.asarray(r['initial']['desired_goal'])[3:6]))>180 for r in records])
            if flags.any() and (~flags).any():
                self.sample_probabilities=np.where(flags,hard_sampling_probability/flags.sum(),
                    (1-hard_sampling_probability)/(~flags).sum())
        self.step_size=np.array([parameters['trans_step_mm']/1000]*3+
            [np.deg2rad(parameters['angle_step_deg'])]*3+[parameters['jaw_step']],dtype=np.float32)
        self.action_lims_low=np.array([-.1,-.1,-.25,np.deg2rad(-270),np.deg2rad(-80),np.deg2rad(-260),0],dtype=np.float32)
        self.action_lims_high=np.array([.1,.1,.05,np.deg2rad(-90),np.deg2rad(80),np.deg2rad(260),1],dtype=np.float32)
        self.action_space=gym.spaces.Box(-1,1,(7,),dtype=np.float32)
        self.observation_space=gym.spaces.Dict({k:gym.spaces.Box(-np.inf,np.inf,(n,),dtype=np.float32)
            for k,n in [('observation',21),('achieved_goal',7),('desired_goal',7)]})

    def _observation(self):
        current=self.psm_goal_list[1].astype(np.float32)
        goal=self.goal_obs.astype(np.float32)
        observation=np.concatenate([current,goal,goal-current]).astype(np.float32)
        multiplier=np.ones(21,dtype=np.float32);multiplier[[0,1,2,7,8,9,14,15,16]]=100
        factor=np.array([100,100,100,1,1,1,1])
        self.obs=dict(observation=observation*multiplier,
            achieved_goal=np.array(current*factor,dtype=np.float32),
            desired_goal=np.array(goal*factor,dtype=np.float32))
        return {k:v.copy() for k,v in self.obs.items()}

    def reset(self,*,seed=None,options=None):
        super().reset(seed=seed)
        index=int(options['index']) if options and 'index' in options else (
            int(self.np_random.choice(len(self.records),p=self.sample_probabilities)) if self.sample_probabilities is not None
            else int(self.np_random.integers(len(self.records))))
        record=self.records[index];initial=record['initial']
        self.goal_obs=np.asarray(initial['desired_goal'],dtype=float).copy();self.goal_obs[:3]/=100
        start=np.asarray(initial['achieved_goal'],dtype=float).copy();start[:3]/=100
        if 'raw_state' in record:
            start=np.asarray(record['raw_state']['current'],dtype=float).copy()
            self.goal_obs=np.asarray(record['raw_state']['goal'],dtype=float).copy()
        if not np.isfinite(np.r_[start,self.goal_obs]).all():raise ValueError('Invalid recorded reset')
        self.entry_obs=np.asarray(record.get('raw_state',{}).get('entry',start),dtype=float).copy()
        self.psm_goal_list=[np.zeros(7),start]
        self.timestep=0;self.info=dict(is_success=False)
        obs=self._observation()
        # Recorded normalized reset state has the original float32 rounding.
        for key in ['observation','achieved_goal','desired_goal']:
            if key in initial:
                obs[key]=np.asarray(initial[key],dtype=np.float32).copy();self.obs[key]=obs[key].copy()
        return obs,dict(self.info)

    def step(self,action):
        action=np.asarray(action,dtype=float).reshape(7).copy()
        if not np.isfinite(action).all():raise ValueError('Invalid action')
        action[-1]=0;self.timestep+=1
        self.psm_goal_list[1]=np.clip(self.psm_goal_list[1]+action*self.step_size,self.action_lims_low,self.action_lims_high)
        obs=self._observation()
        delta=obs['achieved_goal']-obs['desired_goal']
        reached=bool(np.linalg.norm(delta[:3])<=self.parameters['position_tolerance_mm']/10 and
            np.linalg.norm(delta[3:6])<=np.deg2rad(self.parameters['angle_tolerance_deg']))
        self.info=dict(is_success=reached,pose_goal_reached=reached,alignment_rejected=False)
        if reached:
            ideal=self.goal_obs[:3]-self.entry_obs[:3]
            ideal=ideal/np.linalg.norm(ideal)
            actual=self.psm_goal_list[1][:3]-self.entry_obs[:3];norm=np.linalg.norm(actual)
            if norm>1e-3:
                alignment=float(np.dot(ideal,actual/norm));self.info['insertion_alignment']=alignment
                if alignment<.95:self.info.update(is_success=False,alignment_rejected=True)
        success=self.info['is_success']
        return obs,0. if success else -1.,success,False,dict(self.info)
