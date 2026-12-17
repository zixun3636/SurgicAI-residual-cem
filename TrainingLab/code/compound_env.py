"""Composable input bias and pose-jump scenarios, retaining per-component exposure."""
import copy
import numpy as np
from six_axis_env import SixAxisResidual
from adaptive_bias import HybridCompensator

PATTERNS={
    'persistent_translation':[dict(kind='constant',mode='translation',weight=1,onset=0)],
    'persistent_rotation':[dict(kind='constant',mode='rotation',weight=1,onset=0)],
    'persistent_mixed':[dict(kind='constant',mode='mixed',weight=1,onset=0)],
    'impulse_translation':[dict(kind='jump',mode='translation',weight=1,onset=0)],
    'impulse_rotation':[dict(kind='jump',mode='rotation',weight=1,onset=0)],
    'impulse_mixed':[dict(kind='jump',mode='mixed',weight=1,onset=0)],
    'combined_static':[dict(kind='constant',mode='mixed',weight=1,onset=0),dict(kind='jump',mode='mixed',weight=1,onset=16)],
    'combined_flip':[dict(kind='flip',mode='mixed',weight=1,onset=0,interval=16),dict(kind='jump',mode='mixed',weight=1,onset=24)],
    'combined_pulses':[dict(kind='constant',mode='mixed',weight=.7,onset=0),
        dict(kind='pulse',mode='mixed',weight=.3,onset=4,duration=4,interval=16),
        dict(kind='jump',mode='mixed',weight=1,onset=20)]}


def compose(case,levels,horizon=434,patterns=None):
    patterns=patterns or PATTERNS;rng=np.random.default_rng(case['seed'])
    total=np.zeros((horizon,6));jumps=total.copy();components=[];events=[]
    if case['kind']=='clean':return dict(bias=total.tolist(),jumps=jumps.tolist(),events=[],components=[])
    caps=levels[case['level']]
    for component in copy.deepcopy(case['components'] if 'components' in case else patterns[case['kind']]):
        kind=component['kind'];mode=component['mode'];onset=component.get('onset',0)
        if kind not in ['constant','flip','pulse','jump'] or mode not in ['translation','rotation','mixed']:
            raise ValueError('Invalid component')
        if not np.isfinite(component.get('weight',1.)) or component.get('weight',1.)<0:raise ValueError('Invalid component weight')
        if not 0<=onset<horizon:raise ValueError('Component outside episode')
        bounds=np.array([caps['jump_mm'] if kind=='jump' else caps['translation_mm']]*3+
            [caps['jump_deg'] if kind=='jump' else caps['rotation_deg']]*3)*component.get('weight',1.)
        if mode=='translation':bounds[3:]=0
        if mode=='rotation':bounds[:3]=0
        # All active axes are near the stated bound; not zero-to-upper-bound sampling.
        magnitude=rng.uniform(.8,1.,6)*bounds
        signs=np.ones(6) if case.get('profile')=='positive' else -np.ones(6) if case.get('profile')=='negative' else rng.choice([-1.,1.],6)
        vector=magnitude*signs;b=np.zeros_like(total);j=np.zeros_like(total)
        if kind=='constant':b[onset:]=vector
        elif kind=='jump':j[onset]=vector
        elif kind=='flip':
            duration=component['interval']
            if duration<=0:raise ValueError('Invalid flip interval')
            for i,start in enumerate(range(onset,horizon,duration)):b[start:start+duration]=vector*((-1)**i)
        else:
            duration=component['duration'];interval=component['interval']
            if duration<=0 or interval<=0:raise ValueError('Invalid pulse timing')
            for start in range(onset,horizon,duration+interval):b[start:start+duration]=vector
        total+=b;jumps+=j;events.append(onset)
        events.extend((np.flatnonzero(np.any(np.diff(b,axis=0)!=0,axis=1))+1).tolist())
        components.append(dict(definition=component,bias=b.tolist(),jumps=j.tolist()))
    continuous=np.array([caps['translation_mm']]*3+[caps['rotation_deg']]*3)
    jump_bound=np.array([caps['jump_mm']]*3+[caps['jump_deg']]*3)
    if np.any(np.abs(total)>continuous+1e-9) or np.any(np.abs(jumps)>jump_bound+1e-9):
        raise ValueError('Component sum exceeds level envelope; reduce weights or define a larger level')
    return dict(bias=total.tolist(),jumps=jumps.tolist(),events=sorted(set(events)),components=components)


def evaluation_cases(records,stage,seed,repeats=2):
    import next_training as n
    rng=np.random.default_rng(seed);groups={g:[i for i,r in enumerate(records) if n.stratum(r)==g] for g in ['regular_gap','large_gap']}
    result=[dict(id=f'clean_{i}',kind='clean',mode='mixed',level=stage['levels'][0],seed=seed+i,bank_index=i,stratum=n.stratum(r)) for i,r in enumerate(records)]
    for kind in stage['patterns']:
        for level in stage['levels']:
            orders={g:list(rng.permutation(indices)) for g,indices in groups.items()}
            for repeat in range(repeats):
                group=['regular_gap','large_gap'][repeat%2]
                index=int(orders[group][(repeat//2)%len(orders[group])])
                result.append(dict(id=f'{kind}_{level}_{repeat}',kind=kind,mode='mixed',level=level,
                    seed=seed+len(result),bank_index=index,stratum=n.stratum(records[index]),profile=['positive','negative','independent','independent'][(repeat//2)%4]))
    return result


class CompoundResidual(SixAxisResidual):
    def __init__(self,*args,compound,**kwargs):
        super().__init__(*args,**kwargs);self.compound=compound;self.component_seen=[]
        if compound.get('controller','extended')!='none':
            params=compound['params'];options=compound['axis_options'] if compound.get('controller','extended')=='extended' else None
            self.bias_controller=HybridCompensator(params['positive'],params['negative'],
                compound.get('noise_deg',0.),compound.get('seed',0),compound.get('noise_mm',0.),axis_options=options)

    def reset(self,*,seed=None,options=None):
        stage,case=self.stage,self.scenario
        self.scenario=dict(kind='clean',mode='mixed',level=next(iter(self.levels)),seed=seed or 0)
        try:obs,info=super().reset(seed=seed,options=options)
        finally:self.stage,self.scenario=stage,case
        if case is None:
            if stage is None:raise ValueError('Compound training stage required')
            case=dict(kind='clean' if self.rng.random()<self.clean_probability else str(self.rng.choice(stage['patterns'])),
                level=str(self.rng.choice(stage['levels'])),seed=int(self.rng.integers(2**32-1)),
                profile=str(self.rng.choice(['positive','negative','independent','independent'])))
        self.schedule=compose(case,self.levels,self.env._max_episode_steps,self.compound.get('patterns'))
        self.component_seen=[False]*len(self.schedule['components']);self.actual_case=case
        return obs,info

    def step(self,action):
        t=self.t;result=super().step(action)
        for i,c in enumerate(self.schedule['components']):
            self.component_seen[i]=self.component_seen[i] or bool(np.any(c['bias'][t]) or np.any(c['jumps'][t]))
        self.last_diagnostics['component_seen']=self.component_seen.copy()
        self.last_diagnostics['any_exposed']=self.exposed
        self.last_diagnostics['exposed']=bool(self.component_seen) and all(self.component_seen)
        return result
