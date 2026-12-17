from pathlib import Path
import sys
import unittest
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'code'))
from adaptive_bias import DirectionCEM,AxisCompensator,HybridCompensator


class AdaptiveTests(unittest.TestCase):
    def test_policy_history_keeps_policy_command_and_observer_gets_adapter_command(self):
        from types import SimpleNamespace
        from command_insert_env import CommandInsert
        from six_axis_env import SixAxisResidual
        class Spy:
            def reset(self):pass
            def transform(self,command,residual,gain):return command+np.r_[np.ones(6),0.]
            def observe(self,before,after,command,*args):self.actual=command.copy()
        record=dict(initial=dict(achieved_goal=[0,0,-8,-3,0,0,0],desired_goal=[.2,0,-8,-3,0,0,0]))
        parameters=dict(trans_step_mm=.2,angle_step_deg=2.,jaw_step=.02,episode_steps=434,
            position_tolerance_mm=1.,angle_tolerance_deg=5.)
        env=SixAxisResidual(CommandInsert([record],parameters),SimpleNamespace(predict=lambda *a,**kw:(np.full(7,.3),None)))
        env.bias_controller=Spy();env.configure(scenario=dict(kind='clean',mode='mixed',level='low',seed=0))
        env.reset(options=dict(index=0));env.step(np.zeros(7))
        np.testing.assert_allclose(env.records[-1][-8:-2],.3,atol=1e-6)
        np.testing.assert_allclose(env.bias_controller.actual,1.3,atol=1e-6)

    def test_probes_are_bounded_even_when_workspace_prevents_identification(self):
        c=AxisCompensator()
        for _ in range(100):
            c.transform(np.zeros(7),np.zeros(7),1.)
            c.observe(np.ones(6),np.ones(6),np.zeros(6),np.ones(6),-np.ones(6),np.ones(6))
        self.assertTrue((c.probe_count<=6).all())
        self.assertEqual(c.probe_steps,6)

    def test_hybrid_does_not_double_compensate_bias(self):
        c=HybridCompensator([1,1,1,-1,-1,-1],[1,1,1,1,1,1])
        c.direction.direction=1;c.axis.trusted[:]=True;c.axis.estimate[:]=.5
        out=c.transform(np.zeros(7),np.zeros(7),1.)
        np.testing.assert_allclose(out[:6],-.5)

    def observe(self,controller,command,bias):
        command=np.asarray(command,dtype=float);bias=np.asarray(bias,dtype=float)
        before=np.zeros(6);after=np.clip(command+bias,-1,1)
        controller.observe(before,after,command,np.ones(6),np.full(6,-100.),np.full(6,100.))

    def test_direction_uses_command_filter_and_does_not_pool_translation(self):
        c=DirectionCEM([1,1,1,-.5,-.5,-.5],[1,1,1,.5,.5,.5])
        for _ in range(5):self.observe(c,[0,0,0,1.2,0,0],[0,0,0,.5,.5,.5])
        self.assertEqual(c.direction,1)
        out=c.transform(np.zeros(7),np.ones(7),.25)
        np.testing.assert_array_equal(out[:3],[0,0,0])
        np.testing.assert_array_equal(out[3:6],[-.5]*3) # bias outside residual gain
        for _ in range(6):self.observe(c,[0]*6,[0,0,0,-.5,-.5,-.5])
        self.assertEqual(c.direction,-1)

    def test_axis_estimator_identifies_separate_bias_without_truth_input(self):
        c=AxisCompensator()
        true=np.array([.25,-.5,1.75,1.625,-1.625,.75])
        for _ in range(30):
            command=c.transform(np.zeros(7),np.zeros(7),1.)[:6]
            self.observe(c,command,true)
        self.assertTrue(c.trusted.all())
        np.testing.assert_allclose(c.estimate,true,atol=.026)
        corrected=c.transform(np.zeros(7),np.zeros(7),1.)[:6]
        np.testing.assert_allclose(np.clip(corrected+true,-1,1),0,atol=.026)
        self.assertGreater(c.probe_steps,0)
        c.reset();self.assertFalse(c.trusted.any());self.assertEqual(c.probe_steps,0)

    def test_saturation_alone_cannot_identify_magnitude(self):
        c=AxisCompensator(probes=False)
        for _ in range(20):self.observe(c,np.ones(6),np.full(6,1.625))
        self.assertFalse(c.trusted.any())

    def test_boundary_clipping_is_not_mistaken_for_bias(self):
        c=AxisCompensator()
        for _ in range(20):c.observe(np.ones(6),np.ones(6),np.ones(6),np.ones(6),-np.ones(6),np.ones(6))
        self.assertFalse(c.trusted.any())

    def test_teammate_sign_selector_does_not_claim_independent_axis_support(self):
        c=DirectionCEM([1]*6,[1]*6)
        for _ in range(10):self.observe(c,[0]*6,[0,0,0,.5,-.5,0])
        self.assertEqual(c.direction,0)


if __name__=='__main__':unittest.main()
