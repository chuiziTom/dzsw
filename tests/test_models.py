"""Model math and temporal regression tests."""
from __future__ import annotations
import tempfile
import unittest
from pathlib import Path
import numpy as np
import torch
from delayed_feedback import data as D
from delayed_feedback.baselines import Vanilla, VanillaConfig
from delayed_feedback.chapelle_dfm import ChapelleDFM, DFMConfig, joint_nll
from delayed_feedback.ddfm import DDFM, DDFMConfig, ddfm_loss
from delayed_feedback.miss import MISS, MISSConfig
from delayed_feedback.stream import View
from tests import helpers
CHEAP = {"lr": 5e-3, "steps": 1, "batch": 32, "pretrain_steps": 2}

class JointCensoringTest(unittest.TestCase):
    def test_joint_estimation_recovers_rate_and_cvr_with_censoring(self):
        rng = np.random.default_rng(3)
        n, want_p, want_rate = 16000, .3, .25
        age = rng.uniform(.01, 30, n)
        delay = -np.log1p(-rng.uniform(size=n)*(1-np.exp(-want_rate*30)))/want_rate
        event = (rng.uniform(size=n)<want_p) & (delay<=age)
        # Unobserved future delays are not supplied to the optimizer.
        observed = np.where(event, delay, 0)
        logit = torch.nn.Parameter(torch.tensor(-.5,dtype=torch.float64))
        raw = torch.nn.Parameter(torch.tensor(-.5,dtype=torch.float64))
        opt = torch.optim.LBFGS([logit,raw], max_iter=100, tolerance_grad=1e-9)
        def closure():
            opt.zero_grad()
            loss = joint_nll(logit.expand(n),torch.nn.functional.softplus(raw)+1e-6,
                             torch.tensor(event),torch.tensor(age),torch.tensor(observed))
            loss.backward()
            return loss
        opt.step(closure)
        self.assertAlmostEqual(float(torch.sigmoid(logit).detach()),want_p,delta=.025)
        self.assertAlmostEqual(float(torch.nn.functional.softplus(raw).detach()),want_rate,delta=.025)
        self.assertTrue(torch.isfinite(closure()))

class DelayModelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = helpers.temporary_directory()
        _,frame,_,_ = helpers.build(Path(cls.tmp.name))
        cls.dataset,_ = helpers.build_dataset(frame)
        cls.end = helpers.PRETRAIN_DAYS*86400
    @classmethod
    def tearDownClass(cls):
        cls.tmp.cleanup()
    def test_cdf_monotone_closes_and_rate_positive(self):
        model = ChapelleDFM(self.dataset,DFMConfig(**CHEAP),seed=1)
        model.pretrain(self.end)
        cdf = model._cdf(np.array([0,900,3600,86400,7*86400,D.HORIZON_S]))
        self.assertTrue(np.all(np.diff(cdf)>=0))
        self.assertEqual(cdf[0],0)
        self.assertAlmostEqual(cdf[-1],1)
        self.assertGreater(model.rate,0)
    def test_future_delays_do_not_change_current_loss_or_gradient(self):
        model = ChapelleDFM(self.dataset,DFMConfig(**CHEAP),seed=1)
        view = View.at(self.dataset,self.end)
        idx = model._pool(view)
        before = model._loss(idx,view)
        grad = torch.autograd.grad(before,model.raw_rate)[0]
        old = self.dataset.delay_s.copy()
        future = (self.dataset.labels==1) & ~view.arrived
        self.assertTrue(future.any())
        try:
            self.dataset.delay_s[future] += 86400*20
            after = model._loss(idx,View.at(self.dataset,self.end))
            self.assertEqual(before.item(),after.item())
            self.assertEqual(grad.item(),torch.autograd.grad(after,model.raw_rate)[0].item())
        finally:
            self.dataset.delay_s[:] = old
    def test_joint_rate_is_updated_and_predictions_finite(self):
        model = ChapelleDFM(self.dataset,DFMConfig(**CHEAP),seed=1)
        initial = model.rate
        model.pretrain(self.end)
        self.assertNotEqual(initial,model.rate)
        model.update(self.end+3600)
        p = model.predict(np.arange(64))
        self.assertTrue(np.all(np.isfinite(p)&(p>0)&(p<1)))
        self.assertTrue(torch.isfinite(model._loss(model._pool(View.at(self.dataset,self.end)),View.at(self.dataset,self.end))))
    def test_extreme_logits_have_finite_loss_and_gradients(self):
        for value in (-1000.,1000.):
            logit = torch.tensor([value]*4,requires_grad=True)
            rate = torch.tensor(1e-6,requires_grad=True)
            loss = joint_nll(logit,rate,torch.tensor([False,False,True,True]),
                             torch.tensor([0.,30.,1.,30.]),torch.tensor([0.,0.,0.,30.]))
            loss.backward()
            self.assertTrue(torch.isfinite(loss))
            self.assertTrue(torch.isfinite(logit.grad).all() and torch.isfinite(rate.grad))

class DDFMEventTest(unittest.TestCase):
    def setUp(self):
        # 10 minute, 3 day, true negative, beyond-H, exact-wait, exact-H.
        delay = np.array([600,3*86400,-1,D.HORIZON_S+1,900,D.HORIZON_S])
        label = ((delay>=0)&(delay<=D.HORIZON_S)).astype(np.int8)
        self.ds = D.Dataset(cat=np.zeros((6,1),np.int32),num=np.zeros((6,1),np.float32),
            click_ts=np.zeros(6,dtype=np.int64),converted=(delay>=0),delay_s=delay,labels=label,
            arrival_ts=np.where(label,delay,D.HORIZON_S),cardinalities=[2],cat_names=['x'])
        self.model = DDFM(self.ds,DDFMConfig(**CHEAP),seed=1)
    def records(self,click,now):
        e=self.model.events_at(now); mask=e.click_id==click
        return list(zip(e.sample_ts[mask],e.label[mask],e.event_type[mask]))
    def test_A_early_conversion(self):
        self.assertEqual(self.records(0,899),[])
        self.assertEqual(self.records(0,900),[(900,1,'original')])
        self.assertEqual(len(self.records(0,D.HORIZON_S)),1)
    def test_B_delayed_conversion(self):
        self.assertEqual(self.records(1,900),[(900,0,'original')])
        self.assertEqual(self.records(1,3*86400)[1],(3*86400,1,'duplicated_positive'))
    def test_C_mature_negative_and_beyond_horizon(self):
        for i in (2,3):
            self.assertEqual(self.records(i,D.HORIZON_S-1),[(900,0,'original')])
            self.assertEqual(self.records(i,D.HORIZON_S)[1],(D.HORIZON_S,0,'duplicated_negative'))
    def test_D_unarrived_positive_invisible(self):
        self.assertEqual(len(self.records(1,2*86400)),1)
        self.assertEqual(len(self.records(1,3*86400-1)),1)
        self.assertEqual(len(self.records(1,3*86400)),2)
    def test_E_original_retained_with_same_click_and_distinct_times(self):
        e=self.model.events_at(D.HORIZON_S)
        records=self.records(1,D.HORIZON_S)
        self.assertEqual(records[0],(900,0,'original'))
        self.assertEqual(records[1],(3*86400,1,'duplicated_positive'))
        self.assertEqual((e.click_id==1).sum(),2)
    def test_F_snapshots_do_not_duplicate_events(self):
        for now in (D.HORIZON_S,D.HORIZON_S+1,D.HORIZON_S*2):
            for _ in range(3):
                e=self.model.events_at(now)
                keys=list(zip(e.click_id,e.event_type))
                self.assertEqual(len(keys),len(set(keys)))
                self.assertTrue(np.all(e.sample_ts<=now))
    def test_wait_and_horizon_inclusive_boundaries(self):
        self.assertEqual(self.records(4,900),[(900,1,'original')])
        self.assertEqual(self.records(5,D.HORIZON_S)[1],(D.HORIZON_S,1,'duplicated_positive'))
    def test_future_delay_and_label_changes_do_not_change_arrived_events(self):
        before=self.records(1,86400)
        self.ds.delay_s[1]=10*86400
        self.ds.arrival_ts[1]=10*86400
        self.assertEqual(before,self.records(1,86400))
    def test_entire_auxiliary_model_stays_frozen_online(self):
        self.model.pretrain(86400)
        idx=np.arange(6)
        before=[p.detach().clone() for p in self.model.aux_parameters]
        outputs=[t.detach().clone() for t in self.model._aux_logits(idx)]
        self.model.update(3*86400)
        for a,b in zip(before,self.model.aux_parameters):
            self.assertTrue(torch.equal(a,b))
            self.assertFalse(b.requires_grad)
        for a,b in zip(outputs,self.model._aux_logits(idx)):
            self.assertTrue(torch.equal(a,b))
    def test_official_formula_unclipped_and_auxiliary_detached(self):
        x=torch.tensor([-.7,.2,-2.,1.],requires_grad=True)
        tn=torch.tensor([.3,-.2,.5,.8],requires_grad=True)
        dp=torch.tensor([1.,1.,2.,2.],requires_grad=True)
        y=torch.tensor([1.,0.,0.,1.]);d=torch.tensor([0.,0.,1.,1.])
        p=torch.sigmoid(x.detach());z1=torch.sigmoid(tn.detach());z2=1-p+torch.sigmoid(dp.detach())
        self.assertGreater(z2[2],1)
        pos=torch.nn.functional.softplus(-x);neg=torch.nn.functional.softplus(x)
        expected=((1-d)*(y*pos+(1-y)*((1-z1)*pos+z1*neg))
                  + d*(y*pos+(1-y)*((1-z2)*pos+z2*neg))).mean()
        got=ddfm_loss(x,y,d,tn,dp)
        torch.testing.assert_close(got,expected)
        got.backward()
        self.assertIsNone(tn.grad);self.assertIsNone(dp.grad)
        self.assertTrue(torch.isfinite(x.grad).all())

class MISSWindowsTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = helpers.temporary_directory()
        _, cls.frame, _, _ = helpers.build(Path(cls._tmp.name))
        cls.dataset, _ = helpers.build_dataset(cls.frame)
        cls.pretrain_end = helpers.PRETRAIN_DAYS * 86400

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_pretraining_records_all_heads_and_preserves_untrained_synthesizer(self):
        model = MISS(self.dataset, MISSConfig(**CHEAP), seed=1)
        before = [p.detach().clone() for p in model.synth.parameters()]
        model.pretrain(self.pretrain_end)
        self.assertTrue(np.all(model.head_training_counts > 0))
        self.assertLess(model.diagnostics[0]['mature_pool'], 64)
        self.assertEqual(model.synth_training_steps, 0)
        self.assertLessEqual(model.diagnostics[0]['head_mature_negatives'][-1], 1)
        for a,b in zip(before,model.synth.parameters()):
            self.assertTrue(torch.equal(a,b))
        model.update(self.pretrain_end + 4*86400)
        self.assertGreater(model.synth_training_steps,0)

    def test_unarrived_future_delay_cannot_change_current_head_loss(self):
        model = MISS(self.dataset, MISSConfig(**CHEAP), seed=1)
        view = View.at(self.dataset,self.pretrain_end)
        idx = np.flatnonzero(view.age >= 0)
        before = model._batch_loss(idx,view).item()
        old=self.dataset.delay_s.copy()
        future=(self.dataset.labels==1)&~view.arrived
        try:
            self.dataset.delay_s[future] += 40*86400
            self.assertEqual(before,model._batch_loss(idx,view).item())
        finally:
            self.dataset.delay_s[:]=old

    def test_positive_weight_sums_to_one_per_conversion(self) -> None:
        model = MISS(self.dataset, MISSConfig(**CHEAP), seed=1)
        view = View.at(self.dataset, self.pretrain_end + 20 * 86400)
        idx = np.arange(len(self.dataset))
        label, valid, weight = model._masks(view, idx)
        shared = label.astype(bool)
        totals = (weight * shared).sum(axis=1)
        positives = shared.any(axis=1)
        self.assertTrue(positives.any())
        np.testing.assert_allclose(totals[positives], 1.0, atol=1e-6)
        self.assertTrue(np.all(totals[~positives] == 0.0))

    def test_head_labels_follow_their_own_window(self) -> None:
        model = MISS(self.dataset, MISSConfig(**CHEAP), seed=1)
        view = View.at(self.dataset, self.pretrain_end + 20 * 86400)
        idx = np.arange(len(self.dataset))
        label, valid, _ = model._masks(view, idx)
        for column, days in enumerate(model.config.windows_days):
            window_s = days * D.SECONDS_A_DAY
            expected = (self.dataset.labels[idx] == 1) & (self.dataset.delay_s[idx] <= window_s)
            np.testing.assert_array_equal(label[:, column].astype(bool), expected)

    def test_delayed_positive_is_supplemented_before_its_window_elapses(self) -> None:
        model = MISS(self.dataset, MISSConfig(**CHEAP), seed=1)
        now = self.pretrain_end + 20 * 86400
        view = View.at(self.dataset, now)
        idx = np.arange(len(self.dataset))
        label, valid, _ = model._masks(view, idx)
        young = (view.age[idx] >= 3600) & (view.age[idx] < D.SECONDS_A_DAY)
        quick = young & (self.dataset.labels[idx] == 1) & (self.dataset.delay_s[idx] <= 3600)
        self.assertTrue(quick.any(), "the fixture must contain a click that converted quickly")
        self.assertTrue(np.all(valid[quick, 0] == 1),
                        "a converted click joins the one-day head as soon as it arrives")
        slow = young & (self.dataset.labels[idx] == 0)
        self.assertTrue(np.all(valid[slow, 0] == 0),
                        "an unconverted click waits for its window")

    def test_synthesizer_returns_a_distribution_and_a_mixture(self) -> None:
        model = MISS(self.dataset, MISSConfig(**CHEAP), seed=1)
        model.pretrain(self.pretrain_end)
        idx = np.arange(32)
        import torch
        with torch.no_grad():
            logits = model._head_logits(idx)
            weights = model.synth(logits)
        np.testing.assert_allclose(weights.sum(dim=1).numpy(), 1.0, atol=1e-5)
        probs = model.predict(idx)
        head_probs = torch.sigmoid(logits).numpy()
        self.assertTrue(np.all(probs <= head_probs.max(axis=1) + 1e-6))
        self.assertTrue(np.all(probs >= head_probs.min(axis=1) - 1e-6))

    def test_misses_are_not_a_plain_average(self) -> None:
        model = MISS(self.dataset, MISSConfig(**CHEAP), seed=1)
        model.pretrain(self.pretrain_end)
        idx = np.arange(32)
        probs = model.predict(idx)
        with __import__("torch").no_grad():
            head_probs = __import__("torch").sigmoid(model._head_logits(idx)).numpy()
        self.assertFalse(np.allclose(probs, head_probs.mean(axis=1), atol=1e-4),
                         "the synthesizer must weight the heads, not average them")


class VanillaLabelTest(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        cls._tmp = helpers.temporary_directory()
        _, cls.frame, _, _ = helpers.build(Path(cls._tmp.name))
        cls.dataset, _ = helpers.build_dataset(cls.frame)

    @classmethod
    def tearDownClass(cls) -> None:
        cls._tmp.cleanup()

    def test_vanilla_uses_only_the_short_window_label(self) -> None:
        model = Vanilla(self.dataset, VanillaConfig(**CHEAP), seed=1)
        view = View.at(self.dataset, helpers.PRETRAIN_DAYS * 86400)
        idx, label = model._pool(view)
        self.assertTrue(np.all(view.age[idx] >= model.config.observe_s))
        expected = ((self.dataset.labels[idx] == 1)
                    & (self.dataset.delay_s[idx] <= model.config.observe_s))
        np.testing.assert_array_equal(label.astype(bool), expected)

    def test_vanilla_label_positive_rate_is_tiny(self) -> None:
        """The whole point of the baseline: almost every label is a fake negative."""
        model = Vanilla(self.dataset, VanillaConfig(**CHEAP), seed=1)
        view = View.at(self.dataset, helpers.PRETRAIN_DAYS * 86400)
        idx, label = model._pool(view)
        true_rate = float(self.dataset.labels[idx].mean())
        window_rate = float(label.mean())
        self.assertLess(window_rate, true_rate,
                        "a 15-minute window must under-count conversions")


if __name__ == "__main__":
    unittest.main()
