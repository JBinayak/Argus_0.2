"""Numerical checks for class-gradient accounting and recording-aware neighbors."""
import unittest
import numpy as np
from analyze_probe_arrays import target_gradients,softmax,neighbors


class AuditTests(unittest.TestCase):
    def test_class_gradients_sum_to_weighted_loss_finite_difference(self):
        rng=np.random.default_rng(21);z=rng.normal(size=(5,4));y=np.array([0,0,1,2,2])
        w=rng.normal(size=(3,4));b=rng.normal(size=3);weights=np.array([.7,1.4,.9])
        gw,gb,mass=target_gradients(z,y,w,b,weights)
        def loss(w,b):
            p=softmax(z@w.T+b);return -np.sum(mass*np.log(p[np.arange(len(y)),y]))
        eps=1e-6
        for c in range(3):
            plus=b.copy();minus=b.copy();plus[c]+=eps;minus[c]-=eps
            self.assertAlmostEqual(gb.sum(0)[c],(loss(w,plus)-loss(w,minus))/(2*eps),places=7)
            for j in range(4):
                plus=w.copy();minus=w.copy();plus[c,j]+=eps;minus[c,j]-=eps
                self.assertAlmostEqual(gw.sum(0)[c,j],(loss(plus,b)-loss(minus,b))/(2*eps),places=7)

    def test_neighbors_exclude_the_whole_recording_and_report_missing_targets(self):
        z=np.array([[0.],[.01],[1.],[.1]]);y=np.array([0,0,1,0]);train=np.array([True,True,True,False])
        sources=np.array(['metc','metc','jhu','pskus']);groups=np.array(['same','same','other','heldout']);ids=np.array(['a','b','c','v'])
        r=neighbors(z,y,train,sources,groups,ids,'all')
        self.assertEqual(r['records'][0]['neighbor_id'],'c')
        self.assertFalse(r['records'][0]['target_supported_in_candidates'])
        r=neighbors(z,y,train,sources,groups,ids,'within_source')
        self.assertEqual(r['eligible_queries'],0)
        r=neighbors(z,y,train,sources,groups,ids,'validation')
        self.assertEqual(r['records'][0]['neighbor_id'],'b')
        self.assertTrue(r['records'][0]['correct'])


if __name__=='__main__':unittest.main()
