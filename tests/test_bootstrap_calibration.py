"""Checks for cluster-resampling weights and numerical fitting precision."""
import random
import unittest

from brtax_ir.bootstrap import cluster_counts, interval
from brtax_ir.core import fit, predict


class BootstrapCalibrationTests(unittest.TestCase):
    def test_cluster_multiplicity_matches_explicit_repetition(self):
        groups = {'q1':[(.1,0,1),(.6,1,2)],'q2':[(.4,0,3),(.9,1,1)]}
        counts = {'q1':3,'q2':2}
        weighted = [(p,y,w*counts[q]) for q,rows in groups.items() for p,y,w in rows]
        repeated = [row for q,rows in groups.items() for _ in range(counts[q]) for row in rows]
        a,b=fit(weighted,gradient_tolerance=1e-7),fit(repeated,gradient_tolerance=1e-7)
        for p in [.1,.5,.9]:
            self.assertAlmostEqual(predict(p,a),predict(p,b),places=7)

    def test_recovers_known_logistic_map(self):
        # Fractional binomial counts with exact expected positive frequencies.
        truth={'a':.7,'b':-.5}
        rows=[]
        for p in [.05,.15,.3,.5,.7,.85,.95]:
            positive=predict(p,truth)
            rows.extend([(p,1,positive*100),(p,0,(1-positive)*100)])
        model=fit(rows,gradient_tolerance=1e-7)
        self.assertAlmostEqual(model['a'],truth['a'],places=5)
        self.assertAlmostEqual(model['b'],truth['b'],places=5)

    def test_cluster_sample_and_percentiles(self):
        counts=cluster_counts(['a','b','c'],random.Random(42))
        self.assertEqual(sum(counts.values()),3)
        self.assertEqual(counts,cluster_counts(['c','b','a'],random.Random(42)))
        result=interval([0,1,2,3,4])
        self.assertAlmostEqual(result['low'],.1)
        self.assertEqual(result['median'],2)
        self.assertAlmostEqual(result['high'],3.9)


if __name__=='__main__':
    unittest.main()
