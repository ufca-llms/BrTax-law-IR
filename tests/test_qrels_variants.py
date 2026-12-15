import unittest

from brtax_ir.core import choose, ordinal_distribution, query_folds, training_rows
from brtax_ir.core import fit, logit, predict, sigmoid


class QrelsVariantsTest(unittest.TestCase):
    def test_crossing_projection_is_coherent(self):
        p, crossed = ordinal_distribution(.3, .8)
        self.assertTrue(crossed)
        self.assertAlmostEqual(p[0], .45)
        self.assertEqual(p[1], 0)
        self.assertAlmostEqual(p[2], .55)
        self.assertAlmostEqual(sum(p), 1)

    def test_non_crossing_and_endpoints(self):
        for c, d in ((.8,.3),(0,0),(1,1),(1,0)):
            p, crossed = ordinal_distribution(c,d)
            self.assertFalse(crossed)
            self.assertTrue(all(0<=v<=1 for v in p))
            self.assertAlmostEqual(sum(p),1)
        with self.assertRaises(ValueError):
            ordinal_distribution(-.1,.3)

    def test_ties_favor_lower_class(self):
        self.assertEqual(choose([.5,0,.5]),0)
        self.assertEqual(choose([0,.5,.5]),1)

    def test_all_pairs_of_query_are_excluded_from_fit(self):
        folds = query_folds(['a','b','c','d','e','a'])
        rows = [{'query_id':q,'fold':folds[q]} for q in ['a','a','b','c','d','e']]
        train = training_rows(rows,folds['a'])
        self.assertNotIn('a',{r['query_id'] for r in train})
        self.assertEqual(training_rows(rows),rows)
        self.assertEqual(folds,query_folds(reversed(['a','b','c','d','e'])))

    def test_platt_recovers_known_probability_map(self):
        rows = []
        for p in (.05,.15,.3,.5,.7,.85,.95):
            q = sigmoid(.6*logit(p)-.4)
            rows.extend([(p,1,q),(p,0,1-q)])
        model = fit(rows)
        self.assertAlmostEqual(model['a'],.6,places=5)
        self.assertAlmostEqual(model['b'],-.4,places=5)
        self.assertLess(predict(.2,model),predict(.8,model))


if __name__ == '__main__':
    unittest.main()
