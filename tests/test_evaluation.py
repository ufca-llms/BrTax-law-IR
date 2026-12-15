import unittest
from brtax_ir.evaluate import evaluate_run
from brtax_ir.prompt import build_payload,parse_response

class EvaluationTests(unittest.TestCase):
    def test_zero_positive_queries_stay_in_denominator(self):
        result=evaluate_run({'a':{'x':2},'b':{'x':1}}, {'a':{'x':2},'b':{'x':0}}, {'a','b'},{'x'})
        for k in ['ndcg10','mrr10','recall1000']:self.assertEqual(result[k],.5)

    def test_mrr_and_ndcg_follow_distinct_tie_rules(self):
        result=evaluate_run({'q':{'a':1,'z':1}}, {'q':{'a':1,'z':0}}, {'q'},{'a','z'})
        self.assertEqual(result['mrr10'],1)
        self.assertAlmostEqual(result['ndcg10'],.63093)

    def test_rejects_missing_query(self):
        with self.assertRaises(ValueError):evaluate_run({}, {'q':{'x':1}}, {'q'},{'x'})

    def test_original_prompt_keeps_full_answer_and_article(self):
        article={'title':'Law','text':'Article '*10000}
        body=build_payload('Question?','Answer '*10000,article,'test')
        self.assertEqual(body['state']['article'],article)
        self.assertEqual(body['state']['reference_answer'],'Answer '*10000)
        with self.assertRaises(ValueError):parse_response({})
