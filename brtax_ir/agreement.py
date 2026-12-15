"""Human–human and mapped JEV–human agreement on reviewed pairs."""
import argparse
from pathlib import Path
from brtax_ir.core import metrics
from brtax_ir.io import ROOT,read_jsonl,write_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--inputs',type=Path,default=ROOT/'data/inputs')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/agreement.json')
    args=p.parse_args()
    humans=read_jsonl(args.inputs/'humans.jsonl')
    scores={(r['query-id'],r['corpus-id']):min(r['relevance'],2) for r in read_jsonl(args.inputs/'scores.jsonl')}
    result={'human_a_vs_b':metrics([(h['annotator_a'],h['annotator_b']) for h in humans])}
    for ref in ['annotator_a','annotator_b','ceil']:
        result['jev_vs_'+ref]=metrics([(h[ref],scores[h['query_id'],h['corpus_id']]) for h in humans])
    write_json(args.output,result)
    print(f'Agreement: {args.output}')

if __name__=='__main__':main()
