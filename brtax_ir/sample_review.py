"""Reproduce the score-stratified human-review sample (original input order)."""
import argparse
import hashlib
import json
from pathlib import Path
import random
from brtax_ir.io import ROOT,read_jsonl,write_jsonl

def select(scores):
    groups={i:[s for s in scores if s['relevance']==i] for i in range(4)}
    rng=random.Random(42)
    selected=groups[0]+groups[1]+rng.sample(groups[2],50)+rng.sample(groups[3],50)
    return [{'pair_id':hashlib.sha256(json.dumps([s['query-id'],s['corpus-id']],ensure_ascii=False).encode()).hexdigest()[:24],
             'query_id':s['query-id'],'corpus_id':s['corpus-id'],'original_score':s['relevance'],
             'selection_probability':1. if s['relevance']<=1 else 50/len(groups[s['relevance']])} for s in selected]

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--scores',type=Path,default=ROOT/'data/inputs/scores.jsonl')
    p.add_argument('--output',type=Path,default=ROOT/'outputs/review_selection.jsonl')
    args=p.parse_args();rows=select(read_jsonl(args.scores));write_jsonl(args.output,rows)
    print(f'Selected {len(rows)} pairs: {args.output}')

if __name__=='__main__':main()
