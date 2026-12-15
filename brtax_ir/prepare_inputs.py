"""Normalize saved judgments into portable anonymized experiment inputs."""
import argparse
import math
from pathlib import Path
from brtax_ir.io import ROOT, read_jsonl, write_jsonl, write_json, sha256

def main():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['scores','humans','selection']:p.add_argument('--'+name,type=Path,required=True)
    p.add_argument('--output',type=Path,default=ROOT/'data/inputs')
    args=p.parse_args()
    scores=read_jsonl(args.scores);humans=read_jsonl(args.humans);selection=read_jsonl(args.selection)
    normalized=[]
    for h in humans:
        a=h.get('annotator_a',h.get('admin'));b=h.get('annotator_b',h.get('carisio'))
        if a not in (0,1,2) or b not in (0,1,2):raise ValueError('Expected human grades on common 0–2 scale')
        normalized.append({'pair_id':h['pair_id'],'query_id':h['query_id'],'corpus_id':h['corpus_id'],'annotator_a':a,'annotator_b':b,'ceil':math.ceil((a+b)/2)})
    write_jsonl(args.output/'scores.jsonl',[{k:s[k] for k in ['query-id','corpus-id','relevance','probabilities','model_returned']} for s in scores])
    write_jsonl(args.output/'humans.jsonl',normalized)
    write_jsonl(args.output/'selection.jsonl',[{k:s[k] for k in ['pair_id','query_id','corpus_id','original_score','selection_probability']} for s in selection])
    write_json(args.output/'provenance.json',{'source_sha256':{n:sha256(getattr(args,n)) for n in ['scores','humans','selection']},'pairs':len(scores),'reviewed_pairs':len(humans)})
    print(f'Prepared {len(scores)} model judgments and {len(humans)} reviewed pairs: {args.output}')

if __name__=='__main__':main()
