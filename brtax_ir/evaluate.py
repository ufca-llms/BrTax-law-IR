"""Evaluate saved JSON rankings against the three primary qrels."""
import argparse
import json
import math
from pathlib import Path
import zipfile
from brtax_ir.io import ROOT,read_jsonl,write_json,sha256
VARIANTS=('citation_links','automatic_native','automatic_calibrated_mean_up')

def evaluate_run(run,qrels,query_ids,corpus_ids):
    if set(run)!=set(query_ids) or set(qrels)!=set(query_ids):raise ValueError('Query coverage mismatch')
    ndcg=mrr=recall=0.
    for q,docs in run.items():
        if not docs or any(d not in corpus_ids or isinstance(s,bool) or not isinstance(s,(int,float)) or not math.isfinite(s) for d,s in docs.items()):raise ValueError(f'Invalid run for {q}')
        # pytrec_eval nDCG ties: descending document ID; BEIR custom MRR: stable sort.
        ranked=sorted(docs,key=lambda d:(docs[d],d),reverse=True)
        stable=sorted(docs,key=docs.__getitem__,reverse=True)[:10]
        rels=qrels[q]
        ideal=sum(v/math.log2(i+2) for i,v in enumerate(sorted(rels.values(),reverse=True)[:10]))
        dcg=sum(rels.get(d,0)/math.log2(i+2) for i,d in enumerate(ranked[:10]))
        ndcg+=dcg/ideal if ideal else 0
        positive={d for d,s in rels.items() if s>0}
        mrr+=next((1/(i+1) for i,d in enumerate(stable) if d in positive),0)
        recall+=len(positive.intersection(ranked[:1000]))/len(positive) if positive else 0
    n=len(query_ids)
    if not n:raise ValueError('No queries')
    return {'queries':n,'ndcg10':round(ndcg/n,5),'mrr10':round(mrr/n,5),'recall1000':round(recall/n,5)}

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=ROOT/'data/dataset')
    p.add_argument('--qrels',type=Path,default=ROOT/'outputs/qrels')
    p.add_argument('--runs',type=Path,nargs='+',required=True)
    p.add_argument('--output',type=Path,default=ROOT/'outputs/retrieval.json')
    args=p.parse_args()
    qids={q['_id'] for q in read_jsonl(args.dataset/'queries.jsonl')};dids={d['_id'] for d in read_jsonl(args.dataset/'corpus.jsonl')}
    variants={}
    for v in VARIANTS:
        grouped={}
        for r in read_jsonl(args.qrels/f'qrels/{v}/test.jsonl'):
            group=grouped.setdefault(r['query-id'],{})
            if r['corpus-id'] in group:raise ValueError('Duplicate qrel')
            group[r['corpus-id']]=r['score']
        variants[v]=grouped
    summary=[]
    for path in args.runs:
        if path.suffix=='.zip':
            with zipfile.ZipFile(path) as z:runs=[(Path(n).parent.name,json.loads(z.read(n))) for n in z.namelist() if n.endswith('_results.json')]
        else:runs=[(path.stem,json.loads(path.read_text()))]
        for model,run in runs:
            for v,qrels in variants.items():summary.append({'model':model,'variant':v,**evaluate_run(run,qrels,qids,dids)})
    if len({(r['model'],r['variant']) for r in summary})!=len(summary):raise ValueError('Duplicate run labels')
    write_json(args.output,{'summary':summary,'sources_sha256':{p.name:sha256(p) for p in args.runs}})
    print(f'Evaluated {len(summary)} run/qrels combinations: {args.output}')

if __name__=='__main__':main()
