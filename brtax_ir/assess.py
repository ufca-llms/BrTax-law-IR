"""Optional paid JEV assessment with the original complete-answer prompt."""
import argparse
import hashlib
import json
import os
from pathlib import Path
from brtax_ir.client import carregar_env,chamar
from brtax_ir.prompt import build_payload,parse_response
from brtax_ir.io import ROOT,read_jsonl,write_json,write_jsonl

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--dataset',type=Path,default=ROOT/'data/dataset')
    p.add_argument('--answers',type=Path,required=True)
    p.add_argument('--output',type=Path,default=ROOT/'outputs/assessment')
    p.add_argument('--env-file',type=Path,default=ROOT/'.env')
    p.add_argument('--model',default='jev-latest')
    p.add_argument('--limit',type=int)
    p.add_argument('--dry-run',action='store_true')
    args=p.parse_args()
    if args.limit is not None and args.limit<1:p.error('--limit must be positive')
    corpus={d['_id']:d for d in read_jsonl(args.dataset/'corpus.jsonl')}
    queries={q['_id']:q for q in read_jsonl(args.dataset/'queries.jsonl')}
    answers={q['question_number']:q['answer_cleaned'].strip() for q in read_jsonl(args.answers)}
    pairs=read_jsonl(args.dataset/'qrels/citation_links/test.jsonl')
    if args.limit:pairs=pairs[:args.limit]
    carregar_env(args.env_file)
    if not args.dry_run and not os.environ.get('TYPESAFE_API_KEY'):p.error('Set TYPESAFE_API_KEY or use --dry-run')
    rows=[]
    for pair in pairs:
        q,d=pair['query-id'],pair['corpus-id']
        if not answers.get(q):raise ValueError(f'Missing cleaned answer: {q}')
        body=build_payload(queries[q]['text'],answers[q],corpus[d],args.model)
        digest=hashlib.sha256(json.dumps(body,ensure_ascii=False,sort_keys=True).encode()).hexdigest()
        cache=args.output/'cache'/f'{digest}.json'
        if args.dry_run:continue
        response=json.loads(cache.read_text()) if cache.exists() else chamar(body,os.environ['TYPESAFE_API_KEY'],120,2)
        parsed=parse_response(response);write_json(cache,response)
        rows.append({'query-id':q,'corpus-id':d,**parsed,'model_returned':response.get('model'),'request_sha256':digest})
        write_jsonl(args.output/'scores.jsonl',rows)
    print(f'{"Planned" if args.dry_run else "Assessed"} {len(pairs)} pairs')

if __name__=='__main__':main()
