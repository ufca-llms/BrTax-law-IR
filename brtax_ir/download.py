"""Download a pinned public Hugging Face dataset snapshot."""
import argparse
import json
from pathlib import Path
import urllib.request
from urllib.parse import quote
from brtax_ir.io import ROOT,write_json

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--repo',default='ufca-llms/brtax-law')
    p.add_argument('--revision',required=True)
    p.add_argument('--output',type=Path,default=ROOT/'data/dataset')
    args=p.parse_args();base='https://huggingface.co'
    with urllib.request.urlopen(f'{base}/api/datasets/{args.repo}/revision/{quote(args.revision,safe="")}',timeout=120) as response:info=json.load(response)
    commit=info['sha']
    names=['corpus.jsonl','queries.jsonl']+[f'qrels/{v}/test.jsonl' for v in ['citation_links','automatic_native','automatic_calibrated_mean_up','human_a','human_b','human_mean_up']]
    for name in names:
        path=args.output/name;path.parent.mkdir(parents=True,exist_ok=True)
        with urllib.request.urlopen(f'{base}/datasets/{args.repo}/resolve/{commit}/{name}',timeout=120) as response:path.write_bytes(response.read())
    write_json(args.output/'download.json',{'repo':args.repo,'revision':commit,'files':names})
    print(f'Downloaded {args.repo}@{commit}')

if __name__=='__main__':main()
