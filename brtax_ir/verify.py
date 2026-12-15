"""Check reproduced qrels, calibration and retrieval against paper reference values."""
import argparse
import json
from pathlib import Path
from brtax_ir.io import ROOT

def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--qrels',type=Path,default=ROOT/'outputs/qrels')
    p.add_argument('--retrieval',type=Path)
    p.add_argument('--expected',type=Path,default=ROOT/'config/expected_results.json')
    p.add_argument('--bootstrap',type=Path)
    args=p.parse_args();expected=json.loads(args.expected.read_text())
    actual=json.loads((args.qrels/'metadata/report.json').read_text())['variants']
    for variant,values in expected['qrels'].items():
        for name,value in values.items():
            if actual[variant][name]!=value:raise ValueError(f'Qrels mismatch: {variant}/{name}')
    calibration=json.loads((args.qrels/'metadata/evaluation.json').read_text())
    def compare(a,b,path=''):
        if isinstance(b,dict):
            for k,v in b.items():compare(a[k],v,path+'/'+k)
        elif isinstance(b,list):
            if len(a)!=len(b):raise ValueError(path)
            for i,(x,y) in enumerate(zip(a,b)):compare(x,y,path+f'/{i}')
        elif isinstance(b,(float,int)):
            if abs(a-b)>1e-9:raise ValueError(f'Numerical mismatch at {path}')
        elif a!=b:raise ValueError(f'Mismatch at {path}')
    compare(calibration,expected['calibration'])
    if args.bootstrap:
        compare(json.loads((args.bootstrap/'report.json').read_text())['summary'],expected['bootstrap'])
    if args.retrieval:
        rows=json.loads(args.retrieval.read_text())['summary']
        if len(rows)!=len(expected['retrieval']):raise ValueError('Expected all 30 retrieval evaluations')
        for row in rows:
            model='bm25/anserini' if row['model']=='BRTaxLawRetrieval_results' else row['model']
            match=next(r for r in expected['retrieval'] if r['model']==model and r['variant']==row['variant'])
            for metric in ['ndcg10','mrr10','recall1000']:
                if abs(row[metric]-match[metric])>1.1e-5:raise ValueError(f'Retrieval mismatch: {model}/{metric}')
    print('Paper reference checks passed.')

if __name__=='__main__':main()
