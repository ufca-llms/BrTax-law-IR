"""Question-cluster bootstrap of the existing calibrated qrels (no API calls)."""
import argparse
from array import array
from collections import Counter
import hashlib
import json
from pathlib import Path
import random

from brtax_ir.io import ROOT
from brtax_ir.core import ordinal_distribution, choose, query_folds
from brtax_ir.core import fit, predict


def interval(values):
    values = sorted(values)
    def quantile(p):
        at = (len(values)-1)*p
        lo = int(at)
        return values[lo]+(values[min(lo+1,len(values)-1)]-values[lo])*(at-lo)
    return {'low': quantile(.025), 'median': quantile(.5), 'high': quantile(.975)}


def cluster_counts(query_ids, rng):
    return Counter(rng.choices(sorted(query_ids), k=len(query_ids)))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=ROOT/'data/inputs')
    parser.add_argument('--qrels', type=Path, default=ROOT/'outputs/qrels')
    parser.add_argument('--replicates', type=int, default=1000)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--output', type=Path, default=ROOT/'outputs/bootstrap')
    args = parser.parse_args()
    if args.replicates < 2:
        parser.error('At least two replicates are required')
    sources = {}
    def read(name, lines=False):
        raw = (ROOT/name).read_bytes()
        sources[str(name)] = hashlib.sha256(raw).hexdigest()
        return [json.loads(l) for l in raw.splitlines() if l.strip()] if lines else json.loads(raw)
    scores = read(args.inputs/'scores.jsonl', True)
    humans = read(args.inputs/'humans.jsonl', True)
    manifest = {r['pair_id']:r for r in read(args.inputs/'selection.jsonl', True)}
    saved_models = read(args.qrels/'metadata/calibration_models.json')
    saved_predictions = read(args.qrels/'metadata/calibrated_probabilities.jsonl', True)
    qids = sorted({h['query_id'] for h in humans})
    folds = query_folds(qids)
    smap = {(s['query-id'],s['corpus-id']):s for s in scores}
    rows = []
    for h in humans:
        p = smap[h['query_id'],h['corpus_id']]['probabilities']
        rows.append({**h, 'c':1-p['0'], 'd':p['2']+p['3'], 'weight':1/manifest[h['pair_id']]['selection_probability']})
    base = {(p['reference'],p['query-id'],p['corpus-id']):p for p in saved_predictions}
    refs = [('a','annotator_a'),('b','annotator_b'),('mean_up','ceil')]
    all_folds = [None,0,1,2,3,4]
    histories = {(ref,str(f),event,param):[] for ref,_ in refs for f in all_folds for event in ['contribution','direct'] for param in ['a','b']}
    changes = {ref:[] for ref,_ in refs}
    pair_stats = {ref:[{'contribution':array('d'), 'direct':array('d'), 'expected_grade':array('d'), 'grades':[0,0,0]} for s in scores] for ref,_ in refs}
    # Check exact reproduction of the saved baseline before bootstrapping.
    for ref,_ in refs:
        for s in scores:
            p=s['probabilities']; model=saved_models[ref][str(folds.get(s['query-id']))]
            dist,_=ordinal_distribution(predict(1-p['0'],model['contribution']),predict(p['2']+p['3'],model['direct']))
            old=base[ref,s['query-id'],s['corpus-id']]
            assert choose(dist)==old['score'] and max(abs(a-b) for a,b in zip(dist,old['probabilities_0_2']))<1e-10
    max_refit_difference = 0.
    for ref,target in refs:
        for fold in all_folds:
            train = [h for h in rows if fold is None or folds[h['query_id']] != fold]
            for event,key,threshold in [('contribution','c',1),('direct','d',2)]:
                model = fit([(h[key],int(h[target]>=threshold),h['weight']) for h in train], gradient_tolerance=1e-7)
                saved = saved_models[ref][str(fold)][event]
                max_refit_difference = max(max_refit_difference, *[abs(model[k]-saved[k]) for k in ['a','b']])
    assert max_refit_difference < 1e-4, max_refit_difference
    rng = random.Random(args.seed)
    replicate_records = []
    failures = []
    for rep in range(args.replicates):
        counts = cluster_counts(qids,rng)
        fitted = {}
        try:
            for ref,target in refs:
                for fold in all_folds:
                    train = [h for h in rows if counts[h['query_id']] and (fold is None or folds[h['query_id']]!=fold)]
                    model = {}
                    for event,key,threshold in [('contribution','c',1),('direct','d',2)]:
                        data=[(h[key],int(h[target]>=threshold),h['weight']*counts[h['query_id']]) for h in train]
                        if len({y for _,y,_ in data}) != 2:
                            raise ValueError('Single-class bootstrap fit')
                        model[event]=fit(data, gradient_tolerance=1e-7)
                    fitted[ref,str(fold)] = model
        except (ValueError,ZeroDivisionError,OverflowError) as exc:
            failures.append({'replicate':rep,'error':str(exc)})
            if len(failures)<=3: print(f'Fit failure {rep}: {ref}/{fold}/{event}: {exc}',flush=True)
            continue
        record={'replicate':rep,'references':{}}
        for ref,_ in refs:
            for fold in all_folds:
                for event in ['contribution','direct']:
                    for param in ['a','b']:
                        histories[ref,str(fold),event,param].append(fitted[ref,str(fold)][event][param])
            changed=0
            reviewed_changed=0
            for i,s in enumerate(scores):
                p=s['probabilities']; model=fitted[ref,str(folds.get(s['query-id']))]
                c=predict(1-p['0'],model['contribution']);d=predict(p['2']+p['3'],model['direct'])
                dist,_=ordinal_distribution(c,d);grade=choose(dist)
                stats=pair_stats[ref][i]
                stats['contribution'].append(1-dist[0]);stats['direct'].append(dist[2]);stats['expected_grade'].append(dist[1]+2*dist[2]);stats['grades'][grade]+=1
                old=base[ref,s['query-id'],s['corpus-id']]
                changed+=grade!=old['score']
                reviewed_changed+=(grade!=old['score'] and old['reviewed'])
            changes[ref].append(changed/len(scores))
            record['references'][ref]={'changed_pairs':changed,'changed_fraction':changed/len(scores),'changed_reviewed_pairs':reviewed_changed}
        replicate_records.append(record)
        if (rep+1)%50==0:
            print(f'{rep+1}/{args.replicates} replicates; failed={len(failures)}',flush=True)
    if not replicate_records:
        raise RuntimeError('No successful bootstrap replicates')
    output=args.output;output.mkdir(parents=True,exist_ok=True)
    def write(name,obj,lines=False):
        (output/name).write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in obj) if lines else json.dumps(obj,indent=2,ensure_ascii=False)+'\n')
    parameters=[]
    for (ref,fold,event,param),values in histories.items():
        parameters.append({'reference':ref,'fold':fold,'event':event,'parameter':param,'baseline':saved_models[ref][fold][event][param],**interval(values)})
    pairs=[]
    summary={}
    for ref,_ in refs:
        refpairs=[]
        for s,stats in zip(scores,pair_stats[ref]):
            old=base[ref,s['query-id'],s['corpus-id']]
            n=len(replicate_records)
            item={'reference':ref,'query-id':s['query-id'],'corpus-id':s['corpus-id'],'reviewed':old['reviewed'],'baseline_grade':old['score'],'grade_frequencies':[v/n for v in stats['grades']],'label_change_probability':1-stats['grades'][old['score']]/n}
            for event in ['contribution','direct','expected_grade']:
                item[event]=interval(stats[event])
            refpairs.append(item)
        summary[ref]={'changed_fraction':interval(changes[ref]),'mean_changed_fraction':sum(changes[ref])/len(changes[ref]),'pairs_change_probability_above_10pct':sum(p['label_change_probability']>.1 for p in refpairs),'pairs_change_probability_above_50pct':sum(p['label_change_probability']>.5 for p in refpairs),'contribution_interval_width':interval([p['contribution']['high']-p['contribution']['low'] for p in refpairs]),'direct_interval_width':interval([p['direct']['high']-p['direct']['low'] for p in refpairs])}
        pairs+=refpairs
    report={'replicates_requested':args.replicates,'replicates_successful':len(replicate_records),'failures':failures,'seed':args.seed,'baseline_refit_max_parameter_difference':max_refit_difference,'gradient_tolerance':1e-7,'reviewed_pairs':len(humans),'reviewed_questions':len(qids),'candidate_pairs':len(scores),'sources_sha256':sources,'protocol':'Resample 269 question clusters with replacement; multiply fixed inverse-selection weights by cluster multiplicity. Keep original five folds; exclude entire held-out fold from each fit. Refit full-review maps for questions outside review. Apply projection and lower-grade argmax ties exactly as in export. Percentile intervals conditional on observed pool, labels, and folds; not an independent accuracy test or a survey-design variance estimator.','summary':summary}
    write('report.json',report);write('parameter_intervals.json',parameters);write('pair_intervals.jsonl',pairs,True);write('replicates.jsonl',replicate_records,True)
    md=['# Question-cluster bootstrap of calibrated qrels','',report['protocol'],'',f"Successful replicates: {len(replicate_records)}/{args.replicates}; seed {args.seed}.",'','## Full-review fit parameters','', '| Reference | Event | Parameter | Baseline | 95% percentile interval |','|---|---|---|---:|---:|']
    for p in parameters:
        if p['fold']=='None':
            md.append(f"| {p['reference']} | {p['event']} | {p['parameter']} | {p['baseline']:.4f} | [{p['low']:.4f}, {p['high']:.4f}] |")
    md+=['','## Qrels label stability','','| Reference | Mean labels changed | 95% interval across replicates | Pairs with >10% change probability |','|---|---:|---:|---:|']
    for ref,v in summary.items():
        z=v['changed_fraction'];md.append(f"| {ref} | {100*v['mean_changed_fraction']:.1f}% | [{100*z['low']:.1f}%, {100*z['high']:.1f}%] | {v['pairs_change_probability_above_10pct']} / {len(scores)} |")
    md+=['','Parameter intervals quantify fitting sensitivity, not annotation correctness. Pairwise intervals are pointwise, not simultaneous. Label changes compare each resampled fit with the saved calibrated baseline, not with human gold. Large parameter intervals can coexist with stable predictions; evaluate both. Qrels and paper are not modified by this script.']
    (output/'report.md').write_text('\n'.join(md)+'\n')
    print(f'Results: {output}',flush=True)


if __name__=='__main__':
    main()
