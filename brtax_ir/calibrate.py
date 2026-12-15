"""Export human, native, and coherent calibrated article qrels without API calls."""
import argparse
from collections import Counter
import hashlib
import json
import random
import shutil

from pathlib import Path
from brtax_ir.io import ROOT
from brtax_ir.core import metrics
from brtax_ir.core import summarize
from brtax_ir.core import fit, predict


def ordinal_distribution(contribution, direct):
    """Euclidean projection onto 0 <= direct <= contribution <= 1."""
    if not (0 <= contribution <= 1 and 0 <= direct <= 1):
        raise ValueError('Event probabilities outside [0,1]')
    crossed = direct > contribution
    if crossed:
        contribution = direct = (contribution + direct)/2
    return [1-contribution, contribution-direct, direct], crossed


def choose(probabilities):
    # Stable ties favor the lower grade; no tuned threshold.
    return max(range(3), key=probabilities.__getitem__)


def query_folds(query_ids):
    ids = sorted(set(query_ids))
    random.Random(42).shuffle(ids)
    return {q: i % 5 for i, q in enumerate(ids)}


def training_rows(data, fold=None):
    return [r for r in data if fold is None or r['fold'] != fold]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--inputs', type=Path, default=ROOT/'data/inputs')
    parser.add_argument('--dataset', type=Path, default=ROOT/'data/dataset')
    parser.add_argument('--output', type=str, default=str(ROOT/'outputs/qrels'))
    args = parser.parse_args()
    output = Path(args.output)
    sources = {}
    def read(relative, lines=False):
        path = ROOT/relative
        raw = path.read_bytes()
        sources[str(relative)] = hashlib.sha256(raw).hexdigest()
        return [json.loads(l) for l in raw.decode().splitlines() if l.strip()] if lines else json.loads(raw)
    def write(relative, obj, lines=False):
        path = output/relative
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(''.join(json.dumps(r, ensure_ascii=False)+'\n' for r in obj) if lines else json.dumps(obj, ensure_ascii=False, indent=2)+'\n')
    scores = read(args.inputs/'scores.jsonl', True)
    humans = read(args.inputs/'humans.jsonl', True)
    manifest = read(args.inputs/'selection.jsonl', True)
    corpus = read(args.dataset/'corpus.jsonl', True)
    queries = read(args.dataset/'queries.jsonl', True)
    citations = read(args.dataset/'qrels/citation_links/test.jsonl', True)
    key = lambda r: (r['query-id'], r['corpus-id'])
    score_map = {key(r): r for r in scores}
    hmap = {(h['query_id'], h['corpus_id']): h for h in humans}
    mmap = {m['pair_id']: m for m in manifest}
    assert len(score_map) == len(scores) and len(hmap) == len(humans)
    assert set(score_map) == {key(r) for r in citations}
    assert set(hmap) <= set(score_map)
    assert len({r['model_returned'] for r in scores}) == 1
    doc_ids, qids = {d['_id'] for d in corpus}, {q['_id'] for q in queries}
    assert all(q in qids and d in doc_ids for q, d in score_map)
    folds = query_folds(h['query_id'] for h in humans)
    data = []
    for h in humans:
        j, m = score_map[(h['query_id'], h['corpus_id'])], mmap[h['pair_id']]
        assert (m['query_id'], m['corpus_id']) == (h['query_id'], h['corpus_id'])
        assert m['original_score'] == j['relevance']
        assert 0 < m['selection_probability'] <= 1
        data.append({**h, 'p': [j['probabilities'][str(i)] for i in range(4)],
                     'weight': 1/m['selection_probability'], 'fold': folds[h['query_id']]})
    variants = {}
    details = []
    model_report = {}
    evaluations = {}
    def qrel(q, d, score):
        return {'query-id': q, 'corpus-id': d, 'score': float(score)}
    variants['citation_links'] = [qrel(*key(r), 1) for r in citations]
    variants['automatic_native'] = [qrel(*key(r), min(r['relevance'], 2)) for r in scores]
    variants['automatic_probability_argmax'] = []
    for r in scores:
        p = r['probabilities']
        assert abs(sum(p.values())-1) < 1e-8
        variants['automatic_probability_argmax'].append(qrel(*key(r), choose([p['0'], p['1'], p['2']+p['3']])))
    for target, suffix in (('annotator_a', 'a'), ('annotator_b', 'b'), ('ceil', 'mean_up')):
        variants[f'human_{suffix}'] = [qrel(h['query_id'], h['corpus_id'], h[target]) for h in humans]
        models = {}
        for fold in list(range(5))+[None]:
            train = training_rows(data, fold)
            if fold is not None:
                assert {h['query_id'] for h in train}.isdisjoint({q for q, f in folds.items() if f == fold})
            models[str(fold)] = {
                'contribution': fit([(1-h['p'][0], int(h[target]>=1), h['weight']) for h in train]),
                'direct': fit([(h['p'][2]+h['p'][3], int(h[target]==2), h['weight']) for h in train]),
                'training_queries': sorted({h['query_id'] for h in train}), 'training_pairs': len(train)}
        model_report[suffix] = models
        calibrated = []
        target_details = []
        for j in scores:
            q, d = key(j)
            fold = folds.get(q)
            model = models[str(fold)]
            assert q not in model['training_queries']
            p = j['probabilities']
            c, direct = predict(1-p['0'], model['contribution']), predict(p['2']+p['3'], model['direct'])
            distribution, crossed = ordinal_distribution(c, direct)
            grade = choose(distribution)
            calibrated.append(qrel(q, d, grade))
            h = hmap.get((q, d))
            record = {'query-id': q, 'corpus-id': d, 'reference': suffix,
                'fold': fold, 'prediction_mode': 'question_held_out' if fold is not None else 'unseen_question_full_review_fit',
                'reviewed': h is not None, 'origin': 'automatic_calibrated',
                'native_choice_0_3': j['relevance'], 'source_run': '07f49f7d12cd8a48',
                'native_probabilities_0_2': [p['0'], p['1'], p['2']+p['3']],
                'event_probabilities_before_projection': {'contribution': c, 'direct': direct},
                'coherence_projection_applied': crossed, 'probabilities_0_2': distribution,
                'score': grade, 'expected_score': distribution[1]+2*distribution[2]}
            details.append(record)
            if h:
                target_details.append((record, h[target], mmap[h['pair_id']]['selection_probability']))
        variants[f'automatic_calibrated_{suffix}'] = calibrated
        comparisons = {}
        for name, value in (('mapped_native', lambda r: min(score_map[(r['query-id'], r['corpus-id'])]['relevance'],2)),
                            ('native_probability_argmax', lambda r: choose(r['native_probabilities_0_2'])),
                            ('calibrated_argmax', lambda r: r['score'])):
            comparisons[name] = metrics([(y, value(r)) for r, y, pi in target_details])
            total = sum(1/pi for r, y, pi in target_details)
            comparisons[name]['weighted_exact_agreement'] = sum((value(r)==y)/pi for r,y,pi in target_details)/total
        probability_metrics = {}
        for event, threshold in (('contribution', 1), ('direct', 2)):
            probability_metrics[event] = {}
            for state in ('native', 'projected'):
                def probability(r):
                    p = r['native_probabilities_0_2'] if state=='native' else r['probabilities_0_2']
                    return 1-p[0] if event=='contribution' else p[2]
                probability_metrics[event][state] = summarize([(probability(r), int(y>=threshold), 1/pi) for r,y,pi in target_details])
        evaluations[suffix] = {'comparisons': comparisons, 'probability_metrics': probability_metrics,
            'projected_review_pairs': sum(r['coherence_projection_applied'] for r,y,pi in target_details),
            'projected_all_pairs': sum(r['coherence_projection_applied'] for r in details if r['reference']==suffix)}
    output.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(args.dataset/'corpus.jsonl', output/'corpus.jsonl')
    shutil.copyfile(args.dataset/'queries.jsonl', output/'queries.jsonl')
    summary = {}
    for name, rows in variants.items():
        assert len({key(r) for r in rows}) == len(rows)
        write(f'qrels/{name}/test.jsonl', rows, True)
        with (output/f'qrels/{name}/test.tsv').open('w') as f:
            f.write('query-id\tcorpus-id\tscore\n')
            f.writelines(f"{r['query-id']}\t{r['corpus-id']}\t{r['score']}\n" for r in rows)
        # Derived binary judgments retain zeros; unjudged pairs are never added.
        for event, cut in (('contribution',1), ('direct',2)):
            if name != 'citation_links':
                write(f'qrels/{name}/binary_{event}.jsonl', [{**r, 'score': float(r['score']>=cut)} for r in rows], True)
        selected = {r['query-id'] for r in rows}
        no_positive = sorted(selected-{r['query-id'] for r in rows if r['score']>0})
        summary[name] = {'pairs': len(rows), 'queries': len(selected), 'distribution': dict(sorted(Counter(int(r['score']) for r in rows).items())),
                         'queries_without_positive': no_positive, 'query_ids': sorted(selected)}
    write('metadata/calibration_models.json', model_report)
    write('metadata/calibrated_probabilities.jsonl', details, True)
    write('metadata/query_folds.json', folds)
    write('metadata/evaluation.json', evaluations)
    write('metadata/human_judgments.jsonl', [{'query-id': h['query_id'], 'corpus-id': h['corpus_id'], 'annotator_a': h['annotator_a'], 'annotator_b': h['annotator_b'], 'mean_up': h['ceil'], 'origin': 'human', 'selection_probability': mmap[h['pair_id']]['selection_probability']} for h in humans], True)
    write('metadata/report.json', {'source_run': '07f49f7d12cd8a48', 'source_sha256': sources, 'model_returned': scores[0]['model_returned'],
         'seed':42, 'class_choice':'argmax; ties choose lower grade', 'projection':'equal-weight Euclidean cumulative projection',
         'reference_policy':'separate annotator A, B, and upward-rounded mean; no adjudication', 'variants':summary})
    print(f'Results: {output}')


if __name__ == '__main__':
    main()
