"""Numerical routines used in the paper; Python standard library only."""
import math
import random

def sigmoid(x):
    return 1/(1+math.exp(-x)) if x >= 0 else math.exp(x)/(1+math.exp(x))


def logit(p):
    p = max(1e-6, min(1-1e-6, p))
    return math.log(p/(1-p))


def fit(rows, gradient_tolerance=1e-9):
    """Weighted binomial MLE with positive slope, Newton and backtracking."""
    data = [(logit(p), y, w) for p, y, w in rows]
    total = sum(w for x, y, w in data)
    data = [(x, y, w/total) for x, y, w in data]
    def loss(a, b):
        return sum(w*(max(a*x+b, 0)+math.log1p(math.exp(-abs(a*x+b)))-y*(a*x+b)) for x, y, w in data)
    a, b = 1., 0.
    for iteration in range(200):
        ga = gb = 0.
        haa = hbb = 1e-10
        hab = 0.
        for x, y, w in data:
            p = sigmoid(a*x+b)
            d, v = w*(p-y), w*p*(1-p)
            ga += d*x
            gb += d
            haa += v*x*x
            hab += v*x
            hbb += v
        if max(abs(ga), abs(gb)) < gradient_tolerance:
            break
        det = haa*hbb-hab*hab
        da, db = (hbb*ga-hab*gb)/det, (haa*gb-hab*ga)/det
        step = 1.
        old = loss(a, b)
        while step > 1e-12:
            na, nb = a-step*da, b-step*db
            if na > 1e-8 and loss(na, nb) <= old-1e-4*step*(ga*da+gb*db):
                break
            step /= 2
        if step <= 1e-12:
            raise ValueError('Calibration optimization did not converge')
        a, b = na, nb
    else:
        raise ValueError('Calibration iteration limit')
    return {'a': a, 'b': b, 'iterations': iteration, 'training_log_loss': loss(a, b)}


def predict(p, model):
    return sigmoid(model['a']*logit(p)+model['b'])

def summarize(rows):
    total = sum(w for p, y, w in rows)
    avg = lambda f: sum(w*f(p, y) for p, y, w in rows)/total
    bins = []
    for i in range(10):
        group = [(p, y, w) for p, y, w in rows if min(int(p*10), 9) == i]
        weight = sum(w for p, y, w in group)
        if weight:
            bins.append({'low': i/10, 'high': (i+1)/10, 'n': len(group), 'weight': weight,
                         'predicted': sum(p*w for p, y, w in group)/weight,
                         'observed': sum(y*w for p, y, w in group)/weight})
    prevalence = avg(lambda p, y: y)
    return {'n': len(rows), 'weight_total': total, 'prevalence': prevalence,
            'mean_probability': avg(lambda p, y: p), 'brier': avg(lambda p, y: (p-y)**2),
            'constant_baseline_brier': prevalence*(1-prevalence),
            'log_loss': avg(lambda p, y: -y*math.log(max(1e-6, min(1-1e-6, p)))
                            -(1-y)*math.log(max(1e-6, min(1-1e-6, 1-p)))),
            'ece10': sum(b['weight']*abs(b['predicted']-b['observed']) for b in bins)/total,
            'bins': bins}

def metrics(pairs):
    n=len(pairs);matrix=[[0]*4 for _ in range(4)]
    for a,b in pairs:matrix[a][b]+=1
    agree=sum(a==b for a,b in pairs)
    binary=sum((a>0)==(b>0) for a,b in pairs)
    pe=sum(sum(matrix[i])*sum(row[i] for row in matrix) for i in range(4))/(n*n) if n else 0
    po=agree/n if n else 0
    observed=sum((i-j)**2*matrix[i][j] for i in range(4) for j in range(4))/n if n else 0
    expected=sum((i-j)**2*sum(matrix[i])*sum(row[j] for row in matrix)
                 for i in range(4) for j in range(4))/(n*n) if n else 0
    return {'n':n,'matrix_rows_reference_columns_human':matrix,'exact_agreement':po,
            'binary_agreement':binary/n if n else None,
            'kappa':(po-pe)/(1-pe) if n and pe<1 else None,
            'quadratic_weighted_kappa':1-observed/expected if expected else None,
            'mean_absolute_difference':sum(abs(a-b) for a,b in pairs)/n if n else None}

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
