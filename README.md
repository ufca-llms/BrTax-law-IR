# BR-Tax-Law IR experiments

Companion code for **From Legal Citations to Graded Relevance Judgments: Constructing BR-Tax-Law**.

This is a **clean replication repository**, derived from a private exploratory
repository. It retains only
the code, configuration and tests needed to reproduce the experiments reported
in the paper. The original repository contains the broader development history
and exploratory workflows; this repository provides a focused replication path.

The code reproduces the judgment analyses, weighted two-event calibration,
question-cluster bootstrap, and evaluation of saved retrieval rankings reported
in the paper. The resulting dataset is available at
[ufca-llms/brtax-law](https://huggingface.co/datasets/ufca-llms/brtax-law).

This repository contains code, configuration and tests. Dataset text, human
exports, model responses, rankings and generated outputs are not versioned.

## Setup

Python 3.10 or newer is required. The experiment code uses only the Python
standard library; it does not require an API key for saved-score reproduction.
Run commands from the repository root:

```bash
python3 -m venv .venv
source .venv/bin/activate
python3 -m unittest discover -s tests -v
```

No installation is needed when running modules from this directory.

## Inputs

The published collection has 548 questions, 15,706 complete articles, and 1,943
citation-derived pairs. Download a fixed dataset commit (replace the placeholder
with a commit from the dataset history):

```bash
python3 -m brtax_ir.download --revision DATASET_COMMIT
```

The resolved commit is recorded in `data/dataset/download.json`. Alternatively,
place the published corpus, queries and qrels under `data/dataset/`.

To refit the calibration exactly, three additional files are needed in
`data/inputs/`:

| File | Content |
|---|---|
| `scores.jsonl` | Original four-class JEV choice and probabilities for 1,943 pairs |
| `humans.jsonl` | Anonymous A/B grades and upward-rounded mean for 765 reviewed pairs |
| `selection.jsonl` | Pair identity, original JEV stratum and inclusion probability |

The public HF collection provides qrels, but integer qrels alone cannot recover
the original four-class probabilities. **Those reproduction inputs must be
distributed separately before a fresh public checkout can refit the reported
calibration.** A local reproduction-input archive is prepared under
`data/reproduction-inputs.zip`; it is deliberately ignored by Git. Its file
hashes and the original ranking hashes are recorded in
`config/reproduction_assets.json`. No download URL for that separate archive
is claimed here.

For maintainers, normalize saved source files without copying account identities,
annotation history, credentials, or raw model responses:

```bash
python3 -m brtax_ir.prepare_inputs \
  --scores /path/to/pair_scores.jsonl \
  --humans /path/to/consolidated_pairs.jsonl \
  --selection /path/to/manifesto.jsonl
```

Human grades must already be on the common 0–2 scale. This preparation performs
no heuristic relabeling; it preserves A/B judgments and computes the stated
upward-rounded mean.

## Reproduce judgment analyses and qrels

```bash
python3 -m brtax_ir.sample_review
python3 -m brtax_ir.agreement
python3 -m brtax_ir.calibrate
python3 -m brtax_ir.verify
```

The primary qrels are `citation_links`, `automatic_native` and
`automatic_calibrated_mean_up`. Additional human and A/B-calibrated outputs are
retained for the paper's sensitivity analyses. Human judgments have incomplete,
stratified coverage and are not used to evaluate retrieval systems.

The calibration uses inverse-selection weights, five question-disjoint folds
(seed 42), and separate positive-slope Platt maps for contribution and direct
support. If direct support exceeds contribution, both probabilities are replaced
by their mean. The recovered probabilities are `(1-c, c-d, d)`; argmax produces
an integer grade, with ties favoring the lower grade. Questions without human
review use a full-review fit. Every candidate question is absent from the fit
used for its prediction. Explicit zeros and all questions are retained.

Agreement uses mapped JEV choices. The uncalibrated class-decision control uses
argmax after summing the two direct-support probabilities. These decisions are
different and are exported separately.

Outputs, models, reliability bins, class metrics, probability metrics and source
hashes are written to `outputs/qrels/`. The numerical fitting code is preserved
from the implementation used for the paper.

## Bootstrap stability

```bash
python3 -m brtax_ir.bootstrap --replicates 1000 --seed 42
python3 -m brtax_ir.verify --bootstrap outputs/bootstrap
```

This resamples whole reviewed questions, multiplies inverse-selection weights by
cluster multiplicity, keeps the question folds fixed, refits both event maps,
and compares the resulting grades with the baseline. It measures sensitivity to
the reviewed sample, not annotation accuracy. A short installation check can use
`--replicates 10 --output outputs/bootstrap_smoke`; ten replicates do not reproduce
the paper's 1,000-replicate summary.

## Retrieval evaluation

Provide the saved nine-model ranking ZIP and BM25 JSON file:

```bash
python3 -m brtax_ir.evaluate \
  --runs data/runs/brtax-law-runs.zip data/runs/BRTaxLawRetrieval_results.json
python3 -m brtax_ir.verify --retrieval outputs/retrieval.json
```

JSON rankings have shape `{query_id: {article_id: score}}`. ZIP members end in
`_results.json`, with the parent directory supplying the model name. The evaluator
checks query coverage, article IDs and finite scores, and reproduces the paper's
linear-gain nDCG@10, MRR@10 and Recall@1000 over all 548 questions. Queries without
positive judgments contribute zero. Score ties follow the original evaluator:
descending document ID for nDCG/recall, stable score sorting for BEIR-style MRR.

`config/expected_results.json` contains the reference numerical results. This
step reevaluates fixed rankings; it does not regenerate embeddings or rebuild a
BM25 index. Exact model revisions, encoding settings and original BM25 indexing
parameters are not available in the saved run artifacts, so this repository does
not claim exact reconstruction of those inference steps. The original ranking
files are external inputs and also need a public distribution location.

## Optional: rerun JEV assessment

This step uses a paid external API and is **not** required for reproducing the
saved-score experiments. Copy `.env.example` to `.env` and set
`TYPESAFE_API_KEY`. Supply the original question JSONL with `question_number` and
`answer_cleaned`:

```bash
python3 -m brtax_ir.assess --answers data/questions.jsonl --dry-run
python3 -m brtax_ir.assess --answers data/questions.jsonl
```

The original Portuguese prompt and four-grade rubric are preserved in
`brtax_ir/prompt.py`. Both cleaned answer and article remain complete. Responses
are cached by request content. The reported run returned `jev-1.14.0` through
`jev-latest`; a new API execution may return another model and need not reproduce
the saved probabilities. New assessment outputs are not automatically substituted
for the original reproduction inputs.

## Optional: reconstruct the corpus from the pinned sources

The small `brtax/` package retains only the source-download, article-construction
and dataset-export modules needed for this step:

```bash
python3 -m brtax.data.baixar_fontes
python3 -m brtax.data.gerar_dataset_artigos
python3 -m brtax.export.exportar_hf
```

The source revision and hashes are fixed in `config/fontes_brtaxqa.json`, with
extraction corrections in `config/ajustes_extracao.json`. These commands write
ignored source/derived directories and do not replace the primary HF release.
The source is [EduSeiti's BR-TaxQA-R v2.0](https://github.com/eduseiti/br-taxqa-r_v2.0),
GitHub commit `38b37f0ea48617466609aec051b8f6ad1d7fd824`; dataset attribution and
CC BY 4.0 terms apply to that source material.

## Layout

```text
brtax_ir/    calibration, agreement, bootstrap, evaluation and optional JEV calls
brtax/       minimal pinned-source corpus reconstruction
config/      source hashes, extraction corrections and numerical reference results
tests/       numerical, evaluation and extraction checks
data/        external inputs (ignored)
outputs/     generated artifacts (ignored)
```

The manuscript, exploratory nugget experiments, annotation-management tools,
private caches and credentials are intentionally outside this repository.
