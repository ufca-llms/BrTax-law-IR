"""Exporta busca_artigos/ para hf_brtax_artigos/ no esquema de ufca-llms/jua."""
import hashlib
import json
from pathlib import Path

from brtax import fontes
from brtax.paths import ROOT
SRC = ROOT / 'busca_artigos'
OUT = ROOT / 'hf_brtax_artigos'


def main():
    corpus = [json.loads(l) for l in (SRC / 'corpus_artigos.jsonl').read_text().splitlines() if l.strip()]
    perguntas = json.loads((SRC / 'perguntas_artigos.json').read_text())
    relatorio = json.loads((SRC / 'relatorio.json').read_text())
    sem_pendencias = {q['id_pergunta'] for q in json.loads((SRC / 'perguntas_artigos_sem_pendencias.json').read_text())}
    docs = [{'_id': a['id_artigo'], 'title': a['titulo_documento'], 'text': a['texto']} for a in corpus]
    queries = [{'_id': q['id_pergunta'], 'text': q['pergunta']} for q in perguntas]
    qrels = [{'query-id': q['id_pergunta'], 'corpus-id': a, 'score': 1.0}
             for q in perguntas for a in q['artigos_citados']]
    doc_ids = {d['_id'] for d in docs}
    query_ids = {q['_id'] for q in queries}
    assert len(doc_ids) == len(docs) and len(query_ids) == len(queries)
    assert all(r['query-id'] in query_ids and r['corpus-id'] in doc_ids for r in qrels)
    assert len({(r['query-id'], r['corpus-id']) for r in qrels}) == len(qrels)
    assert {r['query-id'] for r in qrels} == query_ids
    assert all(d['text'].strip() for d in docs)
    OUT.mkdir(exist_ok=True)
    (OUT / 'qrels').mkdir(exist_ok=True)
    (OUT / 'metadata').mkdir(exist_ok=True)
    def jsonl(nome, registros):
        with (OUT / nome).open('w', encoding='utf-8') as f:
            for r in registros:
                f.write(json.dumps(r, ensure_ascii=False) + '\n')
    jsonl('corpus.jsonl', docs)
    jsonl('queries.jsonl', queries)
    jsonl('qrels/test.jsonl', qrels)
    with (OUT / 'qrels/test.tsv').open('w', encoding='utf-8') as f:
        f.write('query-id\tcorpus-id\tscore\n')
        for r in qrels:
            f.write(f"{r['query-id']}\t{r['corpus-id']}\t{r['score']}\n")
    jsonl('metadata/artigos.jsonl', [{k: v for k, v in a.items() if k != 'texto'} for a in corpus])
    jsonl('metadata/perguntas.jsonl', [{'query-id': q['_id'], 'sem_pendencias_mapeamento': q['_id'] in sem_pendencias} for q in queries])
    (OUT / 'metadata/relatorio.json').write_text(json.dumps(relatorio, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    card = '''---
pretty_name: BR-TaxQA-R — Article Retrieval
language:
  - pt
license: cc-by-4.0
task_categories:
  - text-retrieval
tags:
  - legal
  - tax
  - brazil
  - retrieval
source_datasets:
  - eduseiti/BR-TaxQA-R
dataset_info:
  - config_name: default
    features:
      - name: query-id
        dtype: string
      - name: corpus-id
        dtype: string
      - name: score
        dtype: float64
    splits:
      - name: test
        num_examples: QRELS_COUNT
  - config_name: corpus
    features:
      - name: _id
        dtype: string
      - name: title
        dtype: string
      - name: text
        dtype: string
    splits:
      - name: corpus
        num_examples: CORPUS_COUNT
  - config_name: queries
    features:
      - name: _id
        dtype: string
      - name: text
        dtype: string
    splits:
      - name: queries
        num_examples: QUERIES_COUNT
configs:
  - config_name: default
    default: true
    data_files:
      - split: test
        path: qrels/test.jsonl
  - config_name: corpus
    data_files:
      - split: corpus
        path: corpus.jsonl
  - config_name: queries
    data_files:
      - split: queries
        path: queries.jsonl
---

# BR-TaxQA-R — Article Retrieval

Dataset de teste de recuperação de artigos de normas jurídicas brasileiras,
derivado de [eduseiti/BR-TaxQA-R](https://huggingface.co/datasets/eduseiti/BR-TaxQA-R)
e dos XMLs LexML de [eduseiti/br-taxqa-r_v2.0](https://github.com/eduseiti/br-taxqa-r_v2.0).
A estrutura de arquivos e os campos seguem [ufca-llms/jua](https://huggingface.co/datasets/ufca-llms/jua).
Esta adaptação altera a unidade de recuperação para artigo completo.

## Conteúdo e formato

| Configuração | Split | Registros | Campos |
|---|---|---:|---|
| `corpus` | `corpus` | CORPUS_COUNT | `_id`, `title`, `text` |
| `queries` | `queries` | QUERIES_COUNT | `_id`, `text` |
| `default` | `test` | QRELS_COUNT | `query-id`, `corpus-id`, `score` |

Há QUERIES_COUNT perguntas e QRELS_COUNT julgamentos positivos. O número de
linhas do split `test` conta pares pergunta–artigo, não perguntas distintas.
Não há split de treinamento. Os IDs são strings; preserve os zeros iniciais
das perguntas, como `001`. Cada artigo usa uma URN como ID. Anexos têm um
prefixo próprio. `score = 1.0` indica artigo citado pela fonte; não há negativos
julgados. `qrels/test.tsv` é uma cópia tabular dos mesmos julgamentos.

O corpus inclui artigos não citados pelas perguntas. `title` contém o título
do documento; `text` contém o artigo inteiro, incluindo seus subdispositivos,
sem truncamento. A extração usa a árvore XML, sem concatenar contexto repetido
dos chunks. Artigos transcritos em alterações permanecem no artigo externo.
O campo de texto não inclui cabeçalhos artificiais dos chunks.

## Construção dos julgamentos

Referências explícitas e embutidas das respostas originais são mapeadas ao
artigo identificado. Citações a parágrafos, incisos e alíneas são promovidas
ao artigo correspondente. Artigos repetidos na mesma pergunta são deduplicados.
Menções à norma inteira sem artigo especificado não geram positivos.
Perguntas sem referências ou sem qualquer artigo mapeado são excluídas.
IDs de artigos duplicados no mesmo XML são excluídos quando ambíguos.

## Limitações de avaliação

Os positivos representam fundamentação citada, não julgamentos exaustivos de
relevância. Artigos não citados podem também ser relevantes. Há 245 perguntas
exportadas com referências pendentes (por exemplo, menções genéricas a normas).
As outras 303 não têm pendências de mapeamento, o que não garante exaustividade
jurídica. `metadata/perguntas.jsonl` identifica esse subconjunto pelo campo
`sem_pendencias_mapeamento`. O relatório detalha todas as pendências.

Uma pergunta pode exigir vários artigos: a mediana é 2 positivos, a média é
3,55 e o máximo é 42. A pergunta `001` tem 28 artigos positivos. Considere
nDCG@10 para qualidade do topo e Recall@50/100 para cobertura; Recall@k tem
teto inferior a 1 quando uma pergunta possui mais de k positivos.

O conteúdo é derivado das fontes fornecidas pelo BR-TaxQA-R, baseado no
Perguntas e Respostas IRPF 2024. Não houve atualização da legislação nem
validação jurídica adicional. A qualidade dos textos depende dos XMLs de origem.

## Uso

```python
from datasets import load_dataset

repo = "SEU_USUARIO/SEU_DATASET"
corpus = load_dataset(repo, "corpus", split="corpus")
queries = load_dataset(repo, "queries", split="queries")
qrels = load_dataset(repo, "default", split="test")
```

Para avaliar apenas perguntas sem pendências de mapeamento, selecione seus
IDs em `metadata/perguntas.jsonl`, filtre queries e qrels por esses IDs e
mantenha o corpus inteiro.

## Proveniência e atribuição

Fonte: EduSeiti, BR-TaxQA-R v2.0, disponibilizado com licença CC BY 4.0.
Consulte os repositórios originais para autoria e documentação completas.
Os arquivos `metadata/artigos.jsonl` e `metadata/relatorio.json` preservam
origem, chunk_ids disponíveis e hashes SHA-256 dos XMLs utilizados.
Os metadados auxiliares não são carregados nas configurações de recuperação.
`SHA256SUMS` permite conferir a integridade desta exportação.
'''
    card = card.replace('QRELS_COUNT', str(len(qrels))).replace('CORPUS_COUNT', str(len(docs))).replace('QUERIES_COUNT', str(len(queries)))
    (OUT / 'README.md').write_text(fontes.fixar_links(card), encoding='utf-8')
    paths = sorted(p for p in OUT.rglob('*') if p.is_file() and p.name != 'SHA256SUMS')
    (OUT / 'SHA256SUMS').write_text(''.join(f'{hashlib.sha256(p.read_bytes()).hexdigest()}  {p.relative_to(OUT)}\n' for p in paths), encoding='utf-8')
    print(f'Exportado em {OUT}: {len(docs)} artigos, {len(queries)} perguntas e {len(qrels)} julgamentos test.')


if __name__ == '__main__':
    main()
