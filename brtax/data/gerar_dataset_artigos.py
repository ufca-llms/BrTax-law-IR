"""Gera corpus de artigos completos, perguntas e qrels a partir do BR-TaxQA-R.

Baixa XMLs ausentes para lexml/ na versão fixada (config/fontes_brtaxqa.json),
confere todos os hashes e extrai cada Artigo uma única vez. Antes, execute
python3 -m brtax.data.baixar_fontes.
Execute: python3 -m brtax.data.gerar_dataset_artigos
"""
import concurrent.futures
import gzip
import hashlib
import json
from collections import Counter, defaultdict
from pathlib import Path
import urllib.request
import xml.etree.ElementTree as ET

import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT))

from brtax.paths import ROOT

from brtax import fontes as versao
from brtax.paths import ROOT
OUT = ROOT / 'busca_artigos'
NS = '{http://www.lexml.gov.br/1.0}'


def ler(nome):
    return [json.loads(l) for l in (ROOT / nome).read_text(encoding='utf-8').splitlines() if l.strip()]


def baixar(caminho):
    destino = ROOT / caminho
    if not destino.exists():
        with urllib.request.urlopen(versao.url_github(caminho), timeout=60) as resposta:
            dados = resposta.read()
        versao.conferir(caminho, dados)  # Não grava respostas inválidas no cache.
        destino.parent.mkdir(parents=True, exist_ok=True)
        destino.write_bytes(dados)
    return caminho

def extrair_ementa(texto):
    if not texto:
        return None

    primeiro = texto.find('|')
    if primeiro == -1:
        return None

    segundo = texto.find('|', primeiro + 1)

    if segundo != -1:
        ementa = texto[primeiro + 1:segundo]
    else:
        fechamento = texto.find(']', primeiro + 1)

        if fechamento == -1:
            return None

        ementa = texto[primeiro + 1:fechamento]

    ementa = ' '.join(ementa.split())
    return ementa or None

def texto(elemento):
    # Blocos p/Rotulo preservam as fronteiras; spans inline ficam na mesma linha.
    if elemento.tag.rsplit('}', 1)[-1] in {'p', 'Rotulo', 'NomeAgrupador'}:
        return [' '.join(''.join(elemento.itertext()).split())]
    linhas = []
    if elemento.text and elemento.text.strip():
        linhas.append(' '.join(elemento.text.split()))
    for filho in elemento:
        linhas.extend(texto(filho))
        if filho.tail and filho.tail.strip():
            linhas.append(' '.join(filho.tail.split()))
    return [l for l in linhas if l]


def continuacao(artigo, pais):
    allowed = {NS + tag for tag in ['p', 'Paragrafo', 'Inciso', 'Alinea', 'Item']}
    groups = {NS + tag for tag in ['Capitulo', 'Secao', 'Subsecao', 'Titulo', 'Subtitulo', 'Livro', 'Parte', 'Articulacao']}
    node = artigo
    while node in pais:
        parent = pais[node]
        siblings = list(parent)
        following = siblings[siblings.index(node) + 1:]
        if following:
            blocks = []
            for block in following:
                if block.tag not in allowed:
                    break
                blocks.append(block)
            return blocks
        # Só atravessa o fechamento de agrupadores; nunca outro artigo.
        if parent.tag not in groups:
            break
        node = parent
    return []


def hash_text(lines):
    return hashlib.sha256('\n'.join(lines).encode()).hexdigest()


def texto_artigo(artigo, pais, arquivo):
    linhas = texto(artigo)
    path = ROOT / 'config/ajustes_extracao.json'
    regras = json.loads(path.read_text(encoding='utf-8')) if path.exists() else {}
    regra = regras.get(arquivo + '#' + artigo.get('id', ''))
    recuperados = []
    if regra:
        blocks = continuacao(artigo, pais)
        recuperados = [line for block in blocks for line in texto(block)]
        if (hash_text(linhas) != regra['before_sha256'] or
            hash_text(recuperados) != regra['continuation_sha256'] or
            len(blocks) != regra['block_count'] or len(recuperados) != regra['line_count']):
            raise ValueError(f'Estrutura mudou em {arquivo}/{artigo.get("id")}: revisar o ajuste')
        linhas.extend(recuperados)
    return '\n'.join(linhas), recuperados


def main():
    for caminho in versao.FONTES['arquivos']:
        versao.conferir_local(caminho)
    documentos = ler('dataset/documents.jsonl')
    referencias = ler('dataset/references.jsonl')
    perguntas = ler('dataset/questions.jsonl')
    chunks_por_artigo = defaultdict(list)
    arquivos = {}
    ementas_por_arquivo = {}
    doc_por_urn = {d['urn']: d for d in documentos}
    with gzip.open(ROOT / 'segmented/chunks_all.jsonl.gz', 'rt', encoding='utf-8') as f:
        for linha in f:
            c = json.loads(linha)
            d = doc_por_urn.get(c['doc_urn'])
            if not d or not d.get('lexml_file', '').startswith('lexml/articulados/'):
                continue
            arquivos[c['arquivo']] = ('lexml/articulados/' + c['arquivo'], d)
            # Extrai a ementa uma única vez por arquivo.
            if c['arquivo'] not in ementas_por_arquivo:
                ementa = extrair_ementa(c.get('Texto', ''))
                if ementa:
                    ementas_por_arquivo[c['arquivo']] = ementa
            if c['variante'] == 'base' and c['nivel'] == 'ART':
                chunks_por_artigo[(c['arquivo'], c['unidade_id'])].append(c)
    caminhos = sorted({p for p, _ in arquivos.values()})
    print(f'Conferindo/baixando {len(caminhos)} XMLs...', flush=True)
    with concurrent.futures.ThreadPoolExecutor(max_workers=8) as pool:
        list(pool.map(baixar, caminhos))

    corpus, indice = [], {}
    fontes, ambiguos, ajustes = [], [], []
    for arquivo, (caminho, doc) in sorted(arquivos.items()):
        dados = (ROOT / caminho).read_bytes()
        versao.conferir(caminho, dados)  # Também detecta cache local desatualizado.
        raiz = ET.fromstring(dados)
        fontes.append({'arquivo': caminho, 'sha256': hashlib.sha256(dados).hexdigest()})
        identificacao = raiz.find('.//' + NS + 'Identificacao')
        urn_xml = identificacao.get('URN')
        # Anexos podem ter numeração de artigos igual à do documento principal.
        urn_unidade = urn_xml
        if '.anexo' in arquivo and '!anexo' not in urn_unidade:
            urn_unidade = doc['urn'] + '!' + Path(arquivo).stem.split('.', 1)[1]
        pais = {filho: pai for pai in raiz.iter() for filho in pai}
        artigos = []
        for a in raiz.iter(NS + 'Artigo'):
            pai = pais.get(a)
            while pai is not None and pai.tag != NS + 'Artigo':
                pai = pais.get(pai)
            # Artigos transcritos em alterações ficam no artigo externo.
            if pai is None:
                artigos.append(a)
        frequencias = Counter(a.get('id') for a in artigos)
        for unidade, n in frequencias.items():
            if n > 1:
                ambiguos.append({'arquivo': caminho, 'artigo_id': unidade, 'ocorrencias': n})
        for artigo in artigos:
            unidade = artigo.get('id')
            if not unidade or frequencias[unidade] > 1:
                continue
            id_artigo = urn_unidade + ('_' if '!' in urn_unidade else '!') + unidade
            chave = (arquivo, unidade)
            if chave in indice:
                raise ValueError(f'Artigo ambíguo no XML: {chave}')
            partes = sorted(chunks_por_artigo.get(chave, []), key=lambda c: int(c['parte']))
            texto_completo, recuperados = texto_artigo(artigo, pais, arquivo)
            if recuperados:
                ajustes.append({'id_artigo': id_artigo, 'arquivo': caminho,
                                'motivo': 'paragrafos_irmaos_fora_do_elemento_Artigo',
                                'paragrafos_recuperados': recuperados})
            registro = {'id_artigo': id_artigo, 'document_id': doc['document_id'],
                        'titulo_documento': doc['title'], 'artigo_id': unidade,
                        'ementa': ementas_por_arquivo.get(arquivo),
                        'citacao': artigo.findtext(NS + 'Rotulo', default='').strip(),
                        'texto': texto_completo,
                        'arquivo_origem': caminho,
                        'chunk_ids_origem': [c['chunk_id'] for c in partes]}
            if not registro['texto']:
                raise ValueError(f'Artigo sem texto: {chave}')
            indice[chave] = registro
            corpus.append(registro)
    assert len({a['id_artigo'] for a in corpus}) == len(corpus)

    artigos_com_ementa = sum(1 for a in corpus if a['ementa'])
    artigos_sem_ementa = len(corpus) - artigos_com_ementa

    refs_por_pergunta = defaultdict(list)
    for r in referencias:
        refs_por_pergunta[r['question_number']].append(r)
    saida, pendencias, sem_refs, sem_artigos = [], [], [], []
    for q in perguntas:
        numero = q['question_number']
        refs = refs_por_pergunta[numero]
        if not refs:
            sem_refs.append(numero)
            continue
        ids = []
        for r in refs:
            for p in r['provisions'] or [None]:
                artigo = None
                if p is None:
                    motivo = 'norma_sem_dispositivo'
                elif not p.get('article_id') or not p.get('lexml_file'):
                    motivo = 'sem_artigo_identificavel'
                else:
                    artigo = indice.get((Path(p['lexml_file']).name, p['article_id']))
                    motivo = 'artigo_ausente_no_corpus'
                if artigo:
                    ids.append(artigo['id_artigo'])
                else:
                    pendencias.append({'id_pergunta': numero, 'reference_id': r['reference_id'],
                                       'motivo': motivo, 'dispositivo': p})
        ids = list(dict.fromkeys(ids))
        if ids:
            saida.append({'id_pergunta': numero, 'pergunta': q['question_text'], 'artigos_citados': ids})
        else:
            sem_artigos.append(numero)
    ids_corpus = {a['id_artigo'] for a in corpus}
    assert all(set(q['artigos_citados']) <= ids_corpus for q in saida)
    assert len({q['id_pergunta'] for q in saida}) == len(saida)
    pendentes = {p['id_pergunta'] for p in pendencias}
    estritas = [q for q in saida if q['id_pergunta'] not in pendentes]
    contagens = sorted(len(q['artigos_citados']) for q in saida)
    resumo = {'artigos_corpus': len(corpus), 'perguntas_total': len(perguntas),
              'artigos_com_ementa': artigos_com_ementa,
              'artigos_sem_ementa': artigos_sem_ementa,
              'perguntas_exportadas': len(saida), 'perguntas_sem_referencias': len(sem_refs),
              'perguntas_sem_artigos_mapeados': len(sem_artigos),
              'perguntas_com_pendencias': sum(q['id_pergunta'] in pendentes for q in saida),
              'perguntas_sem_pendencias': len(estritas),
              'pares_pergunta_artigo': sum(contagens),
              'positivos_por_pergunta': {'min': min(contagens), 'mediana': contagens[len(contagens)//2],
                                        'max': max(contagens), 'media': round(sum(contagens)/len(contagens), 2)},
              'pendencias_por_motivo': dict(Counter(p['motivo'] for p in pendencias))}
    OUT.mkdir(exist_ok=True)
    def salvar(nome, valor):
        (OUT / nome).write_text(json.dumps(valor, ensure_ascii=False, indent=2) + '\n', encoding='utf-8')
    with (OUT / 'corpus_artigos.jsonl').open('w', encoding='utf-8') as f:
        for a in corpus:
            f.write(json.dumps(a, ensure_ascii=False) + '\n')
    salvar('perguntas_artigos.json', saida)
    salvar('perguntas_artigos_sem_pendencias.json', estritas)
    salvar('relatorio.json', {'resumo': resumo, 'sem_referencias': sem_refs,
                             'sem_artigos': sem_artigos, 'pendencias': pendencias,
                             'ajustes_textuais': ajustes,
                             'artigos_ambiguos_excluidos': ambiguos, 'fontes_xml': fontes})
    for nome, conjunto in [('qrels.tsv', saida), ('qrels_sem_pendencias.tsv', estritas)]:
        with (OUT / nome).open('w', encoding='utf-8') as f:
            f.write('query_id\tcorpus_id\tscore\n')
            for q in conjunto:
                for id_artigo in q['artigos_citados']:
                    f.write(f"{q['id_pergunta']}\t{id_artigo}\t1\n")
    print(json.dumps(resumo, ensure_ascii=False, indent=2))


if __name__ == '__main__':
    main()
