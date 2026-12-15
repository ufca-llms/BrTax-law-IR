"""Versão fixada do BR-TaxQA-R v2.0 (config/fontes_brtaxqa.json) e verificação de hashes."""
import hashlib
import json
import re
import urllib.parse

from brtax.paths import ROOT

CONFIG = ROOT / 'config/fontes_brtaxqa.json'
FONTES = json.loads(CONFIG.read_text(encoding='utf-8'))
GITHUB_REPO = FONTES['github']['repo']
GITHUB_COMMIT = FONTES['github']['commit']
HF_REPO = FONTES['huggingface']['repo']
HF_REVISION = FONTES['huggingface']['revision']
GITHUB_RAW = f'https://raw.githubusercontent.com/{GITHUB_REPO}/{GITHUB_COMMIT}/'
GITHUB_TREE = f'https://github.com/{GITHUB_REPO}/tree/{GITHUB_COMMIT}'
HF_TREE = f'https://huggingface.co/datasets/{HF_REPO}/tree/{HF_REVISION}'
HF_RESOLVE = f'https://huggingface.co/datasets/{HF_REPO}/resolve/{HF_REVISION}/'


def url_github(caminho):
    return GITHUB_RAW + urllib.parse.quote(caminho, safe='/')


def sha256(dados):
    return hashlib.sha256(dados).hexdigest()


def esperado(caminho):
    """Hash fixado de um arquivo de origem (dataset, chunks ou XML), ou erro se não fixado."""
    valor = FONTES['arquivos'].get(caminho) or FONTES['xmls'].get(caminho)
    if valor is None:
        raise ValueError(f'{caminho} não pertence à versão fixada ({CONFIG.name})')
    return valor


def conferir(caminho, dados):
    """Falha se o conteúdo não corresponder à versão fixada."""
    obtido = sha256(dados)
    if obtido != esperado(caminho):
        raise ValueError(f'{caminho} difere da versão fixada (sha256 {obtido[:12]}…). '
                         'Apague o arquivo local e baixe-o de novo: python3 -m brtax.data.baixar_fontes '
                         '(dataset/ e segmented/) ou brtax.data.gerar_dataset_artigos (lexml/).')


def conferir_local(caminho):
    conferir(caminho, (ROOT / caminho).read_bytes())


def fixar_links(texto):
    """Troca links e atribuição genéricos do BR-TaxQA-R pelos da versão fixada (cards de datasets)."""
    texto = re.sub(r'https://huggingface\.co/datasets/eduseiti/BR-TaxQA-R(?![-\w/])', HF_TREE, texto)
    texto = re.sub(r'https://github\.com/eduseiti/br-taxqa-r_v2\.0(?![-\w/])', GITHUB_TREE, texto)
    return texto.replace('BR-TaxQA-R v2.0', f'BR-TaxQA-R v2.0 [GitHub {GITHUB_COMMIT[:7]}, HF {HF_REVISION[:7]}]')
