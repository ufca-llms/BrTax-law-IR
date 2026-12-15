"""Baixa a versão fixada do BR-TaxQA-R v2.0 e confere os hashes.

Fonte: GitHub, no commit de config/fontes_brtaxqa.json (público). Arquivos já
presentes são apenas conferidos. Também gera segmented/chunks_all.jsonl.gz a
partir do CSV fixado. Os XMLs LexML são baixados por gerar_dataset_artigos.
Execute: python3 -m brtax.data.baixar_fontes
"""
import csv
import gzip
import io
import json
import urllib.request

from brtax import fontes
from brtax.paths import ROOT

CSV = 'segmented/chunks_all.csv.gz'
JSONL = 'segmented/chunks_all.jsonl.gz'


def obter(caminho):
    destino = ROOT / caminho
    if destino.exists():
        fontes.conferir_local(caminho)
        print(f'ok        {caminho}')
        return
    with urllib.request.urlopen(fontes.url_github(caminho), timeout=120) as resposta:
        dados = resposta.read()
    fontes.conferir(caminho, dados)
    destino.parent.mkdir(parents=True, exist_ok=True)
    destino.write_bytes(dados)
    print(f'baixado   {caminho}')


def gerar_jsonl():
    """Uma linha JSON por chunk, com os valores do CSV como texto."""
    csv.field_size_limit(1 << 30)
    texto = gzip.decompress((ROOT / CSV).read_bytes()).decode('utf-8')
    saida = io.StringIO()
    for linha in csv.DictReader(io.StringIO(texto, newline='')):
        saida.write(json.dumps(linha, ensure_ascii=False) + '\n')
    with gzip.GzipFile(ROOT / JSONL, 'wb', mtime=0) as arquivo:
        arquivo.write(saida.getvalue().encode('utf-8'))
    print(f'gerado    {JSONL}')


def main():
    print(f'BR-TaxQA-R v2.0 em {fontes.GITHUB_REPO}@{fontes.GITHUB_COMMIT[:7]}')
    for caminho in fontes.FONTES['arquivos']:
        obter(caminho)
    gerar_jsonl()


if __name__ == '__main__':
    main()
