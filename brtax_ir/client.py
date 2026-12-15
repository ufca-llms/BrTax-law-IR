"""Minimal JEV HTTP client; credentials never written to outputs."""
import json
import os
import time
import urllib.request
import urllib.error
API_URL = 'https://api.typesafe.ai/v1/systemone'


def carregar_env(path):
    if path.exists():
        for line in path.read_text().splitlines():
            line = line.strip()
            if not line or line.startswith('#') or '=' not in line:
                continue
            key, value = line.removeprefix('export ').split('=', 1)
            value = value.strip()
            if len(value) >= 2 and value[0] == value[-1] and value[0] in "\"'":
                value = value[1:-1]
            os.environ.setdefault(key.strip(), value)


def chamar(body, key, timeout, retries):
    request = urllib.request.Request(API_URL, data=json.dumps(body, ensure_ascii=False).encode(),
              headers={'Authorization': f'Bearer {key}', 'Content-Type': 'application/json'}, method='POST')
    for attempt in range(retries + 1):
        try:
            with urllib.request.urlopen(request, timeout=timeout) as response:
                return json.load(response)
        except urllib.error.HTTPError as error:
            # Não registra corpo de erro nem cabeçalhos com credenciais.
            if error.code not in {429, 500, 502, 503, 504} or attempt == retries:
                raise RuntimeError(f'JEV retornou HTTP {error.code}') from None
        except (urllib.error.URLError, TimeoutError):
            if attempt == retries:
                raise RuntimeError('Falha de rede/timeout ao consultar JEV') from None
        time.sleep(min(2 ** attempt, 8))
