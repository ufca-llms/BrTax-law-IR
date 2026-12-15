import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
import xml.etree.ElementTree as ET
from brtax.data.gerar_dataset_artigos import NS, texto_artigo, continuacao, hash_text, texto


class ArticleRepairTest(unittest.TestCase):
    def fixture(self, chapter=False):
        root = ET.Element(NS+'Articulacao')
        parent=ET.SubElement(root,NS+'Capitulo') if chapter else root
        article = ET.SubElement(parent, NS+'Artigo', id='art26')
        ET.SubElement(article, NS+'p').text='Introdução:'
        for i in range(4):ET.SubElement(root, NS+'p').text=f'Continuação {i}'
        paragraph=ET.SubElement(root,NS+'Paragrafo',id='par1')
        ET.SubElement(paragraph,NS+'p').text='Parágrafo recuperado'
        other=ET.SubElement(root,NS+'Artigo',id='art27')
        ET.SubElement(other,NS+'p').text='Outro artigo'
        return root,article,{c:p for p in root.iter() for c in p}

    def rule(self, a, parents):
        blocks=continuacao(a,parents);extra=[l for b in blocks for l in texto(b)]
        return {'before_sha256':hash_text(texto(a)),'continuation_sha256':hash_text(extra),
                'block_count':len(blocks),'line_count':len(extra)}

    def test_recupera_apos_capitulo_sem_absorver_artigo_seguinte(self):
        _,a,parents=self.fixture(True)
        with tempfile.TemporaryDirectory() as tmp,patch('brtax.data.gerar_dataset_artigos.ROOT',Path(tmp)):
            Path(tmp,'config').mkdir();Path(tmp,'config/ajustes_extracao.json').write_text(json.dumps({'fonte.xml#art26':self.rule(a,parents)}))
            text,recovered=texto_artigo(a,parents,'fonte.xml')
            self.assertEqual(len(recovered),5)
            self.assertIn('Parágrafo recuperado',text)
            self.assertNotIn('Outro artigo',text)

    def test_nao_aplica_sem_regra_auditada(self):
        _,a,parents=self.fixture()
        text,recovered=texto_artigo(a,parents,'nao_auditado.xml')
        self.assertEqual(recovered,[])
        self.assertNotIn('Continuação',text)

    def test_estrutura_alterada_exige_revisao(self):
        _,a,parents=self.fixture()
        rule=self.rule(a,parents)
        a.find(NS+'p').text='Texto mudou:'
        with tempfile.TemporaryDirectory() as tmp,patch('brtax.data.gerar_dataset_artigos.ROOT',Path(tmp)):
            Path(tmp,'config').mkdir();Path(tmp,'config/ajustes_extracao.json').write_text(json.dumps({'fonte.xml#art26':rule}))
            with self.assertRaises(ValueError):texto_artigo(a,parents,'fonte.xml')


if __name__ == '__main__':unittest.main()
