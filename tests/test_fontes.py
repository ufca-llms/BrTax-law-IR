import unittest

from brtax import fontes


class PinnedSourcesTest(unittest.TestCase):
    def test_versao_fixada(self):
        self.assertEqual(len(fontes.GITHUB_COMMIT), 40)
        self.assertEqual(len(fontes.HF_REVISION), 40)
        self.assertIn(fontes.GITHUB_COMMIT, fontes.url_github('lexml/articulados/a b.xml'))
        self.assertTrue(fontes.url_github('lexml/articulados/a b.xml').endswith('/a%20b.xml'))
        self.assertTrue(fontes.FONTES['xmls'])

    def test_conferir(self):
        caminho = 'dataset/questions.jsonl'
        with self.assertRaisesRegex(ValueError, 'difere da versão fixada'):
            fontes.conferir(caminho, b'outro conteudo')
        with self.assertRaisesRegex(ValueError, 'não pertence'):
            fontes.conferir('lexml/articulados/inexistente.xml', b'')

    def test_fixar_links(self):
        texto = ('https://huggingface.co/datasets/eduseiti/BR-TaxQA-R e '
                 'https://huggingface.co/datasets/eduseiti/BR-TaxQA-R-RAG-eval e '
                 'https://github.com/eduseiti/br-taxqa-r_v2.0 . EduSeiti, BR-TaxQA-R v2.0')
        fixado = fontes.fixar_links(texto)
        self.assertIn(fontes.HF_TREE + ' e', fixado)
        self.assertIn('BR-TaxQA-R-RAG-eval e', fixado)
        self.assertIn(fontes.GITHUB_TREE + ' .', fixado)
        self.assertIn(f'v2.0 [GitHub {fontes.GITHUB_COMMIT[:7]}, HF {fontes.HF_REVISION[:7]}]', fixado)


if __name__ == '__main__':
    unittest.main()
