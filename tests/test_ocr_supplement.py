import unittest
from document_acquisition import _supplement


class SupplementTests(unittest.TestCase):
    def test_wrapped_passage_and_ligatures_are_not_added_again(self):
        digital = 'Il significato della ﬁgura viene spiegato\nnel testo con tutti i dettagli necessari.'
        recovered = 'Il significato della figura viene spiegato nel testo con tutti i dettagli necessari.\nNuova didascalia'
        self.assertEqual(_supplement(digital, recovered), digital+'\nNuova didascalia')

    def test_numbers_negations_formulas_and_punctuation_are_not_equated(self):
        for a,b in [('12 mesi','18 mesi'), ('è ammesso','non è ammesso'), ('x²','x2'), ('1,5','15'), ('a < b','a > b')]:
            digital = 'Questo passaggio descrive il valore '+a+' nel contesto della lezione.'
            recovered = digital.replace(a,b)
            self.assertIn(recovered, _supplement(digital,recovered))

    def test_short_table_values_are_not_deleted_as_substrings(self):
        digital = 'Il valore 12 mesi compare nel testo di questa pagina.'
        self.assertIn('\n12 mesi', _supplement(digital, '12 mesi'))

    def test_scanned_page_and_new_visual_content_are_retained(self):
        recovered = 'Titolo\nA | 12\nB | 18\nConclusione'
        self.assertEqual(_supplement('',recovered),recovered)
        self.assertEqual(_supplement('Testo digitale',recovered),'Testo digitale\n'+recovered)

    def test_damaged_text_is_not_fuzzily_replaced(self):
        old = 'Gli a 9 sono compiu= dal PM durante le indagini preliminari.'
        new = 'Gli atti sono compiuti dal PM durante le indagini preliminari.'
        self.assertEqual(_supplement(old,new), old+'\n'+new)

    def test_whole_page_formatting_only_and_word_boundaries(self):
        self.assertEqual(_supplement('Una frase\ncon spazi.', 'Una  frase con spazi.'), 'Una frase\ncon spazi.')
        recovered = 'Questa lunga frase contiene sei parole importanti'
        digital = recovered+'ssime'
        self.assertIn('\n'+recovered, _supplement(digital,recovered))
