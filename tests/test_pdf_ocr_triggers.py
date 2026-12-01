import io
import unittest
from unittest.mock import patch
from pypdf import PdfReader, PdfWriter
from pypdf.generic import DecodedStreamObject, NameObject
from document_acquisition import acquire_document
from test_document_acquisition import AcquisitionTests


class PdfOcrTriggerTests(unittest.TestCase):
    def decorated(self, text='Readable lesson', image=False):
        data = AcquisitionTests().pdf([(text, image)])
        reader = PdfReader(io.BytesIO(data))
        writer = PdfWriter()
        page = writer.add_page(reader.pages[0])
        stream = DecodedStreamObject()
        stream.set_data(page.get_contents().get_data() + b'\n0 0 m 100 100 l S\n10 10 50 50 re S\n20 20 30 30 re f\n')
        page[NameObject('/Contents')] = writer._add_object(stream)
        out = io.BytesIO(); writer.write(out)
        return out.getvalue()

    def test_readable_text_with_lines_and_boxes_does_not_run_ocr(self):
        with patch('document_acquisition.ocr_pdf') as ocr:
            document, report = acquire_document(self.decorated(), 'lesson.pdf')
        ocr.assert_not_called()
        self.assertIn('Readable lesson', document.blocks[0].text)
        self.assertEqual(report['ocr_units'], 0)
        self.assertIn('unresolved_visuals', report['units'][0]['reasons'])

    def test_image_still_runs_ocr_even_with_readable_text(self):
        with patch('document_acquisition.ocr_pdf', return_value='Image caption') as ocr:
            document, report = acquire_document(self.decorated(image=True), 'lesson.pdf')
        ocr.assert_called_once()
        self.assertIn('Image caption', document.blocks[0].text)
        self.assertEqual(report['ocr_units'], 1)

    def test_no_readable_text_still_attempts_recovery(self):
        with patch('document_acquisition.ocr_pdf', return_value='Recovered') as ocr:
            _, report = acquire_document(self.decorated(text=''), 'lesson.pdf')
        ocr.assert_called_once()
        self.assertEqual(report['ocr_units'], 1)
