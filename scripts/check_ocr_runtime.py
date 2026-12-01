"""Offline deployment check. No app import, database access or API calls."""
import json
import shutil
import subprocess


def check():
    paths = {name: shutil.which(name) for name in ('tesseract', 'pdftoppm', 'pdfinfo')}
    missing = [name for name, path in paths.items() if not path]
    if missing:
        raise RuntimeError('Missing OCR runtime tools: ' + ', '.join(missing))
    import pytesseract
    import pdf2image  # Verify the Python wrapper is installed as well.
    version = str(pytesseract.get_tesseract_version())
    if 'eng' not in pytesseract.get_languages(config=''):
        raise RuntimeError('Missing default Tesseract language data: eng')
    for name in ('pdftoppm', 'pdfinfo'):
        subprocess.run([paths[name], '-v'], capture_output=True, check=True, timeout=10)
    print('OCR_RUNTIME_READY ' + json.dumps({'tesseract_version': version, 'tools': paths}))


if __name__ == '__main__':
    check()
