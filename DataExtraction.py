import os
import json
import logging
import subprocess
import tempfile
import warnings

import fitz  # PyMuPDF
from pypdf import PdfReader
from bs4 import BeautifulSoup, XMLParsedAsHTMLWarning

warnings.filterwarnings("ignore", category=XMLParsedAsHTMLWarning)
logging.getLogger("pypdf").setLevel(logging.ERROR)

folder = r"Data"                                               # check this path
output_file = "documents.json"
failed_file = "failed_files.json"
SOFFICE = r"C:\Program Files\LibreOffice\program\soffice.exe"  # check this path

wanted = (".txt", ".html", ".xml", ".log", ".pdf", ".doc", ".rtf", ".ppt", ".xls", ".csv")


def read_text(path):
    with open(path, "r", encoding="utf-8", errors="ignore") as f:
        return f.read()


def read_pdf(path):
    try:
        reader = PdfReader(path)
        return "\n".join((page.extract_text() or "") for page in reader.pages)
    except Exception:
        # fallback for PDFs pypdf can't handle
        doc = fitz.open(path)
        return "\n".join(page.get_text() for page in doc)


def libreoffice_convert(path, target):
    tmp = tempfile.TemporaryDirectory()
    subprocess.run(
        [SOFFICE, "--headless", "--convert-to", target, "--outdir", tmp.name, path],
        check=True, capture_output=True, timeout=120,
    )
    out_name = os.listdir(tmp.name)[0]
    return tmp, os.path.join(tmp.name, out_name)


def extract(path):
    name = path.lower()

    if name.endswith((".txt", ".log", ".csv")):
        return read_text(path)

    if name.endswith((".html", ".xml")):
        return BeautifulSoup(read_text(path), "html.parser").get_text(separator="\n")

    if name.endswith(".pdf"):
        return read_pdf(path)

    if name.endswith((".doc", ".rtf")):
        tmp, out = libreoffice_convert(path, "txt:Text")
        text = read_text(out)
        tmp.cleanup()
        return text

    if name.endswith(".xls"):
        tmp, out = libreoffice_convert(path, "csv")
        text = read_text(out)
        tmp.cleanup()
        return text

    if name.endswith(".ppt"):
        tmp, out = libreoffice_convert(path, "pdf")
        text = read_pdf(out)
        tmp.cleanup()
        return text

    return ""


records = []
failed = []
count = 0

for root, dirs, files in os.walk(folder):
    for name in files:
        if not name.lower().endswith(wanted):
            continue

        count += 1
        full_path = os.path.join(root, name)
        print(f"[{count}] Processing: {full_path}", flush=True)
        print(os.path.abspath(full_path))
        try:
            content = extract(full_path)
        except Exception as e:
            print(f"    FAILED: {e}", flush=True)
            failed.append({"fileName": name, "path": full_path, "error": str(e)})
            continue

        if content.strip():
            records.append({"fileName": name, "path": full_path, "Content": content})
            print(f"    OK ({len(content)} chars)", flush=True)
        else:
            failed.append({"fileName": name, "path": full_path, "error": "empty content"})
            print("    EMPTY (no text found)", flush=True)

with open(output_file, "w", encoding="utf-8") as f:
    json.dump(records, f, ensure_ascii=False, indent=2)

with open(failed_file, "w", encoding="utf-8") as f:
    json.dump(failed, f, ensure_ascii=False, indent=2)

print(f"Saved {len(records)} records to {output_file}")
print(f"Saved {len(failed)} failed files to {failed_file}")
