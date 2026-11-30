# RAG-Document-Search (LangChain + Hugging Face + FAISS + FastAPI)

A small Retrieval-Augmented Generation (RAG) project that runs fully on a laptop CPU. It extracts text from a folder of mixed document types, builds a vector index, and serves two FastAPI endpoints: one for question answering with sources and one for summarizing a document.

> This is a proof of concept built and tested on a small sample (about 57 documents). See [Known limitations](#known-limitations) before relying on it.

## How it works

The project has two separate halves that meet only through saved files.

**Ingestion (offline, run when the data changes)**

1. Scan the data folder and extract text from each supported file (`documents.json`; failures go to `failed_files.json`).
2. Split the text into chunks (800 characters, 100 overlap).
3. Embed each chunk with `BAAI/bge-small-en-v1.5`.
4. Store the vectors in a FAISS index (`faiss_index/`).

**Query API (online)**

1. Embed the question with the same embedding model.
2. FAISS returns the closest chunks.
3. A small instruct model (`Qwen/Qwen2.5-0.5B-Instruct`, run through `transformers`) answers using only those chunks.
4. The response includes the source file paths.

## Requirements

- Windows (the paths below assume Windows; Linux and macOS work with small changes)
- **Python 3.12.** Newer versions (for example 3.14) may not have prebuilt wheels for some packages.
- **LibreOffice** (see the next section)
- About 6 GB of free RAM is a comfortable minimum for the models used here

## LibreOffice (required for legacy Office formats)

LibreOffice is used **only during text extraction**, to convert formats that Python libraries can't read directly:

| File type | How it is read |
|---|---|
| `.txt`, `.log`, `.csv` | Read directly as text |
| `.html`, `.xml` | Parsed with BeautifulSoup |
| `.pdf` | `pypdf`, with PyMuPDF as a fallback |
| `.doc`, `.rtf` | Converted to text by LibreOffice |
| `.xls` | Converted to CSV by LibreOffice (first sheet only) |
| `.ppt` | Converted to PDF by LibreOffice, then read as a PDF |

If you only have `.txt`, `.html`, `.xml`, `.log`, `.csv` and `.pdf` files, LibreOffice is not needed.

**Setup**

1. Install LibreOffice from [libreoffice.org](https://www.libreoffice.org/download/download/).
2. Set the path to `soffice.exe` in `DataExtraction.py` (and in the ingestion script if it has its own copy):

   ```python
   SOFFICE = r"C:\Program Files\LibreOffice\program\soffice.exe"
   ```

   On Linux or macOS, use `soffice` (or the full path to it).

**How it is called**

Each conversion runs LibreOffice in headless mode, with its own temporary profile folder:

```
soffice -env:UserInstallation=file:///<temp>/profile --headless --convert-to <format> --outdir <temp>/out <file>
```

**Troubleshooting**

- **"LibreOffice produced no output" errors:** close any open LibreOffice window and end leftover `soffice.exe` / `soffice.bin` processes in Task Manager, then retry.
- **Fails in one folder but works in another:** a very long path, special characters, or a cloud-synced folder (OneDrive) can break the conversion. Keep the project in a short, plain local folder such as `C:\rag`.
- **Slow extraction:** each `.doc`, `.rtf`, `.xls` or `.ppt` file takes a few seconds to convert.
- **Empty output:** scanned PDFs and images contain no text layer and need OCR (for example Tesseract). They are listed in `failed_files.json` as `empty content`.

## Setup

```bash
py -3.12 -m venv rag-env
rag-env\Scripts\activate
pip install fastapi uvicorn pypdf pymupdf beautifulsoup4 fonttools
pip install langchain-core langchain-text-splitters langchain-community langchain-huggingface
pip install faiss-cpu sentence-transformers transformers torch accelerate huggingface_hub
```

Models download automatically from Hugging Face on first use.

## Project layout
```
DataExtraction.py         extract text from ./Data -> documents.json, failed_files.json
creating_vector_db.py    chunk + embed documents.json -> faiss_index/
main.py           FastAPI app
requirements.txt
README.md
```

## Usage

**1. Put your documents in `./Data`** (any folder structure).

**2. Extract text**

```bash
python DataExtraction.py
```

Produces `documents.json` (records with `fileName`, `path`, `Content`) and `failed_files.json` (files that failed or had no text).

**3. Build the index**

```bash
python creating_vector_db.py
```

Produces the `faiss_index/` folder. This is the slow step. Test on a small sample first, because nothing is saved until the build finishes. Use the same embedding model later when answering questions, and rebuild the index if you change the embedding model or the chunk settings.

**4. Start the API** (from the project folder)

```bash
uvicorn main:app --reload --port 8000
```

Startup is slow because both models load once. Run a single worker, because each extra worker loads its own copy of the models. Add `--reload` only while editing code that does not need the models.

Interactive docs are at `http://localhost:8000/docs`.

## API

**`POST /ask`** answers a question from the indexed documents.

```json
{ "question": "How often must a radio license be renewed?", "k": 3 }
```

Response:

```json
{ "answer": "...", "sources": ["./Data\\000\\000029.pdf"] }
```

If the answer is not in the retrieved text, the model is instructed to say it doesn't know.

**`POST /summarize`** summarizes one document taken from `documents.json`.

```json
{ "file": "000029.pdf", "mode": "auto", "max_pieces": 6 }
```

- `file`: a file name or a path as stored in `documents.json`
- `mode`: `whole` (one call on the text), `chunks` (summarize sections, then combine) or `auto`
- `max_pieces`: how many sections to summarize in `chunks` mode (2 to 20)

The response includes `mode_used` and `coverage`. **Check `coverage`**: for long files it can show that only some of the sections were read (for example `6 of 36 sections`).

## Known limitations

- **Slow generation on CPU.** Answers take tens of seconds. The model must be loaded in float32 because bfloat16 was dramatically slower on the CPU used for testing.
- **One request at a time.** A lock serializes calls to the model, so this is not built for concurrent traffic.
- **Summaries can be partial.** Long documents may be sampled, not read completely. Always check `coverage`.
- **Small models.** A 0.5B model can miss details or occasionally ignore the "answer only from context" instruction. Spot-check answers against the sources.
- **Scanned PDFs and images** have no extracted text and are not indexed.
- **Index scope.** `/ask` can only answer from files that were chunked and embedded into `faiss_index/`.
- **Model licenses.** Check the license on each model card before any commercial use.

## Next steps

- OCR for the files listed in `failed_files.json`
- Incremental indexing so new or changed files don't need a full rebuild
- Retrieval quality checks with a fixed set of test questions
- Score cutoff so out-of-scope questions return "not found" before the model is called
- Background-job summarization for full-document coverage, or a hosted long-context model
- A real vector store (for example OpenSearch) and hybrid keyword + vector search for larger data

## Data

The sample documents come from the GovDocs1 corpus. They are not included in this repository; download them separately.
