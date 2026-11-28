import threading
from contextlib import asynccontextmanager
from pathlib import Path

import torch
from fastapi import FastAPI
from pydantic import BaseModel, Field
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline, ChatHuggingFace
from langchain_community.vectorstores import FAISS
from fastapi import HTTPException



BASE_DIR = Path(__file__).resolve().parent
state = {}
llm_lock = threading.Lock()


@asynccontextmanager
async def lifespan(app: FastAPI):
    torch.set_num_threads(4)

    embeddings = HuggingFaceEmbeddings(
        model_name="BAAI/bge-small-en-v1.5",
        encode_kwargs={"normalize_embeddings": True},
    )
    state["db"] = FAISS.load_local(
        str(BASE_DIR / "faiss_index"), embeddings, allow_dangerous_deserialization=True
    )

    pipe_llm = HuggingFacePipeline.from_model_id(
        model_id="Qwen/Qwen2.5-0.5B-Instruct",
        task="text-generation",
        model_kwargs={"dtype":torch.float32},
        pipeline_kwargs={"max_new_tokens": 120, "do_sample": False, "return_full_text": False},
    )
    state["llm"] = ChatHuggingFace(llm=pipe_llm)
    yield
    state.clear()


app = FastAPI(lifespan=lifespan)


class Question(BaseModel):
    question: str = Field(min_length=3, max_length=500)
    k: int = Field(default=3, ge=1, le=8)


class Answer(BaseModel):
    answer: str
    filenames: list[str]
    sources: list[str]



@app.post("/FindMyDocument", response_model=Answer)
def ask(body: Question):
    results = state["db"].similarity_search(body.question, k=body.k)

    context = "\n\n".join(
        f"[Source: {r.metadata['fileName']}]\n{r.page_content}" for r in results
    )
    prompt = f"""Answer the question using only the context below.
If the answer is not in the context, say "I don't know based on the documents."
Answer in 2 to 3 sentences.

Context:
{context}

Question: {body.question}
Answer:"""

    with llm_lock:
        answer = state["llm"].invoke(prompt).content.strip()
    if answer=="I don't know based on the documents.":
        return "I don't know based on the documents."        
    files,filepath=set(),set()
    for r in results:
        files.add(r.metadata["fileName"])
        filepath.add(r.metadata["path"])
    return Answer(answer=answer,filenames=files,sources=filepath)



"""
Now I am doing Summarization of the documents endpoint. If you remember the DataExtraction.py code generates a json containing 
the data of each files as 
    {
    "fileName": ....,
    "path": .....,
    "Content":.....
    }
so using this the LLm can find and Summarize the files.
"""


import json
import os
from typing import Literal
from fastapi import HTTPException
from langchain_text_splitters import RecursiveCharacterTextSplitter

ALLOWED_DIR = (BASE_DIR / "Data").resolve()     # only files under here can be read
WHOLE_LIMIT = 100000                              # characters sent in a single call
splitter = RecursiveCharacterTextSplitter(chunk_size=3000, chunk_overlap=200)


class SummarizeRequest(BaseModel):
    path: str = Field(min_length=3, max_length=500)
    mode: Literal["auto", "whole", "chunks"] = "auto"
    max_pieces: int = Field(default=6, ge=2, le=20)


class SummaryResponse(BaseModel):
    path: str
    mode_used: str
    coverage: str
    summary: str



def norm(p):
    return os.path.normpath(p).lower()      # "./Data\000\000029.pdf" and "Data/000/000029.pdf" match

with open(BASE_DIR / "documents.json", encoding="utf-8") as f:
    data = json.load(f)

state["by_path"] = {norm(d["path"]): d for d in data}
state["by_name"] = {d["fileName"].lower(): d for d in data}

class SummarizeRequest(BaseModel):
    file: str = Field(min_length=3, max_length=500)   # a file name or a path from documents.json
    mode: Literal["auto", "whole", "chunks"] = "auto"
    max_pieces: int = Field(default=6, ge=2, le=20)


@app.post("/summarize", response_model=SummaryResponse)
def summarize(body: SummarizeRequest):
    doc = state["by_path"].get(norm(body.file)) or state["by_name"].get(body.file.strip().lower())
    if not doc:
        raise HTTPException(404, "File not found in documents.json")

    text = doc["Content"]
    mode = body.mode
    if mode == "auto":
        mode = "whole" if len(text) <= WHOLE_LIMIT else "chunks"

    if mode == "whole":
        used_text = text
        summary = state["llm"].invoke(
            "Summarize the document below in a paragraph. Use only the text.\n\n"
            f"Document:\n{used_text}\n\nSummary:"
        ).content.strip()
        coverage = "whole file" if len(text) <= WHOLE_LIMIT else f"first {WHOLE_LIMIT} of {len(text)} characters"
    else:
        pieces = splitter.split_text(text)
        total = len(pieces)
        if total > body.max_pieces:     # sample evenly across the file
            idx = [round(i * (total - 1) / (body.max_pieces - 1)) for i in range(body.max_pieces)]
            pieces = [pieces[i] for i in idx]
        notes = [
            state["llm"].invoke(f"Summarize this excerpt in a small paragraph.\n\nExcerpt:\n{pc}\n\nSummary:").content.strip()
            for pc in pieces
        ]
        summary = state["llm"].invoke(
            "Combine these notes into one paragraph summary of the document.\n\n"
            + "\n".join(notes) + "\n\nSummary:"
        ).content.strip()
        coverage = f"{len(pieces)} of {total} sections"

    return SummaryResponse(path=doc["path"], mode_used=mode, coverage=coverage, summary=summary)
