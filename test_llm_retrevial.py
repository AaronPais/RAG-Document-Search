from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline, ChatHuggingFace
from langchain_community.vectorstores import FAISS
import torch
# Librarian
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    encode_kwargs={"normalize_embeddings": True},
)
db = FAISS.load_local(
    "faiss_index", embeddings, allow_dangerous_deserialization=True
)

# Writer
pipe_llm = HuggingFacePipeline.from_model_id(
    model_id="Qwen/Qwen2.5-0.5B-Instruct",
    task="text-generation",
    model_kwargs={"torch_dtype": torch.float32},
    pipeline_kwargs={
        "max_new_tokens": 256,
        "temperature": 0.1,
        "do_sample": False,
        "return_full_text": False,
    },
)
llm = ChatHuggingFace(llm=pipe_llm)


def ask(question, k=3):
    results = db.similarity_search(question, k=k)

    context = "\n\n".join(
        f"[Source: {r.metadata['fileName']}]\n{r.page_content}" for r in results
    )

    prompt = f"""Answer the question using only the context below.
If the answer is not in the context, say "I don't know based on the documents."

Context:
{context}

Question: {question}
Answer:"""

    answer = llm.invoke(prompt).content
    sources = sorted({r.metadata["path"] for r in results})
    return answer, sources

import time

def ask(question, k=3):
    t0 = time.time()
    results = db.similarity_search(question, k=k)
    t1 = time.time()

    context = "\n\n".join(
        f"[Source: {r.metadata['fileName']}]\n{r.page_content}" for r in results
    )
    prompt = f"""Answer the question using only the context below.
If the answer is not in the context, say "I don't know based on the documents."
Answer in 2 to 3 sentences.

Context:
{context}

Question: {question}
Answer:"""

    answer = llm.invoke(prompt).content
    t2 = time.time()

    print(f"search: {t1 - t0:.1f}s | LLM: {t2 - t1:.1f}s")
    return answer, sorted({r.metadata["path"] for r in results})

















while True:
    q = input("\nAsk a question or type 'exit':\n ")
    if q.strip().lower() == "exit":
        break
    answer, sources = ask(q)
    print("\nAnswer:", answer)
    print("Sources:", sources)