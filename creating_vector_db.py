import json
from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
import torch
import os
from langchain_community.vectorstores import FAISS


# Step 1: load
with open("documents.json", encoding="utf-8") as f:
    data = json.load(f)

#List of each files as document with metaData as dictionary
docs = [
    Document(
        page_content=item["Content"],
        metadata={"fileName": item["fileName"], "path": item["path"]},
    )
    for item in data
]
print("Documents:", len(docs))

# Step 2: chunk
splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
chunks = splitter.split_documents(docs)
print("Chunks:", len(chunks))

# Look at one chunk
print(chunks[0].metadata)
print(chunks[0].page_content[:500])



from langchain_huggingface import HuggingFaceEmbeddings

embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    model_kwargs={"model_kwargs": {"dtype": torch.float32}},
    encode_kwargs={"normalize_embeddings": True},
    show_progress=True,
)
print("Embeddings completed")
# from langchain_core.vectorstores import InMemoryVectorStore

# vector_store = InMemoryVectorStore(embeddings)


# vector_store.add_documents(documents=chunks)
# print(f"Indexed {len(chunks)} chunks.")

# vector_store.dump("vector_store.json")



#using Meta FASII


INDEX_DIR = "faiss_index"

if os.path.exists(INDEX_DIR):
    vector_store = FAISS.load_local(INDEX_DIR, embeddings, allow_dangerous_deserialization=True)
    print("Loaded saved index")
else:
    vector_store = FAISS.from_documents(chunks, embeddings)
    vector_store.save_local(INDEX_DIR)
    print(f"Indexed {len(chunks)} chunks and saved to {INDEX_DIR}")





    