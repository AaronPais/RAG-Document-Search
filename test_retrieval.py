from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# same model as the build
embeddings = HuggingFaceEmbeddings(
    model_name="BAAI/bge-small-en-v1.5",
    encode_kwargs={"normalize_embeddings": True},
)

db = FAISS.load_local(
    "faiss_index", embeddings, allow_dangerous_deserialization=True
)

while True:
    q = input("\nEnter a Question or type exit to stop\n")
    if q.strip().lower() == "exit":
        break
    for r in db.similarity_search(q, k=10):
        print("\n", r.metadata["fileName"])
        print(r.page_content[:300].replace("\n", " "))