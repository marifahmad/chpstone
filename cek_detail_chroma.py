from dotenv import load_dotenv
load_dotenv()

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

db = Chroma(
    persist_directory="chroma_db",
    embedding_function=OpenAIEmbeddings()
)

print("Jumlah dokumen:", db._collection.count())

data = db._collection.get(include=["documents", "metadatas"])

for i, (doc, meta) in enumerate(zip(data["documents"], data["metadatas"]), 1):
    print("="*40)
    print(f"Chunk {i}")
    print("ID:", meta.get("id"))
    print("Panjang teks:", len(doc))
    print("Preview:", doc[:300])
