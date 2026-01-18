import os
from dotenv import load_dotenv
from pathlib import Path

from langchain_community.document_loaders import (
    TextLoader,
    PyPDFLoader
)
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

# ===============================
# 1️⃣ Load ENV
# ===============================
load_dotenv()

if not os.getenv("OPENAI_API_KEY"):
    raise ValueError("❌ OPENAI_API_KEY tidak ditemukan di .env")

# ===============================
# 2️⃣ Load Dokumen
# ===============================
DATA_DIR = Path("data")
if not DATA_DIR.exists():
    raise ValueError("❌ Folder 'data/' tidak ditemukan")

documents = []

for file in DATA_DIR.glob("*"):
    if file.suffix.lower() == ".txt":
        documents.extend(TextLoader(str(file), encoding="utf-8").load())
    elif file.suffix.lower() == ".pdf":
        documents.extend(PyPDFLoader(str(file)).load())

print(f"📄 Jumlah dokumen asli: {len(documents)}")

if not documents:
    raise ValueError("❌ Tidak ada dokumen yang berhasil diload")

# ===============================
# 3️⃣ Chunking (WAJIB)
# ===============================
splitter = RecursiveCharacterTextSplitter(
    chunk_size=600,
    chunk_overlap=100
)

chunks = splitter.split_documents(documents)
print(f"🧩 Jumlah chunk setelah split: {len(chunks)}")

# ===============================
# 4️⃣ Tambahkan Metadata ID (WAJIB)
# ===============================
for i, chunk in enumerate(chunks):
    chunk.metadata["id"] = f"chunk_{i+1}"

# ===============================
# 5️⃣ Ingest ke Chroma (PERSIST)
# ===============================
embedding = OpenAIEmbeddings()

db = Chroma(
    persist_directory="chroma_db",
    embedding_function=embedding
)

db.add_documents(chunks)
db.persist()

print("✅ INGEST SELESAI")
print("📦 Total chunk di Chroma:", db._collection.count())
