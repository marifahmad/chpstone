from dotenv import load_dotenv
load_dotenv()

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import Chroma

db = Chroma(
    persist_directory="chroma_db",
    embedding_function=OpenAIEmbeddings()
)

print("Jumlah dokumen:", db._collection.count())
