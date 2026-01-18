import os
import glob
import json
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_openai import ChatOpenAI
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.pydantic_v1 import BaseModel, Field
from typing import List

from neo4j import GraphDatabase

# --- 1. Definisikan Skema Output yang Diinginkan ---
# Ini membantu LLM memberikan output JSON yang konsisten
class Node(BaseModel):
    id: str = Field(description="Nama atau ID unik untuk entitas.")
    type: str = Field(description="Jenis entitas (misal: Tokoh, Konsep, Karya, Lokasi, Aliran_Pemikiran).")

class Relationship(BaseModel):
    source: str = Field(description="ID node sumber.")
    target: str = Field(description="ID node target.")
    type: str = Field(description="Jenis hubungan (misal: MEMPENGARUHI, MENULIS, MENGKRITIK).")

class KnowledgeGraph(BaseModel):
    nodes: List[Node] = Field(description="Daftar semua entitas yang diekstrak.")
    relationships: List[Relationship] = Field(description="Daftar semua hubungan yang diekstrak.")

# --- 2. Fungsi untuk Memasukkan Data ke Neo4j ---
def ingest_to_neo4j(graph: KnowledgeGraph, driver):
    with driver.session() as session:
        for node in graph.nodes:
            # Menggunakan MERGE untuk menghindari duplikasi node
            session.run(
                "MERGE (n:`" + node.type + "` {id: $id})", 
                id=node.id
            )
        for rel in graph.relationships:
            # Mencari node sumber dan target, lalu membuat hubungan
            session.run(
                """
                MATCH (source {id: $source_id})
                MATCH (target {id: $target_id})
                MERGE (source)-[:`""" + rel.type + "`]->(target)",
                source_id=rel.source, 
                target_id=rel.target
            )
    print(f"✅ Berhasil memasukkan {len(graph.nodes)} node dan {len(graph.relationships)} hubungan.")

# --- 3. Fungsi Utama ---
def extract_and_ingest():
    # Load environment variables
    load_dotenv()
    uri = os.getenv("NEO4J_URI")
    user = os.getenv("NEO4J_USER")
    password = os.getenv("NEO4J_PASSWORD")
    
    # Inisialisasi driver Neo4j
    driver = GraphDatabase.driver(uri, auth=(user, password))
    
    # Hapus data lama (opsional, tapi disarankan untuk memulai dari awal)
    # print("Menghapus data lama dari Neo4j...")
    # with driver.session() as session:
        # session.run("MATCH (n) DETACH DELETE n")
    
    # Load Dokumen PDF (sama seperti di app.py)
    pdf_files = glob.glob("data/*.pdf")
    all_documents = [doc for pdf_path in pdf_files for doc in PyPDFLoader(pdf_path).load()]
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=100)
    docs_split = splitter.split_documents(all_documents)
    
    print(f"Total dokumen yang akan diproses: {len(docs_split)}")

    # Inisialisasi LLM. Gunakan model yang lebih kuat jika memungkinkan untuk hasil terbaik.
    # gpt-4o sangat direkomendasikan untuk tugas ekstraksi yang kompleks.
    llm = ChatOpenAI(model="gpt-4o", temperature=0)
    
    # Buat LLM yang terstruktur untuk output JSON
    structured_llm = llm.with_structured_output(KnowledgeGraph)
    
    # Buat Prompt Template
    prompt = ChatPromptTemplate.from_template("""
    Anda adalah seorang ahli dalam filsafat Islam dan seorang ahli basis data graf.
    Tugas Anda adalah membaca potongan teks berikut dan mengekstrak semua entitas dan hubungan yang relevan sesuai dengan skema yang diberikan.
    
    Skema:
    - Jenis Node yang diizinkan: Tokoh, Konsep, Karya, Lokasi, Aliran_Pemikiran
    - Jenis Hubungan yang diizinkan: MEMPENGARUHI, MENULIS, MENGKRITIK, BERASAL_DARI, BAGIAN_DARI
    
    Aturan:
    1. Ekstrak hanya informasi yang ada di dalam teks. Jangan berhalusinasi atau menambahkan informasi dari luar.
    2. Pastikan `source` dan `target` dalam hubungan cocok dengan `id` dari node yang diekstrak.
    3. Jika tidak ada entitas atau hubungan yang ditemukan dalam teks, kembalikan daftar kosong.
    
    Teks untuk dianalisis:
    ```{text_chunk}```
    """)
    
    # Buat Rantai Ekstraksi
    chain = prompt | structured_llm
    start_chunk = 1227
    
    # Proses setiap potongan dokumen
    for i, doc in enumerate(docs_split[start_chunk:], start=start_chunk):
        print(f"\n--- Memproses chunk {i+1}/{len(docs_split)} ---")
        try:
            graph_data = chain.invoke({"text_chunk": doc.page_content})
            if graph_data.nodes or graph_data.relationships:
                ingest_to_neo4j(graph_data, driver)
            else:
                print("Tidak ada entitas/hubungan yang ditemukan di chunk ini.")
        except Exception as e:
            print(f"❌ Terjadi kesalahan pada chunk {i+1}: {e}")
            
    # Tutup koneksi driver
    driver.close()
    print("\n🎉 Proses ekstraksi dan ingesti selesai!")

# --- Jalankan Proses ---
if __name__ == "__main__":
    extract_and_ingest()