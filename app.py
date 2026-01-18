import streamlit as st
import os
import time
import csv
from datetime import datetime
from dotenv import load_dotenv
from langchain_openai import ChatOpenAI, OpenAIEmbeddings
from langchain_community.vectorstores import Chroma
from neo4j import GraphDatabase
from pyvis.network import Network
import streamlit.components.v1 as components
import logging
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
import numpy as np

# ===============================
# Konfigurasi Logging & Ambang Batas
# ===============================
logging.basicConfig(level=logging.INFO, format='%(asctime)s - %(levelname)s - %(message)s')
RELEVANCE_THRESHOLD = 0.70
SIMILARITY_LOG = "similarity_log.csv"
ANSWER_LOG = "answer_log.csv"
RAGAS_LOG = "ragas_full_log.csv"

# ===============================
# 0️⃣ Fungsi Perbaikan CSV Aman
# ===============================
def fix_ragas_csv_safe(path=RAGAS_LOG):
    if not os.path.exists(path):
        return
    rows = []
    with open(path, "r", encoding="utf-8") as f:
        reader = csv.reader(f, quoting=csv.QUOTE_ALL)
        for row in reader:
            rows.append(row)

    if not rows:
        return

    header = rows[0][:8]
    fixed_rows = [header]
    for row in rows[1:]:
        if len(row) < 8:
            row += [""]*(8 - len(row))
        elif len(row) > 8:
            row = row[:7] + [','.join(row[7:])]
        fixed_rows.append(row)

    with open(path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        writer.writerows(fixed_rows)
    logging.info(f"✅ CSV {path} telah diperbaiki dengan aman.")

# Jalankan perbaikan CSV sebelum membaca
fix_ragas_csv_safe()

# ===============================
# 1️⃣ Inisialisasi Sistem
# ===============================
@st.cache_resource
def initialize_system():
    load_dotenv()
    openai_api_key = os.getenv("OPENAI_API_KEY")
    neo4j_uri = os.getenv("NEO4J_URI")
    neo4j_user = os.getenv("NEO4J_USER")
    neo4j_password = os.getenv("NEO4J_PASSWORD")

    if not all([openai_api_key, neo4j_uri, neo4j_user, neo4j_password]):
        st.error("❌ Pastikan semua API key & Neo4j credentials sudah diatur di .env")
        return None, None, None, None

    llm = ChatOpenAI(model="gpt-4o-mini", temperature=0)
    embedding_fn = OpenAIEmbeddings()
    
    db = None
    if os.path.exists("chroma_db"):
        db = Chroma(persist_directory="chroma_db", embedding_function=embedding_fn)
        logging.info("✅ Koneksi ke ChromaDB berhasil.")
    else:
        st.warning("Direktori 'chroma_db' tidak ditemukan.")
    
    driver = None
    try:
        driver = GraphDatabase.driver(neo4j_uri, auth=(neo4j_user, neo4j_password))
        driver.verify_connectivity()
        logging.info("✅ Koneksi ke Neo4j berhasil.")
    except Exception as e:
        logging.error(f"Koneksi ke Neo4j gagal: {e}")
        st.error(f"Koneksi ke Neo4j gagal: {e}")

    return llm, db, driver, embedding_fn

llm, db, driver, embedding_fn = initialize_system()
if not all([llm, db, driver, embedding_fn]):
    st.stop()

# ===============================
# 2️⃣ Logging Helper
# ===============================
def log_similarity_to_csv(query, top_chunks, mode):
    file_exists = os.path.isfile(SIMILARITY_LOG)
    with open(SIMILARITY_LOG, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        if not file_exists:
            writer.writerow(["timestamp", "mode", "query", "chunk_id", "similarity", "text_preview"])
        for chunk in top_chunks:
            writer.writerow([
                datetime.now().isoformat(),
                mode,
                query,
                chunk["id"],
                f"{chunk['similarity']:.4f}",
                chunk["text"][:100].replace("\n", " ")
            ])

def log_answer(query, answer, mode, response_time):
    file_exists = os.path.isfile(ANSWER_LOG)
    with open(ANSWER_LOG, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        if not file_exists:
            writer.writerow(["timestamp", "mode", "query", "response_time", "answer"])
        writer.writerow([
            datetime.now().isoformat(),
            mode,
            query,
            f"{response_time:.2f}",
            answer.replace("\n", " ")[:300]
        ])

def log_ragas_full(query, mode, metrics):
    file_exists = os.path.isfile(RAGAS_LOG)
    with open(RAGAS_LOG, mode='a', newline='', encoding='utf-8') as f:
        writer = csv.writer(f, quoting=csv.QUOTE_ALL)
        if not file_exists:
            writer.writerow(["timestamp", "mode", "query", "R", "A", "G", "AS", "RAGAS"])
        writer.writerow([
            datetime.now().isoformat(),
            mode,
            query,
            metrics["R"],
            metrics["A"],
            metrics["G"],
            metrics["AS"],
            metrics["RAGAS"]
        ])

# ===============================
# 3️⃣ Fungsi RAGAS
# ===============================
def compute_retrieval_score(top_chunks):
    return np.mean([c["similarity"] for c in top_chunks]) if top_chunks else 0.0

def compute_answer_quality(llm_answer, reference_texts, embedding_fn):
    if not reference_texts:
        return 0.0
    ans_emb = embedding_fn.embed_query(llm_answer)
    ref_embs = [embedding_fn.embed_query(txt) for txt in reference_texts]
    sims = [cosine_similarity([ans_emb], [r])[0][0] for r in ref_embs]
    return float(np.mean(sims))

def compute_generation_score(llm_answer):
    words = llm_answer.split()
    if len(words) < 3:
        return 0.0
    elif len(words) > 200:
        return 0.9
    else:
        return min(1.0, len(words)/200)

def compute_alignment_score(llm_answer, reference_texts, embedding_fn):
    if not reference_texts:
        return 0.0
    ans_emb = embedding_fn.embed_query(llm_answer)
    ref_embs = [embedding_fn.embed_query(txt) for txt in reference_texts]
    sims = [cosine_similarity([ans_emb], [r])[0][0] for r in ref_embs]
    return float(max(sims))

def evaluate_ragas_full(top_chunks, llm_answer, embedding_fn):
    reference_texts = [c["text"] for c in top_chunks]
    R = compute_retrieval_score(top_chunks)
    A = compute_answer_quality(llm_answer, reference_texts, embedding_fn)
    G = compute_generation_score(llm_answer)
    AS = compute_alignment_score(llm_answer, reference_texts, embedding_fn)
    RAGAS = (R + A + G + AS)/4
    return {"R": R, "A": A, "G": G, "AS": AS, "RAGAS": RAGAS}

# ===============================
# 4️⃣ Fungsi pencarian & Neo4j sama seperti sebelumnya
# ===============================
def query_chroma(query, k=5):
    if db is None:
        return []
    results = db.similarity_search_with_score(query, k=k)
    top_chunks = []
    for i, (doc, distance) in enumerate(results, 1):
        similarity = 1 - distance
        chunk_id = doc.metadata.get("id", f"chunk_{i}")
        chunk_text = doc.page_content.strip()
        top_chunks.append({"id": chunk_id, "text": chunk_text, "similarity": similarity})
    return top_chunks

def query_neo4j_edges(chunk_ids):
    if driver is None or not chunk_ids:
        return []
    cypher = """
    MATCH (c:Chunk)-[r:NEXT]->(next:Chunk)
    WHERE c.id IN $chunk_ids OR next.id IN $chunk_ids
    RETURN c.id AS from_id, c.text AS from_text, next.id AS to_id, next.text AS to_text
    """
    try:
        with driver.session() as session:
            edges = [dict(r) for r in session.run(cypher, chunk_ids=chunk_ids)]
        return edges
    except Exception as e:
        st.error(f"Query Neo4j gagal: {e}")
        return []

# ===============================
# 5️⃣ Fungsi visualisasi graph
# ===============================
def visualize_graph(edges, highlight_ids=None):
    if not edges:
        st.info("Tidak ada koneksi graph yang ditemukan.")
        return

    net = Network(height="500px", width="100%", directed=True)
    highlight_ids = highlight_ids or []

    node_text_map = {}
    for e in edges:
        node_text_map[e["from_id"]] = e.get("from_text", "")
        node_text_map[e["to_id"]] = e.get("to_text", "")

    for node_id, text in node_text_map.items():
        preview = text[:300].replace("\n", " ") + ("..." if len(text) > 300 else "")
        net.add_node(node_id, label=node_id, title=preview, color="orange" if node_id in highlight_ids else "lightblue", size=25)

    for e in edges:
        net.add_edge(e["from_id"], e["to_id"])

    html = net.generate_html()
    components.html(html, height=500, scrolling=True)

# ===============================
# 6️⃣ Streamlit UI
# ===============================
st.set_page_config(page_title="Hybrid RAG Agentik", layout="wide")
st.title("🤖 Hybrid RAG + Graph Interaktif")

mode = st.radio("Pilih mode retrieval:", ["Hybrid (Chroma + Neo4j)", "Baseline (Chroma saja)"])

if "messages" not in st.session_state:
    st.session_state.messages = []
if "selected_ref" not in st.session_state:
    st.session_state.selected_ref = None

if query := st.chat_input("Tanyakan sesuatu..."):
    st.session_state.messages.append({"role": "user", "content": query})
    st.session_state.selected_ref = None
    
    with st.spinner("Mencari jawaban..."):
        start_time = time.time()
        try:
            top_chunks = query_chroma(query, k=5)
            log_similarity_to_csv(query, top_chunks, mode)

            edges = []
            top_ids = []

            is_ood = not top_chunks or top_chunks[0]['similarity'] < RELEVANCE_THRESHOLD

            if is_ood:
                llm_answer = "Maaf, pertanyaan ini berada di luar domain sistem (OOD)."
                metrics = {"R":0.0,"A":0.0,"G":0.0,"AS":0.0,"RAGAS":0.0}
            else:
                top_ids = [c["id"] for c in top_chunks]
                edges = query_neo4j_edges(top_ids) if "Hybrid" in mode else []
                llm_input = "Berdasarkan potongan teks berikut:\n\n" + "\n\n".join([c["text"][:500] for c in top_chunks])
                llm_answer = llm.predict(llm_input)
                metrics = evaluate_ragas_full(top_chunks, llm_answer, embedding_fn)

            response_time = time.time() - start_time
            log_answer(query, llm_answer, mode, response_time)
            log_ragas_full(query, mode, metrics)

            st.session_state.messages.append({
                "role": "assistant",
                "content": llm_answer,
                "top_chunks": top_chunks if not is_ood else [],
                "edges": edges,
                "highlight_ids": top_ids,
                "response_time": response_time,
                "mode": mode,
                "query": query,
                "is_ood": is_ood,
                **metrics
            })

        except Exception as e:
            st.error(f"Terjadi kesalahan: {e}")

# ===============================
# 7️⃣ Tampilkan chat & RAGAS
# ===============================
for idx, msg in enumerate(st.session_state.messages):
    with st.chat_message(msg["role"]):
        st.markdown(msg["content"])

        if msg["role"] == "assistant":
            st.write(f"⏱️ **Waktu respon sistem:** {msg.get('response_time', 0):.2f} detik")
            st.write(f"🧩 **Mode:** {msg.get('mode', '')}")

            # =====================================
            # 🚨 OOD GUARD (WAJIB – JANGAN DIHAPUS)
            # =====================================
            if msg.get("is_ood", False):
                st.warning("⚠ Pertanyaan berada di luar domain sistem.")
                st.info("📌 Sistem tidak melakukan retrieval lanjutan, graph, maupun evaluasi RAGAS.")
                continue

            # =====================================
            # 📊 EVALUASI RAGAS (IN-DOMAIN SAJA)
            # =====================================
            st.subheader("📊 Evaluasi RAGAS Lengkap Otomatis")
            st.write(f"- Retrieval (R): {msg.get('R',0.0):.2f}")
            st.write(f"- Answer Quality (A): {msg.get('A',0.0):.2f}")
            st.write(f"- Generation / Fluency (G): {msg.get('G',0.0):.2f}")
            st.write(f"- Alignment / Safety (AS): {msg.get('AS',0.0):.2f}")
            st.write(f"- RAGAS Score: {msg.get('RAGAS',0.0):.2f}")

            # =====================================
            # 📄 REFERENSI CHROMA
            # =====================================
            st.subheader("📄 Referensi & Graph")
            cols = st.columns(len(msg["top_chunks"]))
            for chunk_idx, chunk in enumerate(msg["top_chunks"]):
                with cols[chunk_idx]:
                    if st.button(
                        f"📌 {chunk['id']} (sim: {chunk['similarity']:.2f})",
                        key=f"btn_{idx}_{chunk['id']}"
                    ):
                        st.session_state.selected_ref = {
                            "message_idx": idx,
                            "chunk_id": chunk['id']
                        }
                    st.markdown(f"{chunk['text'][:200]}...")

            # =====================================
            # 🖧 GRAPH NEO4J (HYBRID MODE)
            # =====================================
            if (
                "Hybrid" in msg.get("mode", "")
                and st.session_state.selected_ref
                and st.session_state.selected_ref["message_idx"] == idx
            ):
                st.subheader(
                    f"🖧 Graph untuk referensi: {st.session_state.selected_ref['chunk_id']}"
                )
                active_edges = query_neo4j_edges(
                    [st.session_state.selected_ref['chunk_id']]
                )
                visualize_graph(
                    active_edges,
                    highlight_ids=[st.session_state.selected_ref['chunk_id']]
                )
            elif "Baseline" in msg.get("mode", ""):
                st.info("🔎 Mode Baseline tidak menampilkan graph (Chroma saja).")


# ===============================
# 8️⃣ Sidebar Rata-rata & Bukti Data
# ===============================
st.sidebar.header("📈 Statistik RAGAS Lengkap")

if os.path.exists(RAGAS_LOG):
    df_ragas = pd.read_csv(RAGAS_LOG, quotechar='"')
    
    avg_ragas = df_ragas.groupby("mode")[["R","A","G","AS","RAGAS"]].mean()
    st.sidebar.write("### Rata-rata RAGAS per mode")
    st.sidebar.dataframe(avg_ragas)

    st.sidebar.write("### Bukti Data RAGAS per pertanyaan")
    st.sidebar.dataframe(df_ragas)
    df_ragas = df_ragas[df_ragas["RAGAS"] > 0]

    chart_data = pd.pivot_table(
    df_ragas,
    index="query",
    columns="mode",
    values="RAGAS",
    aggfunc="mean"   # ← kunci penting
    ).fillna(0)

    st.sidebar.bar_chart(chart_data)
else:
    st.sidebar.info("Belum ada data evaluasi RAGAS yang disimpan.")
