# test_graph.py (Versi Diperbaiki)

import streamlit as st
from dotenv import load_dotenv
import os
from neo4j import GraphDatabase # <-- IMPORT driver asli Neo4j
from neo4j.graph import Node as Neo4jNode, Relationship as Neo4jRelationship
from streamlit_agraph import agraph, Node, Edge, Config

# ==================================================================
# FUNGSI UNTUK MENGAMBIL DAN MEMFORMAT DATA GRAF
# ==================================================================
def get_graph_data(cypher_query: str, driver): # <-- Sekarang menerima driver asli
    nodes, edges, node_ids = [], [], set()
    if not cypher_query:
        return [], []
    
    try:
        # Menggunakan session dari driver asli
        with driver.session() as session:
            result = session.run(cypher_query)
        
            for record in result:
                for key, value in record.items():
                    # Parsing Node
                    if isinstance(value, Neo4jNode):
                        node_id = str(value.element_id)
                        if node_id not in node_ids:
                            labels = list(value.labels)
                            node_label = str(value.get('id', node_id))
                            node_type = labels[0] if labels else "Node"
                            
                            color = {"Tokoh": "#33a02c", "Konsep": "#fb9a99", "Karya": "#e31a1c"}.get(node_type, "#1f78b4")
                            
                            nodes.append(Node(id=node_id, label=node_label, size=15, color=color, title=node_type))
                            node_ids.add(node_id)
                            
                    # Parsing Relationship
                    elif isinstance(value, Neo4jRelationship):
                        source_id = str(value.start_node.element_id)
                        target_id = str(value.end_node.element_id)

                        if source_id not in node_ids:
                            start_node_labels = list(value.start_node.labels)
                            start_node_type = start_node_labels[0] if start_node_labels else "Node"
                            nodes.append(Node(id=source_id, label=str(value.start_node.get('id', source_id)), size=15, title=start_node_type))
                            node_ids.add(source_id)
                        if target_id not in node_ids:
                            end_node_labels = list(value.end_node.labels)
                            end_node_type = end_node_labels[0] if end_node_labels else "Node"
                            nodes.append(Node(id=target_id, label=str(value.end_node.get('id', target_id)), size=15, title=end_node_type))
                            node_ids.add(target_id)
                            
                        edges.append(Edge(source=source_id, target=target_id, label=value.type, arrows="to"))

        return nodes, edges

    except Exception as e:
        st.error(f"Gagal menjalankan query atau memformat graf. Error: {e}")
        return [], []

# ==================================================================
# ANTARMUKA PENGGUNA STREAMLIT UNTUK PENGUJIAN
# ==================================================================

st.set_page_config(page_title="Graph Test", layout="wide")
st.title("🧪 Uji Coba Visualisasi Graf Neo4j")
st.write("Halaman ini hanya untuk mengetes apakah visualisasi graf dari Neo4j bisa berjalan.")

# --- PERBAIKAN UTAMA: KONEKSI LANGSUNG MENGGUNAKAN NEO4J DRIVER ---
try:
    load_dotenv()
    driver = GraphDatabase.driver(
        os.getenv("NEO4J_URI"),
        auth=(os.getenv("NEO4J_USER"), os.getenv("NEO4J_PASSWORD"))
    )
    st.success("✅ Berhasil terhubung ke Neo4j.")
except Exception as e:
    st.error(f"Gagal terhubung ke Neo4j. Pastikan file .env Anda sudah benar. Error: {e}")
    st.stop()

# Contoh query untuk pengguna
default_query = "MATCH (n)-[r]->(m) RETURN n, r, m LIMIT 25"

# Text area untuk input query
query_input = st.text_area("Cypher Query", value=default_query, height=150)

if st.button("Jalankan Query dan Tampilkan Graf"):
    if query_input:
        with st.spinner("Mengambil data dari Neo4j dan menggambar graf..."):
            # Kirim driver asli ke fungsi visualisasi
            nodes, edges = get_graph_data(query_input, driver)
        
        if nodes:
            st.success(f"Berhasil menemukan {len(nodes)} node dan {len(edges)} hubungan.")
            config = Config(width=1000, 
                            height=800, 
                            directed=True, 
                            physics=True, 
                            hierarchical=False,
                            nodeHighlightBehavior=True)
            
            agraph(nodes=nodes, edges=edges, config=config)
        else:
            st.warning("Query berhasil dijalankan, namun tidak ada data graf yang bisa divisualisasikan. Ini bisa berarti query Anda tidak mengembalikan node/relasi, atau database Anda kosong.")
    else:
        st.error("Query tidak boleh kosong.")