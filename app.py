import os
import pandas as pd
import streamlit as st
import chromadb
import duckdb
from google import genai
from google.genai import types

st.set_page_config(page_title="IRCTC Policy RAG Pipeline", page_icon="🚆", layout="wide")

# Load API Key from local env first, fallback to Streamlit Secrets in cloud
api_key = os.environ.get("GEMINI_API_KEY")
if not api_key:
    try:
        api_key = st.secrets.get("GEMINI_API_KEY")
    except Exception:
        api_key = None
if not api_key:
    st.error("Missing GEMINI_API_KEY. Add it to Streamlit Secrets or your environment.")
    st.stop()

client = genai.Client(api_key=api_key)
CHROMA_PATH = "db/chroma"
DUCKDB_PATH = "db/metadata.duckdb"
EMBED_MODEL = "gemini-embedding-001"
LLM_MODEL = "gemini-3.5-flash-lite"

@st.cache_resource
def get_collection():
    chroma_client = chromadb.PersistentClient(path=CHROMA_PATH)
    return chroma_client.get_collection("irctc_policy")

# Session rate limiter to protect free API quota
if "query_count" not in st.session_state:
    st.session_state.query_count = 0

st.title("🚆 IRCTC Ticket Cancellation Policy — RAG Pipeline")
st.caption("Built with PyMuPDF4LLM, DuckDB, ChromaDB, gemini-3.5 Flash & Streamlit")

tab_chat, tab_eval, tab_arch = st.tabs(["💬 Ask Policy Assistant", "📊 Relevance & Faithfulness Tests", "🏗️ Data Pipeline Metadata"])

with tab_chat:
    sample_qs = [
        "What are the cancellation charges for 3AC more than 48 hours before departure?",
        "Is there any refund for cancelling a confirmed Tatkal ticket?",
        "What happens if I cancel an RAC ticket 20 minutes before train departure?"
    ]
    selected_sample = st.selectbox("Try a sample question or type your own below:", [""] + sample_qs)
    user_query = st.text_input("Ask a question about IRCTC cancellation/refund rules:", value=selected_sample)

    if st.button("Get Grounded Answer", type="primary") and user_query.strip():
        if st.session_state.query_count >= 20:
            st.warning("Session limit (20 queries) reached to preserve free API quota. Refresh page to reset.")
            st.stop()

        st.session_state.query_count += 1
        with st.spinner("Retrieving policy chunks & generating cited response..."):
            collection = get_collection()
            q_emb = client.models.embed_content(
                model=EMBED_MODEL,
                contents=user_query,
                config=types.EmbedContentConfig(task_type="RETRIEVAL_QUERY")
            ).embeddings[0].values

            results = collection.query(query_embeddings=[q_emb], n_results=3)
            docs = results["documents"][0]
            metas = results["metadatas"][0]
            dists = results["distances"][0]

            context_blocks = [
                f"[Source: {m['source']} | Page {m['page']} | Cosine Similarity: {1 - d:.3f}]\n{doc}"
                for doc, m, d in zip(docs, metas, dists)
            ]
            full_context = "\n\n---\n\n".join(context_blocks)

            prompt = f"""You are an accurate IRCTC Ticket Cancellation Policy assistant.
Answer the user's question using ONLY the retrieved context below.
- State exact rupee charges, percentages, and time windows clearly.
- Cite the Page Number in brackets like [Page X].
- If the answer is not in the context, reply: "This information is not covered in the uploaded IRCTC cancellation policy document."

Retrieved Context:
{full_context}

User Question: {user_query}"""

            response = client.models.generate_content(
                model=LLM_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(temperature=0.0)
            )

            st.markdown("### Answer")
            st.write(response.text)

            with st.expander("🔍 Inspect Retrieved Chunks & Cosine Similarity Scores"):
                for i, (doc, m, d) in enumerate(zip(docs, metas, dists), 1):
                    st.markdown(f"**Chunk {i} — Page {m['page']} (Similarity Score: `{1 - d:.3f}`)**")
                    st.markdown(doc)
                    st.divider()

with tab_eval:
    st.subheader("Automated LLM-as-a-Judge Evaluation Scorecard")
    st.write("Benchmarks retrieval precision, faithfulness (anti-hallucination), and out-of-scope refusal across edge cases.")
    if os.path.exists("eval_results.csv"):
        eval_df = pd.read_csv("eval_results.csv")
        col1, col2, col3 = st.columns(3)
        col1.metric("Pass Rate", f"{int(eval_df['Passed'].mean() * 100)}%")
        col2.metric("Avg Context Relevance", f"{eval_df['Context Relevance (1-5)'].mean():.1f} / 5.0")
        col3.metric("Avg Faithfulness", f"{eval_df['Faithfulness (1-5)'].mean():.1f} / 5.0")
        st.dataframe(eval_df, use_container_width=True)
    else:
        st.info("Run `python evaluate.py` locally and push `eval_results.csv` to display live test scores here.")

with tab_arch:
    st.subheader("DuckDB Ingestion Audit Log")
    if os.path.exists(DUCKDB_PATH):
        con = duckdb.connect(DUCKDB_PATH, read_only=True)
        logs_df = con.execute("SELECT * FROM ingestion_logs").df()
        con.close()
        st.dataframe(logs_df, use_container_width=True)
    else:
        st.info("No DuckDB audit log found yet.")
