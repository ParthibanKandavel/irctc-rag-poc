# 🚆 IRCTC Ticket Cancellation Policy — RAG Pipeline & Evaluation POC

An end-to-end, zero-cost **Retrieval-Augmented Generation (RAG)** data engineering pipeline built to parse complex railway cancellation rule tables, store vector embeddings with idempotent metadata tracking, and benchmark answer accuracy using automated **LLM-as-a-Judge** tests.

🔗 **Live Interactive App:** [Launch Streamlit Demo](https://irctc-rag-cancellationpolicy.streamlit.app/) *(Note: Allow ~30s cold start if the free cloud instance is waking up)*

---

## 🏗️ Architecture & Data Flow

```text
[IRCTC Policy PDF] 
       │
       ▼ (PyMuPDF4LLM - Layout & Table Preservation)
[Markdown Chunks] ──► [DuckDB Audit Log] (SHA-256 Hash Idempotency)
       │
       ▼ (Gemini Embedding API: gemini-embedding-001)
[ChromaDB Vector Store] (Cosine Similarity Index)
       │
       ├──► [Streamlit UI] ──► Grounded Q&A with Page Citations & Similarity Scores
       └──► [evaluate.py]  ──► Automated Context Relevance & Faithfulness Scorecard
```

---

## 🛠️ Tech Stack
* **Document Parsing & Chunking:** `PyMuPDF4LLM`, `LangChain TextSplitters` (preserves multi-column fare & time-window tables as Markdown)
* **Metadata & Idempotency:** `DuckDB` (tracks SHA-256 file hashes to prevent duplicate ingestion runs)
* **Vector Database:** `ChromaDB` (local persistent cosine-similarity vector index)
* **Embeddings & LLM Inference:** `Google GenAI SDK` (`gemini-embedding-001` & `gemini-2.5-flash`)
* **Evaluation Framework:** Custom **LLM-as-a-Judge** script (`evaluate.py`) scoring *Context Relevance*, *Faithfulness*, and *Out-of-Scope Refusal*
* **Frontend & Hosting:** `Streamlit Community Cloud`

---

## 📂 Repository Structure
```text
irctc-rag-poc/
├── data/
│   └── irctc_cancellation_policy.pdf   # Source policy document
├── db/                                 # Pre-built ChromaDB vectors & DuckDB audit logs
├── ingest.py                           # Idempotent ETL ingestion pipeline
├── evaluate.py                         # Automated RAG relevance & hallucination benchmark
├── app.py                              # Interactive Streamlit web app
├── eval_results.csv                    # Latest evaluation scorecard metrics
└── requirements.txt                    # Python dependencies
```

---

## 🧪 Automated Evaluation & Guardrails
To prevent hallucinations on strict financial/refund rules:
1. **Strict Grounding Prompt:** The model is restricted to answering solely from retrieved policy chunks and must cite exact page numbers.
2. **Cosine Similarity Transparency:** Every response displays the underlying retrieved Markdown chunks and similarity scores in the UI.
3. **LLM-as-a-Judge (`evaluate.py`):** Tests edge cases (e.g., 48-hour vs. 12-hour windows, Tatkal exceptions, RAC/Waitlist rules, and out-of-scope questions) and logs pass rates directly to the Streamlit dashboard.

---

## 🚀 How to Run Locally
1. **Clone the repository:**
   ```bash
   git clone https://github.com
   cd irctc-rag-poc
   ```
2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```
3. **Set your free Gemini API key:**
   ```bash
   export GEMINI_API_KEY="your_api_key_here"
   ```
4. **Run ingestion, evaluation, and the UI:**
   ```bash
   python ingest.py
   python evaluate.py
   streamlit run app.py
   ```
