# 🛍 Retail Customer Review Sentiment & Summary Agent

An AI-powered prototype that analyzes customer reviews, detects sentiment, extracts themes, 
and generates executive summary reports — built with LangChain + GPT-4.1 + ChromaDB + Streamlit.

---

## 📁 Project Structure

```
sentiment-agent/
├── app.py                  # Streamlit frontend (run this)
├── sentiment_agent.py      # Core analysis engine
├── llm.py                  # LLM interface (GPT-4.1 via TCS GenAI Lab)
├── vector.py               # ChromaDB embedding + RAG pipeline
├── strings.py              # All prompts and constants
├── data_generator.py       # Synthetic review data generator
├── requirements.txt        # Python dependencies
├── .env                    # API credentials (fill in your key)
├── chroma_db/              # Vector database (auto-created)
└── tiktoken_cache/         # Tokenizer cache (auto-created)
```

---

## ⚙️ Setup & Run

### 1. Create Virtual Environment
```bash
python -m venv venv

# Windows
venv\Scripts\activate

# Mac/Linux
source venv/bin/activate
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure `.env`
Edit the `.env` file with your API credentials:
```env
API_ENDPOINT="https://genailab.tcs.in"
API_KEY="your-api-key-here"
LLM_MODEL="azure/genailab-maas-gpt-4.1"
EMBEDDING_MODEL="azure/genailab-maas-text-embedding-3-large"
VERIFY_SSL=false
```

### 4. Run the App
```bash
streamlit run app.py
```

---

## 🚀 Features

| Feature | Description |
|---|---|
| **Sentiment Analysis** | Per-review sentiment: Positive/Negative/Neutral/Mixed with score (-1 to +1) |
| **Aspect Analysis** | Product quality, price, service, delivery, packaging, ease-of-use |
| **Strength/Weakness Extraction** | Auto-extracted from each review |
| **Executive Report** | AI-written summary with recommendations |
| **Theme Extraction** | Recurring patterns across all reviews |
| **RAG Q&A** | Ask natural language questions answered from review context |
| **Vector Search** | ChromaDB semantic search over review embeddings |
| **Data Sources** | Synthetic data, CSV/JSON upload, or paste reviews |
| **Dashboard** | Donut chart, radar chart, histogram, KPIs |
| **Review Explorer** | Filter/search/sort with export to CSV |

---

## 🧪 Testing Without API

Run `data_generator.py` to see synthetic reviews:
```bash
python data_generator.py
```

Run `sentiment_agent.py` to test the analysis pipeline:
```bash
python sentiment_agent.py
```

---

## 🏗 Architecture

```
User Input (Reviews)
        ↓
  data_generator.py  ←── Synthetic data
        ↓
  sentiment_agent.py ←── analyze_batch()
        ↓
     llm.py          ←── GPT-4.1 per review
        ↓
  compute_metrics()  ←── Aggregation
        ↓
  vector.py          ←── ChromaDB embeddings
        ↓
    app.py           ←── Streamlit UI (Dashboard / Explorer / Report / Themes / Chat)
```
