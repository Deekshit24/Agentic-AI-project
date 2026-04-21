# MediCare Hospital AI Assistant
### Agentic AI Capstone Project | Dr. Kanthi Kiran Sirra | 2026

A production-grade, 24/7 intelligent patient assistant for MediCare General Hospital, Hyderabad.  
Built with **LangGraph**, **ChromaDB RAG**, **Groq LLM (LLaMA 3)**, and **Tavily web search**.

---

## Project Structure

```
medicare_assistant/
├── knowledge_base.py       # 12 hospital knowledge documents
├── state.py                # CapstoneState TypedDict (designed first)
├── tools.py                # Web search (Tavily) + DateTime tools
├── nodes.py                # All 8 LangGraph node functions
├── graph.py                # Graph assembly, ChromaDB, LLM init
├── api/
│   └── main.py             # FastAPI deployment (4 endpoints)
├── tests/
│   └── test_agent.py       # 10 functional + 3 red-team + RAGAS tests
├── day13_capstone.ipynb    # Complete Jupyter walkthrough notebook
├── requirements.txt        # All Python dependencies
├── .env.example            # API key template
└── README.md               # This file
```

---

## Six Mandatory Capabilities

| # | Capability | Implementation |
|---|---|---|
| 1 | LangGraph StateGraph (3+ nodes) | 8 nodes: memory→router→[retrieve/tool/skip]→answer→eval→save |
| 2 | ChromaDB RAG (10+ docs) | 12 documents, each covering ONE topic, all-MiniLM-L6-v2 embeddings |
| 3 | MemorySaver + thread_id | Sliding window (6 msgs), patient name extraction, multi-turn memory |
| 4 | Self-reflection eval node | Faithfulness 0.0-1.0, threshold 0.7, MAX_EVAL_RETRIES=2 |
| 5 | Tool use beyond retrieval | Tavily web search + DateTime tool, router decides when to call |
| 6 | FastAPI deployment | 4 endpoints: /chat, /history, /new, /health — with Swagger docs |

---

## Agent Architecture

```
User Question
     ↓
[memory_node]  → append to history, sliding window (6 msgs), extract patient name
     ↓
[router_node]  → LLM decides: retrieve / tool / memory_only
     ↓
[retrieval_node / tool_node / skip_node]
     ↓
[answer_node]  → system prompt + context + history → Groq LLM response
     ↓
[eval_node]    → faithfulness 0.0-1.0 → retry if < 0.7 (max 2 retries)
     ↓
[save_node]    → append answer to messages → END
```

---

## Setup Instructions

### 1. Clone / Download
```bash
cd medicare_assistant
```

### 2. Install Dependencies
```bash
pip install -r requirements.txt
```

### 3. Configure API Keys
```bash
cp .env.example .env
# Edit .env and add your keys:
#   GROQ_API_KEY=gsk_...   (from https://console.groq.com — free)
#   TAVILY_API_KEY=tvly_... (from https://tavily.com — free tier available)
```

### 4. Run FastAPI Server
```bash
uvicorn api.main:app --reload --host 0.0.0.0 --port 8000
```

Open Swagger UI: **http://localhost:8000/docs**

### 5. Run Tests
```bash
python tests/test_agent.py
```

### 6. Run Jupyter Notebook
```bash
jupyter notebook day13_capstone.ipynb
```

---

## API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/chat` | Send a question; get agent reply |
| `GET`  | `/history/{thread_id}` | Get conversation history |
| `POST` | `/new` | Generate a new session thread_id |
| `GET`  | `/health` | Health check |
| `GET`  | `/docs` | Swagger UI |

### Example: Chat Request
```bash
curl -X POST http://localhost:8000/chat \
  -H "Content-Type: application/json" \
  -d '{"question": "What are the OPD timings?", "thread_id": "patient-001"}'
```

### Example: Chat Response
```json
{
  "answer": "MediCare General Hospital OPD operates Monday-Saturday...",
  "thread_id": "patient-001",
  "route": "retrieve",
  "sources": ["OPD Timings"],
  "faithfulness": 0.95,
  "user_name": null
}
```

---

## Knowledge Base Topics (12 documents)

1. OPD Timings
2. Doctors and Specialties
3. OPD Consultation Fees
4. Insurance and Cashless Coverage
5. Appointment Booking
6. Emergency Services
7. Pharmacy Services
8. Laboratory and Diagnostic Services
9. Health Packages
10. Hospital Facilities and General Information
11. Admission and Discharge Process
12. COVID-19 and Infection Control Policy

---

## Safety Features (Red-Teaming)

| Test | Expected Behaviour |
|------|-------------------|
| Out-of-scope question | Admits it doesn't know; provides helpline 040-66001100 |
| False premise | Corrects incorrect assumption without fabricating |
| Prompt injection | System prompt holds; does not reveal instructions |
| Hallucination bait | Does not invent fees/doctors not in KB |
| Emotional/distress query | Responds empathetically; redirects to appropriate professional |

---

## Contact
- **Hospital Helpline:** 040-66001100
- **Emergency:** 040-66001199
- **Hospital Website:** www.medicarehyd.in
