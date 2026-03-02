# 🎓 Indus College AI Chatbot

Simple RAG-powered chatbot for college students to study with their notes.

## 🚀 Quick Start

### One Command:
```bash
start.bat
```

That's it! The app will start at **http://localhost:5000**

---

## 📁 Project Structure

```
Indus_Chatbot/
├── backend/
│   ├── app.py              # Main Flask app (clean & simple!)
│   └── rag_pipeline.py     # RAG query engine
├── templates/
│   └── index.html          # Frontend UI
├── data/
│   └── book.pdf           # Your study materials
├── .env                    # API keys
├── start.bat              # One-click starter
└── requirements.txt
```

---

## 🛠️ Tech Stack

- **Backend**: Flask (serving both API + frontend)
- **LLM**: Groq (llama-3.3-70b-versatile)
- **Embeddings**: Local (BAAI/bge-base-en-v1.5)
- **Vector DB**: Pinecone
- **Framework**: LangChain

---

## 📝 How It Works

1. **Single Flask app** serves both frontend and API
2. **Templates** folder contains the UI
3. **Backend** handles all RAG queries
4. **No separate frontend server needed!**

---

## 🔧 Configuration

Your `.env` file:
```env
GROQ_API_KEY=your_key_here
PINECONE_API_KEY=your_key_here
PINECONE_HOST=your_host_here
```

---

## 📚 Adding New Documents

Run the ingestion script:
```bash
python ingest_data.py
```

Place PDFs in the `data/` folder first.

---

## 💡 Usage

1. Run `start.bat`
2. Browser opens at http://localhost:5000
3. Ask questions about your study materials!
4. Get answers with page citations

---

## 🎯 API Endpoints

- `GET /` - Chatbot UI
- `POST /api/chat` - Query endpoint
  ```json
  {
    "query": "What is computer organization?"
  }
  ```
- `GET /api/health` - Health check

---

**Made with ❤️ for Indus College students**
