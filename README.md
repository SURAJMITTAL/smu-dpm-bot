# SMU DPM Admission Assistant 🩺

An AI-powered RAG (Retrieval-Augmented Generation) chatbot designed to help prospective students explore the **Doctor of Podiatric Medicine (DPM)** program at **Samuel Merritt University**.

## ✨ Features
- **Modern UI**: Official SMU "Academic Red" branding with a responsive, glassmorphism-inspired design.
- **RAG-Powered**: Uses FAISS for local knowledge retrieval from official SMU program data.
- **High Performance**: Powered by **Groq (Llama 3.3 70B)** for lightning-fast responses.
- **Session Management**: Easily start new conversations or sync the latest program data.

## 🚀 Quick Start

### 1. Clone the repository
```bash
git clone https://github.com/your-username/smu-dpm-bot.git
cd smu-dpm-bot
```

### 2. Set up environment
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
pip install -r requirements.txt
```

### 3. Configure API Keys
Create a `.env` file in the root directory:
```text
GROQ_API_KEY=your_groq_api_key_here
```

### 4. Initialize Knowledge Base
```bash
python ingest.py
```

### 5. Run the App
```bash
streamlit run app.py
```

## 🛠️ Tech Stack
- **Framework**: Streamlit
- **LLM**: Groq (Llama 3.3 70B)
- **Orchestration**: LangChain
- **Embeddings**: HuggingFace (sentence-transformers)
- **Vector Store**: FAISS

---
*Developed for educational purposes to assist SMU DPM applicants.*
