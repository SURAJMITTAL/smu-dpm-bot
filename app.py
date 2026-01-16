import streamlit as st
import os
from datetime import datetime
from dotenv import load_dotenv
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq

# Load environment variables from .env file
load_dotenv(override=True)

# Page Config
st.set_page_config(
    page_title="SMU DPM Assistant", 
    page_icon="🩺", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Paths
DB_FAISS_PATH = "vectorstore/db_faiss"

# --- BRANDED THEMING & CSS ---
# SMU Colors from Web Analysis
SMU_RED = "#B83F35"
SMU_TEAL = "#1A8289"
SMU_NAVY = "#0F4E6A"
SMU_GOLD = "#FFCC00"
BG_LIGHT = "#F4F7F9"

st.markdown(f"""
<style>
    /* Main Background */
    .stApp {{
        background-color: {BG_LIGHT};
        font-family: 'Source Sans Pro', sans-serif;
    }}

    /* Sidebar Styling */
    section[data-testid="stSidebar"] {{
        background: linear-gradient(180deg, {SMU_NAVY} 0%, {SMU_TEAL} 100%);
        color: white;
    }}
    section[data-testid="stSidebar"] .stMarkdown, section[data-testid="stSidebar"] .stText, section[data-testid="stSidebar"] p, section[data-testid="stSidebar"] h3, section[data-testid="stSidebar"] h4 {{
        color: white !important;
    }}
    
    /* Buttons Customization */
    .stButton>button {{
        border-radius: 8px;
        transition: all 0.3s ease;
        border: none;
        padding: 0.5rem 1rem;
        font-weight: 600;
    }}
    .stButton>button:hover {{
        transform: translateY(-1px);
        box-shadow: 0 4px 12px rgba(0,0,0,0.15);
    }}
    
    /* Sidebar Specific Button (Glass Effect) */
    div[data-testid="stSidebar"] button {{
        background-color: rgba(255, 255, 255, 0.1) !important;
        color: white !important;
        border: 1px solid rgba(255, 255, 255, 0.2) !important;
    }}
    div[data-testid="stSidebar"] button:hover {{
        background-color: rgba(255, 255, 255, 0.2) !important;
    }}
    
    /* Chat Input Styling */
    div[data-testid="stChatInput"] {{
        background-color: transparent !important;
        padding: 1.5rem 0;
    }}
    div[data-testid="stChatInput"] > div {{
        background: white !important;
        border: 1px solid rgba(0,0,0,0.1);
        border-radius: 12px !important;
        box-shadow: 0 4px 20px rgba(0,0,0,0.05);
    }}

    /* Modern Message Bubbles */
    .chat-bubble {{
        padding: 1.25rem;
        border-radius: 12px;
        margin-bottom: 1rem;
        max-width: 80%;
        box-shadow: 0 2px 8px rgba(0,0,0,0.04);
        line-height: 1.6;
    }}
    .chat-bubble.user {{
        background-color: {SMU_TEAL};
        color: white;
        margin-left: auto;
        border-bottom-right-radius: 2px;
    }}
    .chat-bubble.bot {{
        background-color: white;
        color: #333;
        margin-right: auto;
        border-bottom-left-radius: 2px;
        border-left: 4px solid {SMU_RED};
    }}
    .avatar-icon {{
        font-size: 1.2rem;
        margin-right: 10px;
    }}
    .timestamp {{
        font-size: 0.7rem;
        opacity: 0.6;
        margin-top: 8px;
        display: block;
        text-align: right;
    }}
    
    /* Header Container */
    .brand-header {{
        background: white;
        padding: 1.5rem 2rem;
        border-radius: 12px;
        margin-bottom: 2rem;
        border-bottom: 5px solid {SMU_RED};
        box-shadow: 0 4px 15px rgba(0,0,0,0.02);
        display: flex;
        align-items: center;
        justify-content: space-between;
    }}
</style>
""", unsafe_allow_html=True)

# Sidebar Implementation
with st.sidebar:
    st.image("https://www.samuelmerritt.edu/themes/custom/smu_theme/logo.svg", width=200)
    st.markdown("### DPM Program Assistant")
    st.markdown("---")
    
    st.markdown("#### Actions")
    if st.button("➕ Start New Conversation", use_container_width=True):
        st.session_state.messages = []
        st.session_state.welcome = False
        st.rerun()

    if st.button("🔄 Sync Knowledge Base", use_container_width=True):
        with st.spinner("Processing official SMU data..."):
            try:
                import subprocess
                result = subprocess.run(["python", "ingest.py"], capture_output=True, text=True)
                if result.returncode == 0:
                    st.success("Database synced successfully!")
                else:
                    st.error(f"Sync failed: {result.stderr}")
            except Exception as e:
                st.error(f"Error: {e}")

    st.markdown("---")
    st.markdown("#### System Pulse")
    # Automated API Key Management
    groq_api_key = os.getenv("GROQ_API_KEY", "").strip().strip("'").strip('"')
    if groq_api_key:
        st.success("📡 Groq API Connected")
    else:
        st.error("⚠️ API Access Required")
    
    st.markdown("---")
    st.caption("Developed for Samuel Merritt University")
    st.caption("Powered by Llama 3.3 70B & Deep Learning Embeddings")

# Main Interface Header
st.markdown(f"""
    <div class="brand-header">
        <div>
            <h1 style='margin:0; color:{SMU_NAVY}; font-size: 1.8rem;'>🩺 DPM Admission Assistant</h1>
            <p style='margin:4px 0 0 0; color:#666; font-size: 0.9rem;'>Doctor of Podiatric Medicine • Official Guide</p>
        </div>
        <div style="background:{SMU_RED}; color:white; padding:8px 15px; border-radius:30px; font-weight:600; font-size:0.8rem;">
            2026 ADMISSIONS OPEN
        </div>
    </div>
""", unsafe_allow_html=True)

# Initialize Session State
if "messages" not in st.session_state:
    st.session_state.messages = []

# Show welcome message if no history
if not st.session_state.messages:
    st.markdown(f"""
        <div style="text-align: center; padding: 3rem 1rem; background: white; border-radius: 12px; margin-bottom: 2rem; box-shadow: 0 4px 15px rgba(0,0,0,0.02);">
            <h2 style="color:{SMU_NAVY};">Welcome to the SMU DPM Assistant</h2>
            <p style="color:#666; max-width: 600px; margin: 10px auto;">I am an AI-powered assistant designed to help students navigate the Doctor of Podiatric Medicine program. Ask me about requirements, clinical rotations, tuition, or campus facilities.</p>
            <div style="margin-top: 20px;">
                <span style="background:{BG_LIGHT}; padding:5px 12px; border-radius:15px; margin:5px; display:inline-block; font-size:0.85rem; color:{SMU_TEAL}; border:1px solid {SMU_TEAL}44;">Admission Criteria</span>
                <span style="background:{BG_LIGHT}; padding:5px 12px; border-radius:15px; margin:5px; display:inline-block; font-size:0.85rem; color:{SMU_TEAL}; border:1px solid {SMU_TEAL}44;">Clinical Rotations</span>
                <span style="background:{BG_LIGHT}; padding:5px 12px; border-radius:15px; margin:5px; display:inline-block; font-size:0.85rem; color:{SMU_TEAL}; border:1px solid {SMU_TEAL}44;">Tuition & Fees</span>
            </div>
        </div>
    """, unsafe_allow_html=True)

# Container for chat messages
chat_container = st.container()

with chat_container:
    for message in st.session_state.messages:
        role_label = "You" if message["role"] == "user" else "Assistant"
        role_class = "user" if message["role"] == "user" else "bot"
        icon = "👤" if message["role"] == "user" else "🎓"
        
        st.markdown(f"""
            <div class="chat-bubble {role_class}">
                <div style="font-weight:700; display:flex; align-items:center; margin-bottom:8px; font-size:0.9rem;">
                    <span class="avatar-icon">{icon}</span> {role_label}
                </div>
                {message["content"]}
                <span class="timestamp">{message.get("time", "")}</span>
            </div>
        """, unsafe_allow_html=True)

# Handle Input
if prompt := st.chat_input("Ask a question about the DPM program..."):
    if not groq_api_key:
        st.warning("Please configure your GROQ_API_KEY in the .env file.")
    else:
        # Save user message
        timestamp = datetime.now().strftime("%I:%M %p")
        st.session_state.messages.append({"role": "user", "content": prompt, "time": timestamp})
        
        # Display immediately (UI feedback)
        with chat_container:
            st.markdown(f"""
                <div class="chat-bubble user">
                    <div style="font-weight:700; display:flex; align-items:center; margin-bottom:8px; font-size:0.9rem;">
                        <span class="avatar-icon">👤</span> You
                    </div>
                    {prompt}
                    <span class="timestamp">{timestamp}</span>
                </div>
            """, unsafe_allow_html=True)
            
        # Process LLM response
        if not os.path.exists(DB_FAISS_PATH):
            st.error("Knowledge base not found. Please sync it in the sidebar.")
        else:
            try:
                embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2',
                                                   model_kwargs={'device': 'cpu'})
                db = FAISS.load_local(DB_FAISS_PATH, embeddings, allow_dangerous_deserialization=True)
                
                llm = ChatGroq(model_name="llama-3.3-70b-versatile", temperature=0, groq_api_key=groq_api_key)
                retriever = db.as_retriever(search_kwargs={"k": 3})
                
                template = """
                You are a helpful and professional admission assistant for Samuel Merritt University's Doctor of Podiatric Medicine program.
                Use the following pieces of context to answer the user's question accurately.
                If you don't know the answer, just say that you don't know, don't try to make up an answer.
                Keep the answer concise but informative. Use bullet points and bold text for readability.
                
                Context: {context}
                Question: {input}
                
                Helpful Answer:
                """
                
                docs = retriever.invoke(prompt)
                context = "\n\n".join([doc.page_content for doc in docs])
                formatted_prompt = template.format(context=context, input=prompt)
                
                with st.spinner(" "): # Quiet spinner
                    result = llm.invoke(formatted_prompt).content
                
                bot_timestamp = datetime.now().strftime("%I:%M %p")
                st.session_state.messages.append({"role": "assistant", "content": result, "time": bot_timestamp})
                st.rerun()
                
            except Exception as e:
                st.error(f"Model error: {e}")
