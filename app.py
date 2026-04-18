# app.py - Enhanced Local AI Doctor Assistant with Detailed Reports, Severity Alerts, Deeper RAG, and Improved Design

import streamlit as st
import ollama
import json
import sqlite3
from datetime import datetime
import chromadb
from sentence_transformers import SentenceTransformer
from typing import List, Dict

# Constants
MODEL_NAME = "mistral"  # Ollama model
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
MAX_QUESTIONS = 10
DB_PATH = "sessions.db"
CHROMA_COLLECTION_NAME = "medical_rag"

# Custom CSS for better design
st.markdown("""
    <style>
    .stApp {
        background-color: #f0f4f8;
        color: #333;
    }
    .stButton > button {
        background-color: #4CAF50;
        color: white;
        border: none;
        padding: 10px 20px;
        border-radius: 5px;
    }
    .stButton > button:hover {
        background-color: #45a049;
    }
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea,
    .stSelectbox > div > div > select {
        border: 1px solid #ccc;
        border-radius: 5px;
        padding: 10px;
    }
    .alert-box {
        background-color: #f8d7da;
        color: #721c24;
        border: 1px solid #f5c6cb;
        padding: 15px;
        border-radius: 5px;
        margin: 10px 0;
    }
    .report-section {
        background-color: white;
        padding: 15px;
        border-radius: 5px;
        box-shadow: 0 2px 4px rgba(0,0,0,0.1);
        margin-bottom: 15px;
    }
    h1, h2, h3 {
        color: #2c3e50;
    }
    </style>
""", unsafe_allow_html=True)

# Initialize Embedding Model (local)
@st.cache_resource
def get_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)

embedding_model = get_embedding_model()

# Initialize ChromaDB (local persistent)
@st.cache_resource
def get_chroma_client():
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection(name=CHROMA_COLLECTION_NAME)
    return client, collection

_, chroma_collection = get_chroma_client()

# Initialize SQLite
def init_sqlite():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            initial_symptom TEXT,
            context_json TEXT,
            diagnosis_json TEXT,
            timestamp DATETIME
        )
    ''')
    conn.commit()
    conn.close()

init_sqlite()

# Function to generate next question using LLM with deeper RAG (increased n_results)
def generate_next_question(initial_symptom: str, context: List[Dict]) -> Dict:
    # Deeper RAG: Retrieve more similar past contexts (increased to 5)
    query_text = initial_symptom + " " + " ".join([f"{qa['question']}: {qa['answer']}" for qa in context])
    query_embedding = embedding_model.encode(query_text).tolist()
    results = chroma_collection.query(query_embeddings=[query_embedding], n_results=5)
    
    rag_context = ""
    if results['documents']:
        rag_context = "\nSimilar past cases (use these to guide your question):\n" + "\n".join([
            f"Case {i+1}: {doc}" for i, doc in enumerate(results['documents'][0])
        ])
    
    # Build prompt with strict enforcement
    previous_qa = "\n".join([f"Q: {qa['question']}\nA: {qa['answer']}" for qa in context])
    prompt = f"""
You are a medical triage assistant. Based on the user's previous answers and similar past cases, generate ONE next follow-up question that helps narrow down their condition.
{rag_context}

User initial complaint: {initial_symptom}
Previous Q&A: {previous_qa}

Output strictly in JSON. If the question type is "choice", you MUST include at least four  distinct options in the "options" array. If the question type is "text", omit the "options" field or leave it as an empty array.
{{
  "question": "...",
  "type": "choice" or "text",
  "options": ["..."] // required for choice type, at least 2 options
}}
"""
    # Call Ollama
    response = ollama.generate(model=MODEL_NAME, prompt=prompt)
    try:
        json_response = json.loads(response['response'].strip())
        # Validate and fallback for choice type
        if json_response.get("type") == "choice":
            if not json_response.get("options") or len(json_response.get("options", [])) < 2:
                json_response = {
                    "question": "Please specify the severity of your symptoms.",
                    "type": "choice",
                    "options": ["Mild", "Moderate", "Severe"]
                }
            else:
                json_response["options"] = [opt for opt in json_response["options"] if opt]  # Remove empty options
        else:
            json_response["options"] = []  # Ensure options is empty for text type
        return json_response
    except Exception as e:
        # Fallback if JSON parsing fails
        return {"question": "Tell me more about your symptoms.", "type": "text", "options": []}

# Function to generate detailed diagnosis with severity alert and deeper RAG
def generate_diagnosis(initial_symptom: str, context: List[Dict]) -> Dict:
    # Deeper RAG: Retrieve more similar past diagnoses (increased to 5)
    query_text = initial_symptom + " " + " ".join([f"{qa['question']}: {qa['answer']}" for qa in context])
    query_embedding = embedding_model.encode(query_text).tolist()
    results = chroma_collection.query(query_embeddings=[query_embedding], n_results=5)
    
    rag_context = ""
    if results['documents']:
        rag_context = "\nSimilar past diagnoses (use these to inform your analysis):\n" + "\n".join([
            f"Diagnosis {i+1}: {doc}" for i, doc in enumerate(results['documents'][0])
        ])
    
    # Build prompt for more detailed, precise report
    qa_summary = "\n".join([f"Q: {qa['question']}\nA: {qa['answer']}" for qa in context])
    prompt = f"""
You are a medical triage assistant. Given the following user complaint, responses, and similar past diagnoses, provide a concise yet detailed preliminary diagnosis report.
Be precise: Include a brief summary, detailed analysis of symptoms, possible conditions with explanations, recommendations, and if any severe symptoms (e.g., chest pain, difficulty breathing, severe bleeding, loss of consciousness) are mentioned, include an 'alert' field with urgent advice.

{rag_context}

User complaint: {initial_symptom}
Responses:
{qa_summary}

Output strictly in JSON:
{{
  "summary": "Brief overview (1-2 sentences).",
  "detailed_analysis": "Detailed breakdown of symptoms and insights (3-5 paragraphs).",
  "possible_conditions": ["Condition 1: Explanation", "Condition 2: Explanation"],
  "recommendations": ["Step 1", "Step 2", ...],
  "alert": "Urgent alert message if severe symptoms detected, otherwise omit this field."
}}
"""
    # Call Ollama
    response = ollama.generate(model=MODEL_NAME, prompt=prompt)
    try:
        return json.loads(response['response'].strip())
    except:
        return {
            "summary": "Based on your responses, it could be fatigue-related.",
            "detailed_analysis": "Your symptoms suggest mild issues without severe indicators.",
            "possible_conditions": ["Dehydration: Lack of fluids.", "Stress: Mental fatigue."],
            "recommendations": ["Rest and hydrate.", "Consult a doctor if symptoms persist."],
        }

# Function to store session in SQLite and index in Chroma
def store_session(initial_symptom: str, context: List[Dict], diagnosis: Dict):
    context_json = json.dumps(context)
    diagnosis_json = json.dumps(diagnosis)
    timestamp = datetime.now().isoformat()
    
    # SQLite
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        INSERT INTO sessions (initial_symptom, context_json, diagnosis_json, timestamp)
        VALUES (?, ?, ?, ?)
    ''', (initial_symptom, context_json, diagnosis_json, timestamp))
    session_id = c.lastrowid
    conn.commit()
    conn.close()
    
    # Chroma: Index the full context + diagnosis for RAG
    doc_text = f"Symptom: {initial_symptom}\n" + " ".join([f"{qa['question']}: {qa['answer']}" for qa in context]) + f"\nDiagnosis: {json.dumps(diagnosis)}"
    embedding = embedding_model.encode(doc_text).tolist()
    chroma_collection.add(
        documents=[doc_text],
        embeddings=[embedding],
        ids=[f"session_{session_id}"]
    )

# Streamlit App
st.title("Medical Diagnosis Expert System")

# Sidebar for progress and past Q&A
with st.sidebar:
    st.header("Session Progress")
    if 'question_count' in st.session_state:
        st.progress(st.session_state.question_count / MAX_QUESTIONS)
        st.write(f"Questions: {st.session_state.question_count}/{MAX_QUESTIONS}")
    if 'context' in st.session_state and st.session_state.context:
        with st.expander("Previous Q&A"):
            for qa in st.session_state.context:
                st.write(f"Q: {qa['question']}")
                st.write(f"A: {qa['answer']}")
                st.write("---")

if 'step' not in st.session_state:
    st.session_state.step = "initial"
    st.session_state.initial_symptom = ""
    st.session_state.context = []
    st.session_state.current_question = None
    st.session_state.question_count = 0

if st.session_state.step == "initial":
    st.write("Describe how you feel in 2-3 sentences:")
    initial_input = st.text_area("Your description:", height=100)
    if st.button("Start Consultation"):
        if initial_input:
            st.session_state.initial_symptom = initial_input
            st.session_state.step = "questioning"
            # Generate first question with RAG
            st.session_state.current_question = generate_next_question(st.session_state.initial_symptom, st.session_state.context)
            st.session_state.question_count += 1
            st.rerun()

elif st.session_state.step == "questioning":
    if st.session_state.current_question:
        q = st.session_state.current_question
        st.subheader(f"Question {st.session_state.question_count}:")
        st.write(q['question'])
        
        if q['type'] == "choice":
            answer = st.selectbox("Select an option:", q['options'])
        else:
            answer = st.text_input("Your answer:")
        
        if st.button("Submit Answer"):
            if answer:
                st.session_state.context.append({"question": q['question'], "answer": answer})
                if st.session_state.question_count >= MAX_QUESTIONS:
                    st.session_state.step = "diagnosis"
                else:
                    st.session_state.current_question = generate_next_question(st.session_state.initial_symptom, st.session_state.context)
                    st.session_state.question_count += 1
                st.rerun()

elif st.session_state.step == "diagnosis":
    diagnosis = generate_diagnosis(st.session_state.initial_symptom, st.session_state.context)
    st.header("Preliminary Diagnosis Report")
    
    # Display alert if present
    if "alert" in diagnosis:
        st.markdown(f'<div class="alert-box"><strong>URGENT ALERT:</strong> {diagnosis["alert"]}</div>', unsafe_allow_html=True)
    
    # Display report sections
    with st.container():
        st.markdown('<div class="report-section">', unsafe_allow_html=True)
        st.subheader("Summary")
        st.write(diagnosis['summary'])
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="report-section">', unsafe_allow_html=True)
        st.subheader("Detailed Analysis")
        st.write(diagnosis['detailed_analysis'])
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="report-section">', unsafe_allow_html=True)
        st.subheader("Possible Conditions")
        for cond in diagnosis['possible_conditions']:
            st.write(f"- {cond}")
        st.markdown('</div>', unsafe_allow_html=True)
        
        st.markdown('<div class="report-section">', unsafe_allow_html=True)
        st.subheader("Recommendations")
        for rec in diagnosis['recommendations']:
            st.write(f"- {rec}")
        st.markdown('</div>', unsafe_allow_html=True)
    
    # Store
    store_session(st.session_state.initial_symptom, st.session_state.context, diagnosis)
    
    if st.button("Start New Consultation"):
        st.session_state.step = "initial"
        st.session_state.initial_symptom = ""
        st.session_state.context = []
        st.session_state.current_question = None
        st.session_state.question_count = 0
        st.rerun()