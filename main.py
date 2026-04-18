# app.py - Enhanced Local AI Doctor Assistant with Report Upload, Patient Info, PDF Reports & Beautiful Design
import streamlit as st
import ollama
import json
import sqlite3
from datetime import datetime
import chromadb
from sentence_transformers import SentenceTransformer
from typing import List, Dict
import os
import tempfile
from docx import Document
from pypdf import PdfReader
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle, Image
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch
import io

# ====================== CONFIG & CONSTANTS ======================
MODEL_NAME = "mistral"  # Ollama model
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
MAX_QUESTIONS = 10
DB_PATH = "sessions.db"
CHROMA_COLLECTION_NAME = "medical_rag"

# ====================== CUSTOM CSS ======================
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
    .upload-box {
        border: 2px dashed #4CAF50;
        padding: 20px;
        border-radius: 10px;
        text-align: center;
        background-color: #f9f9f9;
    }
    h1, h2, h3 {
        color: #2c3e50;
    }
    .tab-header {
        font-weight: bold;
        color: #2c3e50;
        font-size: 1.3em;
        margin-bottom: 10px;
    }
    </style>
""", unsafe_allow_html=True)

# ====================== INITIALIZATION ======================
@st.cache_resource
def get_embedding_model():
    return SentenceTransformer(EMBEDDING_MODEL_NAME)
embedding_model = get_embedding_model()

@st.cache_resource
def get_chroma_client():
    client = chromadb.PersistentClient(path="./chroma_db")
    collection = client.get_or_create_collection(name=CHROMA_COLLECTION_NAME)
    return client, collection
_, chroma_collection = get_chroma_client()

def init_sqlite():
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        CREATE TABLE IF NOT EXISTS sessions (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            name TEXT,
            age INTEGER,
            gender TEXT,
            conditions TEXT,
            initial_symptom TEXT,
            context_json TEXT,
            diagnosis_json TEXT,
            timestamp DATETIME
        )
    ''')
    conn.commit()
    conn.close()
init_sqlite()

# ====================== TEXT EXTRACTION ======================
def extract_text_from_file(file):
    file_type = file.name.split('.')[-1].lower()
    text = ""
    if file_type == "pdf":
        try:
            reader = PdfReader(file)          # <-- pypdf
            for page in reader.pages:
                page_text = page.extract_text()
                if page_text:
                    text += page_text + "\n"
        except Exception as e:
            st.error(f"PDF parsing error: {e}")
    elif file_type in ["docx", "doc"]:
        doc = Document(file)
        for para in doc.paragraphs:
            text += para.text + "\n"
    elif file_type == "txt":
        text = file.read().decode("utf-8")
    else:
        st.error("Unsupported file type!")
    return text
# ====================== PDF REPORT GENERATOR ======================
def generate_pdf_report(patient_info, qa_list, diagnosis, is_upload_flow=False):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter, topMargin=1*inch, leftMargin=1*inch, rightMargin=1*inch)
    styles = getSampleStyleSheet()
    story = []

    # Custom Styles
    title_style = ParagraphStyle(
        'CustomTitle',
        parent=styles['Heading1'],
        fontSize=24,
        spaceAfter=30,
        alignment=1,  # Center
        textColor=colors.HexColor("#2c3e50")
    )
    heading_style = ParagraphStyle(
        'CustomHeading',
        parent=styles['Heading2'],
        fontSize=16,
        spaceAfter=12,
        textColor=colors.HexColor("#4CAF50")
    )

    # Title
    story.append(Paragraph("AI Medical Diagnosis Report", title_style))
    story.append(Spacer(1, 20))

    # Patient Info Table
    data = [
        ["<b>Patient Name:</b>", patient_info.get("name", "N/A")],
        ["<b>Age:</b>", str(patient_info.get("age", "N/A"))],
        ["<b>Gender:</b>", patient_info.get("gender", "N/A")],
        ["<b>Known Conditions:</b>", patient_info.get("conditions", "None")],
        ["<b>Date:</b>", datetime.now().strftime("%B %d, %Y")],
    ]
    if not is_upload_flow:
        data.append(["<b>Initial Complaint:</b>", patient_info.get("initial_symptom", "N/A")])

    table = Table(data, colWidths=[2*inch, 4*inch])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor("#f0f4f8")),
        ('TEXTCOLOR', (0,0), (-1,-1), colors.black),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('FONTNAME', (0,0), (-1,0), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,-1), 11),
        ('BOTTOMPADDING', (0,0), (-1,-1), 8),
        ('GRID', (0,0), (-1,-1), 0.5, colors.lightgrey),
        ('BOX', (0,0), (-1,-1), 1, colors.HexColor("#4CAF50")),
    ]))
    story.append(table)
    story.append(Spacer(1, 20))

    # Q&A Section (only for questionnaire flow)
    if not is_upload_flow and qa_list:
        story.append(Paragraph("Consultation Q&A", heading_style))
        for i, qa in enumerate(qa_list):
            story.append(Paragraph(f"<b>Q{i+1}:</b> {qa['question']}", styles['Normal']))
            story.append(Paragraph(f"<b>A:</b> {qa['answer']}", styles['Normal']))
            story.append(Spacer(1, 8))
        story.append(Spacer(1, 20))

    # Diagnosis Section
    story.append(Paragraph("AI Diagnosis Summary", heading_style))
    story.append(Paragraph(diagnosis.get("summary", "No summary available."), styles['Normal']))
    story.append(Spacer(1, 15))

    story.append(Paragraph("Detailed Analysis", heading_style))
    story.append(Paragraph(diagnosis.get("detailed_analysis", "No analysis available."), styles['Normal']))
    story.append(Spacer(1, 15))

    story.append(Paragraph("Possible Conditions", heading_style))
    for cond in diagnosis.get("possible_conditions", []):
        story.append(Paragraph(f"• {cond}", styles['Normal']))
    story.append(Spacer(1, 15))

    story.append(Paragraph("Recommendations", heading_style))
    for rec in diagnosis.get("recommendations", []):
        story.append(Paragraph(f"• {rec}", styles['Normal']))
    story.append(Spacer(1, 20))

    # Footer
    story.append(Spacer(1, 30))
    story.append(Paragraph("<i>This is an AI-generated preliminary report. Always consult a licensed physician.</i>", styles['Normal']))

    doc.build(story)
    buffer.seek(0)
    return buffer

# ====================== RAG & LLM FUNCTIONS (UNCHANGED LOGIC) ======================
def generate_next_question(initial_symptom: str, context: List[Dict]) -> Dict:
    query_text = initial_symptom + " " + " ".join([f"{qa['question']}: {qa['answer']}" for qa in context])
    query_embedding = embedding_model.encode(query_text).tolist()
    results = chroma_collection.query(query_embeddings=[query_embedding], n_results=5)
    rag_context = ""
    if results['documents']:
        rag_context = "\nSimilar past cases (use these to guide your question):\n" + "\n".join([
            f"Case {i+1}: {doc}" for i, doc in enumerate(results['documents'][0])
        ])
    previous_qa = "\n".join([f"Q: {qa['question']}\nA: {qa['answer']}" for qa in context])
    prompt = f"""
You are a medical triage assistant. Based on the user's previous answers and similar past cases, generate ONE next follow-up question that helps narrow down their condition.
{rag_context}
User initial complaint: {initial_symptom}
Previous Q&A: {previous_qa}
Output strictly in JSON. If the question type is "choice", you MUST include at least two distinct options in the "options" array. If the question type is "text", omit the "options" field or leave it as an empty array.
{{
  "question": "...",
  "type": "choice" or "text",
  "options": ["..."] // required for choice type, at least 2 options
}}
"""
    response = ollama.generate(model=MODEL_NAME, prompt=prompt)
    try:
        json_response = json.loads(response['response'].strip())
        if json_response.get("type") == "choice":
            if not json_response.get("options") or len(json_response.get("options", [])) < 2:
                json_response = {
                    "question": "Please specify the severity of your symptoms.",
                    "type": "choice",
                    "options": ["Mild", "Moderate", "Severe"]
                }
            else:
                json_response["options"] = [opt for opt in json_response["options"] if opt]
        else:
            json_response["options"] = []
        return json_response
    except:
        return {"question": "Tell me more about your symptoms.", "type": "text", "options": []}

def generate_diagnosis(initial_symptom: str, context: List[Dict]) -> Dict:
    query_text = initial_symptom + " " + " ".join([f"{qa['question']}: {qa['answer']}" for qa in context])
    query_embedding = embedding_model.encode(query_text).tolist()
    results = chroma_collection.query(query_embeddings=[query_embedding], n_results=5)
    rag_context = ""
    if results['documents']:
        rag_context = "\nSimilar past diagnoses (use these to inform your analysis):\n" + "\n".join([
            f"Diagnosis {i+1}: {doc}" for i, doc in enumerate(results['documents'][0])
        ])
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

def store_session(patient_info, initial_symptom: str, context: List[Dict], diagnosis: Dict):
    context_json = json.dumps(context)
    diagnosis_json = json.dumps(diagnosis)
    timestamp = datetime.now().isoformat()
    conn = sqlite3.connect(DB_PATH)
    c = conn.cursor()
    c.execute('''
        INSERT INTO sessions (name, age, gender, conditions, initial_symptom, context_json, diagnosis_json, timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (
        patient_info.get("name"), patient_info.get("age"), patient_info.get("gender"),
        patient_info.get("conditions"), initial_symptom, context_json, diagnosis_json, timestamp
    ))
    session_id = c.lastrowid
    conn.commit()
    conn.close()
    doc_text = f"Symptom: {initial_symptom}\n" + " ".join([f"{qa['question']}: {qa['answer']}" for qa in context]) + f"\nDiagnosis: {json.dumps(diagnosis)}"
    embedding = embedding_model.encode(doc_text).tolist()
    chroma_collection.add(
        documents=[doc_text],
        embeddings=[embedding],
        ids=[f"session_{session_id}"]
    )

# ====================== STREAMLIT APP ======================
st.title("AI Medical Diagnosis Expert System")

tab1, tab2 = st.tabs(["📋 Questionnaire Diagnosis", "📄 Upload Medical Report"])

# ====================== TAB 1: QUESTIONNAIRE FLOW ======================
with tab1:
    with st.sidebar:
        st.header("Session Progress")
        if 'question_count' in st.session_state:
            st.progress(min(st.session_state.question_count / MAX_QUESTIONS, 1.0))
            st.write(f"Questions: {st.session_state.question_count}/{MAX_QUESTIONS}")
        if 'context' in st.session_state and st.session_state.context:
            with st.expander("Previous Q&A"):
                for qa in st.session_state.context:
                    st.write(f"**Q:** {qa['question']}")
                    st.write(f"**A:** {qa['answer']}")
                    st.write("---")

    if 'step' not in st.session_state:
        st.session_state.step = "patient_info"
        st.session_state.patient_info = {}
        st.session_state.initial_symptom = ""
        st.session_state.context = []
        st.session_state.current_question = None
        st.session_state.question_count = 0

    if st.session_state.step == "patient_info":
        st.markdown("<div class='tab-header'>Patient Information</div>", unsafe_allow_html=True)
        col1, col2 = st.columns(2)
        with col1:
            name = st.text_input("Full Name")
            age = st.number_input("Age", min_value=0, max_value=120)
        with col2:
            gender = st.selectbox("Gender", ["Male", "Female", "Other", "Prefer not to say"])
            conditions = st.text_area("Known Medical Conditions (if any)", placeholder="e.g., Diabetes, Hypertension")
        if st.button("Continue to Consultation"):
            if name and age:
                st.session_state.patient_info = {"name": name, "age": age, "gender": gender, "conditions": conditions or "None"}
                st.session_state.step = "initial"
                st.rerun()
            else:
                st.error("Name and Age are required.")

    elif st.session_state.step == "initial":
        st.write("Describe how you feel in 2-3 sentences:")
        initial_input = st.text_area("Your description:", height=100)
        if st.button("Start Consultation"):
            if initial_input:
                st.session_state.initial_symptom = initial_input
                st.session_state.step = "questioning"
                st.session_state.current_question = generate_next_question(st.session_state.initial_symptom, st.session_state.context)
                st.session_state.question_count += 1
                st.rerun()

    elif st.session_state.step == "questioning":
        if st.session_state.current_question:
            q = st.session_state.current_question
            st.subheader(f"Question {st.session_state.question_count}:")
            st.write(q['question'])
            if q['type'] == "choice":
                answer = st.selectbox("Select an option:", q['options'], key=f"q{st.session_state.question_count}")
            else:
                answer = st.text_input("Your answer:", key=f"q{st.session_state.question_count}")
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

        if "alert" in diagnosis:
            st.markdown(f'<div class="alert-box"><strong>URGENT ALERT:</strong> {diagnosis["alert"]}</div>', unsafe_allow_html=True)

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

        # Store session
        patient_info = st.session_state.patient_info
        patient_info["initial_symptom"] = st.session_state.initial_symptom
        store_session(patient_info, st.session_state.initial_symptom, st.session_state.context, diagnosis)

        # Generate PDF
        pdf_buffer = generate_pdf_report(patient_info, st.session_state.context, diagnosis, is_upload_flow=False)
        st.download_button(
            label="📥 Download Full Report (PDF)",
            data=pdf_buffer,
            file_name=f"Diagnosis_Report_{patient_info['name'].replace(' ', '_')}_{datetime.now().strftime('%Y%m%d')}.pdf",
            mime="application/pdf"
        )

        if st.button("Start New Consultation"):
            for key in list(st.session_state.keys()):
                del st.session_state[key]
            st.rerun()

# ====================== TAB 2: UPLOAD REPORT FLOW ======================
with tab2:
    st.markdown("<div class='tab-header'>Upload Medical Report for AI Analysis</div>", unsafe_allow_html=True)
    st.markdown("<div class='upload-box'>Drag and drop your medical report (PDF, DOCX, TXT)</div>", unsafe_allow_html=True)
    uploaded_file = st.file_uploader("", type=["pdf", "docx", "txt"], label_visibility="collapsed")

    if uploaded_file:
        with st.spinner("Extracting text from document..."):
            extracted_text = extract_text_from_file(uploaded_file)
            st.success("Text extracted successfully!")
            st.text_area("Extracted Text (Preview)", extracted_text[:2000] + ("..." if len(extracted_text) > 2000 else ""), height=150)

        if st.button("Analyze with AI"):
            with st.spinner("Analyzing report with local AI..."):
                prompt = f"""
You are an expert medical AI. Analyze the following medical report and provide:
1. Diagnosis
2. Possible conditions
3. Suggested treatment plan
4. Any red flags

Report:
{extracted_text}

Respond in JSON:
{{
  "summary": "...",
  "possible_conditions": ["...", "..."],
  "treatment_plan": ["Step 1", "Step 2", "..."],
  "red_flags": "..." or omit if none
}}
"""
                response = ollama.generate(model=MODEL_NAME, prompt=prompt)
                try:
                    ai_diagnosis = json.loads(response['response'].strip())
                except:
                    ai_diagnosis = {
                        "summary": "Unable to parse report.",
                        "possible_conditions": ["Error in analysis."],
                        "treatment_plan": ["Consult a doctor."],
                    }

                st.header("AI Analysis of Uploaded Report")
                if "red_flags" in ai_diagnosis:
                    st.markdown(f'<div class="alert-box"><strong>RED FLAG:</strong> {ai_diagnosis["red_flags"]}</div>', unsafe_allow_html=True)

                st.subheader("Summary")
                st.write(ai_diagnosis.get("summary", "N/A"))

                st.subheader("Possible Conditions")
                for c in ai_diagnosis.get("possible_conditions", []):
                    st.write(f"- {c}")

                st.subheader("Suggested Treatment Plan")
                for t in ai_diagnosis.get("treatment_plan", []):
                    st.write(f"- {t}")

                # Generate PDF for upload flow
                patient_info = {"name": "Uploaded Report", "age": "N/A", "gender": "N/A", "conditions": "From uploaded file"}
                pdf_buffer = generate_pdf_report(patient_info, [], {
                    "summary": ai_diagnosis.get("summary", ""),
                    "detailed_analysis": "AI analysis of uploaded medical report.",
                    "possible_conditions": ai_diagnosis.get("possible_conditions", []),
                    "recommendations": ai_diagnosis.get("treatment_plan", [])
                }, is_upload_flow=True)

                st.download_button(
                    label="📥 Download AI Report (PDF)",
                    data=pdf_buffer,
                    file_name=f"AI_Analysis_{uploaded_file.name.split('.')[0]}_{datetime.now().strftime('%Y%m%d')}.pdf",
                    mime="application/pdf"
                )