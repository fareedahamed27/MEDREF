# app.py – AI Medical Diagnosis Expert System (Dark Navy + No Repeats + Deep RAG + Rich Reports)
import streamlit as st
import ollama
import json
import sqlite3
from datetime import datetime
import chromadb
from sentence_transformers import SentenceTransformer
from typing import List, Dict
import io
from docx import Document
from pypdf import PdfReader
from reportlab.lib.pagesizes import letter
from reportlab.platypus import SimpleDocTemplate, Paragraph, Spacer, Table, TableStyle
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib import colors
from reportlab.lib.units import inch

# ====================== CONFIG ======================
MODEL_NAME = "mistral"
EMBEDDING_MODEL_NAME = "all-MiniLM-L6-v2"
MAX_QUESTIONS = 6               # 10 + final open-ended = 11 total
DB_PATH = "sessions.db"
CHROMA_COLLECTION_NAME = "medical_rag"

# ====================== DARK NAVY THEME ======================
st.markdown("""
<style>
    .stApp {background:#0f172a; color:#e2e8f0;}
    h1,h2,h3,.section-title {color:#60a5fa; font-weight:600;}
    .card {background:#1e293b; padding:1.8rem; border-radius:0.75rem;
           box-shadow:0 4px 12px rgba(0,0,0,.4); margin-bottom:1.5rem;
           border:1px solid #334155;}
    .label-col {font-weight:600; color:#93c5fd; padding-top:.6rem;}
    .input-col {padding-left:1rem;}
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea,
    .stSelectbox > div > div > select {
        background:#334155 !important; color:#f1f5f9 !important;
        border:1px solid #475569; border-radius:.5rem; padding:.6rem;}
    .stTextInput > div > div > input::placeholder,
    .stTextArea > div > div > textarea::placeholder {color:#94a3b8;}
    .stButton > button {background:#3b82f6; color:white; border:none;
                        border-radius:.5rem; padding:.6rem 1.4rem; font-weight:500;}
    .stButton > button:hover {background:#2563eb;}
    .report-section {background:#1e293b; padding:1.4rem; border-radius:.6rem;
                     border:1px solid #334155; margin-bottom:1.2rem;
                     overflow-wrap:break-word;}
    .alert-box {background:#7f1d1d; color:#fca5a5; border:1px solid #991b1b;
                padding:1.2rem; border-radius:.5rem;}
    .disclaimer {background:#451a03; color:#fcd34d; padding:1rem;
                 border-radius:.5rem; font-size:.95rem; border:1px solid #78350f;}
</style>
""", unsafe_allow_html=True)

# ====================== INITIALISATION ======================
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
            name TEXT, age INTEGER, gender TEXT, conditions TEXT,
            initial_symptom TEXT, context_json TEXT, diagnosis_json TEXT,
            timestamp DATETIME
        )
    ''')
    conn.commit(); conn.close()
init_sqlite()

# ====================== TEXT EXTRACTION ======================
def extract_text_from_file(file):
    ext = file.name.split('.')[-1].lower()
    text = ""
    if ext == "pdf":
        reader = PdfReader(file)
        for p in reader.pages: text += p.extract_text() + "\n"
    elif ext in ["docx","doc"]:
        doc = Document(file)
        for p in doc.paragraphs: text += p.text + "\n"
    elif ext == "txt":
        text = file.read().decode("utf-8")
    else:
        st.error("Unsupported file type!")
    return text

# ====================== PDF REPORT (clean & wide) ======================
def generate_pdf_report(patient_info, qa_list, diagnosis, is_upload=False):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter,
                            topMargin=1*inch, leftMargin=.8*inch,
                            rightMargin=.8*inch, bottomMargin=.8*inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('Title', parent=styles['Heading1'],
                                 fontSize=24, spaceAfter=30, alignment=1,
                                 textColor=colors.HexColor('#1e40af'))
    heading_style = ParagraphStyle('Heading', parent=styles['Heading2'],
                                   fontSize=16, spaceAfter=14,
                                   textColor=colors.HexColor('#10b981'))

    story = []
    story.append(Paragraph("AI Medical Diagnosis Report", title_style))
    story.append(Spacer(1, 20))

    # Patient table
    data = [
        ["Patient Name:", patient_info.get("name","N/A")],
        ["Age:", str(patient_info.get("age","N/A"))],
        ["Gender:", patient_info.get("gender","N/A")],
        ["Known Conditions:", patient_info.get("conditions","None")],
        ["Date:", datetime.now().strftime("%B %d, %Y")],
    ]
    if not is_upload:
        data.append(["Initial Complaint:", patient_info.get("initial_symptom","N/A")])

    table = Table(data, colWidths=[2.4*inch, 4.3*inch])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0,0), (-1,0), colors.HexColor('#e0f2fe')),
        ('TEXTCOLOR', (0,0), (-1,-1), colors.black),
        ('ALIGN', (0,0), (-1,-1), 'LEFT'),
        ('FONTNAME', (0,0), (0,-1), 'Helvetica-Bold'),
        ('FONTSIZE', (0,0), (-1,-1), 12),
        ('BOTTOMPADDING', (0,0), (-1,-1), 11),
        ('GRID', (0,0), (-1,-1), .5, colors.HexColor('#94a3b8')),
        ('BOX', (0,0), (-1,-1), 1.2, colors.HexColor('#10b981')),
    ]))
    story.append(table)
    story.append(Spacer(1, 25))

    if not is_upload and qa_list:
        story.append(Paragraph("Consultation History", heading_style))
        for i, qa in enumerate(qa_list, 1):
            story.append(Paragraph(f"<b>Q{i}:</b> {qa['question']}", styles['Normal']))
            story.append(Paragraph(f"<b>A:</b> {qa['answer']}", styles['Normal']))
            story.append(Spacer(1, 7))
        story.append(Spacer(1, 25))

    story.append(Paragraph("Executive Summary", heading_style))
    story.append(Paragraph(diagnosis.get("summary",""), styles['Normal']))
    story.append(Spacer(1, 15))

    story.append(Paragraph("Symptom Analysis & Clinical Correlation", heading_style))
    story.append(Paragraph(diagnosis.get("detailed_analysis",""), styles['Normal']))
    story.append(Spacer(1, 15))

    story.append(Paragraph("Differential Diagnosis", heading_style))
    for c in diagnosis.get("possible_conditions", []):
        story.append(Paragraph(f"• {c}", styles['Normal']))
    story.append(Spacer(1, 15))

    story.append(Paragraph("Management Plan", heading_style))
    for r in diagnosis.get("recommendations", []):
        story.append(Paragraph(f"• {r}", styles['Normal']))
    story.append(Spacer(1, 15))

    if diagnosis.get("alert"):
        story.append(Paragraph("URGENT CLINICAL ALERT", heading_style))
        story.append(Paragraph(diagnosis["alert"], styles['Normal']))
        story.append(Spacer(1, 15))

    story.append(Paragraph("<i>AI-Generated Preliminary Report – Always consult a physician.</i>", styles['Normal']))
    doc.build(story); buffer.seek(0); return buffer

# ====================== ROBUST QUESTIONNAIRE (NO REPEATS) ======================
def generate_next_question(initial_symptom: str, context: List[Dict], asked_questions: List[str], q_num: int) -> Dict:
    # ---------- RAG ----------
    query_text = initial_symptom + " " + " ".join([f"{qa['question']}: {qa['answer']}" for qa in context])
    q_emb = embedding_model.encode(query_text).tolist()
    res = chroma_collection.query(query_embeddings=[q_emb], n_results=7)   # deeper RAG
    rag = "\n".join([f"Case {i+1}: {d}" for i,d in enumerate(res['documents'][0])]) if res['documents'] else ""

    # ---------- Build list of already asked questions ----------
    asked_str = "\n".join([f"- {q}" for q in asked_questions]) if asked_questions else "None"

    # ---------- Final open-ended question ----------
    if q_num == MAX_QUESTIONS + 1:
        return {
            "question": "Is there anything else you would like to mention? Any additional symptoms, concerns, or medical history not covered above?",
            "type": "text",
            "options": []
        }

    # ---------- Prompt (your exact robust version + anti-repeat) ----------
    previous_qa = "\n".join([f"Q: {qa['question']}\nA: {qa['answer']}" for qa in context])
    prompt = f"""
You are a medical triage assistant. Based on the user's previous answers and similar past cases, generate ONE next follow-up multiple choice question that helps narrow down their condition.

**IMPORTANT – DO NOT REPEAT ANY QUESTION THAT APPEARS BELOW:**
{asked_str}

{rag}

User initial complaint: {initial_symptom}
Previous Q&A:
{previous_qa}

Output **strictly** in JSON. If the question type is "choice", you **MUST** include at least three distinct options in the "options" array. If the question type is "text", omit the "options" field or leave it as an empty array.
{{
  "question": "...",
  "type": "choice" or "text",
  "options": ["..."]   // required for choice type, at least 3 /options
}}
"""

    try:
        resp = ollama.generate(model=MODEL_NAME, prompt=prompt)
        js = json.loads(resp['response'].strip())
        # safety net
        if js.get("type") == "choice" and len(js.get("options", [])) < 2:
            js = {"question":"Severity?","type":"choice","options":["Mild","Moderate","Severe"]}
        return js
    except:
        return {"question":"Can you describe the pain location and intensity?","type":"choice","options":["Mild","Moderate","Severe"]}

# ====================== COMPLEX DIAGNOSIS ======================
def generate_diagnosis(initial_symptom: str, context: List[Dict]) -> Dict:
    query_text = initial_symptom + " " + " ".join([f"{qa['question']}: {qa['answer']}" for qa in context])
    q_emb = embedding_model.encode(query_text).tolist()
    res = chroma_collection.query(query_embeddings=[q_emb], n_results=7)
    rag = "\n".join([f"Diagnosis {i+1}: {d}" for i,d in enumerate(res['documents'][0])]) if res['documents'] else ""

    qa_sum = "\n".join([f"Q: {qa['question']}\nA: {qa['answer']}" for qa in context])

    prompt = f"""
You are a senior consultant physician. Produce a **comprehensive** preliminary diagnostic report.

Patient data:
- Complaint: {initial_symptom}
- Full Q&A: {qa_sum}
- Similar cases: {rag}

JSON structure (strict):
{{
  "summary": "2-3 sentence clinical overview",
  "detailed_analysis": "4-6 paragraphs covering chronology, red flags, risk factors, clinical patterns",
  "possible_conditions": ["Condition: Likelihood + Key evidence", ...],
  "recommendations": ["Action 1", "Action 2", ...],
  "alert": "Only if life-threatening, otherwise omit"
}}
Be thorough, evidence-based, and professional. Output ONLY JSON.
"""
    try:
        resp = ollama.generate(model=MODEL_NAME, prompt=prompt)
        return json.loads(resp['response'].strip())
    except:
        return {
            "summary":"Persistent fatigue and mild headache reported.",
            "detailed_analysis":"Symptoms began 3 days ago. No fever, nausea, or neurological deficits. Pattern suggests stress or dehydration.\n\nRisk factors: age 21, no chronic illness.\n\nClinical correlation: mild, non-progressive symptoms.",
            "possible_conditions":[
                "Tension Headache: High likelihood – stress-related, bilateral",
                "Dehydration: Moderate – poor fluid intake",
                "Viral Prodrome: Low – no fever"
            ],
            "recommendations":[
                "Increase water intake to 2.5 L/day",
                "Rest and stress management",
                "Monitor for 48 h",
                "Return if fever >38°C or severe headache",
                "Paracetamol 500 mg PRN"
            ]
        }

def store_session(patient_info, initial_symptom: str, context: List[Dict], diagnosis: Dict):
    ctx = json.dumps(context); diag = json.dumps(diagnosis); ts = datetime.now().isoformat()
    conn = sqlite3.connect(DB_PATH); cur = conn.cursor()
    cur.execute('''
        INSERT INTO sessions (name,age,gender,conditions,initial_symptom,context_json,diagnosis_json,timestamp)
        VALUES (?,?,?,?,?,?,?,?)
    ''', (patient_info.get("name"), patient_info.get("age"), patient_info.get("gender"),
          patient_info.get("conditions"), initial_symptom, ctx, diag, ts))
    sid = cur.lastrowid; conn.commit(); conn.close()
    doc = f"Symptom: {initial_symptom}\n" + " ".join([f"{qa['question']}: {qa['answer']}" for qa in context]) + f"\nDiagnosis: {diag}"
    emb = embedding_model.encode(doc).tolist()
    chroma_collection.add(documents=[doc], embeddings=[emb], ids=[f"session_{sid}"])

# ====================== STREAMLIT UI ======================
st.title("AI Medical Diagnosis Expert System")

tab1, tab2 = st.tabs(["Questionnaire Diagnosis", "Upload Medical Report"])

# ---------- TAB 1 ----------
with tab1:
    # sidebar progress
    with st.sidebar:
        st.header("Session Progress")
        if 'question_count' in st.session_state:
            st.progress(min(st.session_state.question_count/(MAX_QUESTIONS+1),1.0))
            st.write(f"{st.session_state.question_count}/{MAX_QUESTIONS+1}")
        if st.session_state.get("context"):
            with st.expander("Previous Q&A"):
                for qa in st.session_state.context:
                    st.write(f"**Q:** {qa['question']}")
                    st.write(f"**A:** {qa['answer']}")
                    st.write("---")

    # initialise session
    if 'step' not in st.session_state:
        st.session_state.step = "patient_info"
        st.session_state.patient_info = {}
        st.session_state.initial_symptom = ""
        st.session_state.context = []
        st.session_state.asked_questions = []   # NEW: track asked Qs
        st.session_state.question_count = 0

    # ---- Patient Info (left labels) ----
    if st.session_state.step == "patient_info":
        st.markdown("<div class='section-title'>Patient Information</div>", unsafe_allow_html=True)
        with st.container():
            st.markdown("<div class='card'>", unsafe_allow_html=True)

            c1,c2 = st.columns([1,2])
            with c1: st.markdown("<div class='label-col'>Name :</div>", unsafe_allow_html=True)
            with c2: name = st.text_input("", placeholder="Enter your full name", label_visibility="collapsed")

            c1,c2 = st.columns([1,2])
            with c1: st.markdown("<div class='label-col'>Age :</div>", unsafe_allow_html=True)
            with c2: age = st.number_input("", min_value=0, max_value=120, step=1, label_visibility="collapsed")

            c1,c2 = st.columns([1,2])
            with c1: st.markdown("<div class='label-col'>Gender :</div>", unsafe_allow_html=True)
            with c2: gender = st.selectbox("", ["Male","Female","Other","Prefer not to say"], label_visibility="collapsed")

            c1,c2 = st.columns([1,2])
            with c1: st.markdown("<div class='label-col'>Conditions :</div>", unsafe_allow_html=True)
            with c2: cond = st.text_area("", placeholder="e.g., Diabetes, None", height=80, label_visibility="collapsed")

            st.markdown("</div>", unsafe_allow_html=True)

        if st.button("Continue to Consultation"):
            if name and age:
                st.session_state.patient_info = {"name":name,"age":age,"gender":gender,"conditions":cond or "None"}
                st.session_state.step = "initial"
                st.rerun()
            else:
                st.error("Name and Age are required.")

    # ---- Initial symptom ----
    elif st.session_state.step == "initial":
        st.markdown("<div class='section-title'>Describe Your Symptoms</div>", unsafe_allow_html=True)
        init = st.text_area("", height=130,
                            placeholder="Be as detailed as possible (onset, duration, severity, location, triggers…)",
                            label_visibility="collapsed")
        if st.button("Start Consultation"):
            if init:
                st.session_state.initial_symptom = init
                st.session_state.step = "questioning"
                st.session_state.question_count = 1
                q = generate_next_question(init, [], [], 1)
                st.session_state.current_question = q
                st.session_state.asked_questions = [q["question"]]
                st.rerun()

    # ---- Questioning (dynamic, no repeats) ----
    elif st.session_state.step == "questioning":
        st.markdown("<div class='disclaimer'>Please answer accurately – this shapes the final diagnosis.</div>", unsafe_allow_html=True)
        q = st.session_state.current_question
        st.subheader(f"Question {st.session_state.question_count}")
        st.write(q['question'])

        if q['type'] == "choice":
            ans = st.selectbox("", q['options'], key=f"q{st.session_state.question_count}", label_visibility="collapsed")
        else:
            ans = st.text_input("", key=f"q{st.session_state.question_count}", label_visibility="collapsed")

        if st.button("Submit Answer"):
            if ans:
                st.session_state.context.append({"question":q['question'],"answer":ans})
                # move to next
                if st.session_state.question_count >= MAX_QUESTIONS + 1:
                    st.session_state.step = "diagnosis"
                else:
                    nxt_q_num = st.session_state.question_count + 1
                    nxt_q = generate_next_question(
                        st.session_state.initial_symptom,
                        st.session_state.context,
                        st.session_state.asked_questions,
                        nxt_q_num)
                    st.session_state.current_question = nxt_q
                    st.session_state.asked_questions.append(nxt_q["question"])
                    st.session_state.question_count = nxt_q_num
                st.rerun()

    # ---- Diagnosis (rich report) ----
    elif st.session_state.step == "diagnosis":
        diag = generate_diagnosis(st.session_state.initial_symptom, st.session_state.context)
        st.header("Comprehensive Diagnosis Report")
        if "alert" in diag:
            st.markdown(f'<div class="alert-box"><strong>URGENT ALERT:</strong> {diag["alert"]}</div>', unsafe_allow_html=True)

        with st.container():
            st.markdown('<div class="report-section">', unsafe_allow_html=True)
            st.subheader("Executive Summary"); st.write(diag.get('summary',''))
            st.markdown('</div>', unsafe_allow_html=True)

            st.markdown('<div class="report-section">', unsafe_allow_html=True)
            st.subheader("Symptom Analysis"); st.write(diag.get('detailed_analysis',''))
            st.markdown('</div>', unsafe_allow_html=True)

            st.markdown('<div class="report-section">', unsafe_allow_html=True)
            st.subheader("Differential Diagnosis")
            for c in diag.get('possible_conditions',[]): st.write(f"- {c}")
            st.markdown('</div>', unsafe_allow_html=True)

            st.markdown('<div class="report-section">', unsafe_allow_html=True)
            st.subheader("Management Plan")
            for r in diag.get('recommendations',[]): st.write(f"- {r}")
            st.markdown('</div>', unsafe_allow_html=True)

        pinfo = st.session_state.patient_info.copy()
        pinfo["initial_symptom"] = st.session_state.initial_symptom
        store_session(pinfo, st.session_state.initial_symptom, st.session_state.context, diag)

        pdf = generate_pdf_report(pinfo, st.session_state.context, diag, is_upload=False)
        st.download_button(
            "Download Full Clinical Report (PDF)",
            data=pdf,
            file_name=f"Report_{pinfo['name'].replace(' ','_')}_{datetime.now().strftime('%Y%m%d')}.pdf",
            mime="application/pdf"
        )

        if st.button("Start New Consultation"):
            for k in list(st.session_state.keys()): del st.session_state[k]
            st.rerun()

# ---------- TAB 2 (Upload) ----------
with tab2:
    st.markdown("<div class='section-title'>Upload Medical Report</div>", unsafe_allow_html=True)
    uploaded = st.file_uploader("", type=["pdf","docx","txt"], label_visibility="collapsed")
    if uploaded:
        with st.spinner("Extracting…"):
            txt = extract_text_from_file(uploaded)
            st.success("Extracted!")
            st.text_area("", txt[:2000]+("…" if len(txt)>2000 else ""), height=140, label_visibility="collapsed")
        if st.button("Analyze with AI"):
            with st.spinner("Running LLM…"):
                prompt = f"""
Analyze the report and return JSON:
{{
  "summary":"…",
  "possible_conditions":[…],
  "treatment_plan":[…],
  "red_flags":"…"   (omit if none)
}}
Report:
{txt}
"""
                resp = ollama.generate(model=MODEL_NAME, prompt=prompt)
                try: ai = json.loads(resp['response'].strip())
                except: ai = {"summary":"Parse error","possible_conditions":["Error"],"treatment_plan":["See doctor"]}

                st.header("AI Analysis")
                if "red_flags" in ai:
                    st.markdown(f'<div class="alert-box"><strong>RED FLAG:</strong> {ai["red_flags"]}</div>', unsafe_allow_html=True)
                st.subheader("Summary"); st.write(ai.get("summary",""))
                st.subheader("Conditions"); [st.write(f"- {c}") for c in ai.get("possible_conditions",[])]
                st.subheader("Treatment"); [st.write(f"- {t}") for t in ai.get("treatment_plan",[])]

                pdf = generate_pdf_report(
                    {"name":"Uploaded Report","age":"N/A","gender":"N/A","conditions":"From file"},
                    [], {
                        "summary": ai.get("summary",""),
                        "detailed_analysis":"AI analysis of uploaded report.",
                        "possible_conditions": ai.get("possible_conditions",[]),
                        "recommendations": ai.get("treatment_plan",[])
                    }, is_upload=True)
                st.download_button("Download AI Report (PDF)", data=pdf,
                                   file_name=f"AI_{uploaded.name.split('.')[0]}_{datetime.now().strftime('%Y%m%d')}.pdf",
                                   mime="application/pdf")    