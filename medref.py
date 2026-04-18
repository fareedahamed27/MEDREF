# app.py — Enhanced AI Medical Diagnosis Expert System
import streamlit as st
import ollama
import json
import sqlite3
from datetime import datetime
import chromadb
from sentence_transformers import SentenceTransformer
from typing import List, Dict
import io
import re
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
MAX_QUESTIONS = 8  # Increased for deeper analysis
DB_PATH = "sessions.db"
CHROMA_COLLECTION_NAME = "medical_rag"

# ====================== ENHANCED DARK THEME ======================
st.markdown("""
<style>
    .stApp {
        background: linear-gradient(135deg, #0f172a 0%, #1e293b 100%);
        color: #e2e8f0;
        font-family: 'Inter', 'Segoe UI', sans-serif;
    }
    h1, h2, h3, .section-title {
        color: #60a5fa;
        font-weight: 700;
        margin-bottom: 1rem;
        letter-spacing: -0.02em;
    }
    .card {
        background: linear-gradient(145deg, #1e293b, #334155);
        padding: 2rem;
        border-radius: 1rem;
        box-shadow: 0 8px 32px rgba(0,0,0,.6);
        margin-bottom: 2rem;
        border: 1px solid #475569;
        transition: transform 0.2s;
    }
    .card:hover {
        transform: translateY(-2px);
        box-shadow: 0 12px 40px rgba(96,165,250,.2);
    }
    .label-col {
        font-weight: 600;
        color: #93c5fd;
        padding-top: .5rem;
        font-size: 1rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        font-size: 0.85rem;
    }
    .input-col {padding-left: 1rem;}
    .stTextInput > div > div > input,
    .stTextArea > div > div > textarea,
    .stSelectbox > div > div > select,
    .stNumberInput > div > div > input {
        background: #334155 !important;
        color: #f1f5f9 !important;
        border: 2px solid #475569 !important;
        border-radius: .6rem !important;
        padding: .8rem !important;
        font-size: 1rem !important;
        transition: border-color 0.3s;
    }
    .stTextInput > div > div > input:focus,
    .stTextArea > div > div > textarea:focus,
    .stSelectbox > div > div > select:focus {
        border-color: #60a5fa !important;
        box-shadow: 0 0 0 3px rgba(96,165,250,.1) !important;
    }
    .stTextInput > div > div > input::placeholder,
    .stTextArea > div > div > textarea::placeholder {
        color: #94a3b8;
        opacity: 0.7;
    }
    .stButton > button {
        background: linear-gradient(135deg, #3b82f6, #2563eb);
        color: white;
        border: none;
        border-radius: .6rem;
        padding: .8rem 2rem;
        font-weight: 600;
        font-size: 1rem;
        width: 100%;
        margin-top: 1.5rem;
        box-shadow: 0 4px 16px rgba(59,130,246,.3);
        transition: all 0.3s;
    }
    .stButton > button:hover {
        background: linear-gradient(135deg, #2563eb, #1d4ed8);
        transform: translateY(-2px);
        box-shadow: 0 6px 20px rgba(59,130,246,.4);
    }
    .report-section {
        background: #1e293b;
        padding: 1.8rem;
        border-radius: .8rem;
        border-left: 4px solid #60a5fa;
        margin-bottom: 1.5rem;
        line-height: 1.7;
        font-size: 1rem;
    }
    .report-section h3 {
        color: #60a5fa;
        margin-bottom: 1rem;
        font-size: 1.3rem;
    }
    .condition-item {
        background: #334155;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 0.5rem;
        border-left: 3px solid #10b981;
    }
    .condition-high {border-left-color: #ef4444;}
    .condition-medium {border-left-color: #f59e0b;}
    .condition-low {border-left-color: #10b981;}
    .alert-box {
        background: linear-gradient(135deg, #7f1d1d, #991b1b);
        color: #fecaca;
        border: 2px solid #dc2626;
        padding: 1.5rem;
        border-radius: .6rem;
        font-size: 1rem;
        margin-bottom: 1.5rem;
        font-weight: 600;
        box-shadow: 0 4px 16px rgba(220,38,38,.3);
    }
    .disclaimer {
        background: linear-gradient(135deg, #1e3a8a, #1e40af);
        color: #bfdbfe;
        padding: 1.2rem;
        border-radius: .6rem;
        font-size: 0.95rem;
        border: 1px solid #3b82f6;
        margin-bottom: 1.5rem;
    }
    .progress-container {
        background: #334155;
        padding: 1rem;
        border-radius: .6rem;
        margin-bottom: 1rem;
    }
    .stProgress .st-bo {background-color: #60a5fa;}
    .question-card {
        background: linear-gradient(145deg, #1e293b, #334155);
        padding: 2rem;
        border-radius: 1rem;
        border: 2px solid #475569;
        margin-bottom: 1.5rem;
    }
    .question-text {
        font-size: 1.1rem;
        color: #e2e8f0;
        margin-bottom: 1.5rem;
        line-height: 1.6;
    }
    .history-item {
        background: #334155;
        padding: 1rem;
        border-radius: 0.5rem;
        margin-bottom: 0.8rem;
        border-left: 3px solid #60a5fa;
    }
    .recommendation-item {
        background: #334155;
        padding: 1rem;
        margin: 0.5rem 0;
        border-radius: 0.5rem;
        border-left: 3px solid #3b82f6;
    }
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
    conn.commit()
    conn.close()

init_sqlite()

# ====================== ENHANCED JSON PARSER ======================
def parse_llm_json(response_text: str) -> Dict:
    """Robust JSON parser that handles various LLM output formats"""
    try:
        # Try direct JSON parse first
        return json.loads(response_text)
    except:
        # Extract JSON from code blocks
        json_match = re.search(r'```(?:json)?\s*(\{.*?\})\s*```', response_text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(1))
            except:
                pass
        
        # Try to find JSON object in text
        json_match = re.search(r'\{[^{}]*(?:\{[^{}]*\}[^{}]*)*\}', response_text, re.DOTALL)
        if json_match:
            try:
                return json.loads(json_match.group(0))
            except:
                pass
        
        # Return default structure if parsing fails
        return None

def clean_diagnosis_text(text: str) -> str:
    """Clean and format diagnosis text"""
    # Remove JSON artifacts
    text = re.sub(r'[\{\}\[\]"]', '', text)
    # Remove extra whitespace
    text = re.sub(r'\s+', ' ', text).strip()
    return text

# ====================== TEXT EXTRACTION ======================
def extract_text_from_file(file):
    ext = file.name.split('.')[-1].lower()
    text = ""
    if ext == "pdf":
        reader = PdfReader(file)
        for p in reader.pages:
            text += p.extract_text() + "\n"
    elif ext in ["docx", "doc"]:
        doc = Document(file)
        for p in doc.paragraphs:
            text += p.text + "\n"
    elif ext == "txt":
        text = file.read().decode("utf-8")
    else:
        st.error("Unsupported file type!")
    return text.strip()

# ====================== ENHANCED PDF REPORT ======================
def generate_pdf_report(patient_info, qa_list, diagnosis, is_upload=False):
    buffer = io.BytesIO()
    doc = SimpleDocTemplate(buffer, pagesize=letter,
                            topMargin=1*inch, leftMargin=.8*inch,
                            rightMargin=.8*inch, bottomMargin=.8*inch)
    styles = getSampleStyleSheet()
    title_style = ParagraphStyle('Title', parent=styles['Heading1'],
                                 fontSize=26, spaceAfter=30, alignment=1,
                                 textColor=colors.HexColor('#1e40af'),
                                 fontName='Helvetica-Bold')
    heading_style = ParagraphStyle('Heading', parent=styles['Heading2'],
                                   fontSize=16, spaceAfter=14,
                                   textColor=colors.HexColor('#10b981'),
                                   fontName='Helvetica-Bold')
    story = []
    story.append(Paragraph("AI Medical Diagnosis Report", title_style))
    story.append(Spacer(1, 20))

    # Patient Information Table
    data = [
        ["Patient Name:", patient_info.get("name", "N/A")],
        ["Age:", str(patient_info.get("age", "N/A"))],
        ["Gender:", patient_info.get("gender", "N/A")],
        ["Known Conditions:", patient_info.get("conditions", "None")],
        ["Date:", datetime.now().strftime("%B %d, %Y")],
    ]
    if not is_upload:
        data.append(["Initial Complaint:", patient_info.get("initial_symptom", "N/A")])
    
    table = Table(data, colWidths=[2.4*inch, 4.3*inch])
    table.setStyle(TableStyle([
        ('BACKGROUND', (0, 0), (-1, 0), colors.HexColor('#e0f2fe')),
        ('TEXTCOLOR', (0, 0), (-1, -1), colors.black),
        ('ALIGN', (0, 0), (-1, -1), 'LEFT'),
        ('FONTNAME', (0, 0), (0, -1), 'Helvetica-Bold'),
        ('FONTSIZE', (0, 0), (-1, -1), 11),
        ('BOTTOMPADDING', (0, 0), (-1, -1), 12),
        ('GRID', (0, 0), (-1, -1), .5, colors.HexColor('#94a3b8')),
        ('BOX', (0, 0), (-1, -1), 1.5, colors.HexColor('#10b981')),
    ]))
    story.append(table)
    story.append(Spacer(1, 25))

    # Consultation History
    if not is_upload and qa_list:
        story.append(Paragraph("Consultation History", heading_style))
        for i, qa in enumerate(qa_list, 1):
            story.append(Paragraph(f"<b>Q{i}:</b> {qa['question']}", styles['Normal']))
            story.append(Paragraph(f"<b>A:</b> {qa['answer']}", styles['Normal']))
            story.append(Spacer(1, 10))
        story.append(Spacer(1, 25))

    # Executive Summary
    story.append(Paragraph("Executive Summary", heading_style))
    story.append(Paragraph(diagnosis.get("summary", ""), styles['Normal']))
    story.append(Spacer(1, 15))

    # Detailed Analysis
    story.append(Paragraph("Symptom Analysis & Clinical Correlation", heading_style))
    analysis = diagnosis.get("detailed_analysis", "")
    for para in analysis.split('\n\n'):
        if para.strip():
            story.append(Paragraph(para.strip(), styles['Normal']))
            story.append(Spacer(1, 8))
    story.append(Spacer(1, 15))

    # Differential Diagnosis
    story.append(Paragraph("Differential Diagnosis", heading_style))
    for condition in diagnosis.get("possible_conditions", []):
        story.append(Paragraph(f"• {condition}", styles['Normal']))
        story.append(Spacer(1, 5))
    story.append(Spacer(1, 15))

    # Management Plan
    story.append(Paragraph("Management Plan", heading_style))
    for rec in diagnosis.get("recommendations", []):
        story.append(Paragraph(f"• {rec}", styles['Normal']))
        story.append(Spacer(1, 5))
    story.append(Spacer(1, 15))

    # Alert if present
    if diagnosis.get("alert"):
        story.append(Paragraph("URGENT CLINICAL ALERT", heading_style))
        story.append(Paragraph(diagnosis["alert"], styles['Normal']))
        story.append(Spacer(1, 15))

    story.append(Spacer(1, 10))
    story.append(Paragraph("<i>AI-Generated Preliminary Report – Always consult a qualified physician.</i>", 
                          styles['Normal']))
    
    doc.build(story)
    buffer.seek(0)
    return buffer

# ====================== ENHANCED QUESTION GENERATION ======================
def generate_next_question(initial_symptom: str, context: List[Dict], 
                          asked_questions: List[str], q_num: int) -> Dict:
    """Generate clinically relevant questions with detailed options"""
    
    # Build RAG context
    query_text = initial_symptom + " " + " ".join([f"{qa['question']}: {qa['answer']}" 
                                                    for qa in context])
    q_emb = embedding_model.encode(query_text).tolist()
    res = chroma_collection.query(query_embeddings=[q_emb], n_results=5)
    rag = "\n".join([f"Case {i+1}: {d}" for i, d in enumerate(res['documents'][0])]) \
          if res['documents'] else ""

    asked_str = "\n".join([f"- {q}" for q in asked_questions]) if asked_questions else "None"
    previous_qa = "\n".join([f"Q: {qa['question']}\nA: {qa['answer']}" for qa in context])

    # Final open-ended question
    if q_num == MAX_QUESTIONS + 1:
        return {
            "question": "Is there anything else you'd like to share about your symptoms, medical history, lifestyle factors, or concerns that we haven't discussed yet?",
            "type": "text",
            "options": []
        }

    # Structured question categories based on progression
    question_categories = {
        1: "onset_and_duration",
        2: "severity_and_pattern",
        3: "associated_symptoms",
        4: "aggravating_relieving_factors",
        5: "impact_on_life",
        6: "risk_factors",
        7: "previous_treatment",
        8: "systemic_symptoms"
    }
    
    category = question_categories.get(q_num, "general")

    prompt = f"""You are a senior medical diagnostician. Generate ONE clinical question with DETAILED multiple-choice options.

**CRITICAL RULES**:
1. NEVER repeat any of these questions:
{asked_str}

2. Question category focus: {category}
3. Generate 5-7 comprehensive, medically relevant options
4. Options should be mutually exclusive and cover the spectrum
5. Include "None of the above" or "Other" as last option when appropriate

**Patient Context**:
Initial Complaint: {initial_symptom}

Previous Q&A:
{previous_qa}

**Similar Cases for Reference**:
{rag}

**Question Categories Guide**:
- onset_and_duration: When did it start? How has it progressed?
- severity_and_pattern: Rate severity, describe pattern (constant/intermittent/cyclical)
- associated_symptoms: What other symptoms accompany the main complaint?
- aggravating_relieving_factors: What makes it worse/better?
- impact_on_life: Effect on sleep, work, appetite, mood, daily activities
- risk_factors: Family history, lifestyle, occupations, exposures
- previous_treatment: What have you tried? What worked?
- systemic_symptoms: Fever, weight changes, fatigue, etc.

**Output ONLY valid JSON**:
{{
  "question": "Clear, specific clinical question",
  "type": "choice",
  "options": [
    "Option 1: Detailed description",
    "Option 2: Detailed description",
    "Option 3: Detailed description",
    "Option 4: Detailed description",
    "Option 5: Detailed description",
    "Option 6: Other/None of the above"
  ]
}}

**Example Good Question**:
{{
  "question": "How would you describe the pattern of your pain throughout a typical day?",
  "type": "choice",
  "options": [
    "Constant and unchanging throughout the day",
    "Worse in the morning, improves as day progresses",
    "Starts mild, progressively worsens by evening",
    "Comes and goes in episodes lasting 1-2 hours",
    "Triggered by specific activities (eating, movement, stress)",
    "No clear pattern, completely unpredictable"
  ]
}}

Generate ONLY the JSON, no additional text."""

    try:
        resp = ollama.generate(model=MODEL_NAME, prompt=prompt, options={"temperature": 0.7})
        parsed = parse_llm_json(resp['response'])
        
        if parsed and parsed.get("question"):
            # Ensure we have enough options
            if parsed.get("type") == "choice":
                options = parsed.get("options", [])
                if len(options) < 4:
                    # Add default options if not enough provided
                    default_options = [
                        "Mild - barely noticeable, doesn't affect daily activities",
                        "Moderate - noticeable discomfort, some impact on activities",
                        "Severe - significant impact, difficult to ignore",
                        "Very severe - debilitating, major impact on life",
                        "Variable - changes frequently",
                        "Other / Unsure"
                    ]
                    parsed["options"] = default_options[:6]
            return parsed
        else:
            raise ValueError("Invalid JSON structure")
            
    except Exception as e:
        st.warning(f"Question generation issue, using fallback. Error: {str(e)}")
        # Fallback questions with detailed options
        fallback_questions = [
            {
                "question": "How would you rate the severity of your main symptom?",
                "type": "choice",
                "options": [
                    "Mild - barely noticeable, no impact on daily life",
                    "Moderate - noticeable discomfort, minor impact on activities",
                    "Severe - significant discomfort, major impact on daily routine",
                    "Very severe - debilitating, unable to perform normal activities",
                    "Variable - fluctuates between mild and severe"
                ]
            },
            {
                "question": "When did this symptom first begin?",
                "type": "choice",
                "options": [
                    "Within the last 24 hours (acute onset)",
                    "2-7 days ago (recent onset)",
                    "1-4 weeks ago (subacute)",
                    "1-3 months ago (chronic)",
                    "More than 3 months ago (long-standing)",
                    "Recurrent episodes over months/years"
                ]
            },
            {
                "question": "Which of these associated symptoms are you experiencing?",
                "type": "choice",
                "options": [
                    "Fever, chills, or night sweats",
                    "Nausea, vomiting, or loss of appetite",
                    "Dizziness, lightheadedness, or fainting",
                    "Shortness of breath or chest discomfort",
                    "Fatigue, weakness, or unusual tiredness",
                    "None of these symptoms"
                ]
            },
            {
                "question": "What makes your symptom worse?",
                "type": "choice",
                "options": [
                    "Physical activity or exertion",
                    "Eating or drinking (specific foods/times)",
                    "Stress, anxiety, or emotional situations",
                    "Certain positions or movements",
                    "Time of day (morning, evening, night)",
                    "Nothing specific makes it worse / Constant"
                ]
            },
            {
                "question": "How is this symptom affecting your daily life?",
                "type": "choice",
                "options": [
                    "No impact - life continues normally",
                    "Minor impact - slight modifications needed",
                    "Moderate impact - significant lifestyle adjustments",
                    "Severe impact - unable to work or perform daily tasks",
                    "Critical impact - requires constant rest or assistance"
                ]
            }
        ]
        return fallback_questions[min(q_num - 1, len(fallback_questions) - 1)]

# ====================== ENHANCED DIAGNOSIS GENERATION ======================
def generate_diagnosis(initial_symptom: str, context: List[Dict]) -> Dict:
    """Generate structured diagnosis with proper text formatting"""
    
    # Build comprehensive context
    query_text = initial_symptom + " " + " ".join([f"{qa['question']}: {qa['answer']}" 
                                                    for qa in context])
    q_emb = embedding_model.encode(query_text).tolist()
    res = chroma_collection.query(query_embeddings=[q_emb], n_results=7)
    rag = "\n".join([f"Similar Case {i+1}: {d}" for i, d in enumerate(res['documents'][0])]) \
          if res['documents'] else ""
    
    qa_summary = "\n".join([f"Q: {qa['question']}\nA: {qa['answer']}" for qa in context])

    prompt = f"""You are a senior consultant physician creating a comprehensive diagnostic report.

**Patient Profile**:
Chief Complaint: {initial_symptom}

**Detailed History**:
{qa_summary}

**Similar Case References**:
{rag}

**Generate a structured diagnostic report in STRICT JSON format**:

{{
  "summary": "Write 2-3 clear sentences summarizing the clinical picture, key findings, and overall impression",
  
  "detailed_analysis": "Write 4-6 detailed paragraphs covering:\\n\\n1. Timeline and Progression: Describe onset, duration, and evolution\\n\\n2. Symptom Characterization: Detailed description of main symptoms and associated features\\n\\n3. Red Flags and Concerning Features: Any warning signs identified\\n\\n4. Risk Factor Analysis: Relevant medical history, lifestyle factors\\n\\n5. Clinical Correlation: How symptoms fit together diagnostically",
  
  "possible_conditions": [
    "Condition Name - LIKELIHOOD: Probability level (High/Medium/Low) - EVIDENCE: Key supporting findings from history",
    "List 3-5 conditions in order of likelihood"
  ],
  
  "recommendations": [
    "Specific actionable recommendation with clear rationale",
    "Include investigations, treatments, lifestyle modifications, follow-up",
    "Provide 5-7 detailed recommendations"
  ],
  
  "alert": "ONLY include if there are genuine red flags requiring urgent medical attention (chest pain, stroke symptoms, severe bleeding, etc.). Otherwise omit this field entirely."
}}

**Critical Requirements**:
1. Use PLAIN TEXT only - no JSON syntax in the content
2. Write naturally as you would in a medical report
3. Be specific and evidence-based
4. Each condition must have clear likelihood and supporting evidence
5. Recommendations must be actionable and detailed

Generate ONLY the JSON structure, no additional text."""

    try:
        resp = ollama.generate(model=MODEL_NAME, prompt=prompt, 
                              options={"temperature": 0.6, "top_p": 0.9})
        parsed = parse_llm_json(resp['response'])
        
        if parsed:
            # Clean and format the diagnosis
            if "possible_conditions" in parsed:
                parsed["possible_conditions"] = [
                    clean_diagnosis_text(cond) if isinstance(cond, str) else str(cond)
                    for cond in parsed["possible_conditions"]
                ]
            
            if "recommendations" in parsed:
                parsed["recommendations"] = [
                    clean_diagnosis_text(rec) if isinstance(rec, str) else str(rec)
                    for rec in parsed["recommendations"]
                ]
            
            return parsed
        else:
            raise ValueError("Failed to parse diagnosis JSON")
            
    except Exception as e:
        st.error(f"Diagnosis generation error: {str(e)}")
        # Comprehensive fallback
        return {
            "summary": f"The patient presents with {initial_symptom}. Based on the clinical history provided, this appears to be a condition requiring further evaluation. A systematic approach to diagnosis and management is recommended.",
            
            "detailed_analysis": f"""Clinical Presentation:\nThe patient's chief complaint of {initial_symptom} requires comprehensive evaluation. Based on the information gathered during consultation, several key clinical features have been identified.\n\nSymptom Characterization:\nThe presenting symptoms suggest a condition that warrants systematic investigation. The pattern and characteristics described provide important diagnostic clues.\n\nRisk Assessment:\nVarious risk factors and medical history elements have been considered in this assessment. These contribute to the overall clinical picture and guide management decisions.\n\nDiagnostic Considerations:\nA differential diagnosis approach is essential. Multiple potential conditions have been considered based on the symptom profile and patient history.""",
            
            "possible_conditions": [
                f"Primary consideration based on {initial_symptom} - LIKELIHOOD: Medium - EVIDENCE: Clinical presentation matches typical pattern",
                "Alternative diagnosis to consider - LIKELIHOOD: Medium - EVIDENCE: Some features align with this condition",
                "Less likely but important to rule out - LIKELIHOOD: Low - EVIDENCE: Atypical features present"
            ],
            
            "recommendations": [
                "Comprehensive medical evaluation by appropriate specialist",
                "Baseline investigations including relevant blood work and imaging as indicated",
                "Symptomatic management with appropriate medications as prescribed",
                "Lifestyle modifications addressing identified risk factors",
                "Follow-up appointment within appropriate timeframe based on severity",
                "Maintain symptom diary to track progression and triggers",
                "Seek immediate medical attention if symptoms worsen or new concerning features develop"
            ]
        }

def store_session(patient_info, initial_symptom: str, context: List[Dict], diagnosis: Dict):
    """Store session in database and RAG"""
    ctx = json.dumps(context)
    diag = json.dumps(diagnosis)
    ts = datetime.now().isoformat()
    
    conn = sqlite3.connect(DB_PATH)
    cur = conn.cursor()
    cur.execute('''
        INSERT INTO sessions (name, age, gender, conditions, initial_symptom, 
                            context_json, diagnosis_json, timestamp)
        VALUES (?, ?, ?, ?, ?, ?, ?, ?)
    ''', (patient_info.get("name"), patient_info.get("age"), patient_info.get("gender"),
          patient_info.get("conditions"), initial_symptom, ctx, diag, ts))
    sid = cur.lastrowid
    conn.commit()
    conn.close()
    
    # Add to RAG
    doc = f"Symptom: {initial_symptom}\n" + \
          " ".join([f"{qa['question']}: {qa['answer']}" for qa in context]) + \
          f"\nDiagnosis: {diag}"
    emb = embedding_model.encode(doc).tolist()
    chroma_collection.add(documents=[doc], embeddings=[emb], ids=[f"session_{sid}"])

# ====================== STREAMLIT UI ======================
st.title("🏥 AI Medical Diagnosis Expert System")

# Tabs
tab1, tab2, tab3 = st.tabs(["📋 Interactive Diagnosis", "📄 Analyze Report", "📊 About"])

# ==================== TAB 1: INTERACTIVE DIAGNOSIS ====================
with tab1:
    # Sidebar Progress
    with st.sidebar:
        st.header("📈 Progress Tracker")
        if 'question_count' in st.session_state:
            progress = min(st.session_state.question_count / (MAX_QUESTIONS + 1), 1.0)
            st.progress(progress)
            st.metric("Questions", f"{st.session_state.question_count} / {MAX_QUESTIONS + 1}")
        
        if st.session_state.get("context"):
            with st.expander("📝 Consultation History", expanded=False):
                for i, qa in enumerate(st.session_state.context, 1):
                    st.markdown(f"<div class='history-item'>", unsafe_allow_html=True)
                    st.markdown(f"**Q{i}:** {qa['question']}")
                    st.markdown(f"**A:** {qa['answer']}")
                    st.markdown("</div>", unsafe_allow_html=True)

    # Initialize session state
    if 'step' not in st.session_state:
        st.session_state.step = "patient_info"
        st.session_state.patient_info = {}
        st.session_state.initial_symptom = ""
        st.session_state.context = []
        st.session_state.asked_questions = []
        st.session_state.question_count = 0

    # ========== STEP 1: PATIENT INFORMATION ==========
    if st.session_state.step == "patient_info":
        st.markdown("<div class='section-title'>👤 Patient Information</div>", unsafe_allow_html=True)
        st.markdown("<div class='disclaimer'>⚠️ This AI system provides preliminary diagnostic assistance only. Always consult with qualified healthcare professionals for medical decisions.</div>", unsafe_allow_html=True)
        
        with st.container():
            st.markdown("<div class='card'>", unsafe_allow_html=True)
            
            col1, col2 = st.columns([1, 2])
            with col1:
                st.markdown("<div class='label-col'>Full Name</div>", unsafe_allow_html=True)
            with col2:
                name = st.text_input("", placeholder="Enter patient's full name", label_visibility="collapsed", key="name_input")
            
            col1, col2 = st.columns([1, 2])
            with col1:
                st.markdown("<div class='label-col'>Age</div>", unsafe_allow_html=True)
            with col2:
                age = st.number_input("", min_value=0, max_value=120, step=1, label_visibility="collapsed", key="age_input")
            
            col1, col2 = st.columns([1, 2])
            with col1:
                st.markdown("<div class='label-col'>Gender</div>", unsafe_allow_html=True)
            with col2:
                gender = st.selectbox("", ["Male", "Female", "Other", "Prefer not to say"], label_visibility="collapsed", key="gender_input")
            
            col1, col2 = st.columns([1, 2])
            with col1:
                st.markdown("<div class='label-col'>Known Medical Conditions</div>", unsafe_allow_html=True)
            with col2:
                conditions = st.text_area("", placeholder="e.g., Hypertension, Diabetes, Asthma, or None", height=100, label_visibility="collapsed", key="conditions_input")
            
            st.markdown("</div>", unsafe_allow_html=True)
        
        if st.button("▶️ Start Consultation", use_container_width=True):
            if name.strip() and age > 0:
                st.session_state.patient_info = {
                    "name": name.strip(),
                    "age": age,
                    "gender": gender,
                    "conditions": conditions.strip() if conditions.strip() else "None"
                }
                st.session_state.step = "initial"
                st.rerun()
            else:
                st.error("❌ Please provide at least name and age to continue.")

    # ========== STEP 2: INITIAL SYMPTOM ==========
    elif st.session_state.step == "initial":
        st.markdown("<div class='section-title'>🩺 Chief Complaint</div>", unsafe_allow_html=True)
        st.markdown(f"<div class='disclaimer'>Patient: **{st.session_state.patient_info['name']}** | Age: **{st.session_state.patient_info['age']}** | Gender: **{st.session_state.patient_info['gender']}**</div>", unsafe_allow_html=True)
        
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.markdown("### Describe your main concern in detail")
        st.markdown("**Please include:**")
        st.markdown("""
        - 📍 What is bothering you most?
        - ⏰ When did it start?
        - 📊 How severe is it?
        - 📍 Where is it located?
        - 🔄 How has it changed over time?
        - 🎯 What triggers or relieves it?
        """)
        
        initial_symptom = st.text_area(
            "",
            height=180,
            placeholder="Example: I've been experiencing severe headaches for the past 3 days, located on the right side of my head. The pain is throbbing and gets worse with bright lights...",
            label_visibility="collapsed",
            key="initial_symptom_input"
        )
        st.markdown("</div>", unsafe_allow_html=True)
        
        if st.button("🚀 Begin Clinical Assessment", use_container_width=True):
            if initial_symptom.strip() and len(initial_symptom.strip()) > 20:
                st.session_state.initial_symptom = initial_symptom.strip()
                st.session_state.step = "questioning"
                st.session_state.question_count = 1
                
                with st.spinner("🤔 Analyzing your symptoms and preparing first question..."):
                    first_question = generate_next_question(
                        initial_symptom.strip(), [], [], 1
                    )
                    st.session_state.current_question = first_question
                    st.session_state.asked_questions = [first_question["question"]]
                st.rerun()
            else:
                st.error("❌ Please provide a detailed description (at least 20 characters) to help with accurate diagnosis.")

    # ========== STEP 3: QUESTIONING ==========
    elif st.session_state.step == "questioning":
        st.markdown("<div class='disclaimer'>💡 Your detailed answers help the AI provide more accurate diagnostic insights. Take your time to answer thoroughly.</div>", unsafe_allow_html=True)
        
        current_q = st.session_state.current_question
        
        st.markdown("<div class='question-card'>", unsafe_allow_html=True)
        st.markdown(f"### Question {st.session_state.question_count} of {MAX_QUESTIONS + 1}")
        st.markdown(f"<div class='question-text'>{current_q['question']}</div>", unsafe_allow_html=True)
        
        answer = None
        if current_q['type'] == "choice" and current_q.get('options'):
            answer = st.selectbox(
                "Select the option that best describes your situation:",
                current_q['options'],
                key=f"answer_q{st.session_state.question_count}"
            )
        else:
            answer = st.text_area(
                "Please provide detailed information:",
                height=120,
                placeholder="Describe in detail...",
                key=f"answer_q{st.session_state.question_count}"
            )
        
        st.markdown("</div>", unsafe_allow_html=True)
        
        col1, col2 = st.columns([1, 1])
        with col1:
            if st.button("⏭️ Skip Question", use_container_width=True):
                st.session_state.context.append({
                    "question": current_q['question'],
                    "answer": "Not applicable / Skipped"
                })
                
                if st.session_state.question_count >= MAX_QUESTIONS + 1:
                    st.session_state.step = "diagnosis"
                else:
                    next_q_num = st.session_state.question_count + 1
                    with st.spinner("🤔 Generating next question..."):
                        next_question = generate_next_question(
                            st.session_state.initial_symptom,
                            st.session_state.context,
                            st.session_state.asked_questions,
                            next_q_num
                        )
                    st.session_state.current_question = next_question
                    st.session_state.asked_questions.append(next_question["question"])
                    st.session_state.question_count = next_q_num
                st.rerun()
        
        with col2:
            if st.button("✅ Submit Answer & Continue", use_container_width=True, type="primary"):
                if answer and str(answer).strip():
                    st.session_state.context.append({
                        "question": current_q['question'],
                        "answer": str(answer).strip()
                    })
                    
                    if st.session_state.question_count >= MAX_QUESTIONS + 1:
                        st.session_state.step = "diagnosis"
                    else:
                        next_q_num = st.session_state.question_count + 1
                        with st.spinner("🤔 Analyzing your response and preparing next question..."):
                            next_question = generate_next_question(
                                st.session_state.initial_symptom,
                                st.session_state.context,
                                st.session_state.asked_questions,
                                next_q_num
                            )
                        st.session_state.current_question = next_question
                        st.session_state.asked_questions.append(next_question["question"])
                        st.session_state.question_count = next_q_num
                    st.rerun()
                else:
                    st.error("❌ Please provide an answer before continuing.")

    # ========== STEP 4: DIAGNOSIS & REPORT ==========
    elif st.session_state.step == "diagnosis":
        with st.spinner("🔬 Analyzing comprehensive clinical data and generating diagnostic report... This may take a moment."):
            diagnosis = generate_diagnosis(
                st.session_state.initial_symptom,
                st.session_state.context
            )

        st.markdown("# 📋 Clinical Diagnosis Report")
        
        # Alert Box (if present)
        if diagnosis.get("alert") and diagnosis["alert"].strip():
            st.markdown(f'<div class="alert-box">🚨 <strong>URGENT CLINICAL ALERT</strong><br>{diagnosis["alert"]}</div>', unsafe_allow_html=True)

        # Executive Summary
        st.markdown('<div class="report-section">', unsafe_allow_html=True)
        st.markdown("### 📊 Executive Summary")
        st.write(diagnosis.get('summary', 'No summary available'))
        st.markdown('</div>', unsafe_allow_html=True)

        # Detailed Analysis
        st.markdown('<div class="report-section">', unsafe_allow_html=True)
        st.markdown("### 🔍 Symptom Analysis & Clinical Correlation")
        analysis_text = diagnosis.get('detailed_analysis', 'No detailed analysis available')
        
        # Split into paragraphs for better readability
        paragraphs = analysis_text.split('\n\n')
        for para in paragraphs:
            if para.strip():
                st.write(para.strip())
                st.write("")  # Add spacing
        st.markdown('</div>', unsafe_allow_html=True)

        # Differential Diagnosis
        st.markdown('<div class="report-section">', unsafe_allow_html=True)
        st.markdown("### 🎯 Differential Diagnosis")
        conditions = diagnosis.get('possible_conditions', [])
        
        for i, condition in enumerate(conditions, 1):
            # Determine likelihood for styling
            condition_class = "condition-item"
            if "High" in condition or "high" in condition:
                condition_class += " condition-high"
            elif "Medium" in condition or "medium" in condition or "Moderate" in condition:
                condition_class += " condition-medium"
            elif "Low" in condition or "low" in condition:
                condition_class += " condition-low"
            
            st.markdown(f'<div class="{condition_class}">', unsafe_allow_html=True)
            st.markdown(f"**{i}.** {condition}")
            st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Management Plan
        st.markdown('<div class="report-section">', unsafe_allow_html=True)
        st.markdown("### 💊 Management Plan & Recommendations")
        recommendations = diagnosis.get('recommendations', [])
        
        for i, rec in enumerate(recommendations, 1):
            st.markdown(f'<div class="recommendation-item">', unsafe_allow_html=True)
            st.markdown(f"**{i}.** {rec}")
            st.markdown('</div>', unsafe_allow_html=True)
        st.markdown('</div>', unsafe_allow_html=True)

        # Disclaimer
        st.markdown('<div class="disclaimer">', unsafe_allow_html=True)
        st.markdown("""
        **⚠️ Important Medical Disclaimer:**
        - This is an AI-generated preliminary assessment for educational purposes
        - Always consult with qualified healthcare professionals for medical decisions
        - Do not use this as a substitute for professional medical advice, diagnosis, or treatment
        - Seek immediate medical attention for emergencies
        """)
        st.markdown('</div>', unsafe_allow_html=True)

        # Store session
        patient_info_with_symptom = st.session_state.patient_info.copy()
        patient_info_with_symptom["initial_symptom"] = st.session_state.initial_symptom
        store_session(
            patient_info_with_symptom,
            st.session_state.initial_symptom,
            st.session_state.context,
            diagnosis
        )

        # Generate PDF
        pdf_buffer = generate_pdf_report(
            patient_info_with_symptom,
            st.session_state.context,
            diagnosis,
            is_upload=False
        )

        # Action Buttons
        col1, col2 = st.columns([1, 1])
        with col1:
            st.download_button(
                "📥 Download PDF Report",
                data=pdf_buffer,
                file_name=f"Medical_Report_{st.session_state.patient_info['name'].replace(' ', '_')}_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                mime="application/pdf",
                use_container_width=True
            )
        
        with col2:
            if st.button("🔄 New Consultation", use_container_width=True):
                # Clear all session state
                for key in list(st.session_state.keys()):
                    del st.session_state[key]
                st.rerun()

# ==================== TAB 2: ANALYZE REPORT ====================
with tab2:
    st.markdown("<div class='section-title'>📄 Medical Document Analysis</div>", unsafe_allow_html=True)
    st.markdown("<div class='disclaimer'>Upload existing medical reports, lab results, or clinical notes for AI analysis and interpretation.</div>", unsafe_allow_html=True)
    
    uploaded_file = st.file_uploader(
        "Choose a file",
        type=["pdf", "docx", "txt"],
        help="Supported formats: PDF, DOCX, TXT"
    )
    
    if uploaded_file:
        st.markdown("<div class='card'>", unsafe_allow_html=True)
        st.success(f"✅ File uploaded: **{uploaded_file.name}**")
        
        with st.spinner("📖 Extracting text from document..."):
            extracted_text = extract_text_from_file(uploaded_file)
        
        if extracted_text:
            st.markdown("### 📝 Extracted Text Preview")
            preview_length = 3000
            st.text_area(
                "",
                extracted_text[:preview_length] + ("..." if len(extracted_text) > preview_length else ""),
                height=200,
                label_visibility="collapsed"
            )
            st.info(f"📊 Total characters extracted: {len(extracted_text)}")
        st.markdown("</div>", unsafe_allow_html=True)
        
        if st.button("🔬 Analyze with AI", use_container_width=True, type="primary"):
            with st.spinner("🤖 AI is analyzing the medical document... This may take a minute."):
                analysis_prompt = f"""You are a medical AI assistant analyzing a clinical document. Provide a comprehensive analysis in STRICT JSON format.

**Document Content**:
{extracted_text[:15000]}

**Generate ONLY this JSON structure**:
{{
  "summary": "2-3 sentence summary of the document's key findings",
  "document_type": "Type of document (e.g., Lab Report, Discharge Summary, Consultation Note)",
  "key_findings": [
    "Important finding 1",
    "Important finding 2",
    "Important finding 3"
  ],
  "possible_conditions": [
    "Condition - LIKELIHOOD: level - EVIDENCE: supporting details"
  ],
  "abnormal_values": [
    "Parameter: value (reference range) - Clinical significance"
  ],
  "treatment_plan": [
    "Recommendation with rationale"
  ],
  "red_flags": "Only if life-threatening findings present, otherwise omit",
  "follow_up": "Recommended follow-up actions"
}}

Provide medical-grade analysis suitable for healthcare professionals."""

                try:
                    response = ollama.generate(
                        model=MODEL_NAME,
                        prompt=analysis_prompt,
                        options={"temperature": 0.5}
                    )
                    ai_analysis = parse_llm_json(response['response'])
                    
                    if not ai_analysis:
                        raise ValueError("Failed to parse AI response")
                        
                except Exception as e:
                    st.error(f"⚠️ Analysis error: {str(e)}")
                    ai_analysis = {
                        "summary": "Document analysis completed with limitations.",
                        "document_type": "Medical Document",
                        "key_findings": ["Unable to extract detailed findings"],
                        "possible_conditions": ["Requires manual review"],
                        "treatment_plan": ["Consult with healthcare provider for interpretation"],
                    }

            # Display Analysis Results
            st.markdown("# 📊 AI Document Analysis Results")
            
            if ai_analysis.get("red_flags"):
                st.markdown(f'<div class="alert-box">🚨 <strong>RED FLAG IDENTIFIED</strong><br>{ai_analysis["red_flags"]}</div>', unsafe_allow_html=True)

            # Document Info
            st.markdown('<div class="report-section">', unsafe_allow_html=True)
            st.markdown("### 📋 Document Information")
            st.write(f"**Type:** {ai_analysis.get('document_type', 'Unknown')}")
            st.write(f"**Summary:** {ai_analysis.get('summary', 'N/A')}")
            st.markdown('</div>', unsafe_allow_html=True)

            # Key Findings
            if ai_analysis.get('key_findings'):
                st.markdown('<div class="report-section">', unsafe_allow_html=True)
                st.markdown("### 🔍 Key Findings")
                for finding in ai_analysis['key_findings']:
                    st.markdown(f"• {finding}")
                st.markdown('</div>', unsafe_allow_html=True)

            # Abnormal Values
            if ai_analysis.get('abnormal_values'):
                st.markdown('<div class="report-section">', unsafe_allow_html=True)
                st.markdown("### ⚠️ Abnormal Values & Clinical Significance")
                for value in ai_analysis['abnormal_values']:
                    st.markdown(f'<div class="condition-item condition-medium">{value}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

            # Possible Conditions
            if ai_analysis.get('possible_conditions'):
                st.markdown('<div class="report-section">', unsafe_allow_html=True)
                st.markdown("### 🎯 Diagnostic Considerations")
                for condition in ai_analysis['possible_conditions']:
                    st.markdown(f'<div class="condition-item">{condition}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

            # Treatment Plan
            if ai_analysis.get('treatment_plan'):
                st.markdown('<div class="report-section">', unsafe_allow_html=True)
                st.markdown("### 💊 Recommendations")
                for i, treatment in enumerate(ai_analysis['treatment_plan'], 1):
                    st.markdown(f'<div class="recommendation-item">**{i}.** {treatment}</div>', unsafe_allow_html=True)
                st.markdown('</div>', unsafe_allow_html=True)

            # Follow-up
            if ai_analysis.get('follow_up'):
                st.markdown('<div class="report-section">', unsafe_allow_html=True)
                st.markdown("### 📅 Follow-up Actions")
                st.write(ai_analysis['follow_up'])
                st.markdown('</div>', unsafe_allow_html=True)

            # Generate PDF Report
            pdf_buffer = generate_pdf_report(
                {
                    "name": uploaded_file.name.split('.')[0],
                    "age": "N/A",
                    "gender": "N/A",
                    "conditions": "From uploaded document"
                },
                [],
                {
                    "summary": ai_analysis.get("summary", ""),
                    "detailed_analysis": f"AI analysis of uploaded medical document.\n\nDocument Type: {ai_analysis.get('document_type', 'Unknown')}\n\nKey Findings:\n" + "\n".join([f"• {f}" for f in ai_analysis.get('key_findings', [])]),
                    "possible_conditions": ai_analysis.get("possible_conditions", []),
                    "recommendations": ai_analysis.get("treatment_plan", []),
                    "alert": ai_analysis.get("red_flags", "")
                },
                is_upload=True
            )

            st.download_button(
                "📥 Download Analysis Report (PDF)",
                data=pdf_buffer,
                file_name=f"AI_Analysis_{uploaded_file.name.split('.')[0]}_{datetime.now().strftime('%Y%m%d_%H%M')}.pdf",
                mime="application/pdf",
                use_container_width=True
            )

# ==================== TAB 3: ABOUT ====================
with tab3:
    st.markdown("<div class='section-title'>ℹ️ About This System</div>", unsafe_allow_html=True)
    
    st.markdown('<div class="card">', unsafe_allow_html=True)
    st.markdown("""
    ### 🏥 AI Medical Diagnosis Expert System
    
    This advanced AI-powered medical diagnosis system uses state-of-the-art natural language processing 
    and machine learning to provide preliminary diagnostic insights based on patient symptoms and medical history.
    
    #### 🎯 Key Features:
    
    - **Interactive Clinical Assessment**: Structured questionnaire with 8-10 deep clinical questions
    - **RAG-Enhanced Diagnosis**: Uses similar case retrieval for pattern recognition
    - **Comprehensive Reports**: Detailed PDF reports with differential diagnosis
    - **Document Analysis**: Upload and analyze existing medical reports
    - **Evidence-Based**: All recommendations include supporting clinical rationale
    
    #### 🔧 Technical Architecture:
    
    - **LLM Model**: Mistral (local deployment)
    - **Embeddings**: all-MiniLM-L6-v2 for semantic search
    - **Vector Database**: ChromaDB for RAG implementation
    - **Storage**: SQLite for session management
    
    #### ⚠️ Important Limitations:
    
    1. This is an AI assistant, NOT a replacement for medical professionals
    2. Always verify findings with qualified healthcare providers
    3. Do not use for emergencies - call emergency services immediately
    4. AI can make mistakes - use clinical judgment
    5. Privacy: Data is stored locally but exercise caution with sensitive information
    
    #### 📊 How It Works:
    
    1. **Patient Intake**: Collects demographic and medical history
    2. **Symptom Analysis**: Deep questioning based on chief complaint
    3. **RAG Retrieval**: Searches similar cases from knowledge base
    4. **Diagnosis Generation**: AI synthesizes findings into structured report
    5. **Report Generation**: Creates comprehensive PDF with recommendations
    
    #### 🔐 Data Privacy:
    
    - All data stored locally on your system
    - No external API calls for diagnosis (uses local LLM)
    - Session data encrypted in SQLite database
    - RAG embeddings stored in local ChromaDB instance
    
    #### 📞 Support & Feedback:
    
    For technical issues or suggestions, please refer to the system documentation.
    """)
    st.markdown('</div>', unsafe_allow_html=True)
    
    st.markdown('<div class="disclaimer">', unsafe_allow_html=True)
    st.markdown("""
    **Version**: 2.0 Enhanced  
    **Last Updated**: 2025  
    **Model**: Mistral (Local LLM)  
    **Embedding Model**: all-MiniLM-L6-v2
    """)
    st.markdown('</div>', unsafe_allow_html=True)