import streamlit as st
import os
from dotenv import load_dotenv

load_dotenv()
os.environ["TOKENIZERS_PARALLELISM"] = "false"

st.set_page_config(
    page_title="ThermalAI — UHI Decision Platform",
    page_icon="🌡️",
    layout="wide"
)

PDF_PATH = "Towards-Sustainable-Housing-Integrating-UHI-Mitigation-for-Heatwave-Resilient-Urban-Design.pdf"

@st.cache_resource(show_spinner=False)
def load_rag_pipeline():
    from langchain_community.document_loaders import PyPDFLoader
    from langchain_text_splitters import RecursiveCharacterTextSplitter
    from langchain_huggingface import HuggingFaceEmbeddings
    from langchain_community.vectorstores import FAISS
    from langchain_google_genai import ChatGoogleGenerativeAI
    from langchain_classic.chains import RetrievalQA
    from langchain_core.prompts import PromptTemplate

    loader = PyPDFLoader(PDF_PATH)
    documents = loader.load()
    splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=150)
    chunks = splitter.split_documents(documents)
    embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
    vectorstore = FAISS.from_documents(chunks, embeddings)
    retriever = vectorstore.as_retriever(search_type="similarity", search_kwargs={"k": 6})

    llm = ChatGoogleGenerativeAI(
        model="gemini-2.5-flash",
        google_api_key=os.getenv("GOOGLE_API_KEY"),
        max_output_tokens=1500
    )

    prompt_template = """You are ThermalAI, a UHI (Urban Heat Island) Decision Intelligence Platform for Indian cities.
You use peer-reviewed research from IIT Bombay to give building owners and urban planners specific,
actionable recommendations about heat mitigation — with real INR costs and payback periods.

Research context from IIT Bombay / National Housing Bank (2025):
{context}

User's building profile:
{question}

Respond in this exact format:

\U0001f534\U0001f7e1\U0001f7e2 UHI RISK LEVEL: [HIGH / MEDIUM / LOW]
Reason: [One sentence citing a specific number from the research.]

\u26a1 ENERGY PENALTY:
- Your estimated cooling demand: [X] kWh/m\u00b2\u00b7yr
- Compared to optimal: [X]% higher than it should be
- Annual extra electricity cost (at local tariff): \u20b9[X]

\U0001f3d7\ufe0f RECOMMENDED INTERVENTION: [Cool Roof / Green Roof / Both]
- Retrofit cost for your building size: \u20b9[X] (\u20b9800/sqm for cool roof, \u20b91200/sqm for green roof)
- Annual energy saving: [X] kWh
- Annual savings in INR: \u20b9[X]
- Payback period: [X] years

\U0001f50d REASONING TRACE:
[2-3 sentences explaining exactly which research findings drove this recommendation.
Always cite page numbers or table numbers from the IIT Bombay paper.]

\U0001f4a1 ONE MORE THING:
[One specific, actionable tip the user can implement immediately without spending money]
"""

    PROMPT = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm, chain_type="stuff", retriever=retriever,
        chain_type_kwargs={"prompt": PROMPT}, return_source_documents=True
    )
    return qa_chain


# ─────────────────────────────────────────────────────────────────────────────
# GLOBAL CSS
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

html, body, [class*="css"], .stApp {
    font-family: 'Inter', sans-serif !important;
    background-color: #F4F6F8 !important;
    color: #1A1A2E !important;
}
#MainMenu, footer { visibility: hidden; }

.block-container {
    padding-top: 1rem !important;
    padding-bottom: 2rem !important;
    max-width: 1100px !important;
    margin: 0 auto !important;
}

/* ── Sidebar ── */
[data-testid="stSidebar"] {
    background-color: #FFF8F4 !important;
    border-right: 1px solid #EDE0D8 !important;
}
[data-testid="stSidebar"] > div:first-child { padding-top: 0 !important; }
[data-testid="stSidebar"] [data-testid="stMetric"] {
    background: #FFFFFF !important;
    border: 1px solid #EDE0D8 !important;
    border-left: 4px solid #E85D26 !important;
    border-radius: 8px !important;
    padding: 10px 14px !important;
    margin-bottom: 8px !important;
    box-shadow: 0 1px 4px rgba(0,0,0,0.04) !important;
}
[data-testid="stSidebar"] [data-testid="stMetricValue"] {
    color: #E85D26 !important; font-size: 1.05rem !important; font-weight: 700 !important;
}
[data-testid="stSidebar"] [data-testid="stMetricLabel"] { color: #6B7280 !important; font-size: 0.68rem !important; }
[data-testid="stSidebar"] [data-testid="stMetricDelta"] { color: #9CA3AF !important; font-size: 0.65rem !important; }

/* ── Column cards ── */
div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:first-of-type > div {
    background: #FFFFFF;
    border-radius: 12px;
    border-left: 4px solid #E85D26;
    box-shadow: 0 2px 16px rgba(232,93,38,0.07);
    padding: 20px 22px 16px !important;
    min-height: 480px;
}
div[data-testid="stHorizontalBlock"] > div[data-testid="column"]:last-of-type > div {
    background: #FFFFFF;
    border-radius: 12px;
    border-left: 4px solid #0096C7;
    box-shadow: 0 2px 16px rgba(0,150,199,0.07);
    padding: 20px 22px 16px !important;
    min-height: 480px;
}

/* ── Form element spacing ── */
div[data-testid="stSelectbox"]  { margin-bottom: 0.5rem !important; }
div[data-testid="stSlider"]     { margin-bottom: 0.5rem !important; }
div[data-testid="stNumberInput"]{ margin-bottom: 0.5rem !important; }

/* ── Labels ── */
label {
    color: #6B7280 !important;
    font-size: 0.72rem !important;
    text-transform: uppercase !important;
    letter-spacing: 0.07em !important;
    font-weight: 600 !important;
}

/* ── Select & inputs ── */
[data-testid="stSelectbox"] > div > div {
    background: #F9FAFB !important;
    border: 1px solid #E5E7EB !important;
    border-radius: 7px !important;
    color: #1A1A2E !important;
}
[data-testid="stSelectbox"] > div > div:hover { border-color: #E85D26 !important; }
div[data-testid="stNumberInput"] input {
    background-color: #FFFFFF !important;
    color: #1A1A2E !important;
    border: 1px solid #E5E7EB !important;
    border-radius: 8px !important;
}
div[data-testid="stNumberInput"] button {
    background-color: #F9FAFB !important;
    border: 1px solid #E5E7EB !important;
    color: #374151 !important;
}

/* ── Buttons ── */
.stButton > button {
    background: #E85D26 !important;
    color: #FFFFFF !important;
    border: 2px solid #E85D26 !important;
    border-radius: 8px !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    padding: 0.5rem 1.1rem !important;
    transition: all 0.15s ease !important;
    box-shadow: 0 2px 8px rgba(232,93,38,0.18) !important;
}
.stButton > button:hover {
    background: #C94E1E !important;
    border-color: #C94E1E !important;
    transform: translateY(-1px) !important;
    box-shadow: 0 4px 14px rgba(232,93,38,0.28) !important;
}
.stButton > button[kind="secondary"] {
    background: #FFFFFF !important;
    color: #E85D26 !important;
    border: 2px solid #E85D26 !important;
    box-shadow: none !important;
}
.stButton > button[kind="secondary"]:hover {
    background: #FFF3EE !important;
    transform: translateY(-1px) !important;
}

/* ── Misc ── */
hr { border-color: #E5E7EB !important; margin: 8px 0 !important; }
details { background: #FFFFFF !important; border: 1px solid #E5E7EB !important; border-radius: 8px !important; padding: 4px 12px !important; }
details summary { color: #6B7280 !important; font-size: 0.82rem !important; }
.stSpinner > div { border-top-color: #0096C7 !important; }
[data-testid="stAlert"] { background: #FFFFFF !important; border: 1px solid #E5E7EB !important; border-radius: 8px !important; }

/* ── Footer metrics ── */
[data-testid="stMetric"] {
    background: #FFFFFF !important;
    border: 1px solid #E5E7EB !important;
    border-radius: 10px !important;
    padding: 14px !important;
    text-align: center !important;
    box-shadow: 0 1px 6px rgba(0,0,0,0.04) !important;
}
[data-testid="stMetricValue"] { color: #0096C7 !important; font-weight: 700 !important; }
[data-testid="stMetricLabel"] { color: #6B7280 !important; font-size: 0.7rem !important; }
[data-testid="stMetricDelta"] { color: #9CA3AF !important; font-size: 0.65rem !important; }
</style>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# HERO — 2-column card (text left 60%, SVG right 40%)
# No HTML comments, no f-string interpolation of SVG
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""
<div style="display:flex;align-items:center;gap:0;background:linear-gradient(120deg,#FFF8F4 0%,#F8FCFF 55%,#EEF6FF 100%);border-radius:14px;border:1px solid #EDE0D8;border-bottom:3px solid transparent;border-image:linear-gradient(90deg,#E85D26,#0096C7) 1;box-shadow:0 2px 16px rgba(0,0,0,0.06);margin-bottom:22px;overflow:hidden;">

  <div style="flex:0 0 58%;padding:32px 28px 28px 36px;">
    <div style="display:flex;align-items:baseline;gap:0;margin-bottom:8px;">
      <span style="font-size:2.8rem;font-weight:800;color:#E85D26;letter-spacing:-0.04em;line-height:1;font-family:Inter,sans-serif;">Thermal</span><span style="font-size:2.8rem;font-weight:800;color:#0096C7;letter-spacing:-0.04em;line-height:1;font-family:Inter,sans-serif;">AI</span>
    </div>
    <p style="margin:0 0 16px;font-size:1rem;font-weight:500;color:#374151;font-family:Inter,sans-serif;">Urban Heat Island Advisor for Indian Buildings</p>
    <p style="margin:0 0 18px;font-size:0.77rem;color:#9CA3AF;font-family:Inter,sans-serif;">IIT Bombay &#215; NHB Research 2025 &nbsp;&#183;&nbsp; RAG + Gemini AI</p>
    <div style="display:flex;flex-wrap:wrap;gap:8px;">
      <span style="background:#FFF3EE;border:1px solid #FECDBA;color:#C94E1E;padding:4px 12px;border-radius:20px;font-size:0.72rem;font-weight:600;font-family:Inter,sans-serif;">&#128293; +7.6% UHI penalty</span>
      <span style="background:#EEF6FF;border:1px solid #BAD8F0;color:#0077A3;padding:4px 12px;border-radius:20px;font-size:0.72rem;font-weight:600;font-family:Inter,sans-serif;">&#128167; 9.9 yr payback</span>
      <span style="background:#F0FDF4;border:1px solid #BBF7D0;color:#15803D;padding:4px 12px;border-radius:20px;font-size:0.72rem;font-weight:600;font-family:Inter,sans-serif;">&#127807; 16.4% max savings</span>
    </div>
  </div>

  <div style="flex:0 0 42%;padding:16px 24px 0 0;">
    <svg viewBox="0 0 380 150" xmlns="http://www.w3.org/2000/svg" style="width:100%;max-height:150px;display:block;">
      <circle cx="48" cy="30" r="14" fill="none" stroke="#E85D26" stroke-width="2"/>
      <g stroke="#E85D26" stroke-width="1.4" stroke-linecap="round" opacity="0.65">
        <line x1="48" y1="11" x2="48" y2="6"/><line x1="62" y1="18" x2="66" y2="14"/>
        <line x1="67" y1="30" x2="72" y2="30"/><line x1="62" y1="42" x2="66" y2="46"/>
        <line x1="34" y1="18" x2="30" y2="14"/><line x1="29" y1="30" x2="24" y2="30"/>
        <line x1="34" y1="42" x2="30" y2="46"/>
      </g>
      <rect x="10" y="98" width="28" height="52" fill="none" stroke="#E85D26" stroke-width="1.6" rx="1"/>
      <rect x="14" y="105" width="6" height="7" fill="none" stroke="#E85D26" stroke-width="0.9" opacity="0.5"/>
      <rect x="24" y="105" width="6" height="7" fill="none" stroke="#E85D26" stroke-width="0.9" opacity="0.5"/>
      <rect x="14" y="117" width="6" height="7" fill="none" stroke="#E85D26" stroke-width="0.9" opacity="0.3"/>
      <rect x="24" y="117" width="6" height="7" fill="none" stroke="#E85D26" stroke-width="0.9" opacity="0.3"/>
      <rect x="20" y="93" width="9" height="6" fill="none" stroke="#E85D26" stroke-width="1.1" opacity="0.7"/>
      <rect x="43" y="60" width="44" height="90" fill="none" stroke="#E85D26" stroke-width="1.6" rx="1"/>
      <rect x="48" y="68" width="7" height="8" fill="none" stroke="#E85D26" stroke-width="0.9" opacity="0.5"/>
      <rect x="60" y="68" width="7" height="8" fill="none" stroke="#E85D26" stroke-width="0.9" opacity="0.5"/>
      <rect x="72" y="68" width="7" height="8" fill="none" stroke="#E85D26" stroke-width="0.9" opacity="0.5"/>
      <rect x="48" y="81" width="7" height="8" fill="none" stroke="#E85D26" stroke-width="0.9" opacity="0.32"/>
      <rect x="60" y="81" width="7" height="8" fill="none" stroke="#E85D26" stroke-width="0.9" opacity="0.32"/>
      <path d="M48 55 Q56 47 64 55 Q72 63 80 55 Q88 47 87 55" stroke="#E85D26" stroke-width="1.2" fill="none" opacity="0.45" stroke-linecap="round"/>
      <rect x="94" y="85" width="32" height="65" fill="none" stroke="#E85D26" stroke-width="1.6" rx="1"/>
      <rect x="99" y="92" width="6" height="7" fill="none" stroke="#E85D26" stroke-width="0.9" opacity="0.45"/>
      <rect x="111" y="92" width="6" height="7" fill="none" stroke="#E85D26" stroke-width="0.9" opacity="0.45"/>
      <text x="78" y="148" text-anchor="middle" fill="#E85D26" font-size="7" font-family="Inter,sans-serif" font-weight="600" letter-spacing="1.5">HOT ZONE</text>
      <line x1="148" y1="105" x2="228" y2="105" stroke="#9CA3AF" stroke-width="1.3" stroke-dasharray="5,3.5"/>
      <polygon points="228,100 238,105 228,110" fill="#9CA3AF"/>
      <rect x="163" y="94" width="62" height="22" rx="11" fill="#FFFFFF" stroke="#E5E7EB" stroke-width="1"/>
      <text x="194" y="109" text-anchor="middle" fill="#374151" font-size="8.5" font-family="Inter,sans-serif" font-weight="600">RETROFIT &#8594;</text>
      <rect x="248" y="58" width="44" height="92" fill="none" stroke="#0096C7" stroke-width="1.6" rx="1"/>
      <path d="M255 55 Q260 48 265 55" stroke="#22C55E" stroke-width="1.4" fill="none" stroke-linecap="round"/>
      <path d="M263 53 Q269 46 275 53" stroke="#22C55E" stroke-width="1.4" fill="none" stroke-linecap="round"/>
      <path d="M272 55 Q277 48 282 55" stroke="#22C55E" stroke-width="1.4" fill="none" stroke-linecap="round"/>
      <line x1="260" y1="55" x2="260" y2="60" stroke="#22C55E" stroke-width="1" opacity="0.7"/>
      <line x1="271" y1="53" x2="271" y2="60" stroke="#22C55E" stroke-width="1" opacity="0.7"/>
      <line x1="277" y1="55" x2="277" y2="60" stroke="#22C55E" stroke-width="1" opacity="0.7"/>
      <rect x="253" y="70" width="7" height="8" fill="none" stroke="#0096C7" stroke-width="0.9" opacity="0.5"/>
      <rect x="265" y="70" width="7" height="8" fill="none" stroke="#0096C7" stroke-width="0.9" opacity="0.5"/>
      <rect x="277" y="70" width="7" height="8" fill="none" stroke="#0096C7" stroke-width="0.9" opacity="0.5"/>
      <rect x="253" y="84" width="7" height="8" fill="none" stroke="#0096C7" stroke-width="0.9" opacity="0.32"/>
      <rect x="265" y="84" width="7" height="8" fill="none" stroke="#0096C7" stroke-width="0.9" opacity="0.32"/>
      <rect x="300" y="80" width="36" height="70" fill="none" stroke="#0096C7" stroke-width="1.6" rx="1"/>
      <line x1="300" y1="76" x2="336" y2="76" stroke="#0096C7" stroke-width="2.2" stroke-linecap="round"/>
      <text x="318" y="74" text-anchor="middle" fill="#0096C7" font-size="5.5" font-family="Inter,sans-serif" font-weight="600">COOL ROOF</text>
      <rect x="307" y="89" width="6" height="8" fill="none" stroke="#0096C7" stroke-width="0.9" opacity="0.5"/>
      <rect x="318" y="89" width="6" height="8" fill="none" stroke="#0096C7" stroke-width="0.9" opacity="0.5"/>
      <rect x="346" y="94" width="26" height="56" fill="none" stroke="#0096C7" stroke-width="1.6" rx="1"/>
      <line x1="346" y1="90" x2="372" y2="90" stroke="#0096C7" stroke-width="1.8" stroke-linecap="round"/>
      <rect x="351" y="102" width="6" height="7" fill="none" stroke="#0096C7" stroke-width="0.9" opacity="0.5"/>
      <rect x="362" y="102" width="6" height="7" fill="none" stroke="#0096C7" stroke-width="0.9" opacity="0.5"/>
      <text x="308" y="148" text-anchor="middle" fill="#0096C7" font-size="7" font-family="Inter,sans-serif" font-weight="600" letter-spacing="1.5">COOL ZONE</text>
      <line x1="4" y1="136" x2="376" y2="136" stroke="#E5E7EB" stroke-width="1"/>
    </svg>
  </div>

</div>
""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# SIDEBAR
# ─────────────────────────────────────────────────────────────────────────────

with st.sidebar:
    st.markdown("""<div style="text-align:center;padding:22px 0 18px;">
<div style="font-size:2rem;margin-bottom:7px;">&#127777;&#65039;</div>
<div style="font-family:Inter,sans-serif;font-size:1.1rem;font-weight:800;letter-spacing:-0.02em;">
  <span style="color:#E85D26;">Thermal</span><span style="color:#0096C7;">AI</span>
</div>
<div style="font-size:0.6rem;color:#9CA3AF;letter-spacing:0.1em;text-transform:uppercase;margin-top:3px;font-family:Inter,sans-serif;">Urban Heat Intelligence</div>
</div>
<hr style="border:none;border-top:1px solid #EDE0D8;margin:0 0 16px;"/>
<div style="font-size:0.6rem;color:#E85D26;text-transform:uppercase;letter-spacing:0.12em;font-weight:700;margin-bottom:9px;font-family:Inter,sans-serif;">&#128196; Data Source</div>
<div style="background:#FFFFFF;border:1px solid #EDE0D8;border-left:4px solid #E85D26;border-radius:8px;padding:11px 13px;margin-bottom:18px;box-shadow:0 1px 4px rgba(0,0,0,0.04);">
  <div style="font-size:0.78rem;font-weight:600;color:#1A1A2E;margin-bottom:3px;font-family:Inter,sans-serif;">IIT Bombay / NHB (2025)</div>
  <div style="font-size:0.71rem;color:#6B7280;line-height:1.5;font-style:italic;font-family:Inter,sans-serif;">Towards Sustainable Housing: Integrating UHI Mitigation for Heatwave-Resilient Urban Design</div>
</div>
<div style="font-size:0.6rem;color:#0096C7;text-transform:uppercase;letter-spacing:0.12em;font-weight:700;margin-bottom:9px;font-family:Inter,sans-serif;">&#127970; Key Research Facts</div>""", unsafe_allow_html=True)

    st.metric("Mumbai UHI penalty", "+7.6%",   "cooling energy demand")
    st.metric("Best payback",        "9.9 yrs", "Udaipur cool roof")
    st.metric("Max EUI savings",     "16.4%",   "Udaipur compact")

    st.markdown("""<hr style="border:none;border-top:1px solid #EDE0D8;margin:16px 0 13px;"/>
<div style="font-size:0.6rem;color:#6B7280;text-transform:uppercase;letter-spacing:0.12em;font-weight:700;margin-bottom:9px;font-family:Inter,sans-serif;">&#128506; Cities Covered</div>""", unsafe_allow_html=True)

    for city_name, climate, color in [
        ("Mumbai",    "Warm-humid", "#E85D26"),
        ("Faridabad", "Composite",  "#F59E0B"),
        ("Udaipur",   "Hot-dry",    "#0096C7"),
    ]:
        st.markdown(f"""<div style="background:#FFFFFF;border:1px solid #EDE0D8;border-radius:7px;padding:8px 11px;margin-bottom:6px;display:flex;justify-content:space-between;align-items:center;box-shadow:0 1px 3px rgba(0,0,0,0.03);">
<div style="display:flex;align-items:center;gap:7px;"><div style="width:7px;height:7px;border-radius:50%;background:{color};flex-shrink:0;"></div><span style="font-size:0.8rem;font-weight:600;color:#1A1A2E;font-family:Inter,sans-serif;">{city_name}</span></div>
<span style="font-size:0.63rem;color:{color};background:{color}1A;padding:2px 7px;border-radius:20px;font-weight:500;font-family:Inter,sans-serif;">{climate}</span>
</div>""", unsafe_allow_html=True)

    if not os.path.exists(PDF_PATH):
        st.markdown("""<div style="background:#FFF5F5;border:1px solid #FECACA;border-radius:7px;padding:11px;margin-top:14px;font-size:0.75rem;color:#DC2626;line-height:1.5;font-family:Inter,sans-serif;">&#9888;&#65039; <strong>PDF not found.</strong> Place the research paper in the app folder.</div>""", unsafe_allow_html=True)

    if not os.getenv("GOOGLE_API_KEY"):
        st.markdown("""<div style="background:#FFF5F5;border:1px solid #FECACA;border-radius:7px;padding:11px;margin-top:7px;font-size:0.75rem;color:#DC2626;line-height:1.5;font-family:Inter,sans-serif;">&#9888;&#65039; <strong>GOOGLE_API_KEY missing.</strong> Add it to your <code>.env</code> file.</div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# MAIN COLUMNS  [1, 1] equal width, CSS-styled as cards
# ─────────────────────────────────────────────────────────────────────────────

col1, col2 = st.columns([1, 1], gap="medium")

with col1:
    st.markdown("""<div style="display:flex;align-items:center;gap:9px;margin-bottom:14px;">
<div style="width:32px;height:32px;border-radius:7px;background:#FFF3EE;display:flex;align-items:center;justify-content:center;font-size:1rem;flex-shrink:0;">&#127968;</div>
<div>
  <div style="font-size:0.59rem;color:#E85D26;text-transform:uppercase;letter-spacing:0.12em;font-weight:700;font-family:Inter,sans-serif;">Step 1</div>
  <div style="font-size:0.95rem;font-weight:700;color:#1A1A2E;font-family:Inter,sans-serif;">Your Building Profile</div>
</div></div>""", unsafe_allow_html=True)

    city = st.selectbox("🏙️ City", ["Mumbai", "Faridabad", "Udaipur"])
    building_type = st.selectbox("🏗️ Building Type", [
        "Low-rise residential (< 4 floors)",
        "Mid-rise residential (4–10 floors)",
        "High-rise residential (> 10 floors)",
        "Commercial / mixed-use"
    ])
    highway_dist = st.slider(
        "🛣️ Distance from nearest major highway (m)",
        min_value=0, max_value=1000, value=150, step=25,
        help="E.g. distance from NH-48, Mumbai-Pune Expressway, or state highway"
    )
    vegetation = st.selectbox("🌿 Surrounding Vegetation", [
        "Very sparse — mostly concrete, almost no trees",
        "Some green — scattered trees, small patches",
        "Moderate — tree-lined streets, nearby park",
        "Dense — significant canopy cover nearby"
    ])
    spacing = st.selectbox("📐 Neighbourhood Building Spacing", [
        "Compact / dense (buildings very close together)",
        "Moderate spacing",
        "Sparse / standalone (open plots, wide gaps)"
    ])
    area = st.number_input("📏 Building Floor Area (m²)", min_value=50, max_value=5000, value=150, step=50)

    st.divider()
    demo_clicked    = st.button("🎯 Try a demo scenario",  use_container_width=True)
    analyze_clicked = st.button("🔍 Analyze my building",  type="primary", use_container_width=True)

    if demo_clicked:
        st.session_state["demo"] = True


with col2:
    st.markdown("""<div style="display:flex;align-items:center;gap:9px;margin-bottom:14px;">
<div style="width:32px;height:32px;border-radius:7px;background:#EEF6FF;display:flex;align-items:center;justify-content:center;font-size:1rem;flex-shrink:0;">&#129302;</div>
<div>
  <div style="font-size:0.59rem;color:#0096C7;text-transform:uppercase;letter-spacing:0.12em;font-weight:700;font-family:Inter,sans-serif;">Step 2</div>
  <div style="font-size:0.95rem;font-weight:700;color:#1A1A2E;font-family:Inter,sans-serif;">AI Recommendation</div>
</div></div>""", unsafe_allow_html=True)

    if demo_clicked or st.session_state.get("demo"):
        demo_query = """
        Building profile:
        - City: Udaipur
        - Building type: Low-rise residential (3 floors)
        - Distance from nearest highway: 50 meters
        - Vegetation: Very sparse, almost no trees, concrete surroundings
        - Building density: Compact/dense neighbourhood
        - Floor area: 150 m²
        What is this building's UHI risk? What retrofit is recommended with full cost-benefit analysis?
        """
        with st.spinner("Running demo analysis via RAG + Gemini..."):
            try:
                with st.spinner("🔬 Loading research paper into AI memory — first load only..."):
                    qa = load_rag_pipeline()
                result = qa({"query": demo_query})
                st.markdown(result["result"])
                with st.expander("📚 Research sections retrieved (RAG)"):
                    for i, doc in enumerate(result["source_documents"][:3]):
                        st.markdown(f"**Chunk {i+1}** — Page {doc.metadata.get('page', '?')}")
                        st.caption(doc.page_content[:250] + "...")
                        st.divider()
                st.session_state["demo"] = False
            except Exception as e:
                st.error(f"Error: {e}")

    elif analyze_clicked:
        query = f"""
        Building profile for analysis:
        - City: {city}
        - Building type: {building_type}
        - Distance from nearest major highway: {highway_dist} meters
        - Surrounding vegetation: {vegetation}
        - Neighbourhood building spacing: {spacing}
        - Total floor area: {area} m²
        What is this building's UHI risk level, energy penalty, and recommended mitigation strategy?
        Give me specific INR costs and payback period for the recommended retrofit.
        """
        with st.spinner("Querying IIT Bombay research via RAG + Gemini..."):
            try:
                with st.spinner("🔬 Loading research paper into AI memory — first load only..."):
                    qa = load_rag_pipeline()
                result = qa({"query": query})
                st.markdown(result["result"])
                with st.expander("📚 Research sections retrieved (RAG)"):
                    for i, doc in enumerate(result["source_documents"][:3]):
                        st.markdown(f"**Chunk {i+1}** — Page {doc.metadata.get('page', '?')}")
                        st.caption(doc.page_content[:250] + "...")
                        st.divider()
            except Exception as e:
                st.error(f"Error: {e}")
                st.info("Check that the PDF is in the project folder and GOOGLE_API_KEY is set in .env")

    else:
        st.markdown("""<div style="background:#F8FAFC;border:1.5px dashed #D1D5DB;border-radius:10px;padding:28px 22px;text-align:center;">
<div style="font-size:2.4rem;margin-bottom:10px;">&#127748;</div>
<p style="color:#6B7280;font-size:0.86rem;margin:0 0 18px;line-height:1.6;font-family:Inter,sans-serif;">
  Fill in your building profile and click <strong style="color:#E85D26;">Analyze my building</strong>,<br/>or try the <strong style="color:#F59E0B;">demo scenario</strong> for an instant example.
</p>
<p style="color:#9CA3AF;font-size:0.65rem;text-transform:uppercase;letter-spacing:0.1em;margin:0 0 12px;font-weight:700;font-family:Inter,sans-serif;">What you'll get</p>
<div style="display:flex;flex-wrap:wrap;gap:7px;justify-content:center;">
  <span style="background:#FFF3EE;border:1px solid #FECDBA;color:#C94E1E;padding:4px 12px;border-radius:20px;font-size:0.71rem;font-weight:600;font-family:Inter,sans-serif;">&#128308;&#128993;&#128994; UHI Risk Level</span>
  <span style="background:#FFFBEB;border:1px solid #FDE68A;color:#B45309;padding:4px 12px;border-radius:20px;font-size:0.71rem;font-weight:600;font-family:Inter,sans-serif;">&#9889; Energy Penalty</span>
  <span style="background:#EEF6FF;border:1px solid #BAD8F0;color:#0077A3;padding:4px 12px;border-radius:20px;font-size:0.71rem;font-weight:600;font-family:Inter,sans-serif;">&#127959; Retrofit Cost</span>
  <span style="background:#EEF6FF;border:1px solid #BAD8F0;color:#0077A3;padding:4px 12px;border-radius:20px;font-size:0.71rem;font-weight:600;font-family:Inter,sans-serif;">&#128197; Payback Period</span>
  <span style="background:#F9FAFB;border:1px solid #E5E7EB;color:#4B5563;padding:4px 12px;border-radius:20px;font-size:0.71rem;font-weight:600;font-family:Inter,sans-serif;">&#128269; Reasoning Trace</span>
  <span style="background:#F0FDF4;border:1px solid #BBF7D0;color:#15803D;padding:4px 12px;border-radius:20px;font-size:0.71rem;font-weight:600;font-family:Inter,sans-serif;">&#128161; Free Action</span>
</div></div>""", unsafe_allow_html=True)


# ─────────────────────────────────────────────────────────────────────────────
# FOOTER
# ─────────────────────────────────────────────────────────────────────────────

st.markdown("""<div style="border-top:1px solid #E5E7EB;margin-top:28px;padding-top:16px;margin-bottom:10px;">
<div style="font-size:0.6rem;color:#9CA3AF;text-transform:uppercase;letter-spacing:0.12em;font-weight:700;font-family:Inter,sans-serif;">&#128202; Research Summary — IIT Bombay UHI Study (2025)</div>
</div>""", unsafe_allow_html=True)

c1, c2, c3, c4, c5, c6 = st.columns(6)
c1.metric("Mumbai near highway", "36.58 kWh/m²", "baseline cooling")
c2.metric("Mumbai cool roof",    "10.6%",         "energy reduction")
c3.metric("Faridabad low-rise",  "67.9 kWh/m²",  "baseline cooling")
c4.metric("Faridabad cool roof", "11.4%",         "energy reduction")
c5.metric("Udaipur compact",     "61.56 kWh/m²", "baseline cooling")
c6.metric("Udaipur cool roof",   "16.4%",         "energy reduction ⭐")
