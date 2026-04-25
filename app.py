"""
GhanaLens — Streamlit RAG Application

Student: Samuel Owusu Asante
Roll Number: 10211100307
Course: CS4241 — Introduction to Artificial Intelligence
"""

from pathlib import Path
from datetime import datetime
import base64, json, re
import streamlit as st
from src.pipeline import RAGPipeline

st.set_page_config(page_title="GhanaLens", layout="wide", initial_sidebar_state="expanded")


def _resolve_logo():
    root = Path(__file__).resolve().parent
    for folder in ["images", "assets", "static"]:
        p = root / folder
        if p.exists():
            for ext in ("png", "jpg", "jpeg", "webp"):
                for f in sorted(p.glob(f"*.{ext}")):
                    return str(f)
    return None


def _logo_data_uri(path):
    if not path:
        return ""
    p = Path(path)
    if not p.exists():
        return ""
    mime = {".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg", ".webp": "image/webp"}.get(p.suffix.lower(), "image/png")
    return f"data:{mime};base64,{base64.b64encode(p.read_bytes()).decode()}"


@st.cache_resource(show_spinner="Loading GhanaLens…")
def load_pipeline():
    return RAGPipeline()


def _init():
    for k, v in {
        "app_started": False, "retrieval_k": 5, "hybrid_on": True,
        "sessions": [], "cur_idx": None, "theme": "light",
        "eval_cache": None, "failure_cache": None, "prompt_cache": None, "baseline_cache": None,
        "region": "All Regions", "prompt_style": "strict",
    }.items():
        if k not in st.session_state:
            st.session_state[k] = v


def _new_chat():
    st.session_state.sessions.insert(0, {"label": "New chat", "ts": datetime.now().strftime("%Y-%m-%d %H:%M"), "history": []})
    st.session_state.cur_idx = 0


def _cur_session():
    idx = st.session_state.cur_idx
    if idx is None or idx >= len(st.session_state.sessions):
        return None
    return st.session_state.sessions[idx]


REGIONS = ["All Regions", "Greater Accra", "Ashanti", "Western", "Central", "Eastern",
           "Volta", "Northern", "Upper East", "Upper West", "Brong-Ahafo", "Ahafo",
           "Bono East", "Oti", "Savannah", "North East", "Western North"]


def _intent(q):
    ql = q.lower()
    tokens = set(re.findall(r"\w+", ql))
    e = len(tokens & {"votes","voted","won","winner","candidate","npp","ndc","election","presidential","region","results","akufo","mahama","bawumia"})
    b = len(tokens & {"budget","fiscal","deficit","revenue","expenditure","tax","gdp","policy","borrowing","allocation","spending","growth","debt","ghc"})
    c = len(tokens & {"compare","versus","vs","difference","between","both","higher","lower","more","less"})
    if c and (e or b):
        return "CROSS-DOMAIN"
    return "ELECTION" if e >= b else "FISCAL"


def _vote_data(docs):
    pat = re.compile(r"-\s*([^(]+)\(([^)]+)\):\s*([\d,]+)\s*votes", re.I)
    agg = {}
    for d in docs:
        if d.get("metadata", {}).get("source") != "csv":
            continue
        for n, p, v in pat.findall(d.get("text", "")):
            k = f"{n.strip()} ({p.strip()})"
            try: agg[k] = agg.get(k, 0) + int(v.replace(",", ""))
            except ValueError: pass
    return sorted([{"label": k, "votes": v} for k, v in agg.items()], key=lambda x: x["votes"], reverse=True)[:8] if agg else []


# ── STYLES ────────────────────────────────────────────────────────────────────

def _css():
    dk = st.session_state.theme == "dark"
    bg = "#0c1222" if dk else "#f8fafc"
    srf = "#131c31" if dk else "#ffffff"
    t1 = "#e2e8f0" if dk else "#0f172a"
    t2 = "#94a3b8" if dk else "#64748b"
    bd = "#1e293b" if dk else "#e2e8f0"
    ib = "#1a2540" if dk else "#ffffff"
    ibd = "#2d3a56" if dk else "#cbd5e1"
    it = "#e2e8f0" if dk else "#0f172a"
    sb = "#101828" if dk else "#f1f5f9"
    cb = "#162036" if dk else "#ffffff"
    cs = "rgba(0,0,0,0.25)" if dk else "rgba(0,0,0,0.06)"
    ub = "rgba(13,148,136,0.90)" if dk else "rgba(13,148,136,0.92)"
    bb = "rgba(30,41,59,0.80)" if dk else "rgba(248,250,252,0.95)"
    hov = "rgba(255,255,255,0.05)" if dk else "rgba(0,0,0,0.03)"

    st.markdown(f"""<style>
@import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@300;400;500;600;700;800&display=swap');
:root {{ --bg:{bg};--srf:{srf};--t1:{t1};--t2:{t2};--bd:{bd};--teal:#0d9488;--teal2:#14b8a6;--amber:#f59e0b;--ib:{ib};--ibd:{ibd};--it:{it};--sb:{sb};--cb:{cb};--cs:{cs};--ub:{ub};--bb:{bb}; }}

/* Base */
#MainMenu, footer {{ display:none!important; }}
[data-testid="stHeader"] {{ background:var(--bg)!important; }}
html,body,.stApp,[data-testid="stAppViewContainer"],[data-testid="stAppViewContainer"]>.main {{
  background:var(--bg)!important; color:var(--t1)!important;
  font-family:'Plus Jakarta Sans',system-ui,sans-serif!important;
}}
.main .block-container {{ padding-top:1rem!important; max-width:100%!important; }}
h1,h2,h3,h4,h5,h6 {{ color:var(--t1)!important; font-family:'Plus Jakarta Sans',sans-serif!important; }}
p,span,div,label {{ font-family:'Plus Jakarta Sans',sans-serif!important; }}
span[data-testid="stIconMaterial"] {{ font-family:'Material Symbols Rounded','Material Symbols Outlined'!important; }}
[data-testid="stMarkdownContainer"] p,[data-testid="stMarkdownContainer"] li {{ color:var(--t1)!important; }}
[data-testid="stCaptionContainer"] span {{ color:var(--t2)!important; }}
*::-webkit-scrollbar {{ width:5px; }} *::-webkit-scrollbar-thumb {{ background:var(--teal); border-radius:10px; }}

/* ── SIDEBAR ── */
[data-testid="stSidebar"] {{ background:var(--sb)!important; border-right:1px solid var(--bd)!important; }}
[data-testid="stSidebar"] [data-testid="stSidebarContent"] {{ background:var(--sb)!important; padding:20px 16px!important; }}
/* Sidebar buttons — compact, left-aligned text */
[data-testid="stSidebar"] .stButton>button {{
  background:transparent!important; color:var(--t1)!important;
  border:none!important; border-radius:8px!important;
  font-size:0.88rem!important; font-weight:500!important;
  padding:8px 12px!important; text-align:left!important;
  justify-content:flex-start!important;
}}
[data-testid="stSidebar"] .stButton>button:hover {{ background:{hov}!important; }}
/* "New chat" button — special teal outline */
[data-testid="stSidebar"] .stButton>button[kind="secondary"]:first-of-type {{
  border:1px solid var(--bd)!important;
}}
[data-testid="stSidebar"] hr {{ border-color:var(--bd)!important; margin:10px 0!important; }}
[data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p {{ color:var(--t1)!important; }}
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] label,
[data-testid="stSidebar"] [data-testid="stWidgetLabel"] p {{ color:var(--t1)!important; font-size:0.8rem!important; font-weight:600!important; }}
[data-testid="stSidebar"] [data-testid="stSelectbox"]>div>div {{ background:var(--ib)!important; border-color:var(--ibd)!important; color:var(--it)!important; border-radius:8px!important; }}
[data-testid="stSidebar"] [data-testid="stToggle"] label span {{ color:var(--t1)!important; }}
[data-testid="stSidebar"] [data-testid="stSlider"] [role="slider"] {{ background:var(--teal)!important; }}
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stThumbValue"],
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stTickBarMin"],
[data-testid="stSidebar"] [data-testid="stSlider"] [data-testid="stTickBarMax"] {{ color:var(--t2)!important; }}
/* Active chat button */
[data-testid="stSidebar"] .stButton>button[kind="primary"] {{
  background:rgba(13,148,136,0.12)!important; color:var(--teal)!important;
  font-weight:600!important;
}}
.sb-brand {{ display:flex; align-items:center; gap:8px; font-weight:800; font-size:1.1rem; color:var(--teal); padding-bottom:14px; }}
.sb-label {{ font-size:0.68rem; font-weight:700; color:var(--t2); text-transform:uppercase; letter-spacing:0.08em; margin:14px 0 6px; }}

/* ── BUTTONS ── */
.stButton>button {{ border-radius:10px!important; border:1px solid var(--bd)!important; font-weight:600!important; background:var(--srf)!important; color:var(--t1)!important; padding:0.4rem 0.85rem!important; transition:all .15s!important; }}
.stButton>button:hover {{ border-color:var(--teal)!important; box-shadow:0 4px 12px rgba(13,148,136,0.15)!important; }}

/* ── WIDGETS ── */
[data-testid="stWidgetLabel"] label {{ color:var(--t1)!important; font-weight:600!important; font-size:0.82rem!important; }}
[data-testid="stSelectbox"]>div>div {{ background:var(--ib)!important; border-color:var(--ibd)!important; color:var(--it)!important; border-radius:10px!important; }}
[data-testid="stSelectbox"] [data-baseweb="select"]>div {{ background:var(--ib)!important; color:var(--it)!important; }}
div[data-baseweb="popover"] {{ background:var(--cb)!important; border:1px solid var(--bd)!important; border-radius:10px!important; }}
div[data-baseweb="popover"] li {{ color:var(--t1)!important; }}
div[data-baseweb="popover"] li:hover {{ background:rgba(13,148,136,0.1)!important; }}
[data-testid="stToggle"] label span {{ color:var(--t1)!important; }}
[data-testid="stTextInput"] input {{ background:var(--ib)!important; color:var(--it)!important; border-color:var(--ibd)!important; border-radius:10px!important; }}
textarea {{ color:var(--it)!important; }}
[data-testid="stMetric"] {{ background:var(--cb)!important; border:1px solid var(--bd)!important; border-radius:12px!important; padding:12px!important; }}
[data-testid="stMetricValue"] {{ color:var(--t1)!important; }} [data-testid="stMetricLabel"] {{ color:var(--t2)!important; }}

/* ── TOP BAR ── */
.lens-bar {{ position:fixed;top:0;left:0;right:0;height:3px;z-index:9999;background:linear-gradient(90deg,var(--teal),var(--amber),var(--teal));background-size:200% 100%;animation:ba 4s ease infinite; }}
@keyframes ba {{ 0%{{background-position:0% 50%}} 50%{{background-position:100% 50%}} 100%{{background-position:0% 50%}} }}

/* ── CHAT INPUT ── */
div[data-testid="stChatInput"] {{ position:fixed!important; bottom:12px!important; left:50%!important; transform:translateX(calc(-50% + 122px))!important; width:min(calc(100vw - 320px),760px)!important; z-index:9999; }}
div[data-testid="stChatInput"] textarea {{ border-radius:24px!important; padding:14px 20px!important; border:1.5px solid var(--ibd)!important; font-size:0.92rem!important; background:var(--ib)!important; color:var(--it)!important; box-shadow:0 4px 20px var(--cs)!important; }}
div[data-testid="stChatInput"] textarea:focus {{ border-color:var(--teal)!important; box-shadow:0 4px 20px rgba(13,148,136,0.12),0 0 0 3px rgba(13,148,136,0.08)!important; }}
div[data-testid="stChatInput"] button {{ background:linear-gradient(135deg,var(--teal),var(--teal2))!important; color:white!important; border:none!important; border-radius:24px!important; padding:14px 24px!important; font-weight:700!important; box-shadow:0 4px 14px rgba(13,148,136,0.35)!important; }}

/* ── CHAT ── */
.gl-msg-user {{ display:flex; justify-content:flex-end; padding:0 1rem; }}
.gl-msg-bot  {{ display:flex; justify-content:flex-start; padding:0 1rem; }}
.gl-bubble {{ padding:14px 18px; border-radius:16px; margin:5px 0; line-height:1.65; max-width:78%; word-wrap:break-word; white-space:pre-wrap; font-size:0.93rem; }}
.gl-bubble-user {{ background:var(--ub); color:#fff; border-radius:16px 16px 4px 16px; box-shadow:0 3px 12px rgba(13,148,136,0.25); }}
.gl-bubble-bot {{ background:var(--bb); color:var(--t1); border:1px solid var(--bd); border-radius:16px 16px 16px 4px; }}
.gl-bot-label {{ font-size:0.72rem; font-weight:700; color:var(--teal); margin-bottom:4px; }}
.gl-badge {{ font-size:0.6rem; padding:2px 9px; border-radius:999px; font-weight:700; }}
.gl-badge-election {{ background:rgba(245,158,11,0.15); color:{"#fbbf24" if dk else "#b45309"}; }}
.gl-badge-fiscal {{ background:rgba(13,148,136,0.12); color:{"#2dd4bf" if dk else "#0d9488"}; }}
.gl-badge-cross {{ background:rgba(99,102,241,0.12); color:{"#a5b4fc" if dk else "#6366f1"}; }}
.gl-src-chip {{ display:inline-flex; align-items:center; gap:4px; background:rgba(13,148,136,0.08); border:1px solid rgba(13,148,136,0.18); border-radius:8px; padding:3px 10px; font-size:0.72rem; font-weight:600; color:{"#2dd4bf" if dk else "var(--teal)"}; margin:3px 2px; }}

/* Empty state */
.gl-empty {{ display:flex; flex-direction:column; align-items:center; justify-content:center; padding:80px 20px 40px; text-align:center; }}
.gl-hero {{ font-size:36px; font-weight:800; letter-spacing:-0.03em; background:linear-gradient(135deg,var(--teal),var(--amber)); -webkit-background-clip:text; -webkit-text-fill-color:transparent; margin-bottom:10px; animation:fu .5s ease-out forwards; opacity:0; }}
.gl-sub {{ font-size:15px; color:var(--t2); animation:fu .5s ease-out .1s forwards; opacity:0; margin-bottom:8px; }}
@keyframes fu {{ from{{opacity:0;transform:translateY(30px)}} to{{opacity:1;transform:translateY(0)}} }}
.gl-cards {{ display:flex; gap:16px; padding:24px 20px; max-width:880px; margin:16px auto 0; animation:fu .5s ease-out .2s forwards; opacity:0; flex-wrap:wrap; justify-content:center; }}
.gl-card {{ flex:1; min-width:180px; max-width:260px; background:var(--cb); border:1px solid var(--bd); border-radius:14px; padding:20px 16px; text-align:center; transition:all .25s; border-top:3px solid var(--teal); box-shadow:0 2px 8px var(--cs); }}
.gl-card:nth-child(2) {{ border-top-color:var(--amber); }}
.gl-card:nth-child(3) {{ border-top-color:#6366f1; }}
.gl-card:hover {{ transform:translateY(-4px); box-shadow:0 10px 28px var(--cs); }}
.gl-card h4 {{ font-size:14px; font-weight:700; color:var(--t1); margin:0 0 6px; }}
.gl-card p {{ font-size:12px; color:var(--t2); line-height:1.5; margin:0; }}

/* Expanders */
[data-testid="stExpander"] {{ border:1px solid var(--bd)!important; border-radius:12px!important; background:var(--cb)!important; }}
[data-testid="stExpander"] summary {{ color:var(--t1)!important; font-weight:600!important; }}
pre {{ background:{"#0d1525" if dk else "#f1f5f9"}!important; border:1px solid var(--bd)!important; border-radius:10px!important; color:var(--t1)!important; }}
.gl-stage {{ display:flex; gap:8px; align-items:center; padding:5px 0; border-bottom:1px solid var(--bd); }}
.gl-stage-pill {{ background:linear-gradient(90deg,var(--teal),var(--teal2)); color:white; border-radius:8px; padding:2px 9px; font-size:0.72rem; font-weight:700; white-space:nowrap; }}
.gl-stage-info {{ color:var(--t2); font-size:0.8rem; }}

/* Landing */
.gl-landing {{ position:fixed; inset:0; background:linear-gradient(160deg,#0f172a,#134e4a 50%,#0f172a); display:flex; align-items:center; justify-content:center; z-index:9999; }}
.gl-lcard {{ background:rgba(255,255,255,0.06); backdrop-filter:blur(20px); border:1px solid rgba(255,255,255,0.12); border-radius:24px; padding:48px 56px 40px; text-align:center; max-width:560px; width:88vw; box-shadow:0 20px 50px rgba(0,0,0,0.4); }}
.gl-ltitle {{ font-size:clamp(42px,7vw,68px); font-weight:900; letter-spacing:-2px; background:linear-gradient(135deg,#14b8a6,#f59e0b); -webkit-background-clip:text; -webkit-text-fill-color:transparent; line-height:1; margin-bottom:12px; }}
.gl-lsub {{ color:rgba(255,255,255,0.75); font-size:clamp(14px,1.5vw,18px); margin-bottom:6px; }}
.gl-llogo {{ position:fixed; top:20px; left:24px; display:flex; align-items:center; gap:8px; z-index:10000; }}
.gl-llogo img {{ width:22px; height:22px; }} .gl-llogo span {{ font-size:16px; font-weight:800; background:linear-gradient(90deg,#14b8a6,#f59e0b); -webkit-background-clip:text; -webkit-text-fill-color:transparent; }}
.gl-rot {{ height:2em; position:relative; overflow:hidden; margin:10px 0 28px; }}
.gl-rot span {{ position:absolute; left:0; right:0; color:var(--amber); font-size:clamp(13px,1.3vw,16px); font-weight:600; opacity:0; animation:ro 18s infinite; }}
.gl-rot span:nth-child(1){{animation-delay:0s}} .gl-rot span:nth-child(2){{animation-delay:6s}} .gl-rot span:nth-child(3){{animation-delay:12s}}
@keyframes ro {{ 0%{{opacity:0;transform:translateY(10px)}} 6%{{opacity:1;transform:translateY(0)}} 28%{{opacity:1}} 33%{{opacity:0;transform:translateY(-10px)}} 100%{{opacity:0}} }}
.st-key-launch_btn {{ position:fixed!important; left:50%!important; bottom:max(12vh,60px)!important; top:auto!important; transform:translateX(-50%)!important; z-index:10001!important; width:min(240px,60vw)!important; }}
.st-key-launch_btn .stButton>button {{ background:linear-gradient(135deg,var(--teal),var(--teal2))!important; color:white!important; border:none!important; font-size:1rem!important; font-weight:700!important; padding:.75rem 0!important; width:100%!important; border-radius:999px!important; box-shadow:0 6px 24px rgba(13,148,136,0.5)!important; }}

@media(max-width:1024px) {{ .gl-empty{{padding:60px 16px 30px}} .gl-hero{{font-size:30px}} div[data-testid="stChatInput"]{{transform:translateX(calc(-50% + 122px))!important;width:min(calc(100vw - 300px),700px)!important}} }}
@media(max-width:768px) {{ .gl-cards{{flex-direction:column;align-items:center}} .gl-card{{max-width:100%}} .gl-empty{{padding:40px 12px 20px}} .gl-hero{{font-size:26px}} .gl-bubble{{max-width:92%}} div[data-testid="stChatInput"]{{left:50%!important;transform:translateX(-50%)!important;width:min(95vw,760px)!important}} }}
</style>""", unsafe_allow_html=True)


# ── LANDING ───────────────────────────────────────────────────────────────────

def _landing(logo):
    st.markdown(f"""
    <div class="gl-llogo">{logo}<span>GhanaLens</span></div>
    <div class="gl-landing"><div class="gl-lcard">
      <div class="gl-ltitle">GhanaLens</div>
      <div class="gl-lsub">Research-grade intelligence for Ghana's public data</div>
      <div class="gl-lsub" style="font-size:13px;opacity:0.6;">Elections &bull; 2025 Budget &bull; Policy Analysis</div>
      <div class="gl-rot">
        <span>"Who won the most votes in Ashanti in 2020?"</span>
        <span>"What is the projected 2025 fiscal deficit?"</span>
        <span>"Compare NPP vs NDC performance across regions."</span>
      </div>
    </div></div>""", unsafe_allow_html=True)
    if st.button("Launch GhanaLens", key="launch_btn"):
        st.session_state.app_started = True
        if st.session_state.cur_idx is None:
            _new_chat()
        st.rerun()
    st.stop()


# ── SIDEBAR ───────────────────────────────────────────────────────────────────

def _sidebar(logo):
    with st.sidebar:
        st.markdown(f'<div class="sb-brand">{logo} GhanaLens</div>', unsafe_allow_html=True)

        if st.button("＋  New chat", key="sb_new", use_container_width=True):
            _new_chat()
            st.rerun()

        st.markdown("---")
        st.markdown('<div class="sb-label">Settings</div>', unsafe_allow_html=True)

        st.session_state.retrieval_k = st.slider("Retrieval depth", 1, 10, st.session_state.retrieval_k, key="k_sl")
        st.session_state.hybrid_on = st.toggle("Hybrid search", value=st.session_state.hybrid_on, key="hyb")
        st.session_state.prompt_style = st.selectbox("Response style", ["strict", "base", "chain_of_thought"],
            index=["strict", "base", "chain_of_thought"].index(st.session_state.prompt_style), key="ps")
        st.session_state.region = st.selectbox("Region scope", REGIONS,
            index=REGIONS.index(st.session_state.region), key="rs")

        st.markdown("---")
        icon = "🌙" if st.session_state.theme == "light" else "☀️"
        lbl = "Dark mode" if st.session_state.theme == "light" else "Light mode"
        if st.button(f"{icon}  {lbl}", key="theme_btn", use_container_width=True):
            st.session_state.theme = "dark" if st.session_state.theme == "light" else "light"
            st.rerun()

        if st.session_state.sessions:
            st.markdown("---")
            st.markdown('<div class="sb-label">Recents</div>', unsafe_allow_html=True)
            today = datetime.now().date()
            active = st.session_state.cur_idx
            for i, s in enumerate(st.session_state.sessions):
                title = s.get("label", f"Chat {i+1}")
                short = f"{title[:30]}{'…' if len(title)>30 else ''}"
                tp = "primary" if i == active else "secondary"
                if st.button(short, key=f"s_{i}", use_container_width=True, type=tp):
                    st.session_state.cur_idx = i
                    st.rerun()


# ── HELPERS ───────────────────────────────────────────────────────────────────

def _sources(docs):
    chips, seen = [], set()
    for d in docs:
        md = d.get("metadata", {})
        src = md.get("source", "")
        tag = f"Election — {md.get('region','?')} {md.get('year','')}" if src == "csv" else f"Budget — Page {md.get('page','?')}"
        if tag not in seen:
            seen.add(tag)
            chips.append(f'<span class="gl-src-chip" title="Score: {d.get("score",0):.4f}">{tag}</span>')
    if chips:
        st.markdown('<div style="margin-top:6px;">' + "".join(chips) + '</div>', unsafe_allow_html=True)


def _chart(vd):
    if not vd: return
    st.html(f"""<!DOCTYPE html><html><body style="margin:0;background:transparent;">
<canvas id="vc" style="max-height:200px;"></canvas>
<script src="https://cdn.jsdelivr.net/npm/chart.js@4.4.0/dist/chart.umd.min.js"></script>
<script>new Chart(document.getElementById('vc'),{{type:'bar',data:{{labels:{json.dumps([d["label"] for d in vd])},datasets:[{{data:{json.dumps([d["votes"] for d in vd])},backgroundColor:{json.dumps(["#0d9488","#f59e0b","#6366f1","#ef4444","#8b5cf6","#06b6d4","#ec4899","#10b981"][:len(vd)])},borderRadius:6,borderSkipped:false}}]}},options:{{responsive:true,plugins:{{legend:{{display:false}},tooltip:{{callbacks:{{label:c=>' '+c.raw.toLocaleString()+' votes'}}}}}},scales:{{y:{{beginAtZero:true,ticks:{{callback:v=>(v/1000).toFixed(0)+'K'}},grid:{{color:'rgba(200,200,200,0.12)'}}}},x:{{grid:{{display:false}}}}}}}}}});</script></body></html>""")


# ── MAIN CHAT ─────────────────────────────────────────────────────────────────

def _chat(pipeline, logo):
    if st.session_state.cur_idx is None or st.session_state.cur_idx >= len(st.session_state.sessions):
        _new_chat()
    session = _cur_session()

    _sidebar(logo)

    st.markdown('<div class="lens-bar"></div>', unsafe_allow_html=True)
    st.markdown("<div style='padding-bottom:90px;'>", unsafe_allow_html=True)

    if not session["history"]:
        st.markdown("""<div class="gl-empty">
            <div class="gl-hero">What would you like to explore?</div>
            <div class="gl-sub">Ask about Ghana's elections, fiscal policy, or cross-domain comparisons</div>
            <div class="gl-cards">
                <div class="gl-card"><h4>Electoral Data</h4><p>Presidential results across all 16 regions, 1992–2020</p></div>
                <div class="gl-card"><h4>Fiscal Policy</h4><p>Revenue targets, deficit projections from the 2025 Budget</p></div>
                <div class="gl-card"><h4>Cross-Domain</h4><p>Compare electoral patterns with fiscal outcomes</p></div>
            </div></div>""", unsafe_allow_html=True)

    for i, msg in enumerate(session["history"]):
        if msg["role"] == "user":
            intent = msg.get("intent", "")
            bcls = {"ELECTION":"gl-badge-election","FISCAL":"gl-badge-fiscal","CROSS-DOMAIN":"gl-badge-cross"}.get(intent,"")
            badge = f'<span class="gl-badge {bcls}">{intent}</span> ' if intent else ""
            st.markdown(f'<div class="gl-msg-user"><div class="gl-bubble gl-bubble-user">{badge}{msg["content"]}</div></div>', unsafe_allow_html=True)
        else:
            st.markdown(f'<div class="gl-msg-bot"><div class="gl-bubble gl-bubble-bot"><div class="gl-bot-label">GhanaLens</div>{msg["content"]}</div></div>', unsafe_allow_html=True)
            if msg.get("retrieved_docs"):
                _sources(msg["retrieved_docs"])
            vd = _vote_data(msg.get("retrieved_docs", []))
            pi = session["history"][i-1].get("intent","") if i > 0 else ""
            if vd and pi in ("ELECTION","CROSS-DOMAIN"):
                with st.expander("Vote distribution", expanded=True):
                    _chart(vd)
            with st.expander("Pipeline trace", expanded=False):
                if msg.get("stage_logs"):
                    for sl in msg["stage_logs"]:
                        st.markdown(f'<div class="gl-stage"><span class="gl-stage-pill">{sl["stage"]}</span><span class="gl-stage-info">{" | ".join(f"{k}={v}" for k,v in sl.items() if k!="stage")}</span></div>', unsafe_allow_html=True)
                if msg.get("retrieved_docs"):
                    for j, d in enumerate(msg["retrieved_docs"], 1):
                        with st.expander(f"Chunk {j} — {d.get('score',0):.4f} — {d['metadata'].get('source','?')}", expanded=False):
                            c1, c2 = st.columns(2)
                            c1.metric("Final", f"{d.get('score',0):.4f}")
                            c2.metric("Keyword", f"{d.get('keyword_score',0):.4f}")
                            st.text_area("Text", d["text"], height=80, key=f"c_{i}_{j}", disabled=True)
                if msg.get("final_prompt"):
                    st.code(msg["final_prompt"], language="markdown")
            f1, f2, _ = st.columns([0.06, 0.06, 0.88])
            with f1:
                if st.button("👍", key=f"u_{i}"):
                    pipeline.feedback.record_vote(query=session["history"][i-1]["content"] if i>0 else "", doc_ids=[d.get("doc_id","") for d in msg.get("retrieved_docs",[])], vote=1, response=msg["content"])
                    st.toast("Thanks!")
            with f2:
                if st.button("👎", key=f"d_{i}"):
                    pipeline.feedback.record_vote(query=session["history"][i-1]["content"] if i>0 else "", doc_ids=[d.get("doc_id","") for d in msg.get("retrieved_docs",[])], vote=-1, response=msg["content"])
                    st.toast("Noted.")

    st.markdown("</div>", unsafe_allow_html=True)

    user_input = st.chat_input("Ask about Ghana elections or the 2025 budget…", key="ci")
    if user_input and user_input.strip():
        txt = user_input.strip()
        it = _intent(txt)
        rg = st.session_state.region
        q = f"{txt} region:{rg}" if rg != "All Regions" and it in ("ELECTION","CROSS-DOMAIN") else txt
        session["history"].append({"role":"user","content":txt,"intent":it})
        with st.spinner("Searching…"):
            r = pipeline.answer(query=q, top_k=st.session_state.retrieval_k, use_hybrid=st.session_state.hybrid_on, prompt_variant=st.session_state.prompt_style)
        session["history"].append({"role":"assistant","content":r["response"],"retrieved_docs":r.get("retrieved_docs",[]),"final_prompt":r.get("final_prompt",""),"stage_logs":r.get("stage_logs",[]),"memory_ctx":r.get("memory_ctx","")})
        if session["label"].startswith("New chat") and txt:
            session["label"] = txt[:40]
        st.rerun()


# ── ENTRY ─────────────────────────────────────────────────────────────────────

_init()
_lp = _resolve_logo()
_lu = _logo_data_uri(_lp)
_logo = f'<img src="{_lu}" style="width:26px;height:26px;object-fit:contain;" />' if _lu else '<span style="font-size:15px;">🔍</span>'
_css()

if not st.session_state.app_started:
    _landing(_logo)
else:
    _chat(load_pipeline(), _logo)
