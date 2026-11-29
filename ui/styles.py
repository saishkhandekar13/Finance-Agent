FINANCE_AGENT_CSS = """
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=Source+Serif+4:opsz,wght@8..60,600&display=swap');
:root {
  --olive:#556B2F; --forest:#263A2B; --cream:#F5F5EF; --surface:#FFFFFF;
  --charcoal:#252A24; --secondary:#62685F; --gold:#C5A253;
  --gain:#2F6B3A; --loss:#A33A32; --hairline:#DFE2D7;
}
html, body, [class*="css"] { font-family:'Inter',sans-serif; }
.stApp { background:var(--cream); color:var(--charcoal); }
.stApp, .stApp [data-testid="stMarkdownContainer"], .stApp [data-testid="stMarkdownContainer"] p {
  color:var(--charcoal);
}
[data-testid="stWidgetLabel"] p, [data-testid="stWidgetLabel"] label,
[data-testid="stRadio"] label, [data-testid="stCheckbox"] label,
[data-testid="stFileUploader"] label {
  color:var(--forest)!important;
}
[data-testid="stRadio"] [role="radiogroup"] label p {
  color:var(--charcoal)!important;
}
[data-testid="stRadio"] [role="radio"] {
  border-color:var(--secondary)!important;
}
[data-testid="stRadio"] [role="radio"][aria-checked="true"] {
  border-color:var(--olive)!important;
}
[data-testid="stCaptionContainer"], [data-testid="stCaptionContainer"] p,
.stCaption, .stCaption p {
  color:var(--secondary)!important;
}
[data-testid="stFileUploaderDropzone"] {
  background:var(--surface)!important;
  border:1px dashed var(--secondary)!important;
}
[data-testid="stFileUploaderDropzoneInstructions"],
[data-testid="stFileUploaderDropzoneInstructions"] span {
  color:var(--forest)!important;
}
[data-testid="stFileUploaderDropzone"] button {
  background:var(--olive)!important;
  border-color:var(--olive)!important;
  color:#FFFFFF!important;
}
input, textarea, [data-baseweb="select"] > div {
  color:var(--charcoal)!important;
}
input::placeholder, textarea::placeholder {
  color:#62685F!important;
  opacity:1!important;
}
[data-testid="stAlert"] p, [data-testid="stAlert"] div {
  color:var(--charcoal)!important;
}
[data-testid="stAlert"][kind="success"] p {
  color:#263A2B!important;
}
[data-testid="stButton"] button, [data-testid="stFormSubmitButton"] button,
[data-testid="stFileUploaderDropzone"] button {
  min-height:42px;
}
[data-testid="stSidebar"], [data-testid="stHeader"], [data-testid="stToolbar"] { display:none; }
.block-container { max-width:1240px; padding:0 24px 64px; }
.topbar {
  position:sticky; top:0; z-index:100; min-height:64px;
  display:flex; align-items:center; background:rgba(245,245,239,.96);
  border-bottom:1px solid var(--hairline); margin:0 -24px 40px; padding:0 24px;
  backdrop-filter:blur(8px);
}
.brand { font-family:'Source Serif 4',serif; font-size:24px; color:var(--forest); font-weight:600; }
.topnav-wrap { margin-left:auto; display:flex; align-items:center; gap:8px; }
.topnav-wrap button {
  background:transparent!important; border:0!important; border-radius:0!important;
  color:var(--secondary)!important; box-shadow:none!important; padding:10px 8px!important;
  position:relative; font-size:14px!important;
}
.topnav-wrap button:hover { color:var(--forest)!important; }
.topnav-wrap button[data-testid*="active"]::after,
.topnav-wrap button[kind="primary"]::after {
  content:""; position:absolute; left:8px; right:8px; bottom:2px; height:2px;
  background:var(--olive); transform:scaleX(1); transition:transform .16s ease;
}
.topnav-wrap button[kind="secondary"]::after { transform:scaleX(0); }
.page-kicker, .section-label {
  color:var(--olive); text-transform:uppercase; letter-spacing:.16em;
  font-size:11px; font-weight:700;
}
.page-title {
  font-family:'Source Serif 4',serif; color:var(--forest);
  font-size:44px; line-height:1.06; letter-spacing:-.035em; margin:8px 0 10px;
}
.page-description { color:var(--secondary); font-size:16px; line-height:1.6; margin-bottom:32px; }
.hero {
  background:var(--forest); color:var(--surface); border-radius:12px;
  padding:40px 48px 24px; margin-bottom:32px;
}
.hero h1 { font-family:'Source Serif 4',serif; font-size:48px; line-height:1.02; margin:8px 0 12px; letter-spacing:-.04em; }
.hero p { color:#EEF1E8; margin:0 0 24px; max-width:680px; }
.hero .section-label { color:#D9E1C6; }
.stat-strip { border-top:1px solid rgba(255,255,255,.18); display:flex; margin-top:24px; }
.stat-item { flex:1; padding:16px 24px 8px 0; border-right:1px solid rgba(255,255,255,.16); }
.stat-item:last-child { border-right:0; }
.stat-item strong { display:block; font-size:24px; font-variant-numeric:tabular-nums; }
.stat-item span { color:#CDD4C4; font-size:12px; }
.hairline { border:0; border-top:1px solid var(--hairline); margin:32px 0; }
.card { background:var(--surface); border:1px solid var(--hairline); border-radius:10px; padding:20px; }
.metric-label { color:var(--secondary); font-size:12px; font-weight:600; }
.metric-value { color:var(--forest); font-size:28px; font-weight:700; font-variant-numeric:tabular-nums; }
.editorial { max-width:760px; margin:0 auto; }
.editorial h1,.editorial h2,.editorial h3 { font-family:'Source Serif 4',serif; color:var(--forest); }
.editorial h1 { font-size:38px; } .editorial h2 { font-size:28px; }
.editorial p,.editorial li { line-height:1.72; color:var(--charcoal); }
.research-sources { border-top:1px solid var(--hairline); margin-top:32px; }
.source-item { border-bottom:1px solid var(--hairline); padding:12px 0; }
.takeaway-box { border-left:3px solid var(--gold); background:#FBFBF7; padding:16px 20px; margin:16px 0 24px; }
.report-meta { color:var(--secondary); font-size:12px; text-transform:uppercase; letter-spacing:.08em; }
.pipeline-card { text-align:center; }
.pipeline-card .metric-label { margin-bottom:4px; }
.pipeline-card-note { color:var(--secondary); font-size:12px; margin-top:6px; min-height:18px; }
.section-divider { border-top:1px solid var(--hairline); margin:40px 0 24px; }
.gain { color:var(--gain)!important; font-variant-numeric:tabular-nums; }
.loss { color:var(--loss)!important; font-variant-numeric:tabular-nums; }
div.stButton > button, div[data-testid="stFormSubmitButton"] > button {
  border-radius:999px!important; min-height:42px!important; padding:8px 18px!important;
  border:1px solid var(--olive)!important; background:var(--olive)!important;
  color:#FFFFFF!important; font-weight:700!important; transition:all .16s ease!important;
}
div.stButton > button[kind="secondary"] {
  background:transparent!important; color:var(--olive)!important;
}
div.stButton > button:hover { background:var(--forest)!important; border-color:var(--forest)!important; color:#fff!important; }
div.stButton > button:focus-visible { outline:3px solid rgba(197,162,83,.45)!important; outline-offset:2px!important; }
div[data-testid="stMetric"] {
  background:var(--surface); border:0; border-top:1px solid var(--hairline); border-bottom:1px solid var(--hairline);
  border-radius:0; padding:16px 8px; box-shadow:none;
}
div[data-testid="stMetric"] [data-testid="stMetricLabel"] { color:var(--secondary)!important; font-weight:700; }
div[data-testid="stMetric"] [data-testid="stMetricValue"] { color:var(--forest)!important; font-weight:800; font-variant-numeric:tabular-nums; }
[data-testid="stDataFrame"] { border-top:1px solid var(--hairline); }
[data-baseweb="tab-list"] { border-bottom:1px solid var(--hairline); gap:24px; }
[data-baseweb="tab"] { color:var(--secondary); font-weight:600; }
[aria-selected="true"][data-baseweb="tab"] { color:var(--forest); border-bottom:2px solid var(--olive)!important; }
#MainMenu, footer, [data-testid="stStatusWidget"] { visibility:hidden; height:0; }
@media (max-width:768px) {
  .block-container { padding:0 16px 48px; }
  .topbar { margin:0 -16px 24px; padding:0 16px; flex-wrap:wrap; }
  .topnav-wrap { width:100%; overflow-x:auto; margin:8px 0 0; }
  .hero { padding:32px 24px 16px; }
  .hero h1 { font-size:38px; }
  .stat-strip { display:grid; grid-template-columns:1fr 1fr; }
  .stat-item { border-bottom:1px solid rgba(255,255,255,.16); }
  .page-title { font-size:36px; }
}
@keyframes page-enter { from { opacity:0; transform:translateY(6px); } to { opacity:1; transform:none; } }
.block-container { animation:page-enter .18s ease-out; }
@media (prefers-reduced-motion:reduce) { .block-container { animation:none; } * { transition:none!important; } }
</style>
"""
