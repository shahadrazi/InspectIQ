import io
import time
from datetime import datetime

import streamlit as st
from PIL import Image

from ai_inspector import analyze_product_image


# ============================================================
# CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="InspectIQ | AI Product Inspection",
    page_icon="💠",
    layout="wide",
    initial_sidebar_state="expanded"
)

# This app is intentionally general-purpose:
# Gemini Vision inspects uploaded product images.
# The bottle-only ResNet18 model is not used in this workflow.


# ============================================================
# SESSION STATE
# ============================================================

DEFAULTS = {
    "authenticated": False,
    "operator_name": "Inspector",
    "current_page": "Dashboard",
    "inspection_history": [],
    "latest_results": [],
}

for key, value in DEFAULTS.items():
    if key not in st.session_state:
        st.session_state[key] = value

VALID_PAGES = {"Dashboard", "New Inspection", "Past Reports"}
if st.session_state.current_page not in VALID_PAGES:
    st.session_state.current_page = "Dashboard"


# ============================================================
# STYLING
# ============================================================

st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@500;600;700&family=Syne:wght@600;700;800&display=swap');

:root {
  --bg: #03060c;
  --surface: rgba(12, 20, 36, 0.82);
  --surface-hover: rgba(18, 30, 52, 0.94);
  --border: rgba(56, 189, 248, 0.22);
  --border-bright: rgba(56, 189, 248, 0.6);
  --text: #f8fafc;
  --muted: #94a3b8;
  --cyan: #38bdf8;
}
.stApp {
  background-color: var(--bg);
  background-image:
    radial-gradient(circle at 80% 15%, rgba(56, 189, 248, 0.14), transparent 36%),
    radial-gradient(circle at 15% 85%, rgba(16, 185, 129, 0.09), transparent 40%),
    linear-gradient(rgba(56, 189, 248, 0.025) 1px, transparent 1px),
    linear-gradient(90deg, rgba(56, 189, 248, 0.025) 1px, transparent 1px);
  background-size: 100% 100%, 100% 100%, 36px 36px, 36px 36px;
  color: var(--text);
  font-family: 'Inter', sans-serif;
}
[data-testid="stSidebar"] {
  background: linear-gradient(180deg, rgba(7, 12, 22, 0.98), rgba(3, 6, 12, 0.99));
  border-right: 1px solid rgba(56, 189, 248, 0.18);
}
[data-testid="stHeader"] { background: rgba(3, 6, 12, 0.6); }
.block-container { padding-top: 1.6rem; padding-bottom: 3rem; max-width: 1460px; }
h1, h2, h3 { font-family: 'Syne', sans-serif; color: var(--text); letter-spacing: -0.02em; }
.brand {
  font-family: 'Syne', sans-serif; font-size: 28px; font-weight: 800;
  letter-spacing: -1px; background: linear-gradient(90deg, #fff 25%, #38bdf8 100%);
  -webkit-background-clip: text; -webkit-text-fill-color: transparent;
}
.eyebrow {
  font-family: 'JetBrains Mono', monospace; color: var(--cyan);
  font-size: 11px; font-weight: 700; letter-spacing: 1.5px; text-transform: uppercase;
}
.hero-box {
  background: linear-gradient(135deg, rgba(15, 25, 45, .92), rgba(9, 15, 28, .97));
  border: 1px solid var(--border); border-radius: 20px;
  padding: 32px 38px; margin: 8px 0 24px;
  box-shadow: 0 24px 60px rgba(0,0,0,.4);
}
.hud-card {
  background: var(--surface); border: 1px solid var(--border);
  border-radius: 18px; padding: 22px; height: 100%;
  transition: .25s ease;
}
.hud-card:hover { background: var(--surface-hover); border-color: var(--border-bright); }
.metric-title { font-size: 12px; color: var(--muted); font-weight: 700; text-transform: uppercase; }
.metric-num { font-family: 'Syne', sans-serif; font-size: 34px; font-weight: 700; margin-top: 7px; }
.metric-sub { font-size: 12px; color: var(--cyan); margin-top: 5px; }
.live-badge {
  display: inline-block; color: #34d399; background: rgba(16,185,129,.13);
  border: 1px solid rgba(16,185,129,.35); padding: 5px 10px;
  border-radius: 999px; font: 700 10px 'JetBrains Mono', monospace;
}
.login-shell {
  background: linear-gradient(145deg, rgba(14,24,44,.94), rgba(7,13,25,.98));
  border: 1px solid rgba(56,189,248,.35); border-radius: 24px;
  padding: 35px; box-shadow: 0 30px 80px rgba(0,0,0,.55);
}
div.stButton > button, div.stDownloadButton > button, div.stFormSubmitButton > button {
  background: linear-gradient(135deg, #0ea5e9, #38bdf8);
  color: #030712 !important; font-weight: 700; border: none;
  border-radius: 11px; min-height: 44px;
}
div.stButton > button:hover, div.stDownloadButton > button:hover {
  background: linear-gradient(135deg, #38bdf8, #7dd3fc);
  transform: translateY(-1px);
}
div[data-testid="stFileUploader"] {
  background: rgba(13,21,36,.7); border: 1.5px dashed rgba(56,189,248,.5);
  border-radius: 16px; padding: 16px;
}
div[data-testid="stImage"] img { border-radius: 13px; border: 1px solid var(--border); }
div[data-testid="stTextInput"] input {
  background: rgba(9,15,28,.9) !important; color: #f8fafc !important;
  border: 1px solid rgba(56,189,248,.35) !important; border-radius: 10px !important;
}
footer { visibility: hidden; }
</style>
""", unsafe_allow_html=True)


# ============================================================
# HELPERS
# ============================================================

def go_to(page_name):
    st.session_state.current_page = page_name


def render_report(report):
    """Render the structured Gemini inspection report."""
    if not isinstance(report, dict):
        st.warning("The AI returned an unexpected response format.")
        st.write(report)
        return

    if not report.get("structured"):
        st.warning("The AI response could not be formatted into a structured report.")
        st.write(report.get("raw_report", "No report was returned."))
        return

    c1, c2, c3 = st.columns(3)
    c1.metric("Identified product", report.get("product", "Unknown"))
    c2.metric("Overall condition", report.get("condition", "Uncertain"))
    c3.metric("Damage severity", report.get("severity", "Uncertain"))

    st.markdown("### Visible damage")
    st.write(report.get("damage", "Not provided"))

    st.markdown("### Recommended next steps")
    st.write(report.get("recommendation", "Not provided"))

    c4, c5 = st.columns(2)
    with c4:
        st.markdown("### Suggested repair route")
        st.write(report.get("repair_type", "Not provided"))
    with c5:
        st.markdown("### Why this route?")
        st.write(report.get("repair_reason", "Not provided"))

    st.markdown("### Safety precautions")
    st.warning(report.get("safety", "No specific safety guidance provided."))

    st.markdown("### Inspection limitations")
    st.info(report.get("limitations", "A photo cannot confirm hidden or internal faults."))


def make_preview(image_bytes):
    image = Image.open(io.BytesIO(image_bytes)).convert("RGB")
    image.thumbnail((1000, 1000))
    output = io.BytesIO()
    image.save(output, format="JPEG", quality=88)
    return output.getvalue()


# ============================================================
# LOGIN
# ============================================================

if not st.session_state.authenticated:
    _, center, _ = st.columns([1, 1.25, 1])
    with center:
        st.write("")
        st.write("")
        st.markdown("""
        <div class="login-shell">
          <div style="text-align:center;">
            <div class="eyebrow">AI-POWERED PRODUCT INSPECTION</div>
            <div class="brand" style="font-size:40px; margin:8px 0;">InspectIQ</div>
            <p style="color:#cbd5e1; line-height:1.7;">
              Upload a product photo. Get an AI-assisted visual condition
              assessment, practical next steps, and repair guidance.
            </p>
          </div>
        </div>
        """, unsafe_allow_html=True)

        st.write("")
        with st.form("login_form"):
            operator_id = st.text_input("Your name or work email", placeholder="e.g. inspector@company.com")
            access_key = st.text_input("Password", type="password", placeholder="Enter any password")

            login_col, demo_col = st.columns(2)
            with login_col:
                submit_login = st.form_submit_button("Sign In →", use_container_width=True)
            with demo_col:
                demo_login = st.form_submit_button("Quick Demo Login", use_container_width=True)

            if submit_login:
                if operator_id.strip() and access_key.strip():
                    st.session_state.authenticated = True
                    st.session_state.operator_name = operator_id.split("@")[0].title()
                    st.session_state.current_page = "Dashboard"
                    st.rerun()
                else:
                    st.warning("Enter your name/email and password, or use Quick Demo Login.")

            if demo_login:
                st.session_state.authenticated = True
                st.session_state.operator_name = "Lead Inspector"
                st.session_state.current_page = "Dashboard"
                st.rerun()
    st.stop()


# ============================================================
# SIDEBAR
# ============================================================

with st.sidebar:
    st.markdown("""
    <div class="brand">InspectIQ</div>
    <div class="live-badge">● AI INSPECTION READY</div>
    """, unsafe_allow_html=True)
    st.caption(f"Signed in as {st.session_state.operator_name}")
    st.divider()
    st.markdown('<div class="eyebrow">WORKSPACE</div>', unsafe_allow_html=True)

    if st.button("01  ·  Dashboard", use_container_width=True):
        go_to("Dashboard")
        st.rerun()
    if st.button("02  ·  New Inspection", use_container_width=True):
        go_to("New Inspection")
        st.rerun()
    if st.button("03  ·  Past Reports", use_container_width=True):
        go_to("Past Reports")
        st.rerun()

    st.divider()
    st.markdown("""
    <div class="hud-card" style="padding:16px;">
      <div class="eyebrow">AI SYSTEM</div>
      <div style="font-size:13px; line-height:1.9; color:#cbd5e1; margin-top:8px;">
        <div><b>Vision engine:</b> Gemini</div>
        <div><b>Input:</b> Product images</div>
        <div><b>Analysis:</b> Visual condition</div>
        <div><b>Output:</b> Repair guidance</div>
      </div>
    </div>
    """, unsafe_allow_html=True)
    st.caption("AI findings are photo-based estimates, not a physical diagnostic.")
    if st.button("Sign Out", use_container_width=True):
        st.session_state.authenticated = False
        st.session_state.current_page = "Dashboard"
        st.rerun()


# ============================================================
# DASHBOARD
# ============================================================

if st.session_state.current_page == "Dashboard":
    history = st.session_state.inspection_history
    total = len(history)
    needs_review = sum(
        1 for item in history
        if str(item["report"].get("severity", "")).lower() in {"moderate", "high", "uncertain"}
    )
    no_review = total - needs_review

    st.markdown(f"""
    <div class="hero-box">
      <div class="eyebrow">AI PRODUCT INSPECTION · WELCOME, {st.session_state.operator_name.upper()}</div>
      <h1 style="font-size:clamp(28px,3.6vw,44px); margin:12px 0;">
        Inspect Any Product with AI.
      </h1>
      <p style="color:#cbd5e1; font-size:16px; max-width:800px; line-height:1.7; margin:0;">
        Upload a photo of a phone, laptop, appliance, bottle, or other product.
        InspectIQ analyses visible condition and suggests what to do next.
      </p>
    </div>
    """, unsafe_allow_html=True)

    a, b, c = st.columns(3)
    metrics = [
        ("Total inspections", total, "Images analysed"),
        ("Flagged for review", needs_review, "Moderate, high, or uncertain"),
        ("No issue indicated", no_review, "Based on the AI report"),
    ]
    for col, (title, value, subtitle) in zip((a, b, c), metrics):
        with col:
            st.markdown(f"""
            <div class="hud-card">
              <div class="metric-title">{title}</div>
              <div class="metric-num">{value}</div>
              <div class="metric-sub">{subtitle}</div>
            </div>
            """, unsafe_allow_html=True)

    st.write("")
    st.markdown("### Start here")
    left, right = st.columns(2)
    with left:
        st.markdown("""
        <div class="hud-card">
          <div class="eyebrow">STEP 1 · UPLOAD</div>
          <h3>Inspect a product</h3>
          <p style="color:#cbd5e1; line-height:1.7;">
            Upload one or more clear photos. No product category selection is needed;
            the AI will attempt to identify the item.
          </p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("Upload a Product Image →", use_container_width=True):
            go_to("New Inspection")
            st.rerun()
    with right:
        st.markdown("""
        <div class="hud-card">
          <div class="eyebrow">STEP 2 · REVIEW</div>
          <h3>Understand the result</h3>
          <p style="color:#cbd5e1; line-height:1.7;">
            Review visible damage, severity, recommended next steps,
            repair options, and safety notes.
          </p>
        </div>
        """, unsafe_allow_html=True)
        if st.button("View Past Reports →", use_container_width=True):
            go_to("Past Reports")
            st.rerun()

    if history:
        st.write("")
        st.markdown("### Recent inspections")
        recent = [
            {
                "Image": item["filename"],
                "Product": item["report"].get("product", "Unknown"),
                "Condition": item["report"].get("condition", "Uncertain"),
                "Severity": item["report"].get("severity", "Uncertain"),
                "Inspected": item["time"],
            }
            for item in history[-5:][::-1]
        ]
        st.dataframe(recent, use_container_width=True, hide_index=True)
    else:
        st.info("No inspections yet. Select “Upload a Product Image” to begin.")


# ============================================================
# NEW INSPECTION
# ============================================================

elif st.session_state.current_page == "New Inspection":
    top_left, top_right = st.columns([4, 1])
    with top_left:
        st.markdown('<div class="eyebrow">GENERAL PRODUCT VISUAL ASSESSMENT</div>', unsafe_allow_html=True)
        st.markdown("## Upload any product image")
        st.caption("No category selection required. The AI will identify the product where possible.")
    with top_right:
        if st.button("← Dashboard", use_container_width=True):
            go_to("Dashboard")
            st.rerun()

    st.markdown("""
    <div class="hud-card" style="margin-bottom:18px;">
      <div class="eyebrow">WHAT THE AI WILL CHECK</div>
      <p style="color:#cbd5e1; line-height:1.8; margin:8px 0 0;">
        Visible cracks, dents, scratches, breakage, deformation, stains,
        wear, or other apparent physical issues. It will then suggest
        reasonable next steps and whether professional help may be needed.
      </p>
    </div>
    """, unsafe_allow_html=True)

    uploaded_files = st.file_uploader(
        "Choose product photo(s)",
        type=["jpg", "jpeg", "png", "webp", "bmp"],
        accept_multiple_files=True,
        help="Use clear, well-lit photos. Include close-ups of any suspected damage."
    )

    if uploaded_files:
        st.markdown(f"### Selected images · {len(uploaded_files)}")
        preview_cols = st.columns(min(3, len(uploaded_files)))
        for index, uploaded in enumerate(uploaded_files):
            try:
                preview = Image.open(uploaded).convert("RGB")
                with preview_cols[index % len(preview_cols)]:
                    st.image(preview, caption=uploaded.name, use_container_width=True)
            except Exception:
                st.warning(f"Could not preview {uploaded.name}. Please use a JPG, PNG, WEBP, or BMP image.")

    inspect_clicked = st.button(
        "Analyse Uploaded Image(s) with AI",
        type="primary",
        use_container_width=True,
        disabled=not uploaded_files
    )

    if inspect_clicked and uploaded_files:
        st.session_state.latest_results = []
        progress = st.progress(0)
        status = st.empty()
        completed = []

        for index, uploaded in enumerate(uploaded_files):
            status.info(f"Analysing {uploaded.name} ({index + 1} of {len(uploaded_files)})...")
            try:
                image_bytes = uploaded.getvalue()
                report = analyze_product_image(image_bytes)
                record = {
                    "filename": uploaded.name,
                    "report": report,
                    "time": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
                    "preview": make_preview(image_bytes),
                }
                completed.append(record)
                st.session_state.inspection_history.append(record)
            except Exception as error:
                st.error(f"Could not analyse {uploaded.name}: {error}")
            progress.progress((index + 1) / len(uploaded_files))

        st.session_state.latest_results = completed
        if completed:
            status.success(f"Inspection complete: {len(completed)} image(s) analysed.")
        else:
            status.error("No images could be analysed. Check the API key and try again.")

    results = st.session_state.latest_results
    if results:
        st.divider()
        st.markdown("## Inspection reports")
        for index, item in enumerate(results):
            report = item["report"]
            with st.expander(f"{item['filename']} · AI inspection report", expanded=(index == 0)):
                st.caption(f"Inspected: {item['time']}")
                image_col, report_col = st.columns([0.85, 1.5])
                with image_col:
                    st.image(item["preview"], caption="Uploaded product image", use_container_width=True)
                with report_col:
                    render_report(report)


# ============================================================
# PAST REPORTS
# ============================================================

elif st.session_state.current_page == "Past Reports":
    top_left, top_right = st.columns([4, 1])
    with top_left:
        st.markdown('<div class="eyebrow">INSPECTION HISTORY</div>', unsafe_allow_html=True)
        st.markdown("## Past inspection reports")
    with top_right:
        if st.button("← Dashboard", use_container_width=True):
            go_to("Dashboard")
            st.rerun()

    history = st.session_state.inspection_history
    if not history:
        st.info("No reports saved in this session yet.")
        if st.button("Start a new inspection →"):
            go_to("New Inspection")
            st.rerun()
    else:
        table_rows = [
            {
                "Image": item["filename"],
                "Product": item["report"].get("product", "Unknown"),
                "Condition": item["report"].get("condition", "Uncertain"),
                "Severity": item["report"].get("severity", "Uncertain"),
                "Inspected at": item["time"],
            }
            for item in history[::-1]
        ]
        st.dataframe(table_rows, use_container_width=True, hide_index=True)

        csv_data = __import__("pandas").DataFrame(table_rows).to_csv(index=False).encode("utf-8")
        st.download_button(
            "Download inspection history (CSV)",
            data=csv_data,
            file_name="InspectIQ_inspection_history.csv",
            mime="text/csv"
        )

        st.divider()
        st.markdown("### Open a previous report")
        selected_index = st.selectbox(
            "Select an inspection",
            options=list(range(len(history))),
            format_func=lambda i: (
                f"{history[i]['filename']} · "
                f"{history[i]['report'].get('product', 'Unknown')} · "
                f"{history[i]['time']}"
            ),
        )
        selected = history[selected_index]
        image_col, report_col = st.columns([0.85, 1.5])
        with image_col:
            st.image(selected["preview"], caption=selected["filename"], use_container_width=True)
        with report_col:
            st.caption(f"Inspected: {selected['time']}")
            render_report(selected["report"])

        st.write("")
        if st.button("Clear inspection history"):
            st.session_state.inspection_history = []
            st.session_state.latest_results = []
            st.rerun()
