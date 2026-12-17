"""
Saathi Sneha Care — Customer Conversational Scheduling Assistant & Coordinator Gate
A unified two-portal clinical intake & scheduling interface separated by a role switcher:
1. Patient Portal: Conversational assistant for checking availability & staging booking drafts.
2. Coordinator Portal: Standalone Coordinator Login & Human-in-the-Loop Triage Desk
   to approve staged drafts and commit bookings to Excel via `write_booking`.
Single source of truth: Excel calendar database.
"""

import html
import os
import time
import uuid
import streamlit as st
from langchain_agent import ask_agent, sanitize_output, reset_session
from calendar_engine import (
    EXCEL_PATH,
    get_staged_drafts,
    dismiss_staged_draft,
    write_booking,
    verify_coordinator_credentials,
    load_sheet,
    save_sheet_edits,
    import_bookings_from_workbook,
    pop_session_notifications,
)

MAX_LOGIN_FAILURES = 5
LOGIN_LOCKOUT_SECONDS = 300

# ---------------------------------------------------------------------------
# Page Configuration
# ---------------------------------------------------------------------------
st.set_page_config(
    page_title="Saathi Sneha Care — Clinical Intake & Scheduling",
    page_icon="🏥",
    layout="wide",
    initial_sidebar_state="collapsed",
)

# ---------------------------------------------------------------------------
# Clinical Teal & Slate Styling
# ---------------------------------------------------------------------------
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&display=swap');

    /* Hide sidebar and Streamlit chrome clutter */
    [data-testid="stSidebar"], [data-testid="collapsedControl"] {
        display: none !important;
    }

    html, body, [class*="css"] {
        font-family: 'Inter', -apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, sans-serif;
        -webkit-font-smoothing: antialiased;
    }

    .stApp, [data-testid="stAppViewContainer"] {
        background-color: #F8FAFC !important;
        color: #1E293B;
    }

    [data-testid="stHeader"] {
        background-color: rgba(248, 250, 252, 0.85) !important;
        backdrop-filter: blur(8px);
    }

    .block-container {
        max-width: 100%;
        padding-top: 3.6rem;
        padding-bottom: 4.5rem;
        padding-left: 2rem;
        padding-right: 2rem;
    }

    @keyframes pulseDot {
        0%, 100% { opacity: 1; transform: scale(1); }
        50% { opacity: 0.45; transform: scale(0.85); }
    }
    .pulse-amber {
        width: 8px;
        height: 8px;
        border-radius: 999px;
        background-color: #F59E0B;
        display: inline-block;
        animation: pulseDot 1.6s infinite ease-in-out;
    }

    /* Brand Header Bar */
    .brand-header {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1rem 1.35rem;
        margin-bottom: 0.8rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.04);
    }
    .brand-left {
        display: flex;
        align-items: center;
        gap: 0.85rem;
    }
    .brand-mark {
        width: 44px;
        height: 44px;
        border-radius: 12px;
        background: #0D9488;
        color: #FFFFFF;
        display: flex;
        align-items: center;
        justify-content: center;
        box-shadow: 0 4px 10px rgba(15, 118, 110, 0.22);
        flex-shrink: 0;
    }
    .brand-title-row {
        display: flex;
        align-items: center;
        gap: 0.5rem;
    }
    .brand-title {
        font-size: 1.15rem;
        font-weight: 700;
        color: #0F172A;
        letter-spacing: -0.015em;
        margin: 0;
        line-height: 1.25;
    }
    .active-pill {
        display: inline-flex;
        align-items: center;
        padding: 2px 8px;
        border-radius: 999px;
        font-size: 0.68rem;
        font-weight: 600;
        background: #D1FAE5;
        color: #065F46;
    }
    .brand-subtitle {
        font-size: 0.78rem;
        color: #64748B;
        font-weight: 500;
        margin-top: 2px;
        display: flex;
        align-items: center;
        gap: 5px;
    }

    /* Agent Subheader above Full-Screen Chat */
    .agent-subheader {
        background: transparent;
        border-bottom: 1px solid #E2E8F0;
        padding: 0.35rem 0 0.75rem 0;
        margin: 0.15rem 0 0.9rem 0;
        display: flex;
        align-items: center;
        justify-content: space-between;
        gap: 0.75rem;
    }
    .agent-id-left {
        display: flex;
        align-items: center;
        gap: 0.75rem;
    }
    .agent-avatar-box {
        position: relative;
        width: 38px;
        height: 38px;
        border-radius: 11px;
        background: rgba(13, 148, 136, 0.1);
        border: 1px solid #99F6E4;
        color: #0F766E;
        display: flex;
        align-items: center;
        justify-content: center;
        flex-shrink: 0;
    }
    .agent-online-dot {
        position: absolute;
        bottom: -2px;
        right: -2px;
        width: 11px;
        height: 11px;
        border-radius: 999px;
        background: #10B981;
        border: 2px solid #FFFFFF;
    }
    .agent-name-row {
        display: flex;
        align-items: center;
        gap: 0.45rem;
    }
    .agent-name {
        font-size: 0.92rem;
        font-weight: 600;
        color: #1E293B;
    }
    .agent-badge {
        font-size: 0.66rem;
        font-weight: 600;
        background: #F0FDFA;
        color: #0F766E;
        border: 1px solid #99F6E4;
        padding: 2px 8px;
        border-radius: 999px;
    }
    .agent-sub {
        font-size: 0.73rem;
        color: #64748B;
        margin-top: 1px;
    }

    /* Quick Inquiry Strip */
    .quick-strip-label {
        font-size: 0.72rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.04em;
        margin-top: 0.5rem;
        margin-bottom: 0.4rem;
        display: flex;
        align-items: center;
        gap: 5px;
    }

    /* Buttons */
    .stButton > button {
        border-radius: 10px;
        font-size: 0.83rem;
        font-weight: 500;
        padding: 0.46rem 0.9rem;
        border: 1px solid #CBD5E1;
        background-color: #FFFFFF;
        color: #334155;
        transition: all 0.15s ease;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    .stButton > button:hover {
        background-color: #F0FDFA;
        border-color: #5EEAD4;
        color: #115E59;
    }
    .stButton > button[kind="primary"] {
        background: #0F766E !important;
        border: 1px solid #0F766E !important;
        color: #FFFFFF !important;
        font-weight: 600;
        box-shadow: 0 2px 6px rgba(15, 118, 110, 0.22);
    }
    .stButton > button[kind="primary"]:hover {
        background: #115E59 !important;
        border-color: #115E59 !important;
        color: #FFFFFF !important;
    }

    /* Chat Messages: Clinical Teal for User, Crisp White for Assistant */
    [data-testid="stChatMessage"] {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 0.85rem 1.05rem;
        margin-bottom: 0.65rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) {
        background-color: #0F766E;
        border-color: #0F766E;
        color: #FFFFFF;
        border-radius: 16px 4px 16px 16px;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) p,
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) li,
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) strong,
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarUser"]) span {
        color: #FFFFFF !important;
    }
    [data-testid="stChatMessage"]:has([data-testid="stChatMessageAvatarAssistant"]) {
        background-color: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 4px 16px 16px 16px;
    }

    /* Chat Input Styling */
    [data-testid="stChatInput"] {
        border-radius: 12px !important;
    }
    [data-testid="stChatInput"] textarea:focus {
        border-color: #0D9488 !important;
        box-shadow: 0 0 0 3px rgba(13, 148, 136, 0.14) !important;
    }

    /* Status & Meta Tiles for Coordinator Console */
    .status-badge {
        display: inline-flex;
        align-items: center;
        gap: 6px;
        font-size: 0.72rem;
        font-weight: 600;
        padding: 4px 10px;
        border-radius: 999px;
        white-space: nowrap;
    }
    .status-amber {
        background: #FEF3C7;
        color: #92400E;
        border: 1px solid #FDE68A;
    }
    .meta-grid-2 {
        display: grid;
        grid-template-columns: 1fr 1fr;
        gap: 0.5rem;
        margin-bottom: 0.75rem;
    }
    .meta-tile {
        background: #F8FAFC;
        border: 1px solid #F1F5F9;
        border-radius: 10px;
        padding: 0.65rem 0.75rem;
    }
    .meta-tile-label {
        font-size: 0.68rem;
        color: #94A3B8;
        font-weight: 500;
        display: block;
    }
    .meta-tile-val {
        font-size: 0.78rem;
        color: #1E293B;
        font-weight: 600;
        margin-top: 2px;
        display: block;
    }

    /* Coordinator KPI Cards */
    .kpi-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 14px;
        padding: 0.9rem 1.1rem;
        box-shadow: 0 1px 2px rgba(15, 23, 42, 0.03);
    }
    .kpi-label {
        font-size: 0.7rem;
        font-weight: 600;
        color: #64748B;
        text-transform: uppercase;
        letter-spacing: 0.05em;
    }
    .kpi-value {
        font-size: 1.6rem;
        font-weight: 700;
        color: #0F172A;
        margin-top: 2px;
    }
    .kpi-value-amber { color: #D97706; }
    .kpi-value-teal { color: #0F766E; }
    .kpi-sub {
        font-size: 0.74rem;
        color: #64748B;
        margin-top: 2px;
    }

    /* Coordinator Console Banner */
    .coord-header-card {
        background: #FFFFFF;
        border: 1px solid #E2E8F0;
        border-radius: 16px;
        padding: 1rem 1.25rem;
        margin-bottom: 0.9rem;
        display: flex;
        align-items: center;
        justify-content: space-between;
        flex-wrap: wrap;
        gap: 0.75rem;
    }
    .coord-badge {
        background: #CCFBF1;
        color: #115E59;
        font-size: 0.74rem;
        font-weight: 700;
        padding: 4px 10px;
        border-radius: 999px;
    }

    /* Standalone Login Card Header */
    .login-banner {
        text-align: center;
        padding: 0.5rem 0 0.85rem 0;
    }
    .login-icon {
        width: 54px;
        height: 54px;
        border-radius: 14px;
        background: #F0FDFA;
        border: 1px solid #99F6E4;
        color: #0F766E;
        display: inline-flex;
        align-items: center;
        justify-content: center;
        font-size: 1.45rem;
        margin-bottom: 0.65rem;
    }
    .login-title {
        font-size: 1.2rem;
        font-weight: 700;
        color: #0F172A;
        margin: 0;
    }
    .login-sub {
        font-size: 0.82rem;
        color: #64748B;
        margin-top: 4px;
    }

    /* Draft Queue ID Badge */
    .draft-id-pill {
        font-family: ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace;
        font-size: 0.74rem;
        font-weight: 700;
        background: #F0FDFA;
        color: #134E4A;
        border: 1px solid #99F6E4;
        padding: 2px 8px;
        border-radius: 6px;
    }

    /* Tabs inside Coordinator Workbook */
    [data-baseweb="tab-list"] {
        gap: 0.4rem;
        border-bottom: 1px solid #E2E8F0;
    }
    [data-baseweb="tab"] {
        color: #475569 !important;
        border-radius: 8px 8px 0 0;
        font-weight: 500;
    }
    [aria-selected="true"] {
        background-color: #F0FDFA !important;
        color: #0F766E !important;
        font-weight: 600 !important;
    }

    /* Containers */
    [data-testid="stVerticalBlockBorderWrapper"] {
        background-color: #FFFFFF;
        border-color: #E2E8F0 !important;
        border-radius: 16px !important;
        box-shadow: 0 1px 3px rgba(15, 23, 42, 0.04);
    }
</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------------------------------
# Session Initialization (Exact Existing Logic)
# ---------------------------------------------------------------------------
if "session_id" not in st.session_state:
    st.session_state["session_id"] = f"sess_{uuid.uuid4().hex[:8]}"

if "portal_role" not in st.session_state:
    st.session_state["portal_role"] = "patient"

if "messages" not in st.session_state:
    st.session_state["messages"] = [
        {
            "role": "assistant",
            "content": (
                "Hello! 👋 Welcome to **Saathi Sneha Care**.\n\n"
                "I can help you check doctor & nurse availability for home visits, propose convenient appointment slots, "
                "and prepare an appointment draft for our care coordinator to confirm.\n\n"
                "How can I help you today?"
            ),
        }
    ]

# Deliver coordinator approval / auto-cancellation updates addressed to THIS patient chat session
for _note in pop_session_notifications(st.session_state["session_id"]):
    st.session_state["messages"].append({"role": "assistant", "content": _note})

# Fetch currently staged drafts (scoped per session for patient portal, global for coordinator console)
session_drafts = get_staged_drafts(session_id=st.session_state["session_id"])
staged_drafts = get_staged_drafts()
draft_count = len(staged_drafts)
is_coord_logged_in = st.session_state.get("coord_authenticated", False)
current_role = st.session_state["portal_role"]

# ---------------------------------------------------------------------------
# Brand Header Bar
# ---------------------------------------------------------------------------
HEART_PULSE_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="22" height="22" viewBox="0 0 24 24" '
    'fill="none" stroke="currentColor" stroke-width="2.2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M19 14c1.49-1.46 3-3.21 3-5.5A5.5 5.5 0 0 0 16.5 3c-1.76 0-3 .5-4.5 2-1.5-1.5-2.74-2-4.5-2A5.5 5.5 0 0 0 2 8.5c0 2.3 1.5 4.05 3 5.5l7 7Z"/>'
    '<path d="M3.22 12H9.5l.5-1 2 4.5 2-7 1.5 3.5h5.27"/></svg>'
)

SPARKLES_SVG = (
    '<svg xmlns="http://www.w3.org/2000/svg" width="18" height="18" viewBox="0 0 24 24" '
    'fill="none" stroke="currentColor" stroke-width="2" stroke-linecap="round" stroke-linejoin="round">'
    '<path d="M9.937 15.5A2 2 0 0 0 8.5 14.063l-6.135-1.582a.5.5 0 0 1 0-.962L8.5 9.936A2 2 0 0 0 9.937 8.5l1.582-6.135a.5.5 0 0 1 .963 0L14.063 8.5A2 2 0 0 0 15.5 9.937l6.135 1.581a.5.5 0 0 1 0 .964L15.5 14.063a2 2 0 0 0-1.437 1.437l-1.582 6.135a.5.5 0 0 1-.963 0z"/>'
    '<path d="M20 3v4"/><path d="M22 5h-4"/></svg>'
)

st.markdown(f"""
<div class="brand-header">
    <div class="brand-left">
        <div class="brand-mark">{HEART_PULSE_SVG}</div>
        <div>
            <div class="brand-title-row">
                <div class="brand-title">Saathi Sneha Care</div>
                <span class="active-pill">Active</span>
            </div>
            <div class="brand-subtitle">
                <span>📍</span>
                <span>Home Healthcare Intake &amp; Scheduling • Mumbai, IN</span>
            </div>
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Role Switcher (Clean Balanced 2-Column Switcher)
role_col1, role_col2 = st.columns(2, gap="small")
with role_col1:
    if st.button(
        "💬 Patient Portal",
        key="switch_role_patient",
        type="primary" if current_role == "patient" else "secondary",
        use_container_width=True,
    ):
        st.session_state["portal_role"] = "patient"
        st.rerun()

with role_col2:
    coord_btn_label = (
        f"🩺 Coordinator Portal ({draft_count})"
        if is_coord_logged_in
        else (f"🔐 Coordinator Login ({draft_count})" if draft_count else "🔐 Coordinator Login")
    )
    if st.button(
        coord_btn_label,
        key="switch_role_coordinator",
        type="primary" if current_role == "coordinator" else "secondary",
        use_container_width=True,
    ):
        st.session_state["portal_role"] = "coordinator"
        st.rerun()

st.markdown("<div style='margin-bottom: 0.5rem;'></div>", unsafe_allow_html=True)

# ===========================================================================
# PORTAL 1: 💬 PATIENT PORTAL (Full-Screen Conversational Chat)
# ===========================================================================
if current_role == "patient":
    if len(session_drafts) > 0:
        st.info(
            f"📋 **{len(session_drafts)} appointment draft(s)** from your session staged and awaiting confirmation. "
            f"Coordinators can sign in via **Coordinator Login ({draft_count})** above to approve them."
        )

    st.markdown(f"""
    <div class="agent-subheader">
        <div class="agent-id-left">
            <div class="agent-avatar-box">
                {SPARKLES_SVG}
                <span class="agent-online-dot"></span>
            </div>
            <div>
                <div class="agent-name-row">
                    <span class="agent-name">Saathi Intake Assistant</span>
                    <span class="agent-badge">AI Clinical Concierge</span>
                </div>
                <div class="agent-sub">Realtime availability across Mumbai Suburban &amp; South Mumbai zones</div>
            </div>
        </div>
    </div>
    """, unsafe_allow_html=True)

    # Quick Inquiry Suggestion Strip
    st.markdown('<div class="quick-strip-label">✨ Quick Inquiries</div>', unsafe_allow_html=True)
    q_col1, q_col2 = st.columns(2, gap="small")
    with q_col1:
        btn1 = st.button("Is Dr. Iyer free on 2026-09-28?", use_container_width=True)
        btn2 = st.button("Is Nurse Sunita Rao free on 2026-09-24?", use_container_width=True)
    with q_col2:
        btn3 = st.button("Book Dr. Priya Nair tomorrow (2:00–3:00 PM)", use_container_width=True)
        btn4 = st.button("What doctors are available for a visit today?", use_container_width=True)

    selected_prompt = None
    if btn1:
        selected_prompt = "Is Dr. Iyer free on 2026-09-28?"
    elif btn2:
        selected_prompt = "Is Nurse Sunita Rao free on 2026-09-24?"
    elif btn3:
        selected_prompt = "Can I book Dr. Priya Nair tomorrow from 2:00 PM to 3:00 PM?"
    elif btn4:
        selected_prompt = "What doctors are available for a visit today?"

    st.caption("🔒 *Demo Mode Notice: Please use synthetic patient names and contact details during intake.*")
    st.markdown("<div style='margin-bottom: 0.5rem;'></div>", unsafe_allow_html=True)

    # Full-Screen Conversation Thread
    for msg in st.session_state["messages"]:
        avatar = "🏥" if msg["role"] == "assistant" else "👤"
        with st.chat_message(msg["role"], avatar=avatar):
            st.markdown(msg["content"])

    # Footer Row: Clear Chat
    st.markdown("<div style='margin-top: 0.75rem;'></div>", unsafe_allow_html=True)
    _, foot_r = st.columns([5, 1])
    with foot_r:
        if st.button("🗑️ Clear Chat", use_container_width=True):
            st.session_state["messages"] = []
            reset_session(st.session_state["session_id"])
            st.rerun()

    # Chat Input scoped strictly to Patient Portal (Exact Existing Logic)
    user_input = (
        st.chat_input("Ask about doctor/nurse availability or request to book a home visit...")
        or selected_prompt
    )
    if user_input:
        st.session_state["messages"].append({"role": "user", "content": user_input})
        reply = ask_agent(
            user_query=user_input,
            chat_history=st.session_state["messages"],
            session_id=st.session_state["session_id"],
        )
        st.session_state["messages"].append({"role": "assistant", "content": reply})
        st.rerun()

# ===========================================================================
# PORTAL 2: 🔐 SEPARATE COORDINATOR LOGIN & TRIAGE CONSOLE
# ===========================================================================
else:
    expected_pw = (os.getenv("COORDINATOR_PASSWORD") or os.getenv("COORDINATOR_PIN") or "").strip()

    if not is_coord_logged_in:
        # Standalone, centered Coordinator Login screen (completely separate from Patient Chat)
        _, login_col, _ = st.columns([1, 2.2, 1])
        with login_col:
            with st.container(border=True):
                st.markdown("""
                <div class="login-banner">
                    <div class="login-icon">🔐</div>
                    <div class="login-title">Coordinator Portal Sign In</div>
                    <div class="login-sub">Authorized care coordinators only • Human-in-the-Loop approval gate</div>
                </div>
                """, unsafe_allow_html=True)

                if not expected_pw:
                    st.warning("⚠️ `COORDINATOR_PASSWORD` is not configured in `.env`. Coordinator login is disabled until set.")

                login_id = st.text_input(
                    "Authorized Coordinator ID",
                    value=st.session_state.get("coord_name", "Coordinator_Prashna"),
                    key="login_coord_id",
                )
                login_pw = st.text_input(
                    "Coordinator Password",
                    type="password",
                    placeholder="Enter COORDINATOR_PASSWORD",
                    key="login_coord_pw",
                )

                st.markdown("<div style='margin-top: 0.35rem;'></div>", unsafe_allow_html=True)
                locked_for = int(st.session_state.get("login_locked_until", 0) - time.time())
                if locked_for > 0:
                    st.error(f"🔒 Too many failed sign-in attempts. Try again in {locked_for // 60 + 1} minute(s).")
                if st.button(
                    "Sign In to Coordinator Triage Desk",
                    type="primary",
                    use_container_width=True,
                    disabled=(not expected_pw) or locked_for > 0,
                ):
                    try:
                        verified_id = verify_coordinator_credentials(login_id, login_pw)
                        st.session_state["login_failures"] = 0
                        st.session_state["coord_authenticated"] = True
                        st.session_state["coord_name"] = verified_id
                        st.rerun()
                    except ValueError as auth_err:
                        failures = st.session_state.get("login_failures", 0) + 1
                        st.session_state["login_failures"] = failures
                        if failures >= MAX_LOGIN_FAILURES:
                            st.session_state["login_failures"] = 0
                            st.session_state["login_locked_until"] = time.time() + LOGIN_LOCKOUT_SECONDS
                        st.error(f"❌ {sanitize_output(str(auth_err))}")

                st.caption("Zero unsupervised writes: all patient bookings require verified coordinator approval before writing to Excel.")
    else:
        coord_name = st.session_state.get("coord_name", "Coordinator_Prashna")
        coord_escaped = html.escape(str(coord_name))

        # Coordinator Triage Desk Header
        hdr_l, hdr_r1, hdr_r2 = st.columns([5.2, 1.2, 1.2], gap="small")
        with hdr_l:
            st.markdown(f"""
            <div class="coord-header-card" style="margin-bottom:0;">
                <div>
                    <div style="font-size:1.08rem;font-weight:700;color:#0F172A;">🩺 Coordinator Triage Desk</div>
                    <div style="font-size:0.78rem;color:#64748B;">Live Intake Queue &amp; Verification • Zero Unsupervised Writes active</div>
                </div>
                <span class="coord-badge">{coord_escaped} (On Duty)</span>
            </div>
            """, unsafe_allow_html=True)
        with hdr_r1:
            st.markdown("<div style='margin-top:0.55rem;'></div>", unsafe_allow_html=True)
            if st.button("🔄 Refresh", use_container_width=True):
                st.rerun()
        with hdr_r2:
            st.markdown("<div style='margin-top:0.55rem;'></div>", unsafe_allow_html=True)
            if st.button("🚪 Logout", use_container_width=True):
                st.session_state["coord_authenticated"] = False
                st.session_state.pop("last_confirmed_booking", None)
                st.rerun()

        st.markdown("<div style='margin-top: 0.75rem;'></div>", unsafe_allow_html=True)

        # Operational KPI Strip
        try:
            _bookings_count = len(load_sheet("Bookings Calendar"))
        except Exception:
            _bookings_count = 0
        try:
            _staff_count = len(load_sheet("Staff Availability"))
        except Exception:
            _staff_count = 0

        kpi1, kpi2, kpi3 = st.columns(3, gap="medium")
        with kpi1:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">Pending Drafts</div>
                <div class="kpi-value kpi-value-amber">{draft_count}</div>
                <div class="kpi-sub">Awaiting coordinator approval</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi2:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">Calendar Bookings</div>
                <div class="kpi-value kpi-value-teal">{_bookings_count}</div>
                <div class="kpi-sub">Excel master rows</div>
            </div>
            """, unsafe_allow_html=True)
        with kpi3:
            st.markdown(f"""
            <div class="kpi-card">
                <div class="kpi-label">Active Clinicians</div>
                <div class="kpi-value">{_staff_count}</div>
                <div class="kpi-sub">Doctors &amp; nurses on roster</div>
            </div>
            """, unsafe_allow_html=True)

        st.markdown("<div style='margin-top: 1rem;'></div>", unsafe_allow_html=True)

        # Confirmation Banner (Exact Existing Logic)
        if st.session_state.get("last_confirmed_booking"):
            last_bk = st.session_state["last_confirmed_booking"]
            st.success(
                f"✅ **Confirmed & Written to Excel!** Booking ID **`{last_bk['booking_id']}`** for "
                f"**{last_bk['booking']['patient_name']}** with **{last_bk['booking']['assigned_staff']}** "
                f"on **{last_bk['booking']['date']} ({last_bk['booking']['time_slot']})** — "
                f"Approved by `{last_bk['approved_by']}`."
            )
            cancelled_list = last_bk.get("auto_cancelled_drafts") or []
            if cancelled_list:
                cancelled_summary = ", ".join(
                    f"`{c['draft_id']}` ({c['patient_name']}, {c['time_slot']})" for c in cancelled_list
                )
                st.warning(
                    f"⚠️ **Auto-Cancelled Overlapping Draft(s):** {cancelled_summary} — "
                    f"cancelled immediately because this clinician/time slot was just confirmed."
                )

        # Staged Drafts Queue
        st.markdown("#### 📋 Staged Booking Drafts")
        if not staged_drafts:
            st.info("No staged booking drafts awaiting review. Switch to **💬 Patient Portal** to stage a new booking request.")
        else:
            for draft in staged_drafts:
                d_id = draft["draft_id"]
                with st.container(border=True):
                    st.markdown(
                        f'<div style="display:flex;align-items:center;justify-content:space-between;flex-wrap:wrap;gap:0.5rem;margin-bottom:0.6rem;">'
                        f'<div><span class="draft-id-pill">{html.escape(str(d_id))}</span> '
                        f'<strong style="margin-left:6px;color:#0F172A;">{html.escape(str(draft["assigned_staff"]))}</strong> '
                        f'<span style="color:#64748B;font-size:0.84rem;">({html.escape(str(draft["staff_role"]))})</span></div>'
                        f'<span class="status-badge status-amber"><span class="pulse-amber"></span> Pending Approval</span>'
                        f'</div>',
                        unsafe_allow_html=True,
                    )

                    col_a, col_b = st.columns(2, gap="medium")
                    with col_a:
                        p_name_val = st.text_input(
                            "Patient Name",
                            value=draft["patient_name"],
                            key=f"pname_{d_id}",
                        )
                        contact_val = st.text_input(
                            "Contact Number",
                            value=draft["contact_number"],
                            key=f"contact_{d_id}",
                        )
                        area_val = st.text_input(
                            "Address / Area",
                            value=draft["address_area"],
                            key=f"area_{d_id}",
                        )
                    with col_b:
                        st.markdown(f"""
                        <div class="meta-grid-2" style="margin-top:0.2rem;">
                            <div class="meta-tile">
                                <span class="meta-tile-label">Visit Date</span>
                                <span class="meta-tile-val">📅 {html.escape(str(draft['date']))}</span>
                            </div>
                            <div class="meta-tile">
                                <span class="meta-tile-label">Time Slot</span>
                                <span class="meta-tile-val">⏰ {html.escape(str(draft['time_slot']))}</span>
                            </div>
                        </div>
                        """, unsafe_allow_html=True)
                        st.markdown(f"**🩺 Clinician:** {draft['assigned_staff']} ({draft['staff_role']})")
                        service_val = st.text_input(
                            "Service Type",
                            value=draft["service_type"],
                            key=f"srv_{d_id}",
                        )

                    act_col1, act_col2 = st.columns(2, gap="small")
                    with act_col1:
                        if st.button(
                            "✅ Approve & Write to Calendar",
                            key=f"approve_{d_id}",
                            type="primary",
                            use_container_width=True,
                        ):
                            try:
                                updated_draft = dict(draft)
                                updated_draft["patient_name"] = p_name_val
                                updated_draft["contact_number"] = contact_val
                                updated_draft["address_area"] = area_val
                                updated_draft["service_type"] = service_val

                                res = write_booking(
                                    booking_data=updated_draft,
                                    approved_by=coord_name,
                                )
                                # Patient-facing updates are queued by write_booking for each draft's own chat session
                                st.session_state["last_confirmed_booking"] = res
                                st.rerun()
                            except Exception as e:
                                st.error(f"Approval failed: {e}")

                    with act_col2:
                        if st.button(
                            "❌ Dismiss Draft",
                            key=f"dismiss_{d_id}",
                            use_container_width=True,
                        ):
                            dismiss_staged_draft(d_id)
                            st.rerun()

        # Excel Workbook Viewer & Editor (Exact Existing Logic)
        st.markdown("<div style='margin-top: 1rem;'></div>", unsafe_allow_html=True)
        with st.expander("📊 View & Edit Excel Workbook (Excel / Google Sheets)", expanded=True):
            abs_excel_path = os.path.abspath(EXCEL_PATH)
            gsheets_url = (os.getenv("GOOGLE_SHEETS_URL") or "").strip()

            act_c1, act_c2, act_c3 = st.columns(3, gap="small")
            with act_c1:
                if st.button("📂 Open in Excel", use_container_width=True):
                    try:
                        if os.name == "nt":
                            os.startfile(abs_excel_path)
                            st.info("Opened in Microsoft Excel. Close Excel after saving so the app can write updates.")
                        else:
                            st.info(f"Workbook path: `{abs_excel_path}`")
                    except Exception as e:
                        st.error(f"Could not launch Excel: {e}")
            with act_c2:
                if os.path.exists(abs_excel_path):
                    with open(abs_excel_path, "rb") as xl_file:
                        st.download_button(
                            "⬇️ Download .xlsx",
                            data=xl_file.read(),
                            file_name=os.path.basename(abs_excel_path),
                            mime="application/vnd.openxmlformats-officedocument.spreadsheetml.sheet",
                            use_container_width=True,
                        )
            with act_c3:
                if gsheets_url:
                    st.link_button("🔗 Open Google Sheets", gsheets_url, use_container_width=True)
                else:
                    st.caption("Tip: Set `GOOGLE_SHEETS_URL` in `.env` for a 1-click Google Sheets link, or download `.xlsx` and open in Google Sheets.")

            uploaded_xlsx = st.file_uploader(
                "⬆️ Upload edited .xlsx to sync the Bookings Calendar sheet (Staff Availability is never overwritten)",
                type=["xlsx"],
                key="upload_excel_sync",
            )
            if uploaded_xlsx is not None and st.button("🔄 Apply Uploaded .xlsx", key="apply_uploaded_xlsx"):
                try:
                    synced_n = import_bookings_from_workbook(uploaded_xlsx.getvalue(), approved_by=coord_name)
                    st.success(f"✅ Synced {synced_n} booking row(s) from the uploaded workbook (previous version backed up).")
                    st.rerun()
                except PermissionError:
                    st.error("EXCEL FILE LOCKED: Close the file in Microsoft Excel and try again.")
                except Exception as e:
                    st.error(f"Upload failed: {e}")

            sheet_tab1, sheet_tab2 = st.tabs(["📅 Bookings Calendar (Editable)", "👩‍⚕️ Staff Availability (Read-Only)"])

            with sheet_tab1:
                try:
                    bookings_df = load_sheet("Bookings Calendar")
                    if "Date" in bookings_df.columns:
                        bookings_df["Date"] = bookings_df["Date"].apply(
                            lambda v: v.strftime("%Y-%m-%d") if hasattr(v, "strftime") else ("" if v is None else str(v))
                        )
                    # Editor is keyed to the workbook version: if the file changes (new approval, another
                    # coordinator's save), pending edits are discarded rather than applied to shifted rows.
                    wb_version = int(os.path.getmtime(abs_excel_path) * 1000) if os.path.exists(abs_excel_path) else 0
                    prev_version = st.session_state.get("bookings_editor_version")
                    if prev_version is not None and prev_version != wb_version:
                        stale_edits = st.session_state.get(f"editor_bookings_calendar_{prev_version}") or {}
                        if any(stale_edits.get(k) for k in ("edited_rows", "added_rows", "deleted_rows")):
                            st.warning("⚠️ The calendar changed while you were editing (new approval or another save). "
                                       "Your unsaved edits were discarded — please re-apply them on the latest bookings.")
                    st.session_state["bookings_editor_version"] = wb_version
                    edited_bookings = st.data_editor(
                        bookings_df,
                        num_rows="dynamic",
                        use_container_width=True,
                        hide_index=True,
                        key=f"editor_bookings_calendar_{wb_version}",
                    )
                    if st.button("💾 Save Bookings Calendar", key="save_bookings_btn", type="primary", use_container_width=True):
                        saved_n = save_sheet_edits("Bookings Calendar", edited_bookings, approved_by=coord_name)
                        st.success(f"✅ Saved {saved_n} booking row(s) to Excel!")
                        st.rerun()
                except Exception as e:
                    st.error(f"Bookings Calendar error: {e}")

            with sheet_tab2:
                st.caption("🔒 Read-only view: the agent and app never modify the `Staff Availability` sheet.")
                try:
                    staff_df = load_sheet("Staff Availability")
                    st.dataframe(staff_df, use_container_width=True, hide_index=True)
                except Exception as e:
                    st.error(f"Staff Availability error: {e}")
