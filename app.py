import os
import json
import streamlit as st
import pandas as pd
import numpy as np
import altair as alt
import matplotlib.pyplot as plt

# Custom Modular Imports
from src.auth.auth_service import verify_user, create_user, save_match_history, get_recent_matches, get_system_stats, get_user_info_non_personal
from src.security.pii_shield import PIIShield
from src.security.encryption import encrypt_data, decrypt_data
from src.security.policy import validate_password_strength
from src.parser.nlp_parser import parse_document, parse_user_job_description, extract_text_from_file
from src.knowledge_graph.skill_graph import SkillKnowledgeGraph
from src.matcher.adaptive_ranker import AdaptiveRanker
from src.xai.explainer import XAIExplainer
from src.skill_gap.gap_analyzer import SkillGapAnalyzer
from src.model.trainer import train_scratch_matcher
from src.evaluation.metrics import run_benchmark_evaluations

# App Configuration
st.set_page_config(
    page_title="SkillGraph-XAI Intelligence Center",
    page_icon="🎯",
    layout="wide",
    initial_sidebar_state="collapsed"
)

# Custom High-End Styling Matching User Screenshot
st.markdown("""
<style>
    @import url('https://fonts.googleapis.com/css2?family=Plus+Jakarta+Sans:wght@400;500;600;700;800&family=Inter:wght@400;500;600;700&display=swap');
    
    html, body, [class*="css"] {
        font-family: 'Plus Jakarta Sans', 'Inter', sans-serif;
        background-color: #f8fafc;
        color: #1e293b;
    }
    
    /* Hide default Streamlit padding */
    .block-container {
        padding-top: 1.5rem !important;
        padding-bottom: 2rem !important;
        max-width: 1400px;
    }
    
    /* Top Navbar */
    .top-navbar {
        display: flex;
        align-items: center;
        justify-content: space-between;
        background: #ffffff;
        border-radius: 12px;
        padding: 12px 20px;
        margin-bottom: 20px;
        border: 1px solid #e2e8f0;
        box-shadow: 0 1px 3px rgba(0,0,0,0.04);
    }
    
    .nav-brand {
        display: flex;
        align-items: center;
        gap: 12px;
    }
    
    .logo-box {
        background: #1e3a8a;
        color: white;
        width: 38px;
        height: 38px;
        border-radius: 9px;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 20px;
        font-weight: bold;
    }
    
    .brand-title {
        font-size: 17px;
        font-weight: 800;
        color: #0f172a;
        line-height: 1.1;
    }
    
    .kmec-badge {
        background: #e0f2fe;
        color: #0284c7;
        font-size: 11px;
        font-weight: 700;
        padding: 2px 7px;
        border-radius: 6px;
        margin-left: 6px;
    }
    
    .brand-sub {
        font-size: 11px;
        color: #64748b;
        font-weight: 500;
        margin-top: 2px;
    }

    .api-online-badge {
        display: inline-flex;
        align-items: center;
        background: #f0fdf4;
        color: #16a34a;
        border: 1px solid #bbf7d0;
        padding: 4px 12px;
        border-radius: 20px;
        font-size: 12px;
        font-weight: 600;
    }

    /* Executive Header */
    .exec-banner {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 16px;
        padding: 24px 28px;
        margin-bottom: 22px;
        box-shadow: 0 1px 4px rgba(0,0,0,0.03);
    }
    
    .exec-tag {
        color: #2563eb;
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 0.8px;
        text-transform: uppercase;
        margin-bottom: 6px;
    }
    
    .exec-title {
        font-size: 24px;
        font-weight: 800;
        color: #0f172a;
        margin-bottom: 4px;
    }
    
    .exec-subtitle {
        font-size: 13.5px;
        color: #64748b;
    }

    /* KPI Cards */
    .kpi-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 20px;
        position: relative;
        box-shadow: 0 1px 3px rgba(0,0,0,0.03);
        height: 100%;
        display: flex;
        flex-direction: column;
        justify-content: space-between;
    }
    
    .kpi-header {
        display: flex;
        justify-content: space-between;
        align-items: center;
        margin-bottom: 12px;
    }
    
    .kpi-title {
        font-size: 11px;
        font-weight: 800;
        letter-spacing: 0.7px;
        color: #64748b;
        text-transform: uppercase;
    }
    
    .kpi-icon-circle {
        width: 34px;
        height: 34px;
        border-radius: 50%;
        display: flex;
        align-items: center;
        justify-content: center;
        font-size: 15px;
    }
    
    .kpi-val-row {
        display: flex;
        align-items: baseline;
        gap: 8px;
        margin-bottom: 8px;
    }
    
    .kpi-value {
        font-size: 32px;
        font-weight: 800;
        color: #0f172a;
        line-height: 1;
    }
    
    .kpi-pill {
        font-size: 11px;
        font-weight: 700;
        padding: 3px 8px;
        border-radius: 12px;
    }
    
    .pill-green { background: #dcfce7; color: #15803d; }
    .pill-blue { background: #e0f2fe; color: #0284c7; }
    .pill-purple { background: #f3e8ff; color: #7e22ce; }
    .pill-amber { background: #fef3c7; color: #b45309; }

    .kpi-desc {
        font-size: 12px;
        color: #64748b;
        margin-bottom: 12px;
        min-height: 28px;
    }
    
    .kpi-link {
        font-size: 12.5px;
        font-weight: 700;
        color: #2563eb;
        text-decoration: none;
        display: inline-flex;
        align-items: center;
        gap: 4px;
        margin-top: auto;
    }
    
    .kpi-link:hover {
        color: #1d4ed8;
    }

    /* Bottom Analytics Card */
    .analytics-card {
        background: #ffffff;
        border: 1px solid #e2e8f0;
        border-radius: 14px;
        padding: 22px;
        box-shadow: 0 1px 3px rgba(0,0,0,0.03);
    }
    
    .analytics-title {
        font-size: 15px;
        font-weight: 700;
        color: #0f172a;
        display: flex;
        align-items: center;
        gap: 8px;
    }
    
    .analytics-subtitle {
        font-size: 12px;
        color: #64748b;
        margin-top: 3px;
        margin-bottom: 15px;
    }

    .formula-badge {
        background: #f1f5f9;
        color: #475569;
        border: 1px solid #cbd5e1;
        padding: 2px 8px;
        border-radius: 6px;
        font-family: monospace;
        font-size: 11px;
        font-weight: 600;
    }

    /* Custom Course / Upskilling Card */
    .course-card-modern {
        border: 1px solid #e2e8f0;
        border-radius: 10px;
        padding: 14px;
        background: #ffffff;
        margin-bottom: 12px;
        transition: transform 0.15s ease, box-shadow 0.15s ease;
    }
    .course-card-modern:hover {
        border-color: #3b82f6;
        box-shadow: 0 4px 12px rgba(0,0,0,0.05);
    }
</style>
""", unsafe_allow_html=True)

# State initialization
if "auth_user" not in st.session_state:
    st.session_state.auth_user = None
if "active_nav" not in st.session_state:
    st.session_state.active_nav = "📊 Dashboard"
if "last_match_result" not in st.session_state:
    st.session_state.last_match_result = None

@st.cache_resource
def get_services():
    return AdaptiveRanker(), XAIExplainer(), SkillGapAnalyzer()

ranker, explainer, gap_analyzer = get_services()

# ==============================================================================
# AUTHENTICATION SCREEN (IF NOT LOGGED IN)
# ==============================================================================
if not st.session_state.auth_user:
    col_l, col_center, col_r = st.columns([1, 2, 1])
    with col_center:
        st.markdown("<br>", unsafe_allow_html=True)
        st.markdown("""
        <div style="text-align: center; margin-bottom: 25px;">
            <div style="background: #1e3a8a; color: white; width: 54px; height: 54px; border-radius: 14px; display: inline-flex; align-items: center; justify-content: center; font-size: 26px; font-weight: bold; margin-bottom: 12px; box-shadow: 0 8px 16px rgba(30, 58, 138, 0.25);">
                ☊
            </div>
            <h2 style="font-weight: 800; color: #0f172a; margin-bottom: 4px;">SkillGraph-XAI Intelligence Center</h2>
            <p style="color: #64748b; font-size: 13.5px;">Secure Candidate & Administrator Portal &bull; KMEC B.Tech Major Project</p>
        </div>
        """, unsafe_allow_html=True)
        
        tab_login, tab_reg, tab_admin = st.tabs(["🔐 Candidate Login", "📝 New Candidate Register", "🛡️ Admin Console"])
        
        with tab_login:
            st.markdown("##### Candidate Access")
            c_u = st.text_input("Username", placeholder="Enter your username", key="cand_u")
            c_p = st.text_input("Password", type="password", placeholder="Enter your password", key="cand_p")
            
            c_btn1, c_btn2 = st.columns([1.2, 1])
            with c_btn1:
                if st.button("Sign In to Intelligence Center", type="primary", use_container_width=True):
                    if not (c_u and c_p):
                        st.warning("Please enter your username and password.")
                    else:
                        ok, res = verify_user(c_u, c_p, required_role="user")
                        if ok:
                            st.session_state.auth_user = res
                            st.session_state.active_nav = "📊 Dashboard"
                            st.rerun()
                        else:
                            st.error(res)
            with c_btn2:
                if st.button("Fill Demo Account", use_container_width=True):
                    ok, res = verify_user("candidate", "User@123", required_role="user")
                    if ok:
                        st.session_state.auth_user = res
                        st.session_state.active_nav = "📊 Dashboard"
                        st.rerun()

            st.caption("🔒 Secured with AES-256 Storage & Automated PII Masking")

        with tab_reg:
            st.markdown("##### Create Candidate Profile")
            r_name = st.text_input("Full Name", placeholder="e.g. Kiranmai")
            r_email = st.text_input("Email Address", placeholder="kiranmai@example.com")
            r_uname = st.text_input("Choose Username", placeholder="e.g. kiranmai")
            r_pwd = st.text_input("Choose Password (Min 4 characters)", type="password", placeholder="Enter your password")
            
            if st.button("Register & Sign In Immediately", type="primary", use_container_width=True):
                if not (r_name and r_email and r_uname and r_pwd):
                    st.warning("Please fill in all registration fields.")
                else:
                    ok, msg = create_user(r_uname, r_pwd, r_name, r_email, role="user")
                    if ok:
                        # Auto-login upon registration
                        v_ok, user_data = verify_user(r_uname, r_pwd, required_role="user")
                        if v_ok:
                            st.session_state.auth_user = user_data
                            st.session_state.active_nav = "📊 Dashboard"
                            st.success(f"Welcome, {r_name}! Profile created and signed in.")
                            st.rerun()
                        else:
                            st.success(msg)
                    else:
                        st.error(msg)

        with tab_admin:
            st.markdown("##### Administrator Login")
            a_u = st.text_input("Admin Username", value="admin", key="adm_u")
            a_p = st.text_input("Admin Password", type="password", value="Admin@123", key="adm_p")
            if st.button("Authenticate as Admin", type="primary", use_container_width=True):
                ok, res = verify_user(a_u, a_p, required_role="admin")
                if ok:
                    st.session_state.auth_user = res
                    st.session_state.active_nav = "📊 Dashboard"
                    st.rerun()
                else:
                    st.error(res)

    st.stop()

# ==============================================================================
# LOGGED-IN: TOP NAVBAR (EXACTLY MATCHING USER SCREENSHOT)
# ==============================================================================
curr_user = st.session_state.auth_user

# Render Top Bar HTML Header
st.markdown("""
<div class="top-navbar">
    <div class="nav-brand">
        <div class="logo-box">
            ☊
        </div>
        <div>
            <div style="display: flex; align-items: center;">
                <span class="brand-title">SkillGraph-XAI</span>
                <span class="kmec-badge">KMEC</span>
            </div>
            <div class="brand-sub">Adaptive & Explainable Job Intelligence</div>
        </div>
    </div>
    <div style="display: flex; align-items: center; gap: 14px;">
        <div class="api-online-badge">
            <span style="font-size: 8px; margin-right: 6px;">●</span> API Online
        </div>
    </div>
</div>
""", unsafe_allow_html=True)

# Navigation Menu Bar adaptively configured by role
is_admin = bool(curr_user and curr_user.get('role') == 'admin')

if is_admin:
    # Administrator Elevated Navigation
    nav_options = [
        "📊 Dashboard",
        "➕ Add Data",
        "📈 Benchmarks About All",
        "👥 User Info (Non-Personal)",
        "ℹ️ About All"
    ]
else:
    # Candidate / Standard User Navigation
    nav_options = [
        "📊 Dashboard",
        "✨ Job Matching",
        "🔬 Match Results",
        "💼 Related Job List",
        "🎓 Missing Skills & Platforms"
    ]

# Ensure active_nav is valid for the current role
if st.session_state.active_nav not in nav_options and st.session_state.active_nav not in ["📄 Report", "🚪 Logout"]:
    st.session_state.active_nav = nav_options[0]

nav_cols = st.columns(len(nav_options) + 2)
for i, opt in enumerate(nav_options):
    with nav_cols[i]:
        is_active = (opt == st.session_state.active_nav)
        if st.button(opt, key=f"nav_btn_{i}", use_container_width=True, type="primary" if is_active else "secondary"):
            st.session_state.active_nav = opt
            st.rerun()

with nav_cols[-2]:
    if st.button("📄 Report", key="top_report_btn", use_container_width=True):
        st.session_state.active_nav = "📄 Report"
        st.rerun()

with nav_cols[-1]:
    if st.button("🚪 Logout", key="top_logout_btn", use_container_width=True):
        st.session_state.auth_user = None
        st.rerun()

# Prominent Role & Privilege Difference Indicator
if is_admin:
    st.markdown("""
    <div style="background: #eff6ff; border-left: 5px solid #2563eb; padding: 12px 18px; border-radius: 8px; margin-bottom: 18px; display: flex; justify-content: space-between; align-items: center;">
        <div>
            <span style="font-weight: 800; color: #1e3a8a; font-size: 14px;">🛡️ ADMINISTRATOR CONSOLE (ELEVATED PRIVILEGES)</span>
            <div style="color: #475569; font-size: 12.5px; margin-top: 3px;">Full Authority: <b>Add Data</b> (Jobs & Skills Taxonomy), <b>IR Benchmarks & Scratch Retraining</b>, <b>User Info & Stored Scores</b> (Non-Personal data only), and <b>System Blueprint</b>.</div>
        </div>
        <span style="background: #2563eb; color: white; padding: 4px 12px; border-radius: 12px; font-size: 11px; font-weight: 700;">SYSTEM ADMIN</span>
    </div>
    """, unsafe_allow_html=True)
else:
    st.markdown("""
    <div style="background: #f0fdf4; border-left: 5px solid #10b981; padding: 12px 18px; border-radius: 8px; margin-bottom: 18px; display: flex; justify-content: space-between; align-items: center;">
        <div>
            <span style="font-weight: 800; color: #065f46; font-size: 14px;">👤 CANDIDATE PORTAL (JOB MATCHING & UPSKILLING)</span>
            <div style="color: #475569; font-size: 12.5px; margin-top: 3px;">Candidate Capabilities: <b>Job Matching</b> (Resume + Custom JD Input), <b>Match Results</b> (Scores & Radar), <b>Related Job List</b>, and <b>Missing Skills & Platforms to Learn</b>.</div>
        </div>
        <span style="background: #10b981; color: white; padding: 4px 12px; border-radius: 12px; font-size: 11px; font-weight: 700;">CANDIDATE VIEW</span>
    </div>
    """, unsafe_allow_html=True)

st.markdown("<hr style='margin: 12px 0 20px 0; border: none; border-top: 1px solid #e2e8f0;'>", unsafe_allow_html=True)

# ==============================================================================
# VIEW 1: EXECUTIVE DASHBOARD (EXACT SCREENSHOT VIEW)
# ==============================================================================
if st.session_state.active_nav in ["📊 Dashboard", "🏠 Home"]:
    
    # 1. Executive Banner with Action Buttons
    col_banner_text, col_banner_btns = st.columns([2.5, 1.2])
    with col_banner_text:
        st.markdown("""
        <div>
            <div class="exec-tag">EXECUTIVE DASHBOARD &bull; B.Tech Final Year Presentation View</div>
            <div class="exec-title">SkillGraph-XAI Intelligence Center</div>
            <div class="exec-subtitle">Real-time monitoring of candidate–job alignments, ontology graph inferences, and explainability metrics.</div>
        </div>
        """, unsafe_allow_html=True)
    with col_banner_btns:
        st.markdown("<div style='height: 10px;'></div>", unsafe_allow_html=True)
        b_c1, b_c2 = st.columns(2)
        with b_c1:
            if not is_admin:
                if st.button("✨ Job Matching", type="primary", use_container_width=True):
                    st.session_state.active_nav = "✨ Job Matching"
                    st.rerun()
            else:
                if st.button("➕ Add Data", type="primary", use_container_width=True):
                    st.session_state.active_nav = "➕ Add Data"
                    st.rerun()
        with b_c2:
            if st.button("📄 Generate Report", use_container_width=True):
                st.session_state.active_nav = "📄 Report"
                st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    # 2. Row of 4 KPI Metric Cards
    k1, k2, k3, k4 = st.columns(4)

    # Card 1: OVERALL MATCH
    with k1:
        st.markdown("""
        <div class="kpi-card">
            <div>
                <div class="kpi-header">
                    <span class="kpi-title">OVERALL MATCH</span>
                    <div class="kpi-icon-circle" style="background: #eff6ff; color: #2563eb;">🎖️</div>
                </div>
                <div class="kpi-val-row">
                    <span class="kpi-value">85.4%</span>
                    <span class="kpi-pill pill-blue">Mid</span>
                </div>
                <div class="kpi-desc">Aarav Sharma &rarr; Machine Learning Engin...</div>
                <div style="background: #e2e8f0; border-radius: 6px; height: 5px; width: 100%; margin-bottom: 16px; overflow: hidden;">
                    <div style="background: #2563eb; width: 85.4%; height: 100%;"></div>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        if not is_admin:
            if st.button("View Match Results >", key="kpi_link_1"):
                st.session_state.active_nav = "🔬 Match Results"
                st.rerun()
        else:
            if st.button("View IR Benchmarks >", key="kpi_link_1"):
                st.session_state.active_nav = "📈 Benchmarks About All"
                st.rerun()

    # Card 2: DIRECT SKILLS
    with k2:
        st.markdown("""
        <div class="kpi-card">
            <div>
                <div class="kpi-header">
                    <span class="kpi-title">DIRECT SKILLS</span>
                    <div class="kpi-icon-circle" style="background: #ecfdf5; color: #10b981;">✅</div>
                </div>
                <div class="kpi-val-row">
                    <span class="kpi-value">6 / 6</span>
                    <span class="kpi-pill pill-green">Verified</span>
                </div>
                <div class="kpi-desc">Exact technical skills matched in resume</div>
                <div style="background: #e2e8f0; border-radius: 6px; height: 5px; width: 100%; margin-bottom: 10px; overflow: hidden;">
                    <div style="background: #10b981; width: 100%; height: 100%;"></div>
                </div>
                <div style="display: flex; justify-content: space-between; font-size: 11.5px; color: #64748b; font-weight: 600; margin-bottom: 12px;">
                    <span>Match Ratio:</span>
                    <span style="color: #10b981;">100%</span>
                </div>
            </div>
        </div>
        """, unsafe_allow_html=True)
        if not is_admin:
            if st.button("Go to Job Matching >", key="kpi_link_2"):
                st.session_state.active_nav = "✨ Job Matching"
                st.rerun()
        else:
            if st.button("Add Taxonomy Data >", key="kpi_link_2"):
                st.session_state.active_nav = "➕ Add Data"
                st.rerun()

    # Card 3: RELATED JOBS / KG BRIDGES
    with k3:
        if not is_admin:
            st.markdown("""
            <div class="kpi-card">
                <div>
                    <div class="kpi-header">
                        <span class="kpi-title">RELATED JOB LIST</span>
                        <div class="kpi-icon-circle" style="background: #f5f3ff; color: #8b5cf6;">💼</div>
                    </div>
                    <div class="kpi-val-row">
                        <span class="kpi-value">5+</span>
                        <span class="kpi-pill pill-purple">Openings</span>
                    </div>
                    <div class="kpi-desc">Explore related jobs aligned to your parsed skills</div>
                    <div style="background: #e2e8f0; border-radius: 6px; height: 5px; width: 100%; margin-bottom: 16px; overflow: hidden;">
                        <div style="background: #8b5cf6; width: 80%; height: 100%;"></div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            if st.button("Explore Related Jobs >", key="kpi_link_3"):
                st.session_state.active_nav = "💼 Related Job List"
                st.rerun()
        else:
            st.markdown("""
            <div class="kpi-card">
                <div>
                    <div class="kpi-header">
                        <span class="kpi-title">KG TRANSFER BRIDGES</span>
                        <div class="kpi-icon-circle" style="background: #f5f3ff; color: #8b5cf6;">🕸️</div>
                    </div>
                    <div class="kpi-val-row">
                        <span class="kpi-value">60+</span>
                        <span class="kpi-pill pill-purple">Nodes</span>
                    </div>
                    <div class="kpi-desc">Cognitive skill relations & ontology edges</div>
                    <div style="background: #e2e8f0; border-radius: 6px; height: 5px; width: 100%; margin-bottom: 16px; overflow: hidden;">
                        <div style="background: #8b5cf6; width: 75%; height: 100%;"></div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            if st.button("Add Knowledge Data >", key="kpi_link_3"):
                st.session_state.active_nav = "➕ Add Data"
                st.rerun()

    # Card 4: MISSING SKILLS & PLATFORMS / ADMIN USER INFO
    with k4:
        if not is_admin:
            st.markdown("""
            <div class="kpi-card">
                <div>
                    <div class="kpi-header">
                        <span class="kpi-title">MISSING SKILLS & PLATFORMS</span>
                        <div class="kpi-icon-circle" style="background: #fffbeb; color: #f59e0b;">🎓</div>
                    </div>
                    <div class="kpi-val-row">
                        <span class="kpi-value">5 Paths</span>
                        <span class="kpi-pill pill-amber">Active</span>
                    </div>
                    <div class="kpi-desc">Remediate gaps on Coursera, Udemy, YouTube, Docs</div>
                    <div style="background: #e2e8f0; border-radius: 6px; height: 5px; width: 100%; margin-bottom: 16px; overflow: hidden;">
                        <div style="background: #f59e0b; width: 90%; height: 100%;"></div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            if st.button("View Missing Skills & Platforms >", key="kpi_link_4"):
                st.session_state.active_nav = "🎓 Missing Skills & Platforms"
                st.rerun()
        else:
            st.markdown("""
            <div class="kpi-card">
                <div>
                    <div class="kpi-header">
                        <span class="kpi-title">USER INFO (NON-PERSONAL)</span>
                        <div class="kpi-icon-circle" style="background: #eff6ff; color: #2563eb;">👥</div>
                    </div>
                    <div class="kpi-val-row">
                        <span class="kpi-value">Active</span>
                        <span class="kpi-pill pill-blue">Shielded</span>
                    </div>
                    <div class="kpi-desc">Non-personal user account stats and evaluation logs</div>
                    <div style="background: #e2e8f0; border-radius: 6px; height: 5px; width: 100%; margin-bottom: 16px; overflow: hidden;">
                        <div style="background: #2563eb; width: 100%; height: 100%;"></div>
                    </div>
                </div>
            </div>
            """, unsafe_allow_html=True)
            if st.button("View Anonymized User Info >", key="kpi_link_4"):
                st.session_state.active_nav = "👥 User Info (Non-Personal)"
                st.rerun()

    st.markdown("<br>", unsafe_allow_html=True)

    # 3. Bottom Row: 2 Large Analytics Panels
    row2_left, row2_right = st.columns([1.6, 1.2], gap="large")

    # Left Panel: Seniority-Calibrated Adaptive Weight Distribution
    with row2_left:
        st.markdown("""
        <div class="analytics-card">
            <div style="display: flex; justify-content: space-between; align-items: center;">
                <div class="analytics-title">
                    <span>⚡ Seniority-Calibrated Adaptive Weight Distribution</span>
                </div>
                <span class="formula-badge">S = &Sigma; w_i &bull; S_i</span>
            </div>
            <div class="analytics-subtitle">
                Dynamically reweights technical skills, semantic similarity, experience, and degrees by seniority level.
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        # Multi-group Bar Chart using Altair matching screenshot exactly
        weight_data = pd.DataFrame([
            {"Seniority": "Junior / Entry", "Component": "Exact Skills", "Weight": 0.50},
            {"Seniority": "Junior / Entry", "Component": "Semantic NLP", "Weight": 0.25},
            {"Seniority": "Junior / Entry", "Component": "Experience", "Weight": 0.12},
            {"Seniority": "Junior / Entry", "Component": "Degree/Edu", "Weight": 0.13},
            
            {"Seniority": "Mid-Level", "Component": "Exact Skills", "Weight": 0.42},
            {"Seniority": "Mid-Level", "Component": "Semantic NLP", "Weight": 0.25},
            {"Seniority": "Mid-Level", "Component": "Experience", "Weight": 0.20},
            {"Seniority": "Mid-Level", "Component": "Degree/Edu", "Weight": 0.13},
            
            {"Seniority": "Senior / Lead", "Component": "Exact Skills", "Weight": 0.42},
            {"Seniority": "Senior / Lead", "Component": "Semantic NLP", "Weight": 0.20},
            {"Seniority": "Senior / Lead", "Component": "Experience", "Weight": 0.26},
            {"Seniority": "Senior / Lead", "Component": "Degree/Edu", "Weight": 0.12},
        ])
        
        chart_bars = alt.Chart(weight_data).mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4).encode(
            x=alt.X('Component:N', title=None, axis=alt.Axis(labels=False, ticks=False)),
            y=alt.Y('Weight:Q', axis=alt.Axis(format='%', title=None, tickCount=4)),
            color=alt.Color('Component:N', scale=alt.Scale(range=['#2563eb', '#38bdf8', '#818cf8', '#34d399']), legend=alt.Legend(orient='bottom', title=None)),
            column=alt.Column('Seniority:N', title=None, header=alt.Header(labelFontSize=12, labelFontWeight='bold'))
        ).properties(height=240, width=140)
        
        st.altair_chart(chart_bars, use_container_width=False)

    # Right Panel: Taxonomy Domain Coverage (Donut Chart)
    with row2_right:
        st.markdown("""
        <div class="analytics-card">
            <div class="analytics-title">
                <span>🌐 Taxonomy Domain Coverage</span>
            </div>
            <div class="analytics-subtitle">
                60+ technical skills across 4 engineering tracks
            </div>
        </div>
        """, unsafe_allow_html=True)
        
        taxonomy_data = pd.DataFrame([
            {"Domain": "AI & Deep Learning", "Count": 24},
            {"Domain": "Full Stack & Web", "Count": 18},
            {"Domain": "Cloud & DevOps", "Count": 14},
            {"Domain": "Data & Databases", "Count": 12}
        ])
        
        donut_chart = alt.Chart(taxonomy_data).mark_arc(innerRadius=65, outerRadius=110, cornerRadius=4).encode(
            theta=alt.Theta("Count:Q"),
            color=alt.Color("Domain:N", scale=alt.Scale(range=['#2563eb', '#06b6d4', '#10b981', '#3b82f6']), legend=alt.Legend(orient='bottom', title=None)),
            tooltip=["Domain", "Count"]
        ).properties(height=260)
        
        st.altair_chart(donut_chart, use_container_width=True)


# ==============================================================================
# VIEW 2: JOB MATCHING (100% USER INPUT - RESUME + JD)
# ==============================================================================
elif st.session_state.active_nav in ["✨ Job Matching", "✨ Match Studio"]:
    st.markdown("""
    <div class="exec-banner">
        <div class="exec-tag">CANDIDATE STUDIO &bull; DUAL USER INPUT</div>
        <div class="exec-title">Job Matching Studio</div>
        <div class="exec-subtitle">Input your candidate resume and target job description. The system will extract entities, execute Knowledge Graph inference, and calculate explainable matching scores.</div>
    </div>
    """, unsafe_allow_html=True)
    
    col_input_res, col_input_jd = st.columns([1, 1], gap="large")

    # 1. RESUME INPUT
    with col_input_res:
        st.markdown("#### 📄 1. Candidate Resume")
        res_mode = st.radio("Resume Input Mode:", ["Upload Document (.pdf, .docx, .txt)", "Paste Resume Text"], horizontal=True, key="studio_res_mode")
        res_content = ""
        if res_mode == "Upload Document (.pdf, .docx, .txt)":
            up_file = st.file_uploader("Upload Resume File", type=["pdf", "docx", "txt"], key="studio_res_up")
            if up_file:
                res_content = extract_text_from_file(up_file, up_file.name)
                st.success(f"Loaded '{up_file.name}' ({len(res_content.split())} words)")
        else:
            res_content = st.text_area("Paste Resume Text Here:", height=250, key="studio_res_text",
                                       placeholder="Paste your resume contents: summary, skills, work experience, projects, education...")

    # 2. JOB DESCRIPTION INPUT (100% USER INPUT ONLY!)
    with col_input_jd:
        st.markdown("#### 💼 2. Target Job Description (User Input)")
        jd_mode = st.radio("Job Description Input Mode:", ["Paste Job Description Text", "Upload Job Description File"], horizontal=True, key="studio_jd_mode")
        jd_content = ""
        prefill_text = st.session_state.get("prefill_jd", "")
        if jd_mode == "Paste Job Description Text":
            jd_content = st.text_area("Paste Full Target Job Description Here:", value=prefill_text, height=250, key="studio_jd_text",
                                      placeholder="Paste the target job description (e.g. responsibilities, required technical skills, minimum years of experience, qualifications)...")
        else:
            up_jd = st.file_uploader("Upload Job Description File", type=["pdf", "docx", "txt"], key="studio_jd_up")
            if up_jd:
                jd_content = extract_text_from_file(up_jd, up_jd.name)
                st.success(f"Loaded '{up_jd.name}' ({len(jd_content.split())} words)")

    st.markdown("<br>", unsafe_allow_html=True)
    pii_active = st.checkbox("🛡️ Enable Automatic PII Anonymization (Mask phone numbers, emails, addresses before linguistic analysis)", value=True)

    if st.button("🚀 Run Intelligent Match & XAI Analysis", type="primary", use_container_width=True):
        if not res_content.strip():
            st.error("Please enter or upload a valid Resume.")
        elif not jd_content.strip():
            st.error("Please enter or upload a valid Job Description.")
        else:
            with st.spinner("Processing PII Shield, Knowledge Graph and Siamese BiLSTM Matcher..."):
                if pii_active:
                    sanitized_res, _ = PIIShield.sanitize_resume_text(res_content)
                else:
                    sanitized_res = res_content
                    
                parsed_res = parse_document(sanitized_res)
                parsed_jd = parse_user_job_description(jd_content)
                match_res = ranker.match_resume_to_job(parsed_res, parsed_jd)
                xai_res = explainer.generate_explanations(match_res, parsed_jd["title"])
                gap_res = gap_analyzer.analyze_skill_gaps(
                    parsed_res["skills"],
                    parsed_jd.get("required_skills", []),
                    parsed_jd.get("preferred_skills", [])
                )
                
                # Save into session state
                st.session_state.last_match_result = {
                    "parsed_res": parsed_res,
                    "parsed_jd": parsed_jd,
                    "match_res": match_res,
                    "xai_res": xai_res,
                    "gap_res": gap_res
                }
                
                # Save to encrypted SQLite database
                cand_name = parsed_res.get("contact_info", {}).get("name", curr_user["full_name"])
                save_match_history(
                    curr_user["id"],
                    cand_name,
                    parsed_jd["title"],
                    match_res["overall_match_percentage"],
                    match_res["matched_required_skills"],
                    match_res["missing_required_skills"],
                    components=match_res.get("components")
                )
                
                target_view = "🔬 Match Results"
                st.success(f"✅ Analysis Complete! Switch to '{target_view}' to view.")
                st.session_state.active_nav = target_view
                st.rerun()


# ==============================================================================
# VIEW 3: MATCH RESULTS (SCORES, RADAR, STRENGTHS & XAI)
# ==============================================================================
elif st.session_state.active_nav in ["🔬 Match Results", "🔬 Results & Score", "🔬 Results & XAI"]:
    st.markdown("""
    <div class="exec-banner">
        <div class="exec-tag">EVALUATION SUMMARY &bull; MATCH SCORING</div>
        <div class="exec-title">Candidate Compatibility & Score Breakdown</div>
        <div class="exec-subtitle">Holistic matching score, exact technical skills match, Knowledge Graph topological proximity, and neural contextual alignment.</div>
    </div>
    """, unsafe_allow_html=True)

    if not st.session_state.last_match_result:
        st.info("No active match evaluated yet. Go to **✨ Job Matching** to evaluate your resume against a target job description.")
    else:
        pkg = st.session_state.last_match_result
        m = pkg["match_res"]
        x = pkg["xai_res"]
        p_res = pkg["parsed_res"]
        p_jd = pkg["parsed_jd"]

        r1, r2, r3, r4 = st.columns(4)
        r1.metric("Holistic Match Score", f"{m['overall_match_percentage']}%")
        r2.metric("Exact Skills Match", f"{m['components']['exact_skill_score']}%")
        r3.metric("SkillGraph Proximity", f"{m['components']['graph_skill_score']}%")
        r4.metric("Neural Contextual Fit", f"{m['components']['semantic_similarity_score']}%")

        st.markdown("---")
        col_rad, col_narr = st.columns([1, 1.2], gap="large")
        with col_rad:
            radar_fig = explainer.generate_radar_chart(m["components"])
            st.pyplot(radar_fig, use_container_width=True)
            
            st.markdown("##### ✅ Directly Matched Skills")
            if m["matched_required_skills"]:
                pills = "".join([f"<span class='skill-pill pill-match'>{s}</span>" for s in m["matched_required_skills"]])
                st.markdown(pills, unsafe_allow_html=True)
            else:
                st.caption("No direct skill matches detected.")

        with col_narr:
            st.markdown("#### 🔍 Match Assessment")
            st.info(x["narrative"])
            st.markdown("##### 🌟 Candidate Strengths")
            for s in x["strengths"]:
                st.markdown(f"- {s}")

            st.markdown("<br>", unsafe_allow_html=True)
            nav_c1, nav_c2 = st.columns(2)
            with nav_c1:
                if st.button("💼 Explore Related Job List", type="primary", use_container_width=True):
                    st.session_state.active_nav = "💼 Related Job List"
                    st.rerun()
            with nav_c2:
                if st.button("🎓 View Missing Skills & Platforms", use_container_width=True):
                    st.session_state.active_nav = "🎓 Missing Skills & Platforms"
                    st.rerun()


# ==============================================================================
# VIEW 4: RELATED JOB LIST (SKILL-BASED RECOMMENDATIONS)
# ==============================================================================
elif st.session_state.active_nav in ["💼 Related Job List", "💼 Job Catalog"]:
    st.markdown("""
    <div class="exec-banner">
        <div class="exec-tag">JOB RECOMMENDATIONS &bull; RELEVANCE RANKING</div>
        <div class="exec-title">Related Job List & Openings</div>
        <div class="exec-subtitle">Personalized job recommendations ranked by alignment to your verified skills profile from the candidate resume.</div>
    </div>
    """, unsafe_allow_html=True)

    jobs_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "job_descriptions.json")
    if os.path.exists(jobs_path):
        with open(jobs_path, "r", encoding="utf-8") as f:
            j_list = json.load(f)
    else:
        j_list = []

    if not j_list:
        st.warning("No jobs currently registered in the catalog.")
    else:
        candidate_skills = set()
        cand_name = "Candidate"
        if st.session_state.last_match_result:
            p_res = st.session_state.last_match_result["parsed_res"]
            candidate_skills = set(s.lower().strip() for s in p_res.get("skills", []))
            cand_name = p_res.get("contact_info", {}).get("name", "Candidate")
            st.success(f"🎯 Recommended Openings for **{cand_name}** based on **{len(candidate_skills)}** extracted technical skills.")
        else:
            st.info("💡 **Tip:** Evaluate your resume in **✨ Job Matching** to get real-time personalized fit scores. Showing all available roles below:")

        ranked_jobs = []
        for j in j_list:
            req_skills = set(s.lower().strip() for s in j.get("required_skills", []))
            pref_skills = set(s.lower().strip() for s in j.get("preferred_skills", []))
            
            if candidate_skills:
                matched_req = candidate_skills.intersection(req_skills)
                missing_req = req_skills - candidate_skills
                matched_pref = candidate_skills.intersection(pref_skills)
                total_req = len(req_skills) if req_skills else 1
                fit_score = round(min(100.0, (len(matched_req) / total_req) * 85.0 + (len(matched_pref) / (len(pref_skills) if pref_skills else 1)) * 15.0), 1)
            else:
                matched_req = set()
                missing_req = req_skills
                fit_score = 0.0

            ranked_jobs.append({
                "job": j,
                "fit_score": fit_score,
                "matched_req": matched_req,
                "missing_req": missing_req
            })

        if candidate_skills:
            ranked_jobs.sort(key=lambda x: x["fit_score"], reverse=True)

        for item in ranked_jobs:
            j = item["job"]
            f_score = item["fit_score"]
            m_req = item["matched_req"]
            miss_req = item["missing_req"]

            color_badge = "pill-green" if f_score >= 70 else ("pill-blue" if f_score >= 45 else "pill-amber")
            
            with st.container():
                st.markdown(f"""
                <div class="course-card-modern" style="padding: 18px; margin-bottom: 14px;">
                    <div style="display: flex; justify-content: space-between; align-items: flex-start;">
                        <div>
                            <span style="font-size: 11px; font-weight: 700; color: #64748b; text-transform: uppercase;">{j.get('id', 'JOB')} &bull; {j.get('company', 'Enterprise')}</span>
                            <div style="font-size: 17px; font-weight: 800; color: #0f172a; margin-top: 2px;">{j.get('title')}</div>
                            <div style="font-size: 12.5px; color: #475569; margin-top: 3px;">📍 {j.get('location', 'Remote')} &nbsp;|&nbsp; ⏳ Min Exp: {j.get('min_experience_years', 1)} years &nbsp;|&nbsp; 🎓 {j.get('required_degree', 'CS / IT')}</div>
                        </div>
                        <div style="text-align: right;">
                            <span class="kpi-pill {color_badge}" style="font-size: 13px; padding: 4px 10px;">Fit: {f_score}%</span>
                        </div>
                    </div>
                    <div style="margin-top: 10px; font-size: 13px; color: #334155;">
                        {j.get('description', '')[:220]}...
                    </div>
                </div>
                """, unsafe_allow_html=True)

                col_sk1, col_sk2, col_act = st.columns([1.5, 1.5, 1])
                with col_sk1:
                    if m_req:
                        pills_m = "".join([f"<span class='skill-pill pill-match'>{s}</span>" for s in m_req])
                        st.markdown(f"**Matched Skills:** {pills_m}", unsafe_allow_html=True)
                    else:
                        st.markdown("**Matched Skills:** None yet")
                with col_sk2:
                    if miss_req:
                        pills_gap = "".join([f"<span class='skill-pill pill-gap'>{s}</span>" for s in list(miss_req)[:4]])
                        st.markdown(f"**Skills to Learn:** {pills_gap}", unsafe_allow_html=True)
                with col_act:
                    if st.button(f"🎯 Match in Studio", key=f"btn_match_{j['id']}", use_container_width=True):
                        st.session_state.prefill_jd = j.get("description", "")
                        st.session_state.active_nav = "✨ Job Matching"
                        st.rerun()
                st.markdown("<hr style='margin: 10px 0 16px 0; border: none; border-top: 1px solid #f1f5f9;'>", unsafe_allow_html=True)


# ==============================================================================
# VIEW 5: MISSING SKILLS & LEARNING PLATFORMS (USER UPSKILLING)
# ==============================================================================
elif st.session_state.active_nav in ["🎓 Missing Skills & Platforms", "🎯 Skill Gap & Upskilling Engine", "🎯 Upskilling"]:
    st.markdown("""
    <div class="exec-banner">
        <div class="exec-tag">UPSKILLING ENGINE &bull; MULTI-PLATFORM LEARNING</div>
        <div class="exec-title">Missing Skills & Platforms to Learn</div>
        <div class="exec-subtitle">Bridge identified skill gaps with direct curriculum pathways across Coursera, Udemy, YouTube, freeCodeCamp, and Official Docs.</div>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.last_match_result:
        pkg = st.session_state.last_match_result
        g_details = pkg["gap_res"]
        cand_name = pkg["parsed_res"]["contact_info"]["name"]
        role_name = pkg["parsed_jd"]["title"]
        st.markdown(f"### Skill Remediation Plan for **{cand_name}** &bull; Target: `{role_name}`")
    else:
        # Default demonstration
        g_details = gap_analyzer.analyze_skill_gaps(["python", "pandas"], ["pytorch", "docker", "kubernetes"], ["fastapi"])
        st.info("Demonstrating missing skills roadmap for target Machine Learning role. (Evaluate your resume in **✨ Job Matching** for a personalized report)")

    if not g_details["gap_details"]:
        st.success("🎉 Outstanding! You possess 100% of the required technical skills for this role.")
    else:
        m1, m2, m3 = st.columns(3)
        m1.metric("Mandatory Skills Missing", g_details["missing_required_count"])
        m2.metric("Preferred Skills Missing", g_details["missing_preferred_count"])
        m3.metric("Estimated Learning Velocity", f"{g_details['missing_required_count'] * 12} Hours")

        st.markdown("---")
        with st.expander("🗺️ Suggested Phased Learning Roadmap", expanded=True):
            for step in g_details["roadmap"]:
                st.markdown(f"- {step}")

        st.markdown("### 📚 Recommended Platforms & Direct Course Pathways")
        for item in g_details["gap_details"]:
            st.markdown(f"#### 📘 Missing Skill: **{item['skill']}** &nbsp; <span class='kpi-pill pill-{'blue' if 'Mandatory' in item['priority'] else 'amber'}'>{item['priority']}</span>", unsafe_allow_html=True)
            st.caption(f"Impact: {item['impact']}")
            
            p_cols = st.columns(len(item["platforms"]))
            for idx, p in enumerate(item["platforms"]):
                with p_cols[idx]:
                    st.markdown(f"""
                    <div class="course-card-modern">
                        <div style="font-size: 13px; font-weight: 800; color: #1e3a8a; margin-bottom: 4px;">🏛️ {p['name']}</div>
                        <div style="font-size: 13px; font-weight: 600; color: #0f172a; margin-bottom: 6px;">{p['course']}</div>
                        <div style="font-size: 11.5px; color: #64748b; margin-bottom: 10px;">Level: {p['level']}</div>
                        <a href="{p['url']}" target="_blank" style="display: inline-block; background: #2563eb; color: #ffffff; text-decoration: none; padding: 5px 12px; border-radius: 6px; font-size: 12px; font-weight: 700;">
                            Open Platform &rarr;
                        </a>
                    </div>
                    """, unsafe_allow_html=True)
            st.markdown("")


# ==============================================================================
# VIEW 6: ADD DATA (ADMIN EXCLUSIVE)
# ==============================================================================
elif st.session_state.active_nav in ["➕ Add Data", "➕ Add Data (Jobs & Skills)"]:
    if not is_admin:
        st.error("Access Restricted: 'Add Data' is exclusively available to Administrators.")
    else:
        st.markdown("""
        <div class="exec-banner">
            <div class="exec-tag">ADMINISTRATOR DATA STUDIO &bull; REPOSITORY MANAGEMENT</div>
            <div class="exec-title">Add Data (Job Openings & Knowledge Taxonomy)</div>
            <div class="exec-subtitle">Expand the system repository by creating new Job Descriptions or registering new technical skills into the Knowledge Graph ontology.</div>
        </div>
        """, unsafe_allow_html=True)

        tab_add_job, tab_add_skill, tab_view_jobs = st.tabs(["💼 Add Job Description", "🕸️ Add Skill to Knowledge Graph", "📋 View Job Openings"])

        jobs_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "job_descriptions.json")
        tax_file = os.path.join(os.path.dirname(os.path.abspath(__file__)), "data", "skills_taxonomy.json")

        with tab_add_job:
            st.markdown("#### ➕ Register New Job Description")
            with st.form("form_add_job"):
                f_title = st.text_input("Job Title", placeholder="e.g. Senior DevOps & Cloud Architect")
                c1, c2 = st.columns(2)
                with c1:
                    f_company = st.text_input("Company / Department", placeholder="e.g. CloudScale Tech")
                    f_location = st.text_input("Location", value="Hyderabad / Remote")
                with c2:
                    f_exp = st.number_input("Minimum Experience (Years)", min_value=0, max_value=20, value=2)
                    f_degree = st.text_input("Required Degree", value="B.Tech in Computer Science or equivalent")

                f_req_skills = st.text_area("Required Technical Skills (comma separated)", placeholder="e.g. python, docker, kubernetes, terraform, aws, ci/cd")
                f_pref_skills = st.text_area("Preferred Skills (comma separated)", placeholder="e.g. linux, ansible, prometheus, grafana")
                f_desc = st.text_area("Full Job Description Overview", placeholder="Describe job role responsibilities, deliverables, team context...", height=120)

                submit_job = st.form_submit_button("💾 Save Job Opening to Catalog", type="primary")
                if submit_job:
                    if not f_title.strip() or not f_req_skills.strip():
                        st.error("Job Title and Required Skills are mandatory.")
                    else:
                        req_list = [s.strip().lower() for s in f_req_skills.split(",") if s.strip()]
                        pref_list = [s.strip().lower() for s in f_pref_skills.split(",") if s.strip()]
                        
                        try:
                            if os.path.exists(jobs_file):
                                with open(jobs_file, "r", encoding="utf-8") as jf:
                                    existing_jobs = json.load(jf)
                            else:
                                existing_jobs = []

                            new_id = f"JOB-{len(existing_jobs) + 101}"
                            new_entry = {
                                "id": new_id,
                                "title": f_title.strip(),
                                "company": f_company.strip(),
                                "location": f_location.strip(),
                                "min_experience_years": int(f_exp),
                                "required_skills": req_list,
                                "preferred_skills": pref_list,
                                "required_degree": f_degree.strip(),
                                "description": f_desc.strip() or f"Opening for {f_title.strip()} at {f_company.strip()}."
                            }
                            existing_jobs.append(new_entry)
                            with open(jobs_file, "w", encoding="utf-8") as jf:
                                json.dump(existing_jobs, jf, indent=2)

                            st.success(f"🎉 Job '{f_title}' ({new_id}) successfully saved to repository catalog!")
                        except Exception as e:
                            st.error(f"Failed to save job: {str(e)}")

        with tab_add_skill:
            st.markdown("#### 🕸️ Add New Skill Node to Knowledge Graph")
            with st.form("form_add_skill"):
                s_name = st.text_input("New Skill Name", placeholder="e.g. LangChain")
                s_cat = st.selectbox("Select Domain Category", [
                    "Data Science & Machine Learning",
                    "Frontend Development",
                    "Backend Development",
                    "Cloud & DevOps",
                    "Programming Languages",
                    "Databases & Storage",
                    "Big Data & Data Engineering",
                    "Cybersecurity & Testing",
                    "Core CS & Methodologies"
                ])
                s_target = st.text_input("Related / Prerequisite Skill in Graph", placeholder="e.g. python")
                s_rel = st.selectbox("Relationship Type", ["requires", "child_of", "related_to", "prerequisite_of"])
                s_weight = st.slider("Relational Edge Weight", min_value=0.5, max_value=1.0, value=0.9, step=0.05)

                submit_skill = st.form_submit_button("💾 Register Skill in Knowledge Graph", type="primary")
                if submit_skill:
                    if not s_name.strip():
                        st.error("Please enter a valid skill name.")
                    else:
                        try:
                            if os.path.exists(tax_file):
                                with open(tax_file, "r", encoding="utf-8") as tf:
                                    tax_data = json.load(tf)
                            else:
                                tax_data = {"categories": {}, "relationships": []}

                            s_clean = s_name.strip().lower()
                            if s_cat in tax_data.get("categories", {}):
                                if s_clean not in tax_data["categories"][s_cat]:
                                    tax_data["categories"][s_cat].append(s_clean)
                            else:
                                tax_data.setdefault("categories", {})[s_cat] = [s_clean]

                            if s_target.strip():
                                tax_data.setdefault("relationships", []).append({
                                    "source": s_clean,
                                    "target": s_target.strip().lower(),
                                    "type": s_rel,
                                    "weight": s_weight
                                })

                            with open(tax_file, "w", encoding="utf-8") as tf:
                                json.dump(tax_data, tf, indent=2)

                            ranker.skill_graph.build_graph()
                            st.success(f"🎉 Skill '{s_clean}' successfully added to '{s_cat}' category and Knowledge Graph updated!")
                        except Exception as e:
                            st.error(f"Failed to update taxonomy: {str(e)}")

        with tab_view_jobs:
            st.markdown("#### 📋 Current Catalog Openings")
            if os.path.exists(jobs_file):
                with open(jobs_file, "r", encoding="utf-8") as jf:
                    curr_jobs = json.load(jf)
                df_curr = pd.DataFrame([
                    {"ID": j["id"], "Role": j["title"], "Company": j["company"], "Min Exp": f"{j['min_experience_years']} yrs", "Required Skills": ", ".join(j["required_skills"])}
                    for j in curr_jobs
                ])
                st.dataframe(df_curr, use_container_width=True)


# ==============================================================================
# VIEW 7: BENCHMARKS ABOUT ALL (IR METRICS & SCRATCH RETRAINING)
# ==============================================================================
elif st.session_state.active_nav in ["📈 Benchmarks About All", "📈 IR Benchmarks", "🧠 Scratch Model Training"]:
    if not is_admin:
        st.error("Access Restricted: Benchmarks and Model Retraining are reserved for Administrators.")
    else:
        st.markdown("""
        <div class="exec-banner">
            <div class="exec-tag">SYSTEM EVALUATION &bull; SCRATCH MODEL RETRAINING</div>
            <div class="exec-title">Benchmarks About All & Scratch Neural Training</div>
            <div class="exec-subtitle">Quantitative Information Retrieval benchmarks (P@3, R@3, MRR, NDCG@3) across all models, and scratch PyTorch model retraining.</div>
        </div>
        """, unsafe_allow_html=True)

        tab_bench, tab_train = st.tabs(["📈 Comparative IR Benchmarks", "🧠 Scratch PyTorch Retraining Console"])

        with tab_bench:
            st.markdown("#### Quantitative Information Retrieval Performance Evaluation")
            st.write("Evaluates SkillGraph-XAI against Keyword-based (TF-IDF), Semantic Neural, and Graph-only baselines.")

            summary = run_benchmark_evaluations(k=3)
            df_eval = pd.DataFrame(summary).T
            st.dataframe(df_eval.style.highlight_max(axis=0, color="#dcfce7"), use_container_width=True)

            fig_eval, ax = plt.subplots(figsize=(8, 3.8))
            df_eval.plot(kind="bar", ax=ax, colormap="viridis")
            ax.set_title("IR Metrics Comparison (Precision@3, Recall@3, MRR, NDCG@3)", fontsize=11, fontweight="bold")
            ax.set_ylabel("Score (0.0 to 1.0)")
            ax.set_xticklabels(df_eval.index, rotation=15, ha="right")
            ax.legend(loc="lower right")
            ax.grid(axis="y", linestyle="--", alpha=0.5)
            st.pyplot(fig_eval)

        with tab_train:
            st.markdown("#### Retrain Siamese BiLSTM + Additive Self-Attention From Scratch")
            st.caption("100% scratch PyTorch training. Zero pre-trained weights used.")

            c_tr1, c_tr2 = st.columns([1, 1], gap="medium")
            with c_tr1:
                epochs_input = st.slider("Training Epochs", min_value=5, max_value=30, value=15, step=1)
                lr_input = st.select_slider("Learning Rate", options=[0.0005, 0.001, 0.002, 0.005], value=0.002)
                
                if st.button("🚀 Retrain Model from Scratch", type="primary"):
                    p_bar = st.progress(0)
                    status_lbl = st.empty()
                    loss_hist = []
                    
                    def cb(epoch, total, loss):
                        p_bar.progress(int((epoch / total) * 100))
                        status_lbl.text(f"Epoch [{epoch:02d}/{total:02d}] - MSE Loss: {loss:.6f}")
                        loss_hist.append(loss)
                        
                    with st.spinner("Training PyTorch model from scratch..."):
                        t_res = train_scratch_matcher(epochs=epochs_input, lr=lr_input, progress_callback=cb)
                        
                    st.success(f"✅ Model training completed! Final MSE Loss: {t_res['final_loss']}")
                    fig_l, ax = plt.subplots(figsize=(7, 3.5))
                    ax.plot(range(1, len(loss_hist) + 1), loss_hist, marker='o', color='#2563eb')
                    ax.set_title("Training Loss Convergence Curve (From Scratch)", fontsize=11, fontweight="bold")
                    ax.set_xlabel("Epoch")
                    ax.set_ylabel("MSE Loss")
                    ax.grid(True, linestyle="--", alpha=0.6)
                    st.pyplot(fig_l)

            with c_tr2:
                st.markdown("#### Neural Architecture Specification")
                st.code("""
SiameseBiLSTMAttentionMatcher(
  (embedding): Embedding(vocab_size=375, embed_dim=128)
  (bilstm): LSTM(128, 128, num_layers=2, bidirectional=True)
  (attention): AdditiveSelfAttentionPooling(256)
  (projection): Sequential(
    Linear(256 -> 64),
    LayerNorm(64),
    ReLU(),
    Dropout(p=0.2)
  )
  (similarity): PairwiseCosineDistance()
)
                """, language="text")


# ==============================================================================
# VIEW 8: USER INFO (NON-PERSONAL DATA ONLY - ADMIN EXCLUSIVE)
# ==============================================================================
elif st.session_state.active_nav in ["👥 User Info (Non-Personal)", "👥 User Info (Non-Personal Data)", "📋 Stored Scores & History"]:
    if not is_admin:
        st.error("Access Restricted: User Info and Stored Scores are reserved for Administrators.")
    else:
        st.markdown("""
        <div class="exec-banner">
            <div class="exec-tag">ADMINISTRATIVE AUDIT &bull; ANONYMIZED USER METRICS</div>
            <div class="exec-title">User Accounts & Activity Info (Non-Personal Data Only)</div>
            <div class="exec-subtitle">Review candidate engagement volume, score distributions, and stored evaluations without personal data exposure.</div>
        </div>
        """, unsafe_allow_html=True)

        st.markdown("""
        <div style="background: #eff6ff; border-left: 4px solid #2563eb; padding: 12px 16px; border-radius: 8px; margin-bottom: 20px;">
            <div style="font-weight: 700; color: #1e3a8a; font-size: 13.5px;">🔒 PII Privacy Shield Active</div>
            <div style="color: #475569; font-size: 12.5px; margin-top: 3px;">
                Personal candidate data (raw emails, phone numbers, contact addresses, and hashed credentials) is strictly hidden and encrypted with AES-256. This console surfaces only aggregated non-personal performance and system audit records.
            </div>
        </div>
        """, unsafe_allow_html=True)

        user_records = get_user_info_non_personal()
        
        tab_users, tab_history = st.tabs(["👥 Registered Accounts (Non-Personal)", "📑 Stored Historical Match Records & Scores"])

        with tab_users:
            st.markdown("#### Registered User Accounts & Evaluation Statistics")
            if not user_records:
                st.info("No user accounts registered yet.")
            else:
                user_table = []
                for u in user_records:
                    user_table.append({
                        "User ID": f"#{u[0]}",
                        "Username": u[1],
                        "Account Role": u[2].upper(),
                        "Created Date": u[3],
                        "Total Match Evaluations": u[4],
                        "Average Compatibility Score": f"{u[5]}%"
                    })
                df_u = pd.DataFrame(user_table)
                st.dataframe(df_u, use_container_width=True)

        with tab_history:
            st.markdown("#### 📑 Previous Candidate Evaluations Archive")
            history_records = get_recent_matches(limit=100)

            if not history_records:
                st.info("No candidate matches evaluated yet. Stored scores will appear here automatically.")
            else:
                total_records = len(history_records)
                scores_list = [r[3] for r in history_records]
                avg_score = round(sum(scores_list) / total_records, 1)
                max_score = round(max(scores_list), 1)
                min_score = round(min(scores_list), 1)

                sm1, sm2, sm3, sm4 = st.columns(4)
                sm1.metric("Total Stored Matches", total_records)
                sm2.metric("Average Match Score", f"{avg_score}%")
                sm3.metric("Highest Candidate Score", f"{max_score}%")
                sm4.metric("Lowest Candidate Score", f"{min_score}%")

                table_data = []
                for r in history_records:
                    table_data.append({
                        "Query ID": f"#{r[0]}",
                        "Candidate Name": r[1],
                        "Target Role": r[2],
                        "Overall Score": f"{r[3]}%",
                        "Matched Skills": r[4],
                        "Missing Skills": r[5],
                        "Evaluated At": r[6]
                    })

                df_history = pd.DataFrame(table_data)
                st.dataframe(df_history, use_container_width=True)

                st.markdown("---")
                st.markdown("#### 🔍 Inspect Past Candidate Score Breakdown")
                candidate_options = [f"#{r[0]} - {r[1]} ({r[2]}) - Score: {r[3]}%" for r in history_records]
                selected_cand_idx = st.selectbox("Select Candidate Record:", range(len(candidate_options)), format_func=lambda i: candidate_options[i])
                chosen_rec = history_records[selected_cand_idx]

                col_detail1, col_detail2 = st.columns([1, 1], gap="large")
                with col_detail1:
                    st.markdown(f"**Candidate:** `{chosen_rec[1]}`")
                    st.markdown(f"**Target Role:** `{chosen_rec[2]}`")
                    st.markdown(f"**Overall Match Score:** `{chosen_rec[3]}%`")
                    st.markdown(f"**Date:** `{chosen_rec[6]}`")
                    
                    try:
                        c_dict = json.loads(chosen_rec[7]) if chosen_rec[7] else {}
                    except Exception:
                        c_dict = {}

                    if c_dict:
                        st.markdown("**Component Breakdown:**")
                        st.write(f"- Exact Skills: **{c_dict.get('exact_skill_score', 'N/A')}%**")
                        st.write(f"- SkillGraph Proximity: **{c_dict.get('graph_skill_score', 'N/A')}%**")
                        st.write(f"- Neural Context Fit: **{c_dict.get('semantic_similarity_score', 'N/A')}%**")
                        st.write(f"- Experience Match: **{c_dict.get('experience_fit_score', 'N/A')}%**")

                with col_detail2:
                    st.markdown("**Skills Matched:**")
                    st.info(chosen_rec[4] if chosen_rec[4] else "None")
                    st.markdown("**Skills Missing (Skill Gaps):**")
                    st.warning(chosen_rec[5] if chosen_rec[5] else "None")


# ==============================================================================
# VIEW 9: ABOUT ALL (SYSTEM ARCHITECTURE SPECIFICATION)
# ==============================================================================
elif st.session_state.active_nav in ["ℹ️ About All", "ℹ️ About"]:
    st.markdown("""
    <div class="exec-banner">
        <div class="exec-tag">SYSTEM BLUEPRINT &bull; B.TECH MAJOR PROJECT 4.1</div>
        <div class="exec-title">SkillGraph-XAI Architectural Blueprint (About All)</div>
        <div class="exec-subtitle">Adaptive & Explainable NLP-based Framework for Intelligent Job Matching without Pre-Trained Weights.</div>
    </div>
    """, unsafe_allow_html=True)
    
    st.markdown("""
    ### 📌 Core Architecture Modules:
    1. **NLP Parser**: Regex + boundary entity extractor for resumes and arbitrary job descriptions with zero pre-trained dependency.
    2. **Skill Knowledge Graph**: NetworkX directed ontology graph with topological inference for skill proximity.
    3. **Scratch Neural Matcher**: PyTorch Siamese BiLSTM + Additive Self-Attention trained 100% from scratch.
    4. **Explainable AI (XAI)**: Feature contribution breakdown, radar charts, and natural language justification.
    5. **Security & Privacy Shield**: AES-256 database encryption at rest and automated PII anonymization in memory.
    """)

    st.markdown(r"""
    ### 📐 Mathematical Formulation of Adaptive Multi-Factor Fusion:
    $$\mathcal{S}_{\text{overall}} = w_{\text{skill}} \mathcal{S}_{\text{skill}} + w_{\text{graph}} \mathcal{S}_{\text{graph}} + w_{\text{sem}} \mathcal{S}_{\text{sem}} + w_{\text{exp}} \mathcal{S}_{\text{exp}} + w_{\text{deg}} \mathcal{S}_{\text{deg}}$$
    """)


# ==============================================================================
# VIEW 10: REPORT EXPORT
# ==============================================================================
elif st.session_state.active_nav == "📄 Report":
    st.markdown("""
    <div class="exec-banner">
        <div class="exec-tag">EXECUTIVE SUMMARY &bull; EVALUATION REPORT</div>
        <div class="exec-title">SkillGraph-XAI Candidate Evaluation Report</div>
        <div class="exec-subtitle">Official printable summary of matching metrics, explainability findings, and learning directives.</div>
    </div>
    """, unsafe_allow_html=True)

    if st.session_state.last_match_result:
        pkg = st.session_state.last_match_result
        st.markdown(f"### Candidate: **{pkg['parsed_res']['contact_info']['name']}**")
        st.markdown(f"**Target Role:** `{pkg['parsed_jd']['title']}`")
        st.markdown(f"**Overall Fit:** `{pkg['match_res']['overall_match_percentage']}%`")
        st.markdown(f"**Direct Matched Skills:** {', '.join(pkg['match_res']['matched_required_skills'])}")
        st.markdown(f"**Missing Required Skills:** {', '.join(pkg['match_res']['missing_required_skills'])}")
        st.info(pkg['xai_res']['narrative'])
    else:
        st.info("Please evaluate a match in **✨ Job Matching** first to generate a customized candidate report.")
