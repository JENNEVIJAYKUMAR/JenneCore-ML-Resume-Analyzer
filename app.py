import streamlit as st
from utils import (
    extract_text_from_pdf,
    clean_text,
    calculate_bert_match_score,
    calculate_tfidf_match_score,
    extract_skills,
    generate_feedback,
    get_missing_skills,
    get_resume_only_skills,
)

st.set_page_config(
    page_title="JenneCore ML - Resume Analyzer",
    page_icon="🧠",
    layout="wide",
)

# ---------- Custom Premium UI ----------
st.markdown(
    """
    <style>
    .stApp {
        background: linear-gradient(135deg, #0b1020, #111827, #0f172a);
        color: #f8fafc;
    }

    .main-title {
        font-size: 2.5rem;
        font-weight: 800;
        color: white;
        margin-bottom: 0.2rem;
    }

    .sub-title {
        font-size: 1rem;
        color: #cbd5e1;
        margin-bottom: 1.4rem;
    }

    .card {
        background: rgba(255,255,255,0.06);
        padding: 20px;
        border-radius: 18px;
        border: 1px solid rgba(255,255,255,0.08);
        box-shadow: 0 8px 30px rgba(0,0,0,0.25);
        margin-bottom: 18px;
    }

    .metric-box {
        background: rgba(255,255,255,0.08);
        padding: 18px;
        border-radius: 16px;
        text-align: center;
        border: 1px solid rgba(255,255,255,0.08);
    }

    .section-heading {
        font-size: 1.1rem;
        font-weight: 700;
        color: white;
        margin-bottom: 0.8rem;
        margin-top: 0.4rem;
    }

    .chip {
        display: inline-block;
        padding: 8px 12px;
        margin: 6px 6px 0 0;
        border-radius: 999px;
        background: #1e293b;
        color: #e2e8f0;
        font-size: 0.9rem;
        border: 1px solid rgba(255,255,255,0.08);
    }

    .good-chip {
        background: #052e16;
        color: #bbf7d0;
        border: 1px solid #14532d;
    }

    .warn-chip {
        background: #3f1d0d;
        color: #fed7aa;
        border: 1px solid #7c2d12;
    }

    .info-text {
        color: #cbd5e1;
        font-size: 0.96rem;
        line-height: 1.8;
    }

    .footer-text {
        color: #94a3b8;
        font-size: 0.9rem;
        margin-top: 20px;
        text-align: center;
        font-weight: 600;
    }

    .stTextArea textarea {
        background-color: rgba(255,255,255,0.04) !important;
        color: white !important;
        border-radius: 12px !important;
    }

    .stFileUploader > div {
        background-color: rgba(255,255,255,0.04) !important;
        border-radius: 12px !important;
    }

    .stButton button {
        width: 100%;
        border-radius: 12px;
        background: linear-gradient(90deg, #2563eb, #7c3aed);
        color: white;
        font-weight: 700;
        border: none;
        padding: 0.75rem 1rem;
    }

    [data-testid="stMetricValue"] {
        color: white !important;
    }
    </style>
    """,
    unsafe_allow_html=True,
)

# ---------- Header ----------
st.markdown(
    '<div class="main-title">🧠 JenneCore ML – Resume Analyzer</div>',
    unsafe_allow_html=True
)
st.markdown(
    '<div class="sub-title">BERT-upgraded semantic resume matching with skill extraction, structured insights, and premium UI.</div>',
    unsafe_allow_html=True
)

# ---------- Input Section ----------
col1, col2 = st.columns(2)

with col1:
    st.markdown('<div class="section-heading">📄 Upload Resume</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload Resume (PDF only)", type=["pdf"])

with col2:
    st.markdown('<div class="section-heading">💼 Paste Job Description</div>', unsafe_allow_html=True)
    job_description = st.text_area(
        "Enter target job description",
        height=220,
        placeholder="Paste job description here..."
    )

analyze_btn = st.button("🚀 Analyze with BERT")

# ---------- Analysis ----------
if analyze_btn:
    if uploaded_file is None:
        st.warning("Please upload a resume PDF.")
    elif not job_description.strip():
        st.warning("Please paste the job description.")
    else:
        try:
            resume_text = extract_text_from_pdf(uploaded_file)

            if not resume_text.strip():
                st.error("Could not extract readable text from the uploaded PDF.")
            else:
                cleaned_resume = clean_text(resume_text)
                cleaned_jd = clean_text(job_description)

                bert_score = calculate_bert_match_score(cleaned_resume, cleaned_jd)
                tfidf_score = calculate_tfidf_match_score(cleaned_resume, cleaned_jd)

                resume_skills = extract_skills(cleaned_resume)
                jd_skills = extract_skills(cleaned_jd)
                missing_skills = get_missing_skills(resume_skills, jd_skills)
                resume_only_skills = get_resume_only_skills(resume_skills, jd_skills)

                feedback = generate_feedback(bert_score, missing_skills, jd_skills)

                # ---------- Metrics ----------
                m1, m2, m3, m4 = st.columns(4)

                with m1:
                    st.markdown(
                        f"""
                        <div class="metric-box">
                            <div style="font-size:0.9rem;color:#cbd5e1;">BERT Match</div>
                            <div style="font-size:2rem;font-weight:800;color:white;">{bert_score}%</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                with m2:
                    st.markdown(
                        f"""
                        <div class="metric-box">
                            <div style="font-size:0.9rem;color:#cbd5e1;">TF-IDF Match</div>
                            <div style="font-size:2rem;font-weight:800;color:white;">{tfidf_score}%</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                with m3:
                    st.markdown(
                        f"""
                        <div class="metric-box">
                            <div style="font-size:0.9rem;color:#cbd5e1;">Resume Skills</div>
                            <div style="font-size:2rem;font-weight:800;color:white;">{len(resume_skills)}</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                with m4:
                    st.markdown(
                        f"""
                        <div class="metric-box">
                            <div style="font-size:0.9rem;color:#cbd5e1;">Missing Skills</div>
                            <div style="font-size:2rem;font-weight:800;color:white;">{len(missing_skills)}</div>
                        </div>
                        """,
                        unsafe_allow_html=True
                    )

                st.markdown("<br>", unsafe_allow_html=True)

                # ---------- Main Results ----------
                left, right = st.columns(2)

                with left:
                    st.markdown('<div class="card">', unsafe_allow_html=True)
                    st.markdown('<div class="section-heading">✅ Skills Found in Resume</div>', unsafe_allow_html=True)
                    if resume_skills:
                        st.markdown(
                            "".join([f'<span class="chip good-chip">{s}</span>' for s in resume_skills]),
                            unsafe_allow_html=True
                        )
                    else:
                        st.markdown('<div class="info-text">No tracked skills detected.</div>', unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)

                    st.markdown('<div class="card">', unsafe_allow_html=True)
                    st.markdown('<div class="section-heading">📌 Extra Resume Skills</div>', unsafe_allow_html=True)
                    if resume_only_skills:
                        st.markdown(
                            "".join([f'<span class="chip">{s}</span>' for s in resume_only_skills]),
                            unsafe_allow_html=True
                        )
                    else:
                        st.markdown(
                            '<div class="info-text">No extra tracked skills found beyond the job description.</div>',
                            unsafe_allow_html=True
                        )
                    st.markdown('</div>', unsafe_allow_html=True)

                with right:
                    st.markdown('<div class="card">', unsafe_allow_html=True)
                    st.markdown('<div class="section-heading">⚠️ Missing Job Skills</div>', unsafe_allow_html=True)
                    if missing_skills:
                        st.markdown(
                            "".join([f'<span class="chip warn-chip">{s}</span>' for s in missing_skills]),
                            unsafe_allow_html=True
                        )
                    else:
                        st.markdown(
                            '<div class="info-text">Great — no major missing tracked skills were found.</div>',
                            unsafe_allow_html=True
                        )
                    st.markdown('</div>', unsafe_allow_html=True)

                    st.markdown('<div class="card">', unsafe_allow_html=True)
                    st.markdown('<div class="section-heading">💡 Suggestions</div>', unsafe_allow_html=True)
                    st.markdown(f'<div class="info-text">{feedback}</div>', unsafe_allow_html=True)
                    st.markdown('</div>', unsafe_allow_html=True)

                # ---------- Job Skills ----------
                st.markdown('<div class="card">', unsafe_allow_html=True)
                st.markdown('<div class="section-heading">🎯 Skills Required by Job Description</div>', unsafe_allow_html=True)

                if jd_skills:
                    st.markdown(
                        "".join([f'<span class="chip">{s}</span>' for s in jd_skills]),
                        unsafe_allow_html=True
                    )
                else:
                    st.markdown(
                        '<div class="info-text">No tracked skills were detected from the job description.</div>',
                        unsafe_allow_html=True
                    )

                st.markdown('</div>', unsafe_allow_html=True)

        except Exception as e:
            st.error(f"Something went wrong: {e}")

# ---------- Footer ----------
st.markdown(
    '<div class="footer-text">Built by Vijay Kumar Jenne</div>',
    unsafe_allow_html=True
)