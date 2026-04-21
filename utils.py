import re
import PyPDF2
from sklearn.feature_extraction.text import TfidfVectorizer, ENGLISH_STOP_WORDS
from sklearn.metrics.pairwise import cosine_similarity
from sentence_transformers import SentenceTransformer, util

# ---------- Skill Library ----------
SKILL_KEYWORDS = [
    "python",
    "pandas",
    "numpy",
    "scikit-learn",
    "sklearn",
    "machine learning",
    "deep learning",
    "nlp",
    "tensorflow",
    "pytorch",
    "keras",
    "streamlit",
    "flask",
    "fastapi",
    "sql",
    "mysql",
    "postgresql",
    "mongodb",
    "excel",
    "power bi",
    "tableau",
    "data analysis",
    "data analytics",
    "data science",
    "statistics",
    "probability",
    "linear regression",
    "logistic regression",
    "classification",
    "regression",
    "clustering",
    "decision trees",
    "random forest",
    "xgboost",
    "bert",
    "word2vec",
    "tf-idf",
    "transformers",
    "natural language processing",
    "computer vision",
    "api",
    "rest api",
    "git",
    "github",
    "docker",
    "aws",
    "azure",
    "gcp",
    "selenium",
    "postman",
    "java",
    "html",
    "css",
    "javascript",
    "feature engineering",
    "model deployment",
    "prompt engineering",
]

# ---------- Load Model ----------
model = SentenceTransformer("all-MiniLM-L6-v2")

# ---------- PDF Text Extraction ----------
def extract_text_from_pdf(uploaded_file):
    text = ""
    pdf_reader = PyPDF2.PdfReader(uploaded_file)

    for page in pdf_reader.pages:
        page_text = page.extract_text()
        if page_text:
            text += page_text + " "

    return text.strip()

# ---------- Text Cleaning ----------
def clean_text(text):
    text = text.lower()
    text = re.sub(r"[^a-zA-Z0-9\s\-\+\.#]", " ", text)
    text = re.sub(r"\s+", " ", text).strip()

    tokens = text.split()
    filtered_tokens = [word for word in tokens if word not in ENGLISH_STOP_WORDS]

    return " ".join(filtered_tokens)

# ---------- TF-IDF Match Score ----------
def calculate_tfidf_match_score(resume_text, jd_text):
    vectorizer = TfidfVectorizer(
        ngram_range=(1, 2),
        stop_words="english"
    )
    tfidf_matrix = vectorizer.fit_transform([resume_text, jd_text])
    similarity = cosine_similarity(tfidf_matrix[0:1], tfidf_matrix[1:2])[0][0]
    return round(similarity * 100, 2)

# ---------- BERT Match Score ----------
def calculate_bert_match_score(resume_text, jd_text):
    resume_embedding = model.encode(resume_text, convert_to_tensor=True)
    jd_embedding = model.encode(jd_text, convert_to_tensor=True)
    similarity = util.cos_sim(resume_embedding, jd_embedding).item()
    return round(similarity * 100, 2)

# ---------- Skill Extraction ----------
def extract_skills(text):
    found_skills = set()
    text_lower = text.lower()

    for skill in SKILL_KEYWORDS:
        pattern = r"\b" + re.escape(skill.lower()) + r"\b"
        if re.search(pattern, text_lower):
            found_skills.add(skill)

    return sorted(normalize_skills(found_skills))

# ---------- Skill Normalization ----------
def normalize_skills(skills):
    normalized = set()

    for skill in skills:
        if skill == "sklearn":
            normalized.add("scikit-learn")
        elif skill == "natural language processing":
            normalized.add("nlp")
        else:
            normalized.add(skill)

    return normalized

# ---------- Skill Comparison ----------
def get_missing_skills(resume_skills, jd_skills):
    return sorted(list(set(jd_skills) - set(resume_skills)))

def get_resume_only_skills(resume_skills, jd_skills):
    return sorted(list(set(resume_skills) - set(jd_skills)))

# ---------- Feedback ----------
def generate_feedback(match_score, missing_skills, jd_skills):
    suggestions = []

    if match_score >= 85:
        suggestions.append(
            "Your resume aligns strongly with the target role. To make it even better, strengthen measurable achievements, project outcomes, and business impact."
        )
    elif match_score >= 70:
        suggestions.append(
            "Your resume has a good semantic match with the job description. You can improve it further by making your projects and experience more closely aligned with the target role."
        )
    elif match_score >= 50:
        suggestions.append(
            "Your resume shows moderate alignment. Add more role-specific tools, technical depth, and stronger project descriptions to improve your profile."
        )
    else:
        suggestions.append(
            "Your resume has low alignment with the target role. Tailor your summary, skills, and project sections more specifically to the job description."
        )

    if missing_skills:
        suggestions.append(
            f"Important missing skills identified from the job description are: {', '.join(missing_skills[:8])}."
        )
        suggestions.append(
            "Add these missing skills naturally in your resume only if you genuinely have experience or project exposure in them."
        )

    if jd_skills:
        suggestions.append(
            "Make sure the most important job-related skills are visible in your Summary, Technical Skills, Projects, and Experience sections."
        )

    suggestions.append(
        "Use action-oriented statements in your project and work experience sections to show impact more clearly."
    )

    return "<br><br>".join(suggestions)