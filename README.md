# 🧠 JenneCore ML – Resume Analyzer

JenneCore ML is a recruiter-facing NLP and ML project that analyzes how well a resume matches a target job description using both lexical and semantic similarity.

This application allows users to upload a resume in PDF format, paste a job description, and receive structured insights such as:

- BERT match score
- TF-IDF match score
- resume skills found
- missing job skills
- extra resume skills
- improvement suggestions

Built with **Python, Scikit-learn, Sentence Transformers, and Streamlit**, this project is designed as a portfolio-ready Machine Learning application with a premium dark UI.

---

## 🚀 Features

- Upload resume in **PDF format**
- Paste a target **job description**
- Extract text from PDF automatically
- Clean and preprocess text using NLP
- Calculate **BERT semantic similarity**
- Calculate **TF-IDF lexical similarity**
- Extract technical skills from resume and job description
- Identify **missing job skills**
- Show **extra resume skills**
- Generate detailed **suggestions**
- Premium **dark-themed Streamlit UI**

---

## 🛠️ Tech Stack

- **Python**
- **Pandas**
- **NumPy**
- **Scikit-learn**
- **PyPDF2**
- **Sentence Transformers**
- **BERT embeddings**
- **Streamlit**

---

## 📂 Project Structure

```bash
JenneCore-ML-Resume-Analyzer/
│
├── app.py
├── utils.py
├── requirements.txt
├── README.md
├── .gitignore
├── assets/
│   └── screenshots/
│       ├── home.png
│       ├── result.png
│       └── suggestions.png
└── sample_data/
    ├── sample_resume.pdf
    └── sample_job_description.txt