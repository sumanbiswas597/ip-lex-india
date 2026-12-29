import html
import re
from pathlib import Path

import joblib
import pandas as pd
import streamlit as st
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(page_title="IP-Lex India", page_icon="⚖️", layout="wide")

st.markdown("""
<style>
.block-container {padding-top: 2.5rem; max-width: 1150px;}
.hero {background: linear-gradient(120deg,#0b1f3a,#1d4e89); color:#fff; padding:28px 34px;
       border-radius:16px; border-bottom:4px solid #c9a227; margin-bottom:22px;}
.hero h1 {color:#fff; margin:0; font-family:Georgia,serif; font-size:2.2rem; padding:0;}
.hero p {margin:6px 0 0; color:#dbe6f5;}
.card {background:#fff; border:1px solid #e3e8ef; border-left:5px solid #c9a227; border-radius:12px;
       padding:16px 20px; box-shadow:0 2px 10px rgba(11,31,58,.06); min-height:120px;}
.card small {color:#64748b; text-transform:uppercase; letter-spacing:.08em;}
.card h3 {color:#0b1f3a; margin:4px 0; padding:0; font-size:1.25rem;}
.card span {color:#475569; font-size:.9rem;}
.stButton button {border-radius:8px; font-weight:600;}
</style>
""", unsafe_allow_html=True)


# Notebook wale functions se bilkul same hone chahiye
def clean_text(text):
    text = str(text).lower()
    text = re.sub(r"[^a-z\s]", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def last_part(text, n=30):
    return " ".join(text.split()[-n:])


@st.cache_resource
def load_model():
    return joblib.load(Path(__file__).parent / "ip_lex_model.joblib")


@st.cache_resource
def case_matrix():
    m = load_model()
    return m["category_model"].named_steps["tfidf"].transform(m["data"]["clean_text"])


def card(label, value, note):
    st.markdown(f'<div class="card"><small>{html.escape(label)}</small>'
                f'<h3>{html.escape(value)}</h3><span>{html.escape(note)}</span></div>',
                unsafe_allow_html=True)


def read_upload(file):
    if file.name.lower().endswith(".pdf"):
        from pypdf import PdfReader
        return "\n".join(page.extract_text() or "" for page in PdfReader(file).pages)
    return file.getvalue().decode("utf-8", errors="ignore")


try:
    model = load_model()
except FileNotFoundError:
    st.error("ip_lex_model.joblib nahi mili. Pehle notebook ka Cell 11 chalayein.")
    st.stop()

data = model["data"]
cat_model, out_model = model["category_model"], model["outcome_model"]

with st.sidebar:
    st.title("⚖️ IP-Lex India")
    page = st.radio("Menu", ["Analyse Judgment", "Case Search", "Dashboard", "About"])
    st.divider()
    st.caption("Academic research tool. Legal advice nahi hai. Model synthetic data par trained hai.")

st.markdown('<div class="hero"><h1>IP-Lex India</h1><p>AI-based classification and analysis of '
            'Indian Intellectual Property judgments</p></div>', unsafe_allow_html=True)

if page == "Analyse Judgment":
    upload = st.file_uploader("Judgment upload karein (TXT ya PDF)", type=["txt", "pdf"])
    default = ""
    if upload:
        try:
            default = read_upload(upload)
        except Exception as e:
            st.error(f"File read nahi hui: {e}")
    text = st.text_area("Judgment text", value=default, height=240,
                        placeholder="Judgment ka text yahan paste karein...")

    if st.button("Analyse Judgment", type="primary"):
        cleaned = clean_text(text)
        if len(cleaned.split()) < 15:
            st.warning("Kam se kam 15 words ka text dein.")
            st.stop()

        probs = cat_model.predict_proba([cleaned])[0]
        ranked = pd.Series(probs, index=cat_model.classes_).sort_values(ascending=False)
        out_probs = out_model.predict_proba([last_part(cleaned)])[0]
        best = out_probs.argmax()
        sections = sorted(set(re.findall(r"\bSections?\s+\d+[A-Z]?(?:\(\d+\))?", text, flags=re.I)))

        c1, c2, c3 = st.columns(3)
        with c1:
            card("IPR Category", ranked.index[0], f"Model score {ranked.iloc[0]:.0%}")
        with c2:
            card("Outcome", str(out_model.classes_[best]), f"Model score {out_probs[best]:.0%}")
        with c3:
            card("Sections in text", ", ".join(sections) or "Not found", "Text se nikale gaye")

        if ranked.iloc[0] < 0.5:
            st.warning("Model ko is category par poora bharosa nahi hai. Original judgment verify karein.")

        st.subheader("Top 3 categories")
        for name, p in ranked.head(3).items():
            st.progress(float(p), text=f"{name} — {p:.0%}")

        report = (f"IP-Lex India Report\n\nCategory: {ranked.index[0]} ({ranked.iloc[0]:.0%})\n"
                  f"Outcome: {out_model.classes_[best]} ({out_probs[best]:.0%})\n"
                  f"Sections: {', '.join(sections) or 'Not found'}\n\nResearch aid only.")
        st.download_button("Download report", report, "ip_lex_report.txt")

elif page == "Case Search":
    query = st.text_input("Case search karein", placeholder="e.g. software source code copied")
    a, b = st.columns(2)
    cats = a.multiselect("Category filter", sorted(data["ipr_category"].unique()))
    k = b.slider("Kitne results", 5, 25, 10)
    if query.strip():
        q = cat_model.named_steps["tfidf"].transform([clean_text(query)])
        res = data.assign(similarity=cosine_similarity(q, case_matrix())[0])
        if cats:
            res = res[res["ipr_category"].isin(cats)]
        res = res[res["similarity"] > 0].nlargest(k, "similarity")
        if res.empty:
            st.info("Koi matching case nahi mila.")
        else:
            cols = ["case_id", "case_title", "court_name", "ipr_category", "judgment_outcome", "similarity"]
            st.dataframe(res[cols].round({"similarity": 3}), hide_index=True)
            st.download_button("Download CSV", res[cols].to_csv(index=False), "search_results.csv")

elif page == "Dashboard":
    c1, c2, c3 = st.columns(3)
    with c1:
        card("Total cases", f"{len(data):,}", "Synthetic dataset")
    with c2:
        card("IPR categories", str(data["ipr_category"].nunique()), "Classes")
    with c3:
        card("Courts", str(data["court_name"].nunique()), "High Courts")
    for title, col in [("Cases by category", "ipr_category"), ("Outcomes", "judgment_outcome"),
                       ("Cases by court", "court_name")]:
        st.subheader(title)
        st.bar_chart(data[col].value_counts(), horizontal=True, color="#1d4e89")

else:
    st.subheader("Project ke baare mein")
    st.write("IP-Lex India TF-IDF features aur Logistic Regression se judgment ki IPR category "
             "aur outcome classify karta hai, aur cosine similarity se milte-julte cases dhoondta hai.")
    st.info("Limitation: training data synthetic hai. Asli judgments par performance test nahi hui hai.")