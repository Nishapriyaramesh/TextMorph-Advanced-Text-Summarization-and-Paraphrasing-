# full_app.py
# ---------------------------
# Imports
# ---------------------------
import streamlit as st
import sqlite3
import hashlib
import os
import time
import pandas as pd
from docx import Document
import fitz  # PyMuPDF
from transformers import pipeline
from textstat import flesch_reading_ease, gunning_fog, smog_index
import matplotlib.pyplot as plt
import torch

# ---------------------------
# Streamlit Page Config (must be first Streamlit command)
# ---------------------------
st.set_page_config(page_title="Text Analysis Tool", layout="wide")

# ---------------------------
# Database Setup (users.db)
# ---------------------------
DB_PATH = "users.db"
conn = sqlite3.connect(DB_PATH, check_same_thread=False)
c = conn.cursor()

# Users Table
c.execute("""CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT UNIQUE,
    password TEXT,
    name TEXT,
    age_group TEXT,
    language TEXT
)""")

# Summaries Table
c.execute("""CREATE TABLE IF NOT EXISTS summaries (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT,
    text_content TEXT,
    summary TEXT,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
)""")

# Paraphrases Table
c.execute("""CREATE TABLE IF NOT EXISTS paraphrases (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT,
    text_content TEXT,
    paraphrase TEXT,
    timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
)""")
conn.commit()

# ---------------------------
# Helpers (DB + Text)
# ---------------------------
def make_hash(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()

def verify_hash(password: str, hashed: str) -> bool:
    return make_hash(password) == hashed

def register_user(email, password, name, age_group, language):
    try:
        c.execute("""INSERT INTO users (email, password, name, age_group, language) 
                     VALUES (?,?,?,?,?)""",
                  (email.lower().strip(), make_hash(password), name, age_group, language))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False

def login_user(email, password):
    c.execute("SELECT * FROM users WHERE email=?", (email.lower().strip(),))
    user = c.fetchone()
    if user and verify_hash(password, user[2]):
        return user
    return None

def update_profile(email, name, age_group, language):
    c.execute("UPDATE users SET name=?, age_group=?, language=? WHERE email=?",
              (name, age_group, language, email))
    conn.commit()

def save_summary(email, original_text, summary_text):
    c.execute("INSERT INTO summaries (email, text_content, summary) VALUES (?, ?, ?)",
              (email, original_text, summary_text))
    conn.commit()

def save_paraphrase(email, original_text, paraphrase_text):
    c.execute("INSERT INTO paraphrases (email, text_content, paraphrase) VALUES (?, ?, ?)",
              (email, original_text, paraphrase_text))
    conn.commit()

def get_last_summary(email):
    c.execute("SELECT summary FROM summaries WHERE email=? ORDER BY timestamp DESC LIMIT 1", (email,))
    res = c.fetchone()
    return res[0] if res else "No summary yet."

def get_last_paraphrase(email):
    c.execute("SELECT paraphrase FROM paraphrases WHERE email=? ORDER BY timestamp DESC LIMIT 1", (email,))
    res = c.fetchone()
    return res[0] if res else "No paraphrase yet."

def get_all_summaries(email):
    c.execute("SELECT text_content, summary, timestamp FROM summaries WHERE email=? ORDER BY timestamp DESC", (email,))
    return c.fetchall()

def get_all_paraphrases(email):
    c.execute("SELECT text_content, paraphrase, timestamp FROM paraphrases WHERE email=? ORDER BY timestamp DESC", (email,))
    return c.fetchall()

def extract_text(uploaded_file):
    """Read uploaded file (.txt, .docx, .pdf)."""
    if uploaded_file is None:
        return ""
    ext = os.path.splitext(uploaded_file.name)[1].lower()
    if ext == ".txt":
        return uploaded_file.read().decode("utf-8")
    elif ext == ".docx":
        doc = Document(uploaded_file)
        return "\n".join([p.text for p in doc.paragraphs])
    elif ext == ".pdf":
        doc = fitz.open(stream=uploaded_file.read(), filetype="pdf")
        text = ""
        for page in doc:
            text += page.get_text()
        return text
    else:
        return ""

def avg_readability_scores(text: str):
    """Return average of FK, GF, SMOG for a text. Handles short texts gracefully."""
    try:
        fk = flesch_reading_ease(text)
    except Exception:
        fk = 0.0
    try:
        gf = gunning_fog(text)
    except Exception:
        gf = 0.0
    try:
        sm = smog_index(text)
    except Exception:
        sm = 0.0
    return fk, gf, sm, (fk + gf + sm) / 3.0

# ---------------------------
# AI Model Loaders (cached)
# ---------------------------
@st.cache_resource
def load_pipeline(task, model_name):
    device = 0 if torch.cuda.is_available() else -1
    return pipeline(task, model=model_name, tokenizer=model_name, device=device)

# ---------------------------
# Services
# ---------------------------
class SummarizerService:
    def __init__(self, model_name="facebook/bart-large-cnn"):
        self.summarizer = load_pipeline("summarization", model_name)

    def _chunk_text(self, text, chunk_size=900):
        words = text.split()
        return [" ".join(words[i:i + chunk_size]) for i in range(0, len(words), chunk_size)]

    def summarize(self, text, length="medium"):
        text = text or ""
        if not text.strip():
            return "⚠ No valid text found for summarization."
        words = len(text.split())
        if words < 30:
            return "⚠ Text is too short to summarize."

        if length == "short":
            min_len, max_len = 30, 80
        elif length == "medium":
            min_len, max_len = 80, 200
        elif length == "long":
            min_len, max_len = 150, 280
        else:  # extra-long
            min_len, max_len = 250, 400

        # If very large, chunk and combine
        if words > 1200:
            chunks = self._chunk_text(text, chunk_size=900)
            summaries = []
            progress = st.progress(0)
            for i, chunk in enumerate(chunks, 1):
                try:
                    out = self.summarizer(chunk, min_length=min_len, max_length=max_len, do_sample=False)
                    summaries.append(out[0]["summary_text"])
                except Exception as e:
                    summaries.append(f"[chunk {i} skip: {str(e)}]")
                progress.progress(i / len(chunks))
            combined = " ".join(summaries)
            final = self.summarizer(combined, min_length=max(20, min_len // 2), max_length=max_len, do_sample=False)
            return final[0]["summary_text"]

        out = self.summarizer(text, min_length=min_len, max_length=max_len, do_sample=False)
        return out[0]["summary_text"]

class ParaphraserService:
    def __init__(self, model_name="google/flan-t5-base"):
        self.paraphraser = load_pipeline("text2text-generation", model_name)

    def _chunk_text(self, text, chunk_size=200, overlap=20):
        words = text.split()
        chunks = []
        i = 0
        while i < len(words):
            chunk = words[i:i+chunk_size]
            chunks.append(" ".join(chunk))
            i += chunk_size - overlap
        return chunks

    def paraphrase(self, text, complexity="medium"):
        text = text or ""
        if not text.strip():
            return "⚠ No text provided for paraphrasing."
        max_len_map = {"short":60, "medium":120, "long":250, "extra-long":400}
        max_len = max_len_map.get(complexity, 120)

        # If long, chunk + paraphrase each chunk and join
        if len(text.split()) > 300:
            chunks = self._chunk_text(text)
            paraphrases = []
            progress = st.progress(0)
            for i, chunk in enumerate(chunks, 1):
                try:
                    prompt = f"Paraphrase: {chunk}"
                    out = self.paraphraser(prompt, max_length=max_len, do_sample=True, top_k=50, top_p=0.95)
                    paraphrases.append(out[0].get("generated_text") or out[0].get("summary_text") or "")
                except Exception as e:
                    paraphrases.append(f"[chunk {i} skipped: {str(e)}]")
                progress.progress(i / len(chunks))
            return " ".join(paraphrases)

        prompt = f"Paraphrase: {text}"
        out = self.paraphraser(prompt, max_length=max_len, do_sample=True, top_k=50, top_p=0.95)
        return out[0].get("generated_text") or out[0].get("summary_text") or ""

# ---------------------------
# Navigation
# ---------------------------
menu = [
    "Home",
    "Register",
    "Login",
    "Profile Management",
    "Summarization",
    "Paraphrasing",
    "📂 Saved Results"
]
choice = st.sidebar.radio("Navigation", menu)

# ---------------------------
# Home
# ---------------------------
if choice == "Home":
    st.title("📘 Text Analysis Tool")
    st.write("Welcome! Use the sidebar to navigate. This app stores everything in `users.db`.")

# ---------------------------
# Register
# ---------------------------
elif choice == "Register":
    st.subheader("📝 Create New Account")
    email = st.text_input("Email", key="reg_email")
    password = st.text_input("Password", type="password", key="reg_password")
    name = st.text_input("Full Name", key="reg_name")
    age_group = st.selectbox("Age Group", ["18-25", "26-35", "36-50", "50+"], key="reg_age")
    language = st.radio("Language Preference", ["English", "தமிழ்", "हिंदी"], key="reg_lang")
    if st.button("Register"):
        if not email or not password or not name:
            st.error("Please provide email, password and name.")
        else:
            ok = register_user(email, password, name, age_group, language)
            if ok:
                st.success("✅ Registration successful — please Login.")
            else:
                st.error("❌ Email already exists.")

# ---------------------------
# Login
# ---------------------------
elif choice == "Login":
    st.subheader("🔑 User Login")
    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False
        st.session_state.user = None

    if not st.session_state.logged_in:
        email = st.text_input("Email", key="login_email")
        password = st.text_input("Password", type="password", key="login_password")
        if st.button("Login"):
            user = login_user(email, password)
            if user:
                st.session_state.logged_in = True
                st.session_state.user = user
                st.success(f"✅ Welcome {user[3]} ({user[1]})")
            else:
                st.error("❌ Invalid Email or Password")
    else:
        st.success(f"✅ Already logged in as {st.session_state.user[3]}")

# ---------------------------
# Profile Management
# ---------------------------
elif choice == "Profile Management":
    if "logged_in" not in st.session_state or not st.session_state.logged_in:
        st.warning("⚠️ Please login first to access your profile.")
    else:
        user = st.session_state.user
        st.subheader("👤 Profile Management")
        st.success(f"Logged in as {user[3]} ({user[1]})")

        # Editable profile fields
        new_name = st.text_input("Name", value=user[3], key="prof_name")
        new_age_group = st.selectbox("Age Group", ["18-25", "26-35", "36-50", "50+"],
                                     index=["18-25", "26-35", "36-50", "50+"].index(user[4]), key="prof_age")
        new_language = st.radio("Language Preference", ["English", "தமிழ்", "हिंदी"],
                                index=["English", "தமிழ்", "हिंदी"].index(user[5]), key="prof_lang")

        if st.button("Save Profile"):
            update_profile(user[1], new_name, new_age_group, new_language)
            st.success("✅ Profile updated!")
            # refresh session user object
            st.session_state.user = login_user(user[1], user[2])

        st.write("---")
        st.subheader("📝 Last Saved AI Outputs")
        st.write("**Last Summary:**")
        st.info(get_last_summary(user[1]))
        st.write("**Last Paraphrase:**")
        st.info(get_last_paraphrase(user[1]))

        if st.button("Logout"):
            st.session_state.logged_in = False
            st.session_state.user = None
            st.success("👋 You have been logged out.")

# ---------------------------
# Summarization
# ---------------------------
elif choice == "Summarization":
    if "logged_in" not in st.session_state or not st.session_state.logged_in:
        st.warning("⚠️ Please login first to use summarization.")
    else:
        user = st.session_state.user
        st.subheader("📄 Summarization Tool")
        col_u, col_t = st.columns([1, 3])
        with col_u:
            uploaded_file = st.file_uploader("Upload (.txt, .pdf, .docx)", type=["txt", "pdf", "docx"], key="sum_upload")
            model_choice = st.selectbox("Choose Model", ["facebook/bart-large-cnn", "google/flan-t5-base"], key="sum_model")
            length_choice = st.radio("Summary Length", ["short", "medium", "long", "extra-long"], index=1, key="sum_length")
            generate_btn = st.button("Summarize", key="btn_summarize")
        with col_t:
            text_area_key = "sum_text_area"
            if uploaded_file:
                text_input = extract_text(uploaded_file)
                # show the uploaded text
                st.text_area("Uploaded text (editable)", text_input, height=200, key=text_area_key)
            else:
                text_input = st.text_area("Or paste text here:", height=200, key=text_area_key)

        # generate summary when button pressed
        if generate_btn:
            # fetch text from session (to avoid losing on rerun)
            text_for_summary = st.session_state.get(text_area_key, "").strip()
            if not text_for_summary:
                st.error("Please provide text or upload a document.")
            else:
                with st.spinner("Generating summary — this may take a moment..."):
                    summarizer = SummarizerService(model_name=model_choice)
                    summary = summarizer.summarize(text_for_summary, length=length_choice)
                    # store in session to persist on reruns
                    st.session_state["last_summary_text"] = summary
                    st.session_state["last_original_for_summary"] = text_for_summary

                st.subheader("📌 Summary")
                st.success(summary)

                # Save to DB
                try:
                    save_summary(user[1], text_for_summary, summary)
                    st.success("✅ Summary saved to database.")
                except Exception as e:
                    st.error(f"❌ Failed to save summary: {e}")

                # Download
                st.download_button("⬇ Download Summary", summary, file_name="summary.txt")

                # Readability metrics (Original vs Summary) and visualization (short labels)
                st.subheader("📊 Readability Metrics (Original vs Summary)")
                org_fk, org_gf, org_smog, org_avg = avg_readability_scores(text_for_summary)
                sum_fk, sum_gf, sum_smog, sum_avg = avg_readability_scores(summary)

                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Original Text**")
                    st.metric("Flesch-Kincaid", f"{org_fk:.1f}")
                    st.metric("Gunning Fog", f"{org_gf:.1f}")
                    st.metric("SMOG Index", f"{org_smog:.1f}")
                with col2:
                    st.markdown("**Summary**")
                    st.metric("Flesch-Kincaid", f"{sum_fk:.1f}")
                    st.metric("Gunning Fog", f"{sum_gf:.1f}")
                    st.metric("SMOG Index", f"{sum_smog:.1f}")

                # Plot average readability comparison with short labels
                fig, ax = plt.subplots()
                labels = ["Org", "Sum"]
                scores = [org_avg, sum_avg]
                bars = ax.bar(labels, scores, color=["skyblue", "orange"], alpha=0.85)
                ax.set_ylabel("Average Readability Score")
                ax.set_title("Original vs Summary (average of FK, GF, SMOG)")
                for bar, sc in zip(bars, scores):
                    ax.text(bar.get_x() + bar.get_width()/2, sc + 0.5, f"{sc:.1f}", ha='center')
                st.pyplot(fig)

# ---------------------------
# Paraphrasing
# ---------------------------
elif choice == "Paraphrasing":
    if "logged_in" not in st.session_state or not st.session_state.logged_in:
        st.warning("⚠️ Please login first to use paraphrasing.")
    else:
        user = st.session_state.user
        st.subheader("📝 Paraphrasing Tool")
        col_left, col_right = st.columns([1, 3])
        with col_left:
            model_choice = st.selectbox("T5 Model", ["google/flan-t5-base", "google/flan-t5-large"], key="para_model")
            complexity_choice = st.radio("Complexity", ["short", "medium", "long", "extra-long"], index=1, key="para_complex")
            paraphrase_btn = st.button("Paraphrase", key="btn_paraphrase")
        with col_right:
            uploaded_file_para = st.file_uploader("Upload (.txt, .pdf, .docx) or paste text", type=["txt", "pdf", "docx"], key="para_upload")
            text_area_key_para = "para_text_area"
            if uploaded_file_para:
                text_input_para = extract_text(uploaded_file_para)
                st.text_area("Uploaded text (editable)", text_input_para, height=200, key=text_area_key_para)
            else:
                text_input_para = st.text_area("Or paste text here:", height=200, key=text_area_key_para)

        if paraphrase_btn:
            text_for_para = st.session_state.get(text_area_key_para, "").strip()
            if not text_for_para:
                st.error("Please provide text or upload a document to paraphrase.")
            else:
                with st.spinner("Generating paraphrase — this may take a moment..."):
                    paraphraser = ParaphraserService(model_name=model_choice)
                    paraphrase = paraphraser.paraphrase(text_for_para, complexity=complexity_choice)
                    st.session_state["last_paraphrase_text"] = paraphrase
                    st.session_state["last_original_for_paraphrase"] = text_for_para

                st.subheader("📌 Paraphrased Text")
                st.success(paraphrase)

                # Save to DB
                try:
                    save_paraphrase(user[1], text_for_para, paraphrase)
                    st.success("✅ Paraphrase saved to database.")
                except Exception as e:
                    st.error(f"❌ Failed to save paraphrase: {e}")

                # Download
                st.download_button("⬇ Download Paraphrase", paraphrase, file_name="paraphrase.txt")

                # Readability Metrics (Original vs Paraphrase) and visualization
                st.subheader("📊 Readability Metrics (Original vs Paraphrase)")
                org_fk, org_gf, org_smog, org_avg = avg_readability_scores(text_for_para)
                par_fk, par_gf, par_smog, par_avg = avg_readability_scores(paraphrase)

                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Original Text**")
                    st.metric("Flesch-Kincaid", f"{org_fk:.1f}")
                    st.metric("Gunning Fog", f"{org_gf:.1f}")
                    st.metric("SMOG Index", f"{org_smog:.1f}")
                with col2:
                    st.markdown("**Paraphrase**")
                    st.metric("Flesch-Kincaid", f"{par_fk:.1f}")
                    st.metric("Gunning Fog", f"{par_gf:.1f}")
                    st.metric("SMOG Index", f"{par_smog:.1f}")

                # Plot average readability comparison with short labels
                fig, ax = plt.subplots()
                labels = ["Org", "Par"]
                scores = [org_avg, par_avg]
                bars = ax.bar(labels, scores, color=["skyblue", "orange"], alpha=0.85)
                ax.set_ylabel("Average Readability Score")
                ax.set_title("Original vs Paraphrase (average of FK, GF, SMOG)")
                for bar, sc in zip(bars, scores):
                    ax.text(bar.get_x() + bar.get_width()/2, sc + 0.5, f"{sc:.1f}", ha='center')
                st.pyplot(fig)

# ---------------------------
# Saved Results (Summaries + Paraphrases)
# ---------------------------
elif choice == "📂 Saved Results":
    if "logged_in" not in st.session_state or not st.session_state.logged_in:
        st.warning("⚠️ Please login first to view saved results.")
    else:
        user = st.session_state.user
        st.subheader("📂 Your Saved Results")

        # Summaries
        summaries = get_all_summaries(user[1])
        if summaries:
            st.write("### 📝 Summaries")
            df_sum = pd.DataFrame(summaries, columns=["Original Text", "Summary", "Timestamp"])
            st.dataframe(df_sum, use_container_width=True)
            csv_sum = df_sum.to_csv(index=False)
            st.download_button("⬇ Download Summaries (CSV)", csv_sum, file_name="summaries.csv")
            # allow download individual summary as txt (optional)
            for i, row in df_sum.iterrows():
                with st.expander(f"Summary #{i+1} — {row['Timestamp']}"):
                    st.write("**Original:**")
                    st.write(row["Original Text"][:1000] + ("..." if len(row["Original Text"])>1000 else ""))
                    st.write("**Summary:**")
                    st.write(row["Summary"])
                    st.download_button(f"Download Summary #{i+1}", row["Summary"], file_name=f"summary_{i+1}.txt")
        else:
            st.info("No summaries saved yet.")

        st.write("---")

        # Paraphrases
        paraphrases = get_all_paraphrases(user[1])
        if paraphrases:
            st.write("### 📝 Paraphrases")
            df_para = pd.DataFrame(paraphrases, columns=["Original Text", "Paraphrase", "Timestamp"])
            st.dataframe(df_para, use_container_width=True)
            csv_para = df_para.to_csv(index=False)
            st.download_button("⬇ Download Paraphrases (CSV)", csv_para, file_name="paraphrases.csv")
            for i, row in df_para.iterrows():
                with st.expander(f"Paraphrase #{i+1} — {row['Timestamp']}"):
                    st.write("**Original:**")
                    st.write(row["Original Text"][:1000] + ("..." if len(row["Original Text"])>1000 else ""))
                    st.write("**Paraphrase:**")
                    st.write(row["Paraphrase"])
                    st.download_button(f"Download Paraphrase #{i+1}", row["Paraphrase"], file_name=f"paraphrase_{i+1}.txt")
        else:
            st.info("No paraphrases saved yet.")
