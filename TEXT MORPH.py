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
from transformers import (
    pipeline, 
    BartForConditionalGeneration, BartTokenizer,
    T5ForConditionalGeneration, T5Tokenizer,
    PegasusForConditionalGeneration, PegasusTokenizer,
    Trainer, TrainingArguments,
    MarianMTModel, MarianTokenizer
)
from datasets import Dataset
import shutil
import re
from textstat import flesch_reading_ease, gunning_fog, smog_index
import matplotlib.pyplot as plt
import torch
import nltk
import numpy as np
from nltk.translate.bleu_score import sentence_bleu, SmoothingFunction
from rouge_score import rouge_scorer
from sentence_transformers import SentenceTransformer, util

# Download required NLTK data
try:
    nltk.download('punkt', quiet=True)
except:
    pass

# ---------------------------
# Streamlit Page Config (must be first Streamlit command)
# ---------------------------
st.set_page_config(page_title="TEXT MORPH Tool", layout="wide")

# ---------------------------
# Database Setup (users.db)
# ---------------------------
DB_PATH = "users.db"

def get_db_connection():
    """Create a new database connection for each operation"""
    conn = sqlite3.connect(DB_PATH, check_same_thread=False)
    conn.row_factory = sqlite3.Row
    return conn

def init_db():
    """Initialize database tables"""
    conn = get_db_connection()
    c = conn.cursor()
    
    # Users Table
    c.execute("""CREATE TABLE IF NOT EXISTS users (
        id INTEGER PRIMARY KEY AUTOINCREMENT,
        email TEXT UNIQUE,
        password TEXT,
        name TEXT,
        age_group TEXT,
        language TEXT,
        is_admin INTEGER DEFAULT 0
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

    # Check if feedback table exists with correct schema
    c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='feedback'")
    feedback_table_exists = c.fetchone()
    
    if feedback_table_exists:
        # Check if feedback table has the correct columns
        c.execute("PRAGMA table_info(feedback)")
        columns = [column[1] for column in c.fetchall()]
        required_columns = ['id', 'email', 'output_type', 'output_id', 'rating', 'comment', 'timestamp']
        
        if not all(col in columns for col in required_columns):
            # Drop and recreate if schema is incorrect
            c.execute("DROP TABLE IF EXISTS feedback")
            feedback_table_exists = False
    
    if not feedback_table_exists:
        # Create feedback table with correct schema
        c.execute("""CREATE TABLE feedback (
            id INTEGER PRIMARY KEY AUTOINCREMENT,
            email TEXT,
            output_type TEXT,
            output_id INTEGER,
            rating INTEGER,
            comment TEXT,
            timestamp DATETIME DEFAULT CURRENT_TIMESTAMP
        )""")

    # Check if is_admin column exists in users table, if not add it
    try:
        c.execute("SELECT is_admin FROM users LIMIT 1")
    except sqlite3.OperationalError:
        # Add the is_admin column if it doesn't exist
        c.execute("ALTER TABLE users ADD COLUMN is_admin INTEGER DEFAULT 0")

    conn.commit()
    conn.close()

# Initialize database
init_db()

# ---------------------------
# Helpers (DB + Text)
# ---------------------------
def make_hash(password: str) -> str:
    return hashlib.sha256(password.encode()).hexdigest()

def verify_hash(password: str, hashed: str) -> bool:
    return make_hash(password) == hashed

def register_user(email, password, name, age_group, language):
    conn = get_db_connection()
    c = conn.cursor()
    try:
        c.execute("""INSERT INTO users (email, password, name, age_group, language) 
                     VALUES (?,?,?,?,?)""",
                  (email.lower().strip(), make_hash(password), name, age_group, language))
        conn.commit()
        return True
    except sqlite3.IntegrityError:
        return False
    finally:
        conn.close()

def login_user(email, password):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("SELECT * FROM users WHERE email=?", (email.lower().strip(),))
    user = c.fetchone()
    conn.close()
    
    if user and verify_hash(password, user[2]):
        return user
    return None

def update_profile(email, name, age_group, language):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("UPDATE users SET name=?, age_group=?, language=? WHERE email=?",
              (name, age_group, language, email))
    conn.commit()
    conn.close()

def save_summary(email, original_text, summary_text):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("INSERT INTO summaries (email, text_content, summary) VALUES (?, ?, ?)",
              (email, original_text, summary_text))
    summary_id = c.lastrowid
    conn.commit()
    conn.close()
    return summary_id

def save_paraphrase(email, original_text, paraphrase_text):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("INSERT INTO paraphrases (email, text_content, paraphrase) VALUES (?, ?, ?)",
              (email, original_text, paraphrase_text))
    paraphrase_id = c.lastrowid
    conn.commit()
    conn.close()
    return paraphrase_id

def get_last_summary(email):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("SELECT summary FROM summaries WHERE email=? ORDER BY timestamp DESC LIMIT 1", (email,))
    res = c.fetchone()
    conn.close()
    return res[0] if res else "No summary yet."

def get_last_paraphrase(email):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("SELECT paraphrase FROM paraphrases WHERE email=? ORDER BY timestamp DESC LIMIT 1", (email,))
    res = c.fetchone()
    conn.close()
    return res[0] if res else "No paraphrase yet."

def get_all_summaries(email):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("SELECT id, text_content, summary, timestamp FROM summaries WHERE email=? ORDER BY timestamp DESC", (email,))
    results = c.fetchall()
    conn.close()
    return results

def get_all_paraphrases(email):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("SELECT id, text_content, paraphrase, timestamp FROM paraphrases WHERE email=? ORDER BY timestamp DESC", (email,))
    results = c.fetchall()
    conn.close()
    return results

def save_feedback(email, output_type, output_id, rating, comment):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("""INSERT INTO feedback (email, output_type, output_id, rating, comment) 
                 VALUES (?, ?, ?, ?, ?)""",
              (email, output_type, output_id, rating, comment))
    conn.commit()
    conn.close()

def get_feedback_for_output(output_type, output_id):
    conn = get_db_connection()
    c = conn.cursor()
    try:
        c.execute("""SELECT f.rating, f.comment, f.timestamp, u.name 
                     FROM feedback f 
                     JOIN users u ON f.email = u.email 
                     WHERE f.output_type = ? AND f.output_id = ? 
                     ORDER BY f.timestamp DESC""", 
                  (output_type, output_id))
        results = c.fetchall()
        return results
    except Exception as e:
        st.error(f"Error fetching feedback: {e}")
        return []
    finally:
        conn.close()

def get_all_summaries_admin():
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("""SELECT s.id, s.email, u.name, s.text_content, s.summary, s.timestamp 
                 FROM summaries s 
                 JOIN users u ON s.email = u.email 
                 ORDER BY s.timestamp DESC""")
    results = c.fetchall()
    conn.close()
    return results

def get_all_paraphrases_admin():
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("""SELECT p.id, p.email, u.name, p.text_content, p.paraphrase, p.timestamp 
                 FROM paraphrases p 
                 JOIN users u ON p.email = u.email 
                 ORDER BY p.timestamp DESC""")
    results = c.fetchall()
    conn.close()
    return results

def get_all_feedback():
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("""SELECT f.id, f.email, u.name, f.output_type, f.output_id, f.rating, f.comment, f.timestamp 
                 FROM feedback f 
                 JOIN users u ON f.email = u.email 
                 ORDER BY f.timestamp DESC""")
    results = c.fetchall()
    conn.close()
    return results

def get_user_stats():
    conn = get_db_connection()
    c = conn.cursor()
    
    c.execute("SELECT COUNT(*) FROM users")
    total_users = c.fetchone()[0]
    
    c.execute("SELECT COUNT(DISTINCT email) FROM summaries")
    summary_users = c.fetchone()[0]
    
    c.execute("SELECT COUNT(DISTINCT email) FROM paraphrases")
    paraphrase_users = c.fetchone()[0]
    
    c.execute("SELECT COUNT(*) FROM summaries")
    total_summaries = c.fetchone()[0]
    
    c.execute("SELECT COUNT(*) FROM paraphrases")
    total_paraphrases = c.fetchone()[0]
    
    c.execute("SELECT COUNT(*) FROM feedback")
    total_feedback = c.fetchone()[0]
    
    conn.close()
    
    return {
        "total_users": total_users,
        "summary_users": summary_users,
        "paraphrase_users": paraphrase_users,
        "total_summaries": total_summaries,
        "total_paraphrases": total_paraphrases,
        "total_feedback": total_feedback
    }

def update_summary(summary_id, new_summary):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("UPDATE summaries SET summary = ? WHERE id = ?", (new_summary, summary_id))
    conn.commit()
    conn.close()

def update_paraphrase(paraphrase_id, new_paraphrase):
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("UPDATE paraphrases SET paraphrase = ? WHERE id = ?", (new_paraphrase, paraphrase_id))
    conn.commit()
    conn.close()

def delete_summary(summary_id):
    """Delete a summary and its associated feedback"""
    conn = get_db_connection()
    c = conn.cursor()
    try:
        # First delete associated feedback
        c.execute("DELETE FROM feedback WHERE output_type = 'summary' AND output_id = ?", (summary_id,))
        # Then delete the summary
        c.execute("DELETE FROM summaries WHERE id = ?", (summary_id,))
        conn.commit()
        return True
    except Exception as e:
        st.error(f"Error deleting summary: {e}")
        return False
    finally:
        conn.close()

def delete_paraphrase(paraphrase_id):
    """Delete a paraphrase and its associated feedback"""
    conn = get_db_connection()
    c = conn.cursor()
    try:
        # First delete associated feedback
        c.execute("DELETE FROM feedback WHERE output_type = 'paraphrase' AND output_id = ?", (paraphrase_id,))
        # Then delete the paraphrase
        c.execute("DELETE FROM paraphrases WHERE id = ?", (paraphrase_id,))
        conn.commit()
        return True
    except Exception as e:
        st.error(f"Error deleting paraphrase: {e}")
        return False
    finally:
        conn.close()

def delete_feedback(feedback_id):
    """Delete a specific feedback entry"""
    conn = get_db_connection()
    c = conn.cursor()
    try:
        c.execute("DELETE FROM feedback WHERE id = ?", (feedback_id,))
        conn.commit()
        return True
    except Exception as e:
        st.error(f"Error deleting feedback: {e}")
        return False
    finally:
        conn.close()

def is_admin(email):
    conn = get_db_connection()
    c = conn.cursor()
    try:
        c.execute("SELECT is_admin FROM users WHERE email = ?", (email,))
        result = c.fetchone()
        conn.close()
        return result and result[0] == 1
    except sqlite3.OperationalError:
        conn.close()
        # If is_admin column doesn't exist, return False
        return False

def make_user_admin(email):
    """Helper function to make a user an admin"""
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("UPDATE users SET is_admin = 1 WHERE email = ?", (email,))
    conn.commit()
    affected_rows = c.rowcount
    conn.close()
    return affected_rows > 0

def debug_feedback():
    """Debug function to check feedback data"""
    conn = get_db_connection()
    c = conn.cursor()
    
    # Check if feedback table exists and has data
    c.execute("SELECT name FROM sqlite_master WHERE type='table' AND name='feedback'")
    table_exists = c.fetchone()
    
    if table_exists:
        c.execute("SELECT COUNT(*) FROM feedback")
        count = c.fetchone()[0]
        c.execute("SELECT * FROM feedback LIMIT 5")
        sample_data = c.fetchall()
    else:
        count = 0
        sample_data = []
    
    conn.close()
    
    return {
        "table_exists": bool(table_exists),
        "total_feedback": count,
        "sample_data": sample_data
    }

def get_all_feedback_debug():
    """Get all feedback for debugging"""
    conn = get_db_connection()
    c = conn.cursor()
    c.execute("SELECT * FROM feedback ORDER BY timestamp DESC")
    results = c.fetchall()
    conn.close()
    return results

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
# Translation Service
# ---------------------------
class TranslationService:
    def __init__(self):
        self.models = {}
        self.supported_languages = {
            "English": "en",
            "हिंदी (Hindi)": "hi",
            "Español (Spanish)": "es",
            "Français (French)": "fr",
            "Deutsch (German)": "de",
            "Italiano (Italian)": "it"
        }
    
    def get_model(self, target_lang):
        """Get translation model for target language"""
        if target_lang not in self.models:
            try:
                if target_lang == "hi":  # Hindi
                    model_name = "Helsinki-NLP/opus-mt-en-hi"
                elif target_lang == "es":  # Spanish
                    model_name = "Helsinki-NLP/opus-mt-en-es"
                elif target_lang == "fr":  # French
                    model_name = "Helsinki-NLP/opus-mt-en-fr"
                elif target_lang == "de":  # German
                    model_name = "Helsinki-NLP/opus-mt-en-de"
                elif target_lang == "it":  # Italian
                    model_name = "Helsinki-NLP/opus-mt-en-it"
                else:
                    return None
                
                self.models[target_lang] = {
                    'model': MarianMTModel.from_pretrained(model_name),
                    'tokenizer': MarianTokenizer.from_pretrained(model_name)
                }
            except Exception as e:
                st.error(f"Error loading translation model for {target_lang}: {e}")
                return None
        return self.models[target_lang]
    
    def translate_text(self, text, target_lang):
        """Translate text to target language"""
        if not text or not text.strip():
            return text
            
        if target_lang == "en":  # No translation needed
            return text
            
        model_info = self.get_model(target_lang)
        if not model_info:
            return f"Translation to {target_lang} not available"
        
        try:
            # Split long text into chunks
            chunks = self._split_text(text)
            translated_chunks = []
            
            for chunk in chunks:
                inputs = model_info['tokenizer'](chunk, return_tensors="pt", truncation=True, max_length=512)
                outputs = model_info['model'].generate(**inputs)
                translated = model_info['tokenizer'].decode(outputs[0], skip_special_tokens=True)
                translated_chunks.append(translated)
            
            return " ".join(translated_chunks)
        except Exception as e:
            st.error(f"Translation error: {e}")
            return f"Translation failed: {str(e)}"
    
    def _split_text(self, text, max_length=500):
        """Split text into chunks for translation"""
        sentences = nltk.sent_tokenize(text)
        chunks = []
        current_chunk = ""
        
        for sentence in sentences:
            if len(current_chunk) + len(sentence) <= max_length:
                current_chunk += " " + sentence
            else:
                if current_chunk:
                    chunks.append(current_chunk.strip())
                current_chunk = sentence
        
        if current_chunk:
            chunks.append(current_chunk.strip())
        
        return chunks

# Initialize translation service
translation_service = TranslationService()

# ---------------------------
# Model Training Utilities
# ---------------------------
def clean_text(text: str) -> str:
    """Clean text for training"""
    text = re.sub(r"[ ▬𡌶]+", " ", text)
    text = re.sub(r"\\+", " ", text)
    text = re.sub(r"\s+", " ", text)
    text = re.sub(r"(.)\1{3,}", r"\1", text)
    return text.strip()

def evaluate_model_output(input_text, generated_text, reference_text=""):
    """Evaluate model output with multiple metrics"""
    try:
        # Load embedding model for semantic similarity
        emb_model = SentenceTransformer("all-MiniLM-L6-v2")
        
        base_text = reference_text if reference_text else input_text
        emb1 = emb_model.encode(base_text, convert_to_tensor=True)
        emb2 = emb_model.encode(generated_text, convert_to_tensor=True)
        similarity = util.pytorch_cos_sim(emb1, emb2).item()
        
        # Readability scores
        readability_ref = flesch_reading_ease(base_text)
        readability_gen = flesch_reading_ease(generated_text)
        readability_delta = readability_gen - readability_ref
        
        # Other metrics
        fact_preservation = round(similarity * 100, 2)
        coherence = similarity
        fluency = max(0, 100 - abs(readability_gen - 60)) / 100
        
        # BLEU and ROUGE scores if reference is available
        bleu1 = bleu2 = bleu4 = 0.0
        rouge1 = rouge2 = rougel = 0.0
        
        if reference_text.strip():
            ref_tokens = [nltk.word_tokenize(base_text)]
            gen_tokens = nltk.word_tokenize(generated_text)
            smoothie = SmoothingFunction().method4
            
            try:
                bleu1 = sentence_bleu(ref_tokens, gen_tokens, weights=(1, 0, 0, 0), smoothing_function=smoothie)
                bleu2 = sentence_bleu(ref_tokens, gen_tokens, weights=(0.5, 0.5, 0, 0), smoothing_function=smoothie)
                bleu4 = sentence_bleu(ref_tokens, gen_tokens, weights=(0.25, 0.25, 0.25, 0.25), smoothing_function=smoothie)
                
                scorer = rouge_scorer.RougeScorer(['rouge1', 'rouge2', 'rougeL'], use_stemmer=True)
                rouge_scores = scorer.score(base_text, generated_text)
                rouge1 = rouge_scores['rouge1'].fmeasure
                rouge2 = rouge_scores['rouge2'].fmeasure
                rougel = rouge_scores['rougeL'].fmeasure
            except Exception as e:
                st.warning(f"Some evaluation metrics failed: {e}")
        
        return {
            "similarity": similarity,
            "readability_ref": readability_ref,
            "readability_gen": readability_gen,
            "readability_delta": readability_delta,
            "fact_preservation": fact_preservation,
            "coherence": coherence,
            "fluency": fluency,
            "bleu1": bleu1,
            "bleu2": bleu2,
            "bleu4": bleu4,
            "rouge1": rouge1,
            "rouge2": rouge2,
            "rougel": rougel
        }
    except Exception as e:
        st.error(f"Evaluation failed: {e}")
        return {}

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
    "📂 Saved Results",
    "🤖 Model Training"
]

# Add Admin Dashboard to menu if user is admin
if "logged_in" in st.session_state and st.session_state.logged_in:
    if is_admin(st.session_state.user[1]):
        menu.append("👨‍💼 Admin Dashboard")

choice = st.sidebar.radio("Navigation", menu)

# ---------------------------
# Home
# ---------------------------
if choice == "Home":
    st.title("📘 TEXT MORPH Tool")
    st.write("Welcome! Use the sidebar to navigate. This app stores everything in `users.db`.")
    
    # Admin setup helper (only show on home page for convenience)
    if st.checkbox("Show Admin Tools (for setup)"):
        st.subheader("Admin Setup")
        admin_email = st.text_input("Email to make admin")
        if st.button("Make User Admin"):
            if make_user_admin(admin_email):
                st.success(f"User {admin_email} is now an admin!")
            else:
                st.error("User not found or already admin")

# ---------------------------
# Register
# ---------------------------
elif choice == "Register":
    st.subheader("📝 Create New Account")
    email = st.text_input("Email", key="reg_email")
    password = st.text_input("Password", type="password", key="reg_password")
    name = st.text_input("Full Name", key="reg_name")
    age_group = st.selectbox("Age Group", ["18-25", "26-35", "36-50", "50+"], key="reg_age")
    language = st.radio("Language Preference", ["English", "हिंदी (Hindi)", "Español (Spanish)"], key="reg_lang")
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
        new_language = st.radio("Language Preference", ["English", "हिंदी (Hindi)", "Español (Spanish)"],
                                index=["English", "हिंदी (Hindi)", "Español (Spanish)"].index(user[5]), key="prof_lang")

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
        
        # Initialize session state for current summary
        if 'current_summary_id' not in st.session_state:
            st.session_state.current_summary_id = None
        if 'current_summary_text' not in st.session_state:
            st.session_state.current_summary_text = None
        if 'current_original_text' not in st.session_state:
            st.session_state.current_original_text = None
        if 'summary_feedback_given' not in st.session_state:
            st.session_state.summary_feedback_given = False
        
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
                    # Save to DB and get ID
                    summary_id = save_summary(user[1], text_for_summary, summary)
                    
                    # Store in session state
                    st.session_state.current_summary_id = summary_id
                    st.session_state.current_summary_text = summary
                    st.session_state.current_original_text = text_for_summary
                    st.session_state.summary_feedback_given = False

                st.success("✅ Summary generated and saved!")

        # Display current summary if exists
        if st.session_state.current_summary_text:
            st.subheader("📌 Current Summary")
            
            # Translation options
            st.write("**🌐 View in your preferred language:**")
            translation_lang = st.selectbox(
                "Select language for translation:",
                list(translation_service.supported_languages.keys()),
                key="sum_translation_lang"
            )
            
            # Display original and translated versions
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Original Summary (English):**")
                st.success(st.session_state.current_summary_text)
            
            with col2:
                st.write(f"**Translated Summary ({translation_lang}):**")
                if translation_lang != "English":
                    with st.spinner("Translating..."):
                        translated_summary = translation_service.translate_text(
                            st.session_state.current_summary_text, 
                            translation_service.supported_languages[translation_lang]
                        )
                        st.info(translated_summary)
                else:
                    st.info(st.session_state.current_summary_text)

            # Download options
            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                st.download_button(
                    "⬇ Download English Summary", 
                    st.session_state.current_summary_text, 
                    file_name="summary_english.txt"
                )
            with col_dl2:
                if translation_lang != "English":
                    translated_summary = translation_service.translate_text(
                        st.session_state.current_summary_text, 
                        translation_service.supported_languages[translation_lang]
                    )
                    st.download_button(
                        f"⬇ Download {translation_lang} Summary", 
                        translated_summary, 
                        file_name=f"summary_{translation_lang}.txt"
                    )

            # User Feedback Section
            st.subheader("💬 Feedback")
            
            # Check if user already gave feedback for this summary
            existing_feedback = get_feedback_for_output("summary", st.session_state.current_summary_id)
            user_feedback_given = any(fb[3] == user[3] for fb in existing_feedback)
            
            if user_feedback_given or st.session_state.summary_feedback_given:
                st.info("✅ Thank you for your feedback!")
            else:
                st.write("How would you rate this summary?")
                
                col1, col2 = st.columns([1, 1])
                with col1:
                    if st.button("👍", key="sum_thumbs_up", use_container_width=True):
                        save_feedback(user[1], "summary", st.session_state.current_summary_id, 1, "")
                        st.session_state.summary_feedback_given = True
                        st.success("Thanks for your feedback! 👍")
                        st.rerun()
                
                with col2:
                    if st.button("👎", key="sum_thumbs_down", use_container_width=True):
                        st.session_state.show_sum_comment = True
                        st.rerun()
                
                if st.session_state.get('show_sum_comment', False):
                    comment = st.text_area("Please explain what could be improved:", key="sum_comment")
                    col1, col2 = st.columns([3, 1])
                    with col2:
                        if st.button("Submit Feedback", key="sum_submit_feedback"):
                            if comment.strip():
                                save_feedback(user[1], "summary", st.session_state.current_summary_id, 0, comment.strip())
                                st.session_state.summary_feedback_given = True
                                st.session_state.show_sum_comment = False
                                st.success("Thanks for your detailed feedback!")
                                st.rerun()
                            else:
                                st.warning("Please provide some explanation for your feedback.")

            # Readability metrics (Original vs Summary) and visualization
            if st.session_state.current_original_text:
                st.subheader("📊 Readability Metrics (Original vs Summary)")
                org_fk, org_gf, org_smog, org_avg = avg_readability_scores(st.session_state.current_original_text)
                sum_fk, sum_gf, sum_smog, sum_avg = avg_readability_scores(st.session_state.current_summary_text)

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
        
        # Initialize session state for current paraphrase
        if 'current_paraphrase_id' not in st.session_state:
            st.session_state.current_paraphrase_id = None
        if 'current_paraphrase_text' not in st.session_state:
            st.session_state.current_paraphrase_text = None
        if 'current_para_original_text' not in st.session_state:
            st.session_state.current_para_original_text = None
        if 'para_feedback_given' not in st.session_state:
            st.session_state.para_feedback_given = False
        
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
                    # Save to DB and get ID
                    paraphrase_id = save_paraphrase(user[1], text_for_para, paraphrase)
                    
                    # Store in session state
                    st.session_state.current_paraphrase_id = paraphrase_id
                    st.session_state.current_paraphrase_text = paraphrase
                    st.session_state.current_para_original_text = text_for_para
                    st.session_state.para_feedback_given = False

                st.success("✅ Paraphrase generated and saved!")

        # Display current paraphrase if exists
        if st.session_state.current_paraphrase_text:
            st.subheader("📌 Current Paraphrase")
            
            # Translation options
            st.write("**🌐 View in your preferred language:**")
            translation_lang = st.selectbox(
                "Select language for translation:",
                list(translation_service.supported_languages.keys()),
                key="para_translation_lang"
            )
            
            # Display original and translated versions
            col1, col2 = st.columns(2)
            
            with col1:
                st.write("**Original Paraphrase (English):**")
                st.success(st.session_state.current_paraphrase_text)
            
            with col2:
                st.write(f"**Translated Paraphrase ({translation_lang}):**")
                if translation_lang != "English":
                    with st.spinner("Translating..."):
                        translated_paraphrase = translation_service.translate_text(
                            st.session_state.current_paraphrase_text, 
                            translation_service.supported_languages[translation_lang]
                        )
                        st.info(translated_paraphrase)
                else:
                    st.info(st.session_state.current_paraphrase_text)

            # Download options
            col_dl1, col_dl2 = st.columns(2)
            with col_dl1:
                st.download_button(
                    "⬇ Download English Paraphrase", 
                    st.session_state.current_paraphrase_text, 
                    file_name="paraphrase_english.txt"
                )
            with col_dl2:
                if translation_lang != "English":
                    translated_paraphrase = translation_service.translate_text(
                        st.session_state.current_paraphrase_text, 
                        translation_service.supported_languages[translation_lang]
                    )
                    st.download_button(
                        f"⬇ Download {translation_lang} Paraphrase", 
                        translated_paraphrase, 
                        file_name=f"paraphrase_{translation_lang}.txt"
                    )

            # User Feedback Section
            st.subheader("💬 Feedback")
            
            # Check if user already gave feedback for this paraphrase
            existing_feedback = get_feedback_for_output("paraphrase", st.session_state.current_paraphrase_id)
            user_feedback_given = any(fb[3] == user[3] for fb in existing_feedback)
            
            if user_feedback_given or st.session_state.para_feedback_given:
                st.info("✅ Thank you for your feedback!")
            else:
                st.write("How would you rate this paraphrase?")
                
                col1, col2 = st.columns([1, 1])
                with col1:
                    if st.button("👍", key="para_thumbs_up", use_container_width=True):
                        save_feedback(user[1], "paraphrase", st.session_state.current_paraphrase_id, 1, "")
                        st.session_state.para_feedback_given = True
                        st.success("Thanks for your feedback! 👍")
                        st.rerun()
                
                with col2:
                    if st.button("👎", key="para_thumbs_down", use_container_width=True):
                        st.session_state.show_para_comment = True
                        st.rerun()
                
                if st.session_state.get('show_para_comment', False):
                    comment = st.text_area("Please explain what could be improved:", key="para_comment")
                    col1, col2 = st.columns([3, 1])
                    with col2:
                        if st.button("Submit Feedback", key="para_submit_feedback"):
                            if comment.strip():
                                save_feedback(user[1], "paraphrase", st.session_state.current_paraphrase_id, 0, comment.strip())
                                st.session_state.para_feedback_given = True
                                st.session_state.show_para_comment = False
                                st.success("Thanks for your detailed feedback!")
                                st.rerun()
                            else:
                                st.warning("Please provide some explanation for your feedback.")

            # Readability Metrics (Original vs Paraphrase) and visualization
            if st.session_state.current_para_original_text:
                st.subheader("📊 Readability Metrics (Original vs Paraphrase)")
                org_fk, org_gf, org_smog, org_avg = avg_readability_scores(st.session_state.current_para_original_text)
                par_fk, par_gf, par_smog, par_avg = avg_readability_scores(st.session_state.current_paraphrase_text)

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

        # Translation option for all saved results
        st.write("**🌐 View all results in your preferred language:**")
        translation_lang = st.selectbox(
            "Select language for translation:",
            list(translation_service.supported_languages.keys()),
            key="saved_translation_lang"
        )

        # Summaries
        summaries = get_all_summaries(user[1])
        if summaries:
            st.write("### 📝 Summaries")
            df_sum = pd.DataFrame(summaries, columns=["ID", "Original Text", "Summary", "Timestamp"])
            st.dataframe(df_sum[["Original Text", "Summary", "Timestamp"]], use_container_width=True)
            csv_sum = df_sum.to_csv(index=False)
            st.download_button("⬇ Download Summaries (CSV)", csv_sum, file_name="summaries.csv")
            
            # Show individual summaries with feedback and translation
            for i, row in df_sum.iterrows():
                with st.expander(f"Summary #{i+1} — {row['Timestamp']}"):
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**Original:**")
                        st.write(row["Original Text"][:1000] + ("..." if len(row["Original Text"])>1000 else ""))
                        st.write("**Summary (English):**")
                        st.write(row["Summary"])
                    
                    with col2:
                        if translation_lang != "English":
                            st.write(f"**Summary ({translation_lang}):**")
                            translated_summary = translation_service.translate_text(
                                row["Summary"], 
                                translation_service.supported_languages[translation_lang]
                            )
                            st.write(translated_summary)
                        
                        # Download buttons
                        st.download_button(
                            f"Download English Summary #{i+1}", 
                            row["Summary"], 
                            file_name=f"summary_{i+1}_english.txt"
                        )
                        
                        if translation_lang != "English":
                            st.download_button(
                                f"Download {translation_lang} Summary #{i+1}", 
                                translated_summary, 
                                file_name=f"summary_{i+1}_{translation_lang}.txt"
                            )
                    
                    # Show feedback for this summary
                    feedback = get_feedback_for_output("summary", row["ID"])
                    if feedback:
                        st.write("**Your Feedback:**")
                        for fb in feedback:
                            rating = "👍" if fb[0] == 1 else "👎"
                            st.write(f"{rating} - {fb[1]} - {fb[2]}")
                    else:
                        st.write("No feedback provided for this summary.")
        else:
            st.info("No summaries saved yet.")

        st.write("---")

        # Paraphrases
        paraphrases = get_all_paraphrases(user[1])
        if paraphrases:
            st.write("### 📝 Paraphrases")
            df_para = pd.DataFrame(paraphrases, columns=["ID", "Original Text", "Paraphrase", "Timestamp"])
            st.dataframe(df_para[["Original Text", "Paraphrase", "Timestamp"]], use_container_width=True)
            csv_para = df_para.to_csv(index=False)
            st.download_button("⬇ Download Paraphrases (CSV)", csv_para, file_name="paraphrases.csv")
            
            for i, row in df_para.iterrows():
                with st.expander(f"Paraphrase #{i+1} — {row['Timestamp']}"):
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.write("**Original:**")
                        st.write(row["Original Text"][:1000] + ("..." if len(row["Original Text"])>1000 else ""))
                        st.write("**Paraphrase (English):**")
                        st.write(row["Paraphrase"])
                    
                    with col2:
                        if translation_lang != "English":
                            st.write(f"**Paraphrase ({translation_lang}):**")
                            translated_paraphrase = translation_service.translate_text(
                                row["Paraphrase"], 
                                translation_service.supported_languages[translation_lang]
                            )
                            st.write(translated_paraphrase)
                        
                        # Download buttons
                        st.download_button(
                            f"Download English Paraphrase #{i+1}", 
                            row["Paraphrase"], 
                            file_name=f"paraphrase_{i+1}_english.txt"
                        )
                        
                        if translation_lang != "English":
                            st.download_button(
                                f"Download {translation_lang} Paraphrase #{i+1}", 
                                translated_paraphrase, 
                                file_name=f"paraphrase_{i+1}_{translation_lang}.txt"
                            )
                    
                    # Show feedback for this paraphrase
                    feedback = get_feedback_for_output("paraphrase", row["ID"])
                    if feedback:
                        st.write("**Your Feedback:**")
                        for fb in feedback:
                            rating = "👍" if fb[0] == 1 else "👎"
                            st.write(f"{rating} - {fb[1]} - {fb[2]}")
                    else:
                        st.write("No feedback provided for this paraphrase.")
        else:
            st.info("No paraphrases saved yet.")

# ---------------------------
# Model Training
# ---------------------------
elif choice == "🤖 Model Training":
    if "logged_in" not in st.session_state or not st.session_state.logged_in:
        st.warning("⚠️ Please login first to access model training.")
    else:
        st.title("🤖 Model Training & Evaluation")
        
        # Training Section
        st.header("🎯 Model Training")
        
        uploaded_file = st.file_uploader("Upload CSV for training (source_text & target_text)", type=["csv"])
        if uploaded_file:
            try:
                df = pd.read_csv(uploaded_file)
            except UnicodeDecodeError:
                uploaded_file.seek(0)
                df = pd.read_csv(uploaded_file, encoding='latin1')
            st.session_state.df = df
            st.success(f"✅ Uploaded {uploaded_file.name}")
            st.write(df.head())

        task = st.selectbox("Select Task for Training", ["Summarization", "Paraphrasing"])
        default_model_choice = "facebook/bart-base" if task == "Summarization" else "google/flan-t5-small"
        use_pretrained = st.checkbox("Use pretrained model (skip training)", value=True)

        if not use_pretrained and 'df' in st.session_state:
            df = st.session_state.df.head(50)  # Limit for demo
            source_col = st.selectbox("Source Column", df.columns)
            target_col = st.selectbox("Target Column", df.columns)
            epochs = st.number_input("Epochs", min_value=1, max_value=3, value=1)
            
            if st.button("Start Fast Training"):
                st.info(f"Training task: {task} on model: {default_model_choice}")
                device = "cuda" if torch.cuda.is_available() else "cpu"
                output_dir = f"./finetuned_{default_model_choice.split('/')[-1]}"
                
                if os.path.exists(output_dir):
                    shutil.rmtree(output_dir)
                
                dataset = Dataset.from_pandas(df)
                
                if "bart" in default_model_choice:
                    model = BartForConditionalGeneration.from_pretrained(default_model_choice).to(device)
                    tokenizer = BartTokenizer.from_pretrained(default_model_choice)
                else:
                    model = T5ForConditionalGeneration.from_pretrained(default_model_choice).to(device)
                    tokenizer = T5Tokenizer.from_pretrained(default_model_choice)

                def tokenize(batch):
                    inputs = tokenizer(batch[source_col], truncation=True, padding="max_length", max_length=128)
                    labels = tokenizer(batch[target_col], truncation=True, padding="max_length", max_length=128)
                    inputs["labels"] = labels["input_ids"]
                    return inputs

                tokenized_dataset = dataset.map(tokenize, batched=True)
                training_args = TrainingArguments(
                    output_dir=output_dir,
                    num_train_epochs=epochs,
                    per_device_train_batch_size=1,
                    logging_steps=1,
                    save_strategy="no",
                    learning_rate=5e-5
                )

                step = {"count": 0}
                total_steps = len(tokenized_dataset) * epochs
                progress_bar = st.progress(0)
                status_text = st.empty()

                class StreamlitTrainer(Trainer):
                    def log(self, logs, *args, **kwargs):
                        super().log(logs, *args, **kwargs)
                        step["count"] += 1
                        progress = min(int(step["count"] / total_steps * 100), 100)
                        progress_bar.progress(progress)
                        if "loss" in logs:
                            status_text.text(f"Step {step['count']}/{total_steps}, Loss: {logs['loss']:.4f}")

                trainer = StreamlitTrainer(model=model, args=training_args, train_dataset=tokenized_dataset)
                st.info("Training...")
                trainer.train()
                st.success("✅ Training completed!")
                trainer.save_model(output_dir)
                st.session_state["finetuned_model_path"] = output_dir

        # Evaluation Section
        st.header("🔍 Model Evaluation")
        
        eval_model_choice = st.selectbox(
            "Choose Model for Evaluation",
            ["facebook/bart-base", "google/flan-t5-small", "google/pegasus-xsum"]
        )
        
        eval_task = st.selectbox("Choose Task for Evaluation", ["Summarization", "Paraphrasing"])
        eval_file = st.file_uploader("Upload CSV, TXT, or PDF for evaluation", 
                                   type=["csv", "txt", "pdf"], key="eval_file")

        if eval_file:
            eval_df = None
            if eval_file.name.endswith(".csv"):
                eval_df = pd.read_csv(eval_file)
            elif eval_file.name.endswith(".txt"):
                text = eval_file.read().decode("utf-8")
                eval_df = pd.DataFrame({"Input": [text]})
            elif eval_file.name.endswith(".pdf"):
                import fitz
                pdf_bytes = eval_file.read()
                with open("temp.pdf", "wb") as f:
                    f.write(pdf_bytes)
                doc = fitz.open("temp.pdf")
                all_text = [page.get_text("text").strip() for page in doc if page.get_text("text").strip()]
                text = "\n".join(all_text)
                eval_df = pd.DataFrame({"Input": [text]})
                st.success(f"✅ Extracted {len(all_text)} pages from PDF")

            if eval_df is not None:
                st.write("Preview (first 1000 chars):")
                preview_text = eval_df.iloc[0]["Input"][:1000] + "..." if len(eval_df.iloc[0]["Input"]) > 1000 else eval_df.iloc[0]["Input"]
                st.text(preview_text)

                if st.button("Run Evaluation"):
                    device = "cuda" if torch.cuda.is_available() else "cpu"
                    model_path = eval_model_choice

                    # Load Model
                    try:
                        if "bart" in model_path.lower():
                            tokenizer = BartTokenizer.from_pretrained(model_path)
                            model = BartForConditionalGeneration.from_pretrained(model_path).to(device)
                            max_input_len = 1024
                        elif "pegasus" in model_path.lower():
                            tokenizer = PegasusTokenizer.from_pretrained(model_path)
                            model = PegasusForConditionalGeneration.from_pretrained(model_path).to(device)
                            max_input_len = 512
                        else:
                            tokenizer = T5Tokenizer.from_pretrained(model_path)
                            model = T5ForConditionalGeneration.from_pretrained(model_path).to(device)
                            max_input_len = 512
                    except Exception as e:
                        st.error(f"❌ Failed to load model: {e}")
                        st.stop()

                    # Generate output
                    input_text = clean_text(eval_df.iloc[0]["Input"])
                    reference_text = eval_df.iloc[0][1] if eval_df.shape[1] > 1 else ""

                    prompt = f"Paraphrase this document in a new way: {input_text}" if eval_task == "Paraphrasing" else f"Summarize this document: {input_text}"
                    
                    inputs = tokenizer(prompt, return_tensors="pt", truncation=True, max_length=max_input_len).to(device)
                    out = model.generate(**inputs, max_length=512, min_length=50, num_beams=4, early_stopping=True, repetition_penalty=1.2)
                    generated_text = clean_text(tokenizer.decode(out[0], skip_special_tokens=True))

                    # Evaluate
                    metrics = evaluate_model_output(input_text, generated_text, reference_text)
                    
                    # Display results with translation option
                    st.subheader("🌐 Generated Output with Translation")
                    translation_lang = st.selectbox(
                        "View output in:",
                        list(translation_service.supported_languages.keys()),
                        key="eval_translation_lang"
                    )
                    
                    col1, col2, col3 = st.columns(3)
                    with col1:
                        st.write("**Input Text**")
                        st.write(input_text[:1500] + "..." if len(input_text) > 1500 else input_text)
                    with col2:
                        st.write("**Generated Text (English)**")
                        st.write(generated_text[:1500] + "..." if len(generated_text) > 1500 else generated_text)
                        
                        if translation_lang != "English":
                            st.write(f"**Generated Text ({translation_lang})**")
                            translated_output = translation_service.translate_text(
                                generated_text, 
                                translation_service.supported_languages[translation_lang]
                            )
                            st.write(translated_output)
                    with col3:
                        st.write("**Reference Text**")
                        st.write(reference_text if reference_text else "-")
                    
                    st.caption(f"Semantic Similarity: {round(metrics.get('similarity', 0) * 100, 1)}%")

                    # Display metrics
                    if metrics:
                        col1, col2, col3, col4, col5 = st.columns(5)
                        col1.metric("Readability Δ", f"{metrics.get('readability_delta', 0):.2f}")
                        col2.metric("Similarity", f"{metrics.get('similarity', 0):.2f}")
                        col3.metric("Fact Preservation", f"{metrics.get('fact_preservation', 0)}%")
                        col4.metric("Coherence", f"{metrics.get('coherence', 0):.2f}")
                        col5.metric("Fluency", f"{metrics.get('fluency', 0):.2f}")

                        if reference_text.strip():
                            st.markdown("### 🔹 BLEU & ROUGE Scores")
                            col6, col7, col8, col9, col10, col11 = st.columns(6)
                            col6.metric("BLEU-1", f"{metrics.get('bleu1', 0):.2f}")
                            col7.metric("BLEU-2", f"{metrics.get('bleu2', 0):.2f}")
                            col8.metric("BLEU-4", f"{metrics.get('bleu4', 0):.2f}")
                            col9.metric("ROUGE-1", f"{metrics.get('rouge1', 0):.2f}")
                            col10.metric("ROUGE-2", f"{metrics.get('rouge2', 0):.2f}")
                            col11.metric("ROUGE-L", f"{metrics.get('rougel', 0):.2f}")

                        # Charts
                        metrics_radar = {
                            "Readability Δ": max(-1, min(1, metrics.get('readability_delta', 0) / 100)),
                            "Similarity": metrics.get('similarity', 0),
                            "Fact Preservation": metrics.get('fact_preservation', 0) / 100,
                            "Coherence": metrics.get('coherence', 0),
                            "Fluency": metrics.get('fluency', 0)
                        }
                        
                        labels = list(metrics_radar.keys())
                        values = list(metrics_radar.values())
                        values += values[:1]
                        
                        angles = np.linspace(0, 2 * np.pi, len(labels), endpoint=False).tolist()
                        angles += angles[:1]
                        
                        fig, ax = plt.subplots(figsize=(4, 4), subplot_kw=dict(polar=True))
                        ax.plot(angles, values, "o-", linewidth=2)
                        ax.fill(angles, values, alpha=0.25)
                        ax.set_thetagrids(np.degrees(angles[:-1]), labels)
                        ax.set_title("Radar Chart: Evaluation Metrics")
                        st.pyplot(fig)
                        
                        fig2, ax2 = plt.subplots()
                        ax2.bar(["Input Readability", "Generated Readability"], 
                               [metrics.get('readability_ref', 0), metrics.get('readability_gen', 0)], 
                               color=["skyblue", "lightgreen"])
                        ax2.set_ylabel("Flesch Reading Ease")
                        ax2.set_title("Readability Comparison")
                        st.pyplot(fig2)

# ---------------------------
# Admin Dashboard
# ---------------------------
elif choice == "👨‍💼 Admin Dashboard":
    if "logged_in" not in st.session_state or not st.session_state.logged_in:
        st.warning("⚠️ Please login first to access the admin dashboard.")
    elif not is_admin(st.session_state.user[1]):
        st.error("❌ Access denied. Admin privileges required.")
    else:
        st.title("👨‍💼 Admin Dashboard")
        
        # Stats Overview
        st.subheader("📊 Usage Statistics")
        stats = get_user_stats()
        
        col1, col2, col3 = st.columns(3)
        with col1:
            st.metric("Total Users", stats["total_users"])
            st.metric("Users with Summaries", stats["summary_users"])
        with col2:
            st.metric("Total Summaries", stats["total_summaries"])
            st.metric("Total Paraphrases", stats["total_paraphrases"])
        with col3:
            st.metric("Users with Paraphrases", stats["paraphrase_users"])
            st.metric("Total Feedback", stats["total_feedback"])
        
        # Debug Info (can be removed later)
        if st.checkbox("Show Debug Info"):
            st.subheader("🔧 Debug Information")
            debug_info = debug_feedback()
            st.write(f"Feedback table exists: {debug_info['table_exists']}")
            st.write(f"Total feedback entries: {debug_info['total_feedback']}")
            st.write("Sample feedback data:")
            st.write(debug_info['sample_data'])
            
            # Also show recent summaries and paraphrases with their IDs
            st.write("Recent Summaries (with IDs):")
            recent_summaries = get_all_summaries_admin()[:3]
            for summary in recent_summaries:
                st.write(f"ID: {summary[0]}, User: {summary[1]}")
            
            st.write("Recent Paraphrases (with IDs):")
            recent_paraphrases = get_all_paraphrases_admin()[:3]
            for paraphrase in recent_paraphrases:
                st.write(f"ID: {paraphrase[0]}, User: {paraphrase[1]}")
        
        # All Feedback Raw Data
        if st.checkbox("Show Raw Feedback Data"):
            st.subheader("📋 Raw Feedback Data")
            all_feedback = get_all_feedback_debug()
            if all_feedback:
                df_raw = pd.DataFrame(all_feedback, columns=["ID", "Email", "Type", "Output ID", "Rating", "Comment", "Timestamp"])
                st.dataframe(df_raw)
                
                # Add delete option for individual feedback
                st.subheader("🗑️ Delete Feedback")
                feedback_id_to_delete = st.number_input("Enter Feedback ID to delete:", min_value=1, step=1)
                if st.button("Delete Feedback Entry"):
                    if delete_feedback(feedback_id_to_delete):
                        st.success(f"Feedback #{feedback_id_to_delete} deleted successfully!")
                        st.rerun()
                    else:
                        st.error("Failed to delete feedback.")
            else:
                st.info("No feedback data found in database.")
        
        # All Summaries
        st.subheader("📝 All Generated Summaries")
        summaries = get_all_summaries_admin()
        if summaries:
            df_sum = pd.DataFrame(summaries, columns=["ID", "Email", "Name", "Original Text", "Summary", "Timestamp"])
            for i, row in df_sum.iterrows():
                with st.expander(f"Summary #{row['ID']} by {row['Name']} ({row['Email']}) - {row['Timestamp']}"):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write("**Original Text:**")
                        st.text_area(f"Original_{row['ID']}", row["Original Text"], height=150, key=f"orig_sum_{row['ID']}")
                    with col2:
                        st.write("**Summary:**")
                        new_summary = st.text_area(f"Summary_{row['ID']}", row["Summary"], height=150, key=f"sum_{row['ID']}")
                    
                    # Update and Delete buttons in a row
                    col_update, col_delete = st.columns(2)
                    with col_update:
                        if st.button(f"Update Summary #{row['ID']}", key=f"update_sum_{row['ID']}"):
                            update_summary(row["ID"], new_summary)
                            st.success("Summary updated successfully!")
                            st.rerun()
                    
                    with col_delete:
                        if st.button(f"🗑️ Delete Summary #{row['ID']}", key=f"delete_sum_{row['ID']}"):
                            if delete_summary(row["ID"]):
                                st.success(f"Summary #{row['ID']} deleted successfully!")
                                st.rerun()
                            else:
                                st.error("Failed to delete summary.")
                    
                    # Show feedback for this summary
                    feedback = get_feedback_for_output("summary", row["ID"])
                    if feedback:
                        st.write("**Feedback:**")
                        for fb in feedback:
                            rating = "👍" if fb[0] == 1 else "👎"
                            st.write(f"{fb[3]} ({rating}): {fb[1]} - {fb[2]}")
                    else:
                        st.write("No feedback for this summary.")
        else:
            st.info("No summaries found.")
        
        # All Paraphrases
        st.subheader("📝 All Generated Paraphrases")
        paraphrases = get_all_paraphrases_admin()
        if paraphrases:
            df_para = pd.DataFrame(paraphrases, columns=["ID", "Email", "Name", "Original Text", "Paraphrase", "Timestamp"])
            for i, row in df_para.iterrows():
                with st.expander(f"Paraphrase #{row['ID']} by {row['Name']} ({row['Email']}) - {row['Timestamp']}"):
                    col1, col2 = st.columns(2)
                    with col1:
                        st.write("**Original Text:**")
                        st.text_area(f"Original_{row['ID']}", row["Original Text"], height=150, key=f"orig_para_{row['ID']}")
                    with col2:
                        st.write("**Paraphrase:**")
                        new_paraphrase = st.text_area(f"Paraphrase_{row['ID']}", row["Paraphrase"], height=150, key=f"para_{row['ID']}")
                    
                    # Update and Delete buttons in a row
                    col_update, col_delete = st.columns(2)
                    with col_update:
                        if st.button(f"Update Paraphrase #{row['ID']}", key=f"update_para_{row['ID']}"):
                            update_paraphrase(row["ID"], new_paraphrase)
                            st.success("Paraphrase updated successfully!")
                            st.rerun()
                    
                    with col_delete:
                        if st.button(f"🗑️ Delete Paraphrase #{row['ID']}", key=f"delete_para_{row['ID']}"):
                            if delete_paraphrase(row["ID"]):
                                st.success(f"Paraphrase #{row['ID']} deleted successfully!")
                                st.rerun()
                            else:
                                st.error("Failed to delete paraphrase.")
                    
                    # Show feedback for this paraphrase
                    feedback = get_feedback_for_output("paraphrase", row["ID"])
                    if feedback:
                        st.write("**Feedback:**")
                        for fb in feedback:
                            rating = "👍" if fb[0] == 1 else "👎"
                            st.write(f"{fb[3]} ({rating}): {fb[1]} - {fb[2]}")
                    else:
                        st.write("No feedback for this paraphrase.")
        else:
            st.info("No paraphrases found.")
        
        # All Feedback
        st.subheader("💬 All User Feedback")
        feedbacks = get_all_feedback()
        if feedbacks:
            df_fb = pd.DataFrame(feedbacks, columns=["ID", "Email", "Name", "Type", "Output ID", "Rating", "Comment", "Timestamp"])
            st.dataframe(df_fb, use_container_width=True)
            
            # Feedback analysis
            positive_fb = len(df_fb[df_fb["Rating"] == 1])
            negative_fb = len(df_fb[df_fb["Rating"] == 0])
            
            col1, col2 = st.columns(2)
            with col1:
                st.metric("Positive Feedback (👍)", positive_fb)
            with col2:
                st.metric("Negative Feedback (👎)", negative_fb)
        else:
            st.info("No feedback found.")