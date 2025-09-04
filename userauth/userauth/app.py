import streamlit as st
import sqlite3
import hashlib
import os
from docx import Document
import fitz  # PyMuPDF
import matplotlib.pyplot as plt
from textstat import flesch_reading_ease, gunning_fog, smog_index

# ---------------------------
# Database Setup
# ---------------------------
conn = sqlite3.connect("users.db", check_same_thread=False)
c = conn.cursor()
c.execute("""CREATE TABLE IF NOT EXISTS users (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    email TEXT UNIQUE,
    password TEXT,
    name TEXT,
    age_group TEXT,
    language TEXT
)""")
conn.commit()

# ---------------------------
# Helpers
# ---------------------------
def make_hash(password):
    return hashlib.sha256(password.encode()).hexdigest()

def verify_hash(password, hashed):
    return make_hash(password) == hashed

def register_user(email, password, name, age_group, language):
    try:
        c.execute("INSERT INTO users (email, password, name, age_group, language) VALUES (?,?,?,?,?)",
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

def extract_text(uploaded_file):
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

# ---------------------------
# Streamlit App
# ---------------------------
st.set_page_config(page_title="Text Analysis Tool", layout="wide")

menu = ["Home", "Register", "Login", "Upload"]
choice = st.sidebar.radio("Navigation", menu)

# ---------------------------
# Home
# ---------------------------
if choice == "Home":
    st.title("📘 Text Analysis Tool")
    st.write("Welcome! Please register or login to continue.")

# ---------------------------
# Register
# ---------------------------
elif choice == "Register":
    st.subheader("📝 Create New Account")
    email = st.text_input("Email")
    password = st.text_input("Password", type="password")
    name = st.text_input("Full Name")
    age_group = st.selectbox("Age Group", ["18-25", "26-35", "36-50", "50+"])
    language = st.radio("Language Preference", ["English", "தமிழ்", "हिंदी"])

    if st.button("Register"):
        if register_user(email, password, name, age_group, language):
            st.success("✅ Registration Successful! Please login.")
        else:
            st.error("❌ Email already exists!")

# ---------------------------
# Login & Profile Management
# ---------------------------
elif choice == "Login":
    st.subheader("🔑 User Login")

    if "logged_in" not in st.session_state:
        st.session_state.logged_in = False
        st.session_state.user = None

    if not st.session_state.logged_in:
        email = st.text_input("Email")
        password = st.text_input("Password", type="password")
        if st.button("Login"):
            user = login_user(email, password)
            if user:
                st.session_state.logged_in = True
                st.session_state.user = user
                st.success(f"✅ Welcome {user[3]} ({user[1]})")
            else:
                st.error("❌ Invalid Email or Password")

    if st.session_state.logged_in and st.session_state.user:
        user = st.session_state.user
        st.success(f"✅ Welcome {user[3]} ({user[1]})")

        # Profile Management
        st.subheader("👤 Profile Management")
        new_name = st.text_input("Name", value=user[3])
        new_age_group = st.selectbox("Age Group", ["18-25", "26-35", "36-50", "50+"],
                                     index=["18-25", "26-35", "36-50", "50+"].index(user[4]))
        new_language = st.radio("Language Preference", ["English", "தமிழ்", "हिंदी"],
                                index=["English", "தமிழ்", "हिंदी"].index(user[5]))

        if st.button("Save Profile"):
            update_profile(user[1], new_name, new_age_group, new_language)
            st.success("✅ Profile updated successfully!")

        if st.button("Logout"):
            st.session_state.logged_in = False
            st.session_state.user = None
            st.success("👋 You have been logged out.")

# ---------------------------
# Upload & Analysis
# ---------------------------
elif choice == "Upload":
    st.subheader("📄 Upload Document for Analysis")

    if "logged_in" not in st.session_state or not st.session_state.logged_in:
        st.warning("⚠️ Please login first to upload files.")
    else:
        uploaded_file = st.file_uploader("Upload a document", type=["txt", "pdf", "docx"])

        if uploaded_file is not None:
            text = extract_text(uploaded_file)

            if not text.strip():
                st.error("⚠️ Could not extract text from file. Please try another file.")
            else:
                st.text_area("Uploaded Text", text, height=200)

                # Readability Metrics
                fk_score = flesch_reading_ease(text)
                gf_score = gunning_fog(text)
                smog_score = smog_index(text)

                col1, col2, col3 = st.columns(3)
                col1.metric("Flesch-Kincaid", f"{fk_score:.1f}")
                col2.metric("Gunning Fog", f"{gf_score:.1f}")
                col3.metric("SMOG Index", f"{smog_score:.1f}")

                # Visualization
                st.subheader("📊 Readability Distribution")
                categories = ["Flesch-Kincaid", "Gunning Fog", "SMOG Index"]
                values = [fk_score, gf_score, smog_score]

                fig, ax = plt.subplots()
                ax.bar(categories, values, color=["green", "yellow", "red"])
                ax.set_ylabel("Score")
                st.pyplot(fig)

                # Simple Text Summary
                st.subheader("📝 AI Summary")
                sentences = text.split(".")
                summary = ". ".join(sentences[:3]) + "..." if len(sentences) > 3 else text
                st.info(summary)
