import os
import shutil
import json
import logging
import requests  # For HF if needed
from flask import Flask, request, jsonify, render_template, redirect, url_for, flash, session
from werkzeug.utils import secure_filename
from dotenv import load_dotenv
from flask_sqlalchemy import SQLAlchemy
from werkzeug.security import generate_password_hash, check_password_hash
from config import Config
import re
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.document_loaders import PyPDFLoader, TextLoader, DirectoryLoader
from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from openai import OpenAI, RateLimitError
from pinecone import Pinecone, ServerlessSpec
from datetime import datetime, timedelta, UTC  # For time-based grouping (added UTC)
import time
from typing import Dict, List, Any

# -------------------- Load env + config --------------------
load_dotenv()

OPENAI_API_KEY = os.getenv("OPENAI_API_KEY", "")
HUGGINGFACE_TOKEN = os.getenv("HUGGINGFACE_TOKEN", "")
HUGGINGFACE_MODEL = os.getenv("HUGGINGFACE_MODEL", "sentence-transformers/all-MiniLM-L6-v2")

PINECONE_API_KEY = os.getenv("PINECONE_API_KEY", "")
PINECONE_INDEX_NAME = os.getenv("PINECONE_INDEX_NAME", "edtech-docs")

# -------------------- Flask + DB (Postgres for Render) --------------------
app = Flask(__name__, static_folder="static", template_folder="templates")
UPLOAD_FOLDER = os.path.join(os.getcwd(), 'uploads')
app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 32 * 1024 * 1024  # 32 MB
app.secret_key = os.getenv('SECRET_KEY', Config.SECRET_KEY)  # Use your config's SECRET_KEY

# DB URI: MySQL default (your XAMPP setup); override with DATABASE_URL for cloud
if os.getenv('DATABASE_URL'):
    # Cloud: Parse Postgres URL (e.g., from Render)
    uri = os.getenv('DATABASE_URL').replace("postgres://", "postgresql://")
    app.config['SQLALCHEMY_DATABASE_URI'] = uri
else:
    # Local: MySQL via your config.py
    app.config['SQLALCHEMY_DATABASE_URI'] = (
        f"mysql+pymysql://{Config.MYSQL_USER}:{Config.MYSQL_PASSWORD}@"
        f"{Config.MYSQL_HOST}:{Config.MYSQL_PORT}/{Config.MYSQL_DB}"
    )
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False
db = SQLAlchemy(app)

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

# -------------------- API clients --------------------
if not OPENAI_API_KEY:
    logger.warning("OPENAI_API_KEY not set; OpenAI endpoints will fail.")
client = OpenAI(api_key=OPENAI_API_KEY) if OPENAI_API_KEY else None

if not HUGGINGFACE_TOKEN:
    logger.warning("HUGGINGFACE_TOKEN not set; HF inference may fail where used.")

if not PINECONE_API_KEY:
    logger.warning("PINECONE_API_KEY not set; Pinecone features will fail.")
pc = Pinecone(api_key=PINECONE_API_KEY) if PINECONE_API_KEY else None
pinecone_index = None
if pc:
    try:
        existing = pc.list_indexes().names()
        if PINECONE_INDEX_NAME not in existing:
            pc.create_index(
                name=PINECONE_INDEX_NAME,
                dimension=768,  # matches all-MiniLM-L6-v2
                metric='cosine',
                spec=ServerlessSpec(cloud='aws', region='us-east-1')
            )
            logger.info("Created Pinecone index: %s", PINECONE_INDEX_NAME)
        pinecone_index = pc.Index(PINECONE_INDEX_NAME)
        logger.info("Connected to Pinecone index: %s", PINECONE_INDEX_NAME)
    except Exception as e:
        logger.exception("Failed to initialize Pinecone client/index: %s", e)
        pinecone_index = None

# -------------------- Global state --------------------
VECTOR_STORE = False  # True once vectors are uploaded
ROADMAP_DATA = {}
WEBSITE_INFO = {}

# -------------------- DB models --------------------
class User(db.Model):
    __tablename__ = 'users'
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(100), unique=True, nullable=False)
    password = db.Column(db.String(255), nullable=False)

class ChatSession(db.Model):
    __tablename__ = 'chat_sessions'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    title = db.Column(db.String(100), default="Untitled Chat")
    pinned = db.Column(db.Boolean, default=False)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(UTC))
    last_updated = db.Column(db.DateTime, default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC))

class ChatMessage(db.Model):
    __tablename__ = 'chat_messages'
    id = db.Column(db.Integer, primary_key=True)
    session_id = db.Column(db.Integer, db.ForeignKey('chat_sessions.id'), nullable=False)
    content = db.Column(db.Text, nullable=False)
    is_user = db.Column(db.Boolean, default=True)
    timestamp = db.Column(db.DateTime, default=lambda: datetime.now(UTC))

# NEW MODELS FOR ROADMAP HISTORY
class RoadmapHistory(db.Model):
    __tablename__ = 'roadmap_history'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    title = db.Column(db.String(200), nullable=False)
    subject = db.Column(db.String(100), nullable=False)
    weeks = db.Column(db.Integer, nullable=False)
    skill_level = db.Column(db.String(50), nullable=False)
    learning_style = db.Column(db.String(50), nullable=False)
    time_commitment = db.Column(db.String(50), nullable=False)
    focus_areas = db.Column(db.Text)  # JSON string
    roadmap_data = db.Column(db.Text, nullable=False)  # JSON string of the full roadmap
    progress_data = db.Column(db.Text)  # JSON string of completed weeks
    is_public = db.Column(db.Boolean, default=False)
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(UTC))
    updated_at = db.Column(db.DateTime, default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC))
    
    # Relationship
    user = db.relationship('User', backref='roadmaps')

class RoadmapProgress(db.Model):
    __tablename__ = 'roadmap_progress'
    id = db.Column(db.Integer, primary_key=True)
    roadmap_id = db.Column(db.Integer, db.ForeignKey('roadmap_history.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    week_number = db.Column(db.Integer, nullable=False)
    completed = db.Column(db.Boolean, default=False)
    completed_at = db.Column(db.DateTime)
    notes = db.Column(db.Text)
    
    # Unique constraint to prevent duplicate progress entries
    __table_args__ = (db.UniqueConstraint('roadmap_id', 'user_id', 'week_number', name='unique_progress_entry'),)

# NEW MODELS FOR FLASHCARD HISTORY
class FlashcardSet(db.Model):
    __tablename__ = 'flashcard_sets'
    id = db.Column(db.Integer, primary_key=True)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    title = db.Column(db.String(200), nullable=False)
    content = db.Column(db.Text)  # Original content used to generate flashcards
    flashcards_data = db.Column(db.Text, nullable=False)  # JSON string of flashcards
    mastered_cards = db.Column(db.Text)  # JSON array of mastered card indices
    study_sessions = db.Column(db.Integer, default=0)
    total_study_time = db.Column(db.Integer, default=0)  # in minutes
    created_at = db.Column(db.DateTime, default=lambda: datetime.now(UTC))
    updated_at = db.Column(db.DateTime, default=lambda: datetime.now(UTC), onupdate=lambda: datetime.now(UTC))
    
    # Relationship
    user = db.relationship('User', backref='flashcard_sets')

class FlashcardProgress(db.Model):
    __tablename__ = 'flashcard_progress'
    id = db.Column(db.Integer, primary_key=True)
    flashcard_set_id = db.Column(db.Integer, db.ForeignKey('flashcard_sets.id'), nullable=False)
    user_id = db.Column(db.Integer, db.ForeignKey('users.id'), nullable=False)
    card_index = db.Column(db.Integer, nullable=False)
    mastered = db.Column(db.Boolean, default=False)
    last_reviewed = db.Column(db.DateTime)
    review_count = db.Column(db.Integer, default=0)
    
    # Unique constraint
    __table_args__ = (db.UniqueConstraint('flashcard_set_id', 'user_id', 'card_index', name='unique_flashcard_progress'),)

# -------------------- Helpers --------------------
def load_roadmap_data():
    global ROADMAP_DATA
    try:
        with open('roadmaps.json', 'r') as f:
            ROADMAP_DATA = json.load(f)
        logger.info("Loaded roadmaps.json")
    except FileNotFoundError:
        logger.warning("roadmaps.json not found; using empty.")
        ROADMAP_DATA = {}
    except Exception as e:
        logger.exception("Error loading roadmaps.json: %s", e)
        ROADMAP_DATA = {}

def load_website_info():
    global WEBSITE_INFO
    try:
        with open('website_info.json', 'r', encoding='utf-8') as f:
            WEBSITE_INFO = json.load(f)
        logger.info("Loaded website_info.json")
        return True
    except Exception as e:
        logger.warning("website_info.json missing or invalid: %s", e)
        WEBSITE_INFO = {}
        return False

def safe_truncate(text: str, max_chars: int):
    if not text:
        return text
    if len(text) <= max_chars:
        return text
    truncated = text[:max_chars]
    last_period = max(truncated.rfind('.'), truncated.rfind('\n'))
    if last_period > int(max_chars * 0.5):
        return truncated[:last_period + 1]
    return truncated

def extract_json_from_text(text: str):
    try:
        return json.loads(text)
    except Exception:
        # attempt to locate JSON substring
        idx_array = text.find('[')
        idx_obj = text.find('{')
        start_idx = -1
        if idx_array != -1 and (idx_array < idx_obj or idx_obj == -1):
            start_idx = idx_array
        elif idx_obj != -1:
            start_idx = idx_obj
        if start_idx == -1:
            return None
        candidate = text[start_idx:]
        for _ in range(3):
            try:
                return json.loads(candidate)
            except Exception:
                candidate = candidate[:-1]
        return None

# Group sessions by time (like Grok), with Pinned as first group
def group_sessions_by_time(sessions):
    pinned = [s for s in sessions if s.pinned]
    unpinned = [s for s in sessions if not s.pinned]
    today = datetime.now(UTC).date()
    yesterday = today - timedelta(days=1)
    week_ago = today - timedelta(days=7)
    groups = {'Pinned': pinned}  # Always include, even if empty (but skip in render)
    if unpinned:
        time_groups = {'Today': [], 'Yesterday': [], 'This Week': [], 'Earlier': []}
        for s in unpinned:
            update_date = s.last_updated.date()
            if update_date == today:
                time_groups['Today'].append(s)
            elif update_date == yesterday:
                time_groups['Yesterday'].append(s)
            elif week_ago <= update_date < today:
                time_groups['This Week'].append(s)
            else:
                time_groups['Earlier'].append(s)
        groups.update(time_groups)
    return groups

# -------------------- Embeddings model --------------------
try:
    embeddings_model = HuggingFaceEmbeddings(model_name=HUGGINGFACE_MODEL)
    logger.info("Initialized HuggingFace embeddings: %s", HUGGINGFACE_MODEL)
except Exception as e:
    logger.exception("Failed to initialize embeddings model: %s", e)
    embeddings_model = None

# -------------------- Pinecone upsert / retrieval --------------------
def build_vector_store(folder_path, user_id=None):
    """Split PDFs/TXTs from folder_path, embed chunks and upsert to Pinecone. Returns True/False."""
    global VECTOR_STORE, pinecone_index, embeddings_model

    if pinecone_index is None:
        logger.error("Pinecone index not initialized.")
        return False
    if embeddings_model is None:
        logger.error("Embeddings model not initialized.")
        return False

    if not os.path.isdir(folder_path) or not os.listdir(folder_path):
        logger.warning("No files found in %s", folder_path)
        VECTOR_STORE = False
        return False

    try:
        # Custom loader for mixed PDF/TXT (replaces DirectoryLoader)
        docs = []
        for filename in os.listdir(folder_path):
            file_path = os.path.join(folder_path, filename)
            if filename.lower().endswith('.pdf'):
                loader = PyPDFLoader(file_path)
            elif filename.lower().endswith('.txt'):
                loader = TextLoader(file_path, encoding='utf-8')
            else:
                logger.warning("Skipping unsupported file: %s", filename)
                continue
            docs.extend(loader.load())
            logger.info("Loaded %d pages from %s", len(loader.load()), filename)

        if not docs:
            logger.info("No docs loaded from files in %s", folder_path)
            VECTOR_STORE = False
            return False

        splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
        chunks = splitter.split_documents(docs)

        to_upsert = []
        for i, chunk in enumerate(chunks):
            text = chunk.page_content
            metadata = chunk.metadata.copy() if isinstance(chunk.metadata, dict) else {}
            metadata['text'] = text
            metadata['source'] = metadata.get('source', f'doc_{i}')
            prefix = f"user{user_id}_" if user_id else ""
            doc_id = f"{prefix}{metadata['source']}_{i}"
            vector = embeddings_model.embed_query(text)
            to_upsert.append((doc_id, vector, metadata))

        batch = 50
        for i in range(0, len(to_upsert), batch):
            pinecone_index.upsert(to_upsert[i:i+batch])

        VECTOR_STORE = True
        logger.info("Upserted %d chunks to Pinecone.", len(chunks))
        return True
    except Exception as e:
        VECTOR_STORE = False
        logger.exception("Error building vector store: %s", e)
        return False

def retrieve_context(query, k=5):
    """Return concatenated top-k chunk texts for query."""
    if not VECTOR_STORE or pinecone_index is None or embeddings_model is None:
        return None  # Changed: Return None if no store
    try:
        qvec = embeddings_model.embed_query(query)
        res = pinecone_index.query(vector=qvec, top_k=k, include_metadata=True)
        matches = res.get('matches', []) if isinstance(res, dict) else getattr(res, 'matches', [])
        contexts = []
        for m in matches:
            md = m.get('metadata', {}) if isinstance(m, dict) else {}
            text = md.get('text') or md.get('page_content') or ''
            contexts.append(text)
        return "\n\n".join(contexts)
    except Exception as e:
        logger.exception("Pinecone query error: %s", e)
        return None

# -------------------- Routes --------------------
@app.route('/')
def index():
    return render_template('index.html')

@app.route('/signup', methods=['GET', 'POST'])
def signup():
    msg = ''
    if request.method == 'POST':
        name      = request.form.get('name', '').strip()
        email     = request.form.get('email', '').strip()
        password  = request.form.get('password', '')
        confirm   = request.form.get('confirmPassword', '')

        # ---------- 1. Basic presence ----------
        if not all([name, email, password, confirm]):
            msg = 'Please fill out all fields.'
        # ---------- 2. Name ----------
        elif not re.fullmatch(r"[A-Za-z\s]{6,}", name):
            msg = 'Name must be at least 6 characters and contain only letters and spaces.'
        # ---------- 3. Email ----------
        elif not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email):
            msg = 'Please enter a valid email address.'
        # ---------- 4. Email uniqueness ----------
        elif User.query.filter_by(email=email).first():
            msg = 'An account with this email already exists.'
        # ---------- 5. Password strength ----------
        elif (len(password) < 8 or
              not re.search(r'[A-Z]', password) or
              not re.search(r'[0-9]', password) or
              not re.search(r'[!@#$%^&*(),.?":{}|<>]', password)):
            msg = ('Password must be at least 8 characters and contain '
                   '1 uppercase letter, 1 number and 1 special character.')
        # ---------- 6. Confirm password ----------
        elif password != confirm:
            msg = 'Passwords do not match.'
        # ---------- 7. All good ----------
        else:
            hashed = generate_password_hash(password)
            new_user = User(name=name, email=email, password=hashed)
            db.session.add(new_user)
            db.session.commit()
            flash('Account created! Please log in.', 'success')
            return redirect(url_for('login'))

    return render_template('signup.html', msg=msg)

@app.route('/login', methods=['GET', 'POST'])
def login():
    msg = ''
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')

        if not email or not password:
            msg = 'Email and password are required.'
        elif not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email):
            msg = 'Please enter a valid email address.'
        else:
            user = User.query.filter_by(email=email).first()
            if user and check_password_hash(user.password, password):
                session['loggedin'] = True
                session['id'] = user.id
                session['email'] = user.email
                session['name'] = user.name
                flash('Welcome back!', 'success')
                return redirect(url_for('dashboard'))
            else:
                msg = 'Incorrect email or password.'
    return render_template('login.html', msg=msg)

@app.route('/dashboard')
def dashboard():
    if 'loggedin' in session:
        return render_template('dashboard.html', email=session.get('email'))
    flash('Please log in first.', 'warning')
    return redirect(url_for('login'))

@app.route('/logout')
def logout():
    session.clear()
    flash('Logged out.', 'info')
    return redirect(url_for('index'))

# Keep the AI Chat page route name as AI_Chat to match templates
@app.route('/AI_Chat')
def AI_Chat():
    if 'loggedin' not in session:
        flash('Login required for chat history.', 'warning')
        # Still allow chat, but no history
    rag_ready = VECTOR_STORE
    return render_template('AI_Chat.html', rag_ready=rag_ready)

@app.route('/roadmap_page')
def roadmap_page():
    subjects = list(ROADMAP_DATA.keys())
    return render_template('roadmap.html', subjects=subjects)

# Forgot / reset
@app.route('/forgot_password', methods=['GET', 'POST'])
def forgot_password():
    msg = ''
    if request.method == 'POST':
        email = request.form.get('email', '').strip().lower()

        # === 1. Presence ===
        if not email:
            msg = 'Email is required.'
        # === 2. Format ===
        elif not re.fullmatch(r"[^\s@]+@[^\s@]+\.[^\s@]+", email):
            msg = 'Please enter a valid email address.'
        # === 3. User exists ===
        else:
            user = User.query.filter_by(email=email).first()
            if user:
                # In production: send real email
                flash('If an account exists, a reset link has been sent.', 'info')
                return redirect(url_for('reset_password', email=email))
            else:
                # Don't reveal if email exists
                flash('If an account exists, a reset link has been sent.', 'info')
                return redirect(url_for('login'))

    return render_template('forgot_password.html', msg=msg)

@app.route('/reset_password', methods=['GET', 'POST'])
def reset_password():
    email = request.args.get('email', '').strip().lower()
    msg = ''

    if not email:
        flash('Invalid reset link.', 'danger')
        return redirect(url_for('login'))

    if request.method == 'POST':
        password = request.form.get('password', '')

        # === Server-side validation ===
        if len(password) < 8:
            msg = 'Password must be at least 8 characters.'
        elif not re.search(r'[A-Z]', password):
            msg = 'Password must contain an uppercase letter.'
        elif not re.search(r'[0-9]', password):
            msg = 'Password must contain a number.'
        elif not re.search(r'[!@#$%^&*(),.?":{}|<>]', password):
            msg = 'Password must contain a special character.'
        else:
            user = User.query.filter_by(email=email).first()
            if user:
                user.password = generate_password_hash(password)
                db.session.commit()
                flash('Password reset successful! Please log in.', 'success')
                return redirect(url_for('login'))
            else:
                flash('Invalid user.', 'danger')
                return redirect(url_for('login'))

    return render_template('reset_password.html', email=email, msg=msg)

# Upload endpoint (now supports PDF/TXT, optional for chat)
@app.route('/upload', methods=['POST'])
def upload_file():
    if 'file' not in request.files:
        return jsonify({'success': False, 'message': 'No file provided'}), 400
    file = request.files['file']
    if file.filename == '':
        return jsonify({'success': False, 'message': 'No file selected'}), 400
    if not file.filename.lower().endswith(('.pdf', '.txt')):  # TXT support
        return jsonify({'success': False, 'message': 'Only PDF or TXT files supported.'}), 400

    user_id = session.get('id')
    try:
        import tempfile
        with tempfile.TemporaryDirectory() as temp_upload_dir:  # Temp dir (cloud-safe)
            filename = secure_filename(file.filename)
            file_path = os.path.join(temp_upload_dir, filename)
            file.save(file_path)  # Save directly here

            # Debug: Log files in dir
            logger.info("Files in temp dir: %s", os.listdir(temp_upload_dir))

            if build_vector_store(folder_path=temp_upload_dir, user_id=user_id):
                return jsonify({'success': True, 'message': f"'{filename}' uploaded and processed."})
            return jsonify({'success': False, 'message': 'Failed to process document.'}), 500
    except Exception as e:
        logger.exception("Upload failed: %s", e)
        return jsonify({'success': False, 'message': str(e)}), 500

# RAG chat (updated: save to history, require login for history)
@app.route('/chat', methods=['POST'])
def chat():
    if 'loggedin' not in session:
        return jsonify({'answer': 'Login required for full chat features.'}), 401
    if client is None:
        return jsonify({'answer': 'OpenAI API key missing.'}), 500
    data = request.get_json() or {}
    query = data.get('query', '').strip()
    if not query:
        return jsonify({'answer': 'Please enter a question.'}), 400

    user_id = session['id']
    # Get or create current session
    session_id = session.get('current_chat_session_id')
    if not session_id:
        new_session = ChatSession(user_id=user_id)
        db.session.add(new_session)
        db.session.commit()
        session_id = new_session.id
        session['current_chat_session_id'] = session_id

    # Save user message
    user_msg = ChatMessage(session_id=session_id, content=query, is_user=True)
    db.session.add(user_msg)
    db.session.commit()

    # Auto-title if first message
    current_session = db.session.get(ChatSession, session_id)
    if current_session.title == "Untitled Chat":
        current_session.title = safe_truncate(query, 50)
        db.session.commit()

    context = retrieve_context(query) if VECTOR_STORE else None
    if context and not "No documents available." in context:
        # RAG mode
        truncated = safe_truncate(context, 3800)
        prompt = (
            "Use ONLY the following context to answer. Cite sources (filenames) where applicable.\n\n"
            f"Context:\n{truncated}\n\nQuestion: {query}"
        )
    else:
        # No context: General answer + prompt for upload
        prompt = (
            f"You are a helpful AI assistant for students. The user asked: '{query}'. "
            "You have no document context yet. If the question seems to require specific sources or document knowledge, "
            "politely ask the user to upload a PDF or TXT document so you can provide accurate, sourced answers. "
            "Otherwise, answer generally using your knowledge, but suggest uploading for better, customized help."
        )

    try:
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": "You are a precise RAG assistant."},
                {"role": "user", "content": prompt}
            ],
            temperature=0.0
        )
        answer = response.choices[0].message.content.strip()
        sources = []  # Add if context used

        # Save bot message
        bot_msg = ChatMessage(session_id=session_id, content=answer, is_user=False)
        db.session.add(bot_msg)
        
        # FIX: Explicitly update last_updated after new interaction
        current_session.last_updated = datetime.now(UTC)
        db.session.commit()

        return jsonify({'answer': answer, 'sources': sources})
    except RateLimitError as e:
        error_msg = e.response.json().get('error', {}).get('message', '') if e.response else str(e)
        wait_match = re.search(r'try again in ([\dhm\s.]+)s?\.?\s*$', error_msg, re.IGNORECASE)
        wait_time = wait_match.group(1).strip() if wait_match else "a few minutes"
        return jsonify({'error': f'API rate limit exceeded. Please wait {wait_time} and try again. Upgrade limits at https://platform.openai.com/account/billing.'}), 429
    except Exception as e:
        logger.exception("OpenAI chat failed: %s", e)
        return jsonify({'answer': 'Error generating answer.'}), 500

# New Chat: Create new session
@app.route('/new_chat', methods=['POST'])
def new_chat():
    if 'loggedin' not in session:
        return jsonify({'error': 'Login required.'}), 401
    user_id = session['id']
    new_session = ChatSession(user_id=user_id)
    db.session.add(new_session)
    db.session.commit()
    session['current_chat_session_id'] = new_session.id
    return jsonify({'session_id': new_session.id})

# Get History: Grouped by time, with Pinned first
@app.route('/get_history', methods=['GET'])
def get_history():
    if 'loggedin' not in session:
        return jsonify({'groups': {}}), 401
    user_id = session['id']
    sessions = ChatSession.query.filter_by(user_id=user_id).order_by(
        ChatSession.pinned.desc(),  # Pinned first
        ChatSession.last_updated.desc()
    ).limit(200).all()
    groups = group_sessions_by_time(sessions)
    grouped_json = {}
    for group, sess_list in groups.items():
        if group == 'Pinned' and not sess_list:  # Skip empty Pinned
            continue
        grouped_json[group] = [
            {'id': s.id, 'title': s.title, 'last_updated': s.last_updated.isoformat() + 'Z', 'pinned': s.pinned}
            for s in sess_list
        ]
    return jsonify({'groups': grouped_json})

# Load Chat: Get messages for a session
@app.route('/load_chat/<int:session_id>', methods=['GET'])
def load_chat(session_id):
    if 'loggedin' not in session:
        return jsonify({'error': 'Login required.'}), 401
    user_id = session['id']
    session_obj = db.session.get(ChatSession, session_id)
    if not session_obj or session_obj.user_id != user_id:
        return jsonify({'error': 'Chat not found.'}), 404
    messages = ChatMessage.query.filter_by(session_id=session_id).order_by(ChatMessage.timestamp.asc()).all()
    msg_list = [{'content': m.content, 'is_user': m.is_user} for m in messages]
    session['current_chat_session_id'] = session_id  # Set as current
    return jsonify({'messages': msg_list})

# Rename Session
@app.route('/rename_session/<int:session_id>', methods=['POST'])
def rename_session(session_id):
    if 'loggedin' not in session:
        return jsonify({'error': 'Login required.'}), 401
    user_id = session['id']
    session_obj = db.session.get(ChatSession, session_id)
    if not session_obj or session_obj.user_id != user_id:
        return jsonify({'error': 'Session not found.'}), 404
    data = request.get_json() or {}
    new_title = data.get('title', '').strip()
    if not new_title or len(new_title) > 100:
        return jsonify({'error': 'Invalid title.'}), 400
    session_obj.title = new_title
    db.session.commit()
    return jsonify({'success': True, 'title': new_title})

# Delete Session (and messages)
@app.route('/delete_session/<int:session_id>', methods=['DELETE'])
def delete_session(session_id):
    if 'loggedin' not in session:
        return jsonify({'error': 'Login required.'}), 401
    user_id = session['id']
    session_obj = db.session.get(ChatSession, session_id)
    if not session_obj or session_obj.user_id != user_id:
        return jsonify({'error': 'Session not found.'}), 404
    # Delete messages first
    ChatMessage.query.filter_by(session_id=session_id).delete()
    db.session.delete(session_obj)
    db.session.commit()
    # If current session, clear it
    if session.get('current_chat_session_id') == session_id:
        session.pop('current_chat_session_id', None)
    return jsonify({'success': True})

# Pin/Unpin Session
@app.route('/pin_session/<int:session_id>', methods=['POST'])
def pin_session(session_id):
    if 'loggedin' not in session:
        return jsonify({'error': 'Login required.'}), 401
    user_id = session['id']
    session_obj = db.session.get(ChatSession, session_id)
    if not session_obj or session_obj.user_id != user_id:
        return jsonify({'error': 'Session not found.'}), 404
    session_obj.pinned = not session_obj.pinned
    db.session.commit()
    return jsonify({'success': True, 'pinned': session_obj.pinned})

# ------------------ Dynamic Roadmap (OpenAI) ------------------
@app.route('/generate_roadmap', methods=['POST'])
def generate_dynamic_roadmap():
    if client is None:
        return jsonify({'roadmap': 'OpenAI API key is missing.'}), 500
    
    data = request.get_json()
    subject = data.get('subject', '').strip()
    weeks = data.get('weeks', '')
    skill_level = data.get('skillLevel', 'intermediate')
    learning_style = data.get('learningStyle', 'reading')
    time_commitment = data.get('timeCommitment', 'moderate')
    focus_areas = data.get('focusAreas', [])
    
    if not subject or not weeks:
        return jsonify({'roadmap': 'Missing subject or study duration.'}), 400
    
    # Validate weeks input
    try:
        weeks_int = int(weeks)
        if weeks_int < 1 or weeks_int > 52:
            return jsonify({'roadmap': 'Duration must be between 1-52 weeks.'}), 400
    except ValueError:
        return jsonify({'roadmap': 'Invalid duration format.'}), 400
    
    # Enhanced prompt with detailed formatting and learning science principles
    focus_text = f" with focus on {', '.join(focus_areas)}" if focus_areas else ""
    
    time_mapping = {
        'light': '2-5 hours per week',
        'moderate': '5-10 hours per week', 
        'intensive': '10-20 hours per week',
        'fulltime': '20+ hours per week'
    }
    time_text = time_mapping.get(time_commitment, '5-10 hours per week')
    
    learning_style_tips = {
        'visual': 'Include diagrams, mind maps, and visual projects',
        'auditory': 'Focus on podcasts, discussions, and verbal explanations',
        'reading': 'Emphasize books, articles, and written materials',
        'kinesthetic': 'Prioritize hands-on projects and practical exercises'
    }
    
    skill_level_descriptors = {
        'beginner': 'Assume no prior knowledge, start with fundamentals',
        'intermediate': 'Build on basic knowledge, focus on practical applications',
        'advanced': 'Deep dive into complex topics and real-world projects'
    }
    
    # Advanced prompt with learning science principles
    prompt = f"""
Create a comprehensive {weeks}-week study roadmap for {subject} at {skill_level} level.
Target audience: {learning_style} learner{focus_text}.
Time commitment: {time_text}.

LEARNING SCIENCE PRINCIPLES TO INCORPORATE:
1. Spaced Repetition: Include review sessions and practice exercises
2. Progressive Overload: Gradually increase complexity each week
3. Active Recall: Include self-testing and project-based learning
4. Interleaving: Mix related topics to enhance connections
5. Metacognition: Include reflection points and progress checks

{skill_level_descriptors.get(skill_level, '')}
{learning_style_tips.get(learning_style, '')}

FORMAT REQUIREMENTS:
- Start each week with "Week X: [Catchy Title]" where X is the week number
- Use emojis to make it visually appealing
- Include 4-6 bullet points per week with specific, actionable items
- Include practical projects and exercises
- Add review sessions for spaced repetition
- Include progress checkpoints
- Make it motivational and engaging

***CRITICAL: You MUST include the "### Recommended Resources" section at the end with ALL these sub-sections:***
### Recommended Resources
**Books:**
- [List 3-5 relevant books with authors]

**Online Courses:**
- [List 3-5 online courses from platforms like Coursera, Udemy, edX]

**Tools & Platforms:**
- [List essential software, frameworks, and tools]

**Communities:**
- [List active online communities, forums, Discord servers]

**Projects & Portfolio:**
- [List 3-5 portfolio-worthy project ideas]

WEEKLY STRUCTURE TEMPLATE:
Week 1: 🚀 Foundation & Setup
• Set up development environment and tools
• Learn basic concepts and terminology with examples
• Complete first hands-on project
• Join relevant communities and set learning goals
• [Review] Quick quiz on fundamentals

Continue for all {weeks} weeks...

Week {weeks}: 🎯 Capstone & Next Steps
• Final project combining all skills
• Portfolio preparation
• Career guidance and next steps

### Recommended Resources
[Ensure this section is comprehensive and specific to {subject}]
"""

    try:
        start_time = time.time()
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {
                    "role": "system", 
                    "content": """You are an expert educational planner and learning scientist. 
Create engaging, practical, and scientifically-backed study roadmaps. 
Always incorporate learning science principles: spaced repetition, active recall, progressive overload.
Use emojis and motivational language. Ensure the roadmap is achievable and time-bound."""
                },
                {
                    "role": "user", 
                    "content": prompt
                }
            ],
            temperature=0.3,
            max_tokens=4000,  # Increased for more detailed roadmaps
            top_p=0.9,
            frequency_penalty=0.1,
            presence_penalty=0.1
        )
        
        generation_time = time.time() - start_time
        logger.info(f"Roadmap generated in {generation_time:.2f}s for {subject} ({weeks} weeks)")
        
        roadmap_text = response.choices[0].message.content.strip()
        
        # Validate roadmap structure
        if not any(f'Week {i}:' in roadmap_text for i in range(1, min(weeks_int + 1, 10))):
            logger.warning("Roadmap may have formatting issues")
            
        return jsonify({
            'roadmap': roadmap_text,
            'metadata': {
                'generation_time': round(generation_time, 2),
                'weeks': weeks_int,
                'skill_level': skill_level,
                'learning_style': learning_style,
                'time_commitment': time_commitment
            }
        })
        
    except RateLimitError as e:
        error_msg = e.response.json().get('error', {}).get('message', '') if e.response else str(e)
        wait_match = re.search(r'try again in ([\dhm\s.]+)s?\.?\s*$', error_msg, re.IGNORECASE)
        wait_time = wait_match.group(1).strip() if wait_match else "a few minutes"
        return jsonify({'error': f'API rate limit exceeded. Please wait {wait_time} and try again. Upgrade limits at https://platform.openai.com/account/billing.'}), 429
    
    except Exception as e:
        logger.exception("Roadmap generation failed: %s", e)
        return jsonify({'error': f'Error generating roadmap: {str(e)}'}), 500

# -------------------- Roadmap History Routes --------------------

@app.route('/save_roadmap', methods=['POST'])
def save_roadmap():
    """Save roadmap to user's history"""
    if 'loggedin' not in session:
        return jsonify({'error': 'Login required to save roadmaps.'}), 401
    
    user_id = session['id']
    data = request.get_json() or {}
    
    # Validate required fields
    required_fields = ['subject', 'weeks', 'skillLevel', 'learningStyle', 'timeCommitment', 'roadmapData']
    for field in required_fields:
        if field not in data:
            return jsonify({'error': f'Missing required field: {field}'}), 400
    
    try:
        # Check if roadmap already exists for this user and subject
        existing_roadmap = RoadmapHistory.query.filter_by(
            user_id=user_id, 
            subject=data['subject']
        ).first()
        
        if existing_roadmap:
            # Update existing roadmap
            existing_roadmap.weeks = data['weeks']
            existing_roadmap.skill_level = data['skillLevel']
            existing_roadmap.learning_style = data['learningStyle']
            existing_roadmap.time_commitment = data['timeCommitment']
            existing_roadmap.focus_areas = json.dumps(data.get('focusAreas', []))
            existing_roadmap.roadmap_data = json.dumps(data['roadmapData'])
            existing_roadmap.progress_data = json.dumps(data.get('progress', []))
            existing_roadmap.updated_at = datetime.now(UTC)
        else:
            # Create new roadmap
            new_roadmap = RoadmapHistory(
                user_id=user_id,
                title=f"{data['subject']} - {data['weeks']} Week Roadmap",
                subject=data['subject'],
                weeks=data['weeks'],
                skill_level=data['skillLevel'],
                learning_style=data['learningStyle'],
                time_commitment=data['timeCommitment'],
                focus_areas=json.dumps(data.get('focusAreas', [])),
                roadmap_data=json.dumps(data['roadmapData']),
                progress_data=json.dumps(data.get('progress', []))
            )
            db.session.add(new_roadmap)
        
        db.session.commit()
        return jsonify({'success': True, 'message': 'Roadmap saved successfully!'})
        
    except Exception as e:
        db.session.rollback()
        logger.exception("Error saving roadmap: %s", e)
        return jsonify({'error': 'Failed to save roadmap'}), 500


@app.route('/rename_roadmap/<int:roadmap_id>', methods=['POST'])
def rename_roadmap(roadmap_id):
    """Rename a roadmap in history"""
    if 'loggedin' not in session:
        return jsonify({'error': 'Login required to rename roadmaps.'}), 401
    
    user_id = session['id']
    data = request.get_json() or {}
    
    new_title = data.get('title', '').strip()
    if not new_title or len(new_title) > 200:
        return jsonify({'error': 'Invalid title. Title must be 1-200 characters.'}), 400
    
    try:
        roadmap = RoadmapHistory.query.filter_by(id=roadmap_id, user_id=user_id).first()
        
        if not roadmap:
            return jsonify({'error': 'Roadmap not found or access denied'}), 404
        
        # Update title
        roadmap.title = new_title
        roadmap.updated_at = datetime.now(UTC)
        
        db.session.commit()
        return jsonify({'success': True, 'message': 'Roadmap renamed successfully!', 'title': new_title})
        
    except Exception as e:
        db.session.rollback()
        logger.exception("Error renaming roadmap: %s", e)
        return jsonify({'error': 'Failed to rename roadmap'}), 500

@app.route('/get_roadmap_history', methods=['GET'])
def get_roadmap_history():
    """Get user's roadmap history"""
    if 'loggedin' not in session:
        return jsonify({'error': 'Login required to view roadmap history.'}), 401
    
    user_id = session['id']
    
    try:
        roadmaps = RoadmapHistory.query.filter_by(user_id=user_id).order_by(
            RoadmapHistory.updated_at.desc()
        ).limit(50).all()
        
        roadmap_list = []
        for roadmap in roadmaps:
            try:
                progress_data = json.loads(roadmap.progress_data) if roadmap.progress_data else []
                focus_areas = json.loads(roadmap.focus_areas) if roadmap.focus_areas else []
                
                roadmap_list.append({
                    'id': roadmap.id,
                    'title': roadmap.title,
                    'subject': roadmap.subject,
                    'weeks': roadmap.weeks,
                    'skill_level': roadmap.skill_level,
                    'learning_style': roadmap.learning_style,
                    'time_commitment': roadmap.time_commitment,
                    'focus_areas': focus_areas,
                    'progress': progress_data,
                    'progress_percentage': len(progress_data) / roadmap.weeks * 100 if roadmap.weeks > 0 else 0,
                    'created_at': roadmap.created_at.isoformat() + 'Z',
                    'updated_at': roadmap.updated_at.isoformat() + 'Z'
                })
            except json.JSONDecodeError as e:
                logger.warning("Error parsing roadmap data for ID %s: %s", roadmap.id, e)
                continue
        
        return jsonify({'roadmaps': roadmap_list})
        
    except Exception as e:
        logger.exception("Error fetching roadmap history: %s", e)
        return jsonify({'error': 'Failed to fetch roadmap history'}), 500

@app.route('/load_roadmap/<int:roadmap_id>', methods=['GET'])
def load_roadmap(roadmap_id):
    """Load a specific roadmap from history"""
    if 'loggedin' not in session:
        return jsonify({'error': 'Login required to load roadmaps.'}), 401
    
    user_id = session['id']
    
    try:
        roadmap = RoadmapHistory.query.filter_by(id=roadmap_id, user_id=user_id).first()
        
        if not roadmap:
            return jsonify({'error': 'Roadmap not found or access denied'}), 404
        
        # Parse stored data
        roadmap_data = json.loads(roadmap.roadmap_data)
        progress_data = json.loads(roadmap.progress_data) if roadmap.progress_data else []
        focus_areas = json.loads(roadmap.focus_areas) if roadmap.focus_areas else []
        
        return jsonify({
            'success': True,
            'roadmap': {
                'subject': roadmap.subject,
                'weeks': roadmap.weeks,
                'skill_level': roadmap.skill_level,
                'learning_style': roadmap.learning_style,
                'time_commitment': roadmap.time_commitment,
                'focus_areas': focus_areas,
                'roadmap_data': roadmap_data,
                'progress': progress_data
            }
        })
        
    except Exception as e:
        logger.exception("Error loading roadmap: %s", e)
        return jsonify({'error': 'Failed to load roadmap'}), 500

@app.route('/update_roadmap_progress', methods=['POST'])
def update_roadmap_progress():
    """Update progress for a specific roadmap"""
    if 'loggedin' not in session:
        return jsonify({'error': 'Login required to update progress.'}), 401
    
    user_id = session['id']
    data = request.get_json() or {}
    
    required_fields = ['roadmap_id', 'progress']
    for field in required_fields:
        if field not in data:
            return jsonify({'error': f'Missing required field: {field}'}), 400
    
    try:
        roadmap = RoadmapHistory.query.filter_by(id=data['roadmap_id'], user_id=user_id).first()
        
        if not roadmap:
            return jsonify({'error': 'Roadmap not found or access denied'}), 404
        
        # Update progress data
        roadmap.progress_data = json.dumps(data['progress'])
        roadmap.updated_at = datetime.now(UTC)
        
        db.session.commit()
        return jsonify({'success': True, 'message': 'Progress updated successfully!'})
        
    except Exception as e:
        db.session.rollback()
        logger.exception("Error updating roadmap progress: %s", e)
        return jsonify({'error': 'Failed to update progress'}), 500

@app.route('/delete_roadmap/<int:roadmap_id>', methods=['DELETE'])
def delete_roadmap(roadmap_id):
    """Delete a roadmap from history"""
    if 'loggedin' not in session:
        return jsonify({'error': 'Login required to delete roadmaps.'}), 401
    
    user_id = session['id']
    
    try:
        roadmap = RoadmapHistory.query.filter_by(id=roadmap_id, user_id=user_id).first()
        
        if not roadmap:
            return jsonify({'error': 'Roadmap not found or access denied'}), 404
        
        # Delete associated progress records first
        RoadmapProgress.query.filter_by(roadmap_id=roadmap_id).delete()
        
        # Delete the roadmap
        db.session.delete(roadmap)
        db.session.commit()
        
        return jsonify({'success': True, 'message': 'Roadmap deleted successfully!'})
        
    except Exception as e:
        db.session.rollback()
        logger.exception("Error deleting roadmap: %s", e)
        return jsonify({'error': 'Failed to delete roadmap'}), 500

# ---------Enhanced roadmap analytics with progress tracking-----------
@app.route('/roadmap_analytics', methods=['POST'])
def roadmap_analytics():
    """Analyze roadmap completeness and provide insights with progress tracking"""
    try:
        data = request.get_json()
        roadmap_text = data.get('roadmap', '')
        subject = data.get('subject', '')
        user_id = session.get('id')
        
        if not roadmap_text:
            return jsonify({'error': 'No roadmap provided'}), 400
            
        # Basic analytics
        total_weeks = len(re.findall(r'Week \d+:', roadmap_text))
        has_resources = '### Recommended Resources' in roadmap_text
        has_projects = any(word in roadmap_text.lower() for word in ['project', 'build', 'create', 'develop'])
        bullet_points = len(re.findall(r'•', roadmap_text))
        
        # Calculate completeness score
        completeness_score = 0
        if total_weeks > 0: completeness_score += 30
        if has_resources: completeness_score += 25
        if has_projects: completeness_score += 25
        if bullet_points > total_weeks * 3: completeness_score += 20
        
        # Progress tracking insights
        analytics = {
            'total_weeks': total_weeks,
            'has_resources': has_resources,
            'has_projects': has_projects,
            'bullet_points': bullet_points,
            'completeness_score': min(completeness_score, 100),
            'estimated_study_hours': total_weeks * 8,  # Rough estimate
            'difficulty_level': 'Intermediate',  # Could be calculated based on content
            'recommendations': [],
            'progress_metrics': {
                'estimated_completion_time': f"{total_weeks} weeks",
                'weekly_commitment': '5-10 hours',
                'learning_pace': 'Moderate'
            }
        }
        
        # Generate recommendations
        if not has_resources:
            analytics['recommendations'].append('Add recommended resources for better learning')
        if not has_projects:
            analytics['recommendations'].append('Include hands-on projects for practical experience')
        if bullet_points < total_weeks * 3:
            analytics['recommendations'].append('Add more detailed weekly activities')
            
        # If user is logged in, track roadmap generation analytics
        if user_id:
            try:
                # You could store analytics in a separate table here
                logger.info(f"User {user_id} generated roadmap for {subject} with {total_weeks} weeks")
            except Exception as e:
                logger.warning("Failed to track roadmap analytics: %s", e)
            
        return jsonify(analytics)
        
    except Exception as e:
        logger.exception("Roadmap analytics failed: %s", e)
        return jsonify({'error': 'Analytics generation failed'}), 500

# ------------------ Static Roadmap ------------------
@app.route('/static_roadmap', methods=['POST'])
def get_static_roadmap():
    data = request.get_json()
    subject = data.get('subject', '').lower().replace(' ', '_')
    roadmap = ROADMAP_DATA.get(subject)
    if roadmap:
        return jsonify(roadmap)
    return jsonify({'roadmap': 'Static roadmap not found for that subject.'}), 404

# ------------------ Enhanced Flashcard Generation (OpenAI) ------------------
@app.route('/flashcards_AI')
def flashcard_page():
    return render_template('flashcard.html')

@app.route('/generate_flashcards', methods=['POST'])
def generate_flashcards():
    try:
        data = request.get_json() or {}
        query_text = data.get('text', '').strip()
        flashcard_type = data.get('type', 'qa')
        card_count = int(data.get('count', 15))
        content_focus = data.get('focus', '')
        
        if not query_text:
            if VECTOR_STORE:
                docs_context = retrieve_context("Summarize key topics and terms", k=10)
                if not docs_context:
                    return jsonify({'error': 'No document content available to generate flashcards.'}), 400
            else:
                return jsonify({'error': 'No text or document available to generate flashcards.'}), 400
        else:
            docs_context = query_text
            
        truncated_content = safe_truncate(docs_context, 3000)
        
        # Enhanced system prompt based on flashcard type
        system_prompts = {
            'qa': """
            You are an expert educational assistant. Create study flashcards from the provided content.
            Focus on creating clear question-answer pairs that test understanding.
            Respond ONLY with a valid JSON array of objects, each having exactly two fields: "question" and "answer".
            """,
            'vocabulary': """
            You are an expert educational assistant. Create vocabulary flashcards from the provided content.
            Focus on key terms and their definitions.
            Respond ONLY with a valid JSON array of objects, each having exactly two fields: "question" and "answer".
            """,
            'concepts': """
            You are an expert educational assistant. Create concept explanation flashcards from the provided content.
            Focus on explaining complex concepts in simple terms.
            Respond ONLY with a valid JSON array of objects, each having exactly two fields: "question" and "answer".
            """,
            'mixed': """
            You are an expert educational assistant. Create diverse flashcards from the provided content.
            Include a mix of definitions, concepts, and application questions.
            Respond ONLY with a valid JSON array of objects, each having exactly two fields: "question" and "answer".
            """
        }
        
        system_prompt = system_prompts.get(flashcard_type, system_prompts['qa'])
        
        # Enhanced user prompt with focus and count
        focus_text = f" with focus on {content_focus}" if content_focus else ""
        user_prompt = f"Generate {card_count} concise flashcards{focus_text} from the following content:\n\n{truncated_content}"
        
        logger.info("Generating flashcards via OpenAI model gpt-4o-mini, type: %s, count: %d", flashcard_type, card_count)
        
        response = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_prompt}
            ],
            temperature=0.2,
            response_format={"type": "json_object"}
        )
        
        output_text = response.choices[0].message.content.strip()
        flashcards = extract_json_from_text(output_text)
        
        if flashcards is None:
            flashcards = []
        if isinstance(flashcards, dict):
            if 'flashcards' in flashcards and isinstance(flashcards['flashcards'], list):
                flashcards = flashcards['flashcards']
            elif 'cards' in flashcards and isinstance(flashcards['cards'], list):
                flashcards = flashcards['cards']
            else:
                flashcards = [flashcards]
        elif not isinstance(flashcards, list):
            flashcards = [flashcards]
            
        valid_cards = []
        for item in flashcards:
            if not isinstance(item, dict):
                continue
            q = item.get('question') or item.get('Question') or item.get('q')
            a = item.get('answer') or item.get('Answer') or item.get('a')
            if q and a:
                valid_cards.append({'question': str(q).strip(), 'answer': str(a).strip()})
                
        # Limit to requested count
        valid_cards = valid_cards[:card_count]
        
        if not valid_cards:
            logger.warning("No valid flashcards extracted from model output.")
            return jsonify({'flashcards': []}), 200
            
        return jsonify({
            'flashcards': valid_cards,
            'metadata': {
                'count': len(valid_cards),
                'type': flashcard_type,
                'generated_at': datetime.now(UTC).isoformat()
            }
        }), 200
        
    except RateLimitError as e:
        error_msg = e.response.json().get('error', {}).get('message', '') if e.response else str(e)
        wait_match = re.search(r'try again in ([\dhm\s.]+)s?\.?\s*$', error_msg, re.IGNORECASE)
        wait_time = wait_match.group(1).strip() if wait_match else "a few minutes"
        return jsonify({'error': f'API rate limit exceeded. Please wait {wait_time} and try again. Upgrade limits at https://platform.openai.com/account/billing.'}), 429
    except Exception as e:
        logger.exception("Flashcard generation failed: %s", e)
        return jsonify({'error': f'Error generating flashcards: {str(e)}'}), 500

# -------------------- Flashcard History Routes --------------------

@app.route('/save_flashcards', methods=['POST'])
def save_flashcards():
    """Save flashcard set to user's history"""
    if 'loggedin' not in session:
        return jsonify({'error': 'Login required to save flashcards.'}), 401
    
    user_id = session['id']
    data = request.get_json() or {}
    
    # Validate required fields
    required_fields = ['content', 'flashcards', 'title']
    for field in required_fields:
        if field not in data:
            return jsonify({'error': f'Missing required field: {field}'}), 400
    
    try:
        # Check if flashcard set already exists for this user and content
        existing_set = FlashcardSet.query.filter_by(
            user_id=user_id,
            title=data['title']
        ).first()
        
        if existing_set:
            # Update existing set
            existing_set.content = data['content']
            existing_set.flashcards_data = json.dumps(data['flashcards'])
            existing_set.mastered_cards = json.dumps(data.get('masteredCards', []))
            existing_set.study_sessions = data.get('studySessions', 0)
            existing_set.total_study_time = data.get('totalStudyTime', 0)
            existing_set.updated_at = datetime.now(UTC)
        else:
            # Create new flashcard set
            new_set = FlashcardSet(
                user_id=user_id,
                title=data['title'],
                content=data['content'],
                flashcards_data=json.dumps(data['flashcards']),
                mastered_cards=json.dumps(data.get('masteredCards', [])),
                study_sessions=data.get('studySessions', 0),
                total_study_time=data.get('totalStudyTime', 0)
            )
            db.session.add(new_set)
        
        db.session.commit()
        return jsonify({'success': True, 'message': 'Flashcards saved successfully!'})
        
    except Exception as e:
        db.session.rollback()
        logger.exception("Error saving flashcards: %s", e)
        return jsonify({'error': 'Failed to save flashcards'}), 500

# Add these routes to your app.py after the existing flashcard routes

@app.route('/rename_flashcards/<int:set_id>', methods=['POST'])
def rename_flashcards(set_id):
    """Rename a flashcard set"""
    if 'loggedin' not in session:
        return jsonify({'error': 'Login required to rename flashcards.'}), 401
    
    user_id = session['id']
    data = request.get_json() or {}
    
    new_title = data.get('title', '').strip()
    if not new_title or len(new_title) > 200:
        return jsonify({'error': 'Invalid title. Title must be 1-200 characters.'}), 400
    
    try:
        flashcard_set = FlashcardSet.query.filter_by(id=set_id, user_id=user_id).first()
        
        if not flashcard_set:
            return jsonify({'error': 'Flashcard set not found or access denied'}), 404
        
        # Update title
        flashcard_set.title = new_title
        flashcard_set.updated_at = datetime.now(UTC)
        
        db.session.commit()
        return jsonify({'success': True, 'message': 'Flashcard set renamed successfully!', 'title': new_title})
        
    except Exception as e:
        db.session.rollback()
        logger.exception("Error renaming flashcard set: %s", e)
        return jsonify({'error': 'Failed to rename flashcard set'}), 500

@app.route('/get_flashcard_sets', methods=['GET'])
def get_flashcard_sets():
    """Get all flashcard sets for the current user with enhanced data"""
    if 'loggedin' not in session:
        return jsonify({'error': 'Login required to view flashcards.'}), 401
    
    user_id = session['id']
    
    try:
        flashcard_sets = FlashcardSet.query.filter_by(user_id=user_id).order_by(
            FlashcardSet.updated_at.desc()
        ).all()
        
        sets_data = []
        for flashcard_set in flashcard_sets:
            try:
                # Parse the flashcards data
                flashcards = []
                if flashcard_set.flashcards_data:
                    if isinstance(flashcard_set.flashcards_data, str):
                        flashcards = json.loads(flashcard_set.flashcards_data)
                    elif isinstance(flashcard_set.flashcards_data, list):
                        flashcards = flashcard_set.flashcards_data
                
                # Parse mastered cards
                mastered_cards = []
                if flashcard_set.mastered_cards:
                    if isinstance(flashcard_set.mastered_cards, str):
                        mastered_cards = json.loads(flashcard_set.mastered_cards)
                    elif isinstance(flashcard_set.mastered_cards, list):
                        mastered_cards = flashcard_set.mastered_cards
                
                # Calculate statistics
                total_cards = len(flashcards) if isinstance(flashcards, list) else 0
                mastered_count = len(mastered_cards) if isinstance(mastered_cards, list) else 0
                mastery_percentage = (mastered_count / total_cards * 100) if total_cards > 0 else 0
                
                sets_data.append({
                    'id': flashcard_set.id,
                    'title': flashcard_set.title,
                    'content': flashcard_set.content[:100] + '...' if flashcard_set.content and len(flashcard_set.content) > 100 else flashcard_set.content,
                    'total_cards': total_cards,
                    'mastered_cards': mastered_count,
                    'mastery_percentage': round(mastery_percentage, 1),
                    'study_sessions': flashcard_set.study_sessions or 0,
                    'total_study_time': flashcard_set.total_study_time or 0,
                    'created_at': flashcard_set.created_at.isoformat() + 'Z',
                    'updated_at': flashcard_set.updated_at.isoformat() + 'Z',
                    'is_recent': (datetime.now(UTC) - flashcard_set.updated_at).days < 7
                })
            except json.JSONDecodeError as e:
                logger.warning(f"Error parsing flashcard set {flashcard_set.id}: {e}")
                continue
        
        return jsonify({
            'success': True,
            'flashcard_sets': sets_data,
            'total_sets': len(sets_data)
        })
        
    except Exception as e:
        logger.exception("Error fetching flashcard sets: %s", e)
        return jsonify({'error': 'Failed to fetch flashcard sets'}), 500

@app.route('/search_flashcards', methods=['GET'])
def search_flashcards():
    """Search flashcard sets by title or content"""
    if 'loggedin' not in session:
        return jsonify({'error': 'Login required to search flashcards.'}), 401
    
    user_id = session['id']
    search_term = request.args.get('q', '').strip()
    
    if not search_term:
        return jsonify({'error': 'Search term is required'}), 400
    
    try:
        # Search in title and content
        flashcard_sets = FlashcardSet.query.filter_by(user_id=user_id).filter(
            (FlashcardSet.title.ilike(f'%{search_term}%')) | 
            (FlashcardSet.content.ilike(f'%{search_term}%'))
        ).order_by(FlashcardSet.updated_at.desc()).all()
        
        search_results = []
        for flashcard_set in flashcard_sets:
            try:
                # Parse basic data for search results
                flashcards = []
                if flashcard_set.flashcards_data:
                    if isinstance(flashcard_set.flashcards_data, str):
                        flashcards = json.loads(flashcard_set.flashcards_data)
                    elif isinstance(flashcard_set.flashcards_data, list):
                        flashcards = flashcard_set.flashcards_data
                
                total_cards = len(flashcards) if isinstance(flashcards, list) else 0
                
                search_results.append({
                    'id': flashcard_set.id,
                    'title': flashcard_set.title,
                    'content_preview': flashcard_set.content[:150] + '...' if flashcard_set.content and len(flashcard_set.content) > 150 else flashcard_set.content,
                    'total_cards': total_cards,
                    'updated_at': flashcard_set.updated_at.isoformat() + 'Z'
                })
            except json.JSONDecodeError:
                continue
        
        return jsonify({
            'success': True,
            'results': search_results,
            'count': len(search_results)
        })
        
    except Exception as e:
        logger.exception("Error searching flashcards: %s", e)
        return jsonify({'error': 'Search failed'}), 500

@app.route('/duplicate_flashcards/<int:set_id>', methods=['POST'])
def duplicate_flashcards(set_id):
    """Duplicate an existing flashcard set"""
    if 'loggedin' not in session:
        return jsonify({'error': 'Login required to duplicate flashcards.'}), 401
    
    user_id = session['id']
    
    try:
        original_set = FlashcardSet.query.filter_by(id=set_id, user_id=user_id).first()
        
        if not original_set:
            return jsonify({'error': 'Flashcard set not found or access denied'}), 404
        
        # Create duplicate
        duplicate_set = FlashcardSet(
            user_id=user_id,
            title=f"{original_set.title} (Copy)",
            content=original_set.content,
            flashcards_data=original_set.flashcards_data,
            mastered_cards='[]',  # Reset mastered cards
            study_sessions=0,
            total_study_time=0
        )
        
        db.session.add(duplicate_set)
        db.session.commit()
        
        return jsonify({
            'success': True,
            'message': 'Flashcard set duplicated successfully!',
            'new_set_id': duplicate_set.id
        })
        
    except Exception as e:
        db.session.rollback()
        logger.exception("Error duplicating flashcard set: %s", e)
        return jsonify({'error': 'Failed to duplicate flashcard set'}), 500

@app.route('/export_flashcards/<int:set_id>', methods=['GET'])
def export_flashcards(set_id):
    """Export flashcard set as JSON or CSV"""
    if 'loggedin' not in session:
        return jsonify({'error': 'Login required to export flashcards.'}), 401
    
    user_id = session['id']
    export_format = request.args.get('format', 'json')
    
    try:
        flashcard_set = FlashcardSet.query.filter_by(id=set_id, user_id=user_id).first()
        
        if not flashcard_set:
            return jsonify({'error': 'Flashcard set not found or access denied'}), 404
        
        # Parse flashcards data
        flashcards = []
        if flashcard_set.flashcards_data:
            if isinstance(flashcard_set.flashcards_data, str):
                flashcards = json.loads(flashcard_set.flashcards_data)
            elif isinstance(flashcard_set.flashcards_data, list):
                flashcards = flashcard_set.flashcards_data
        
        if export_format.lower() == 'csv':
            # Generate CSV content
            csv_content = "Question,Answer,Mastered\n"
            mastered_cards = []
            if flashcard_set.mastered_cards:
                if isinstance(flashcard_set.mastered_cards, str):
                    mastered_cards = json.loads(flashcard_set.mastered_cards)
                elif isinstance(flashcard_set.mastered_cards, list):
                    mastered_cards = flashcard_set.mastered_cards
            
            for i, card in enumerate(flashcards):
                is_mastered = i in mastered_cards if i < len(flashcards) else False
                question = card.get('question', '').replace('"', '""')
                answer = card.get('answer', '').replace('"', '""')
                csv_content += f'"{question}","{answer}","{is_mastered}"\n'
            
            return Response(
                csv_content,
                mimetype="text/csv",
                headers={"Content-disposition": f"attachment; filename={flashcard_set.title.replace(' ', '_')}.csv"}
            )
        else:
            # Default to JSON export
            export_data = {
                'title': flashcard_set.title,
                'content': flashcard_set.content,
                'flashcards': flashcards,
                'mastered_cards': json.loads(flashcard_set.mastered_cards) if flashcard_set.mastered_cards else [],
                'study_sessions': flashcard_set.study_sessions,
                'total_study_time': flashcard_set.total_study_time,
                'created_at': flashcard_set.created_at.isoformat(),
                'updated_at': flashcard_set.updated_at.isoformat()
            }
            
            return jsonify({
                'success': True,
                'data': export_data
            })
        
    except Exception as e:
        logger.exception("Error exporting flashcard set: %s", e)
        return jsonify({'error': 'Failed to export flashcard set'}), 500

@app.route('/bulk_delete_flashcards', methods=['POST'])
def bulk_delete_flashcards():
    """Delete multiple flashcard sets at once"""
    if 'loggedin' not in session:
        return jsonify({'error': 'Login required to delete flashcards.'}), 401
    
    user_id = session['id']
    data = request.get_json() or {}
    
    set_ids = data.get('set_ids', [])
    if not isinstance(set_ids, list) or not set_ids:
        return jsonify({'error': 'No flashcard sets selected for deletion.'}), 400
    
    try:
        deleted_count = 0
        
        for set_id in set_ids:
            flashcard_set = FlashcardSet.query.filter_by(id=set_id, user_id=user_id).first()
            
            if flashcard_set:
                # Delete associated progress records
                FlashcardProgress.query.filter_by(flashcard_set_id=set_id).delete()
                
                # Delete the flashcard set
                db.session.delete(flashcard_set)
                deleted_count += 1
        
        if deleted_count > 0:
            db.session.commit()
            return jsonify({
                'success': True,
                'message': f'Successfully deleted {deleted_count} flashcard set(s)!',
                'deleted_count': deleted_count
            })
        else:
            return jsonify({'error': 'No flashcard sets found to delete.'}), 404
        
    except Exception as e:
        db.session.rollback()
        logger.exception("Error bulk deleting flashcard sets: %s", e)
        return jsonify({'error': 'Failed to delete flashcard sets'}), 500

@app.route('/flashcard_set_stats', methods=['GET'])
def flashcard_set_stats():
    """Get overall statistics for user's flashcard sets"""
    if 'loggedin' not in session:
        return jsonify({'error': 'Login required to view statistics.'}), 401
    
    user_id = session['id']
    
    try:
        # Get all flashcard sets for the user
        flashcard_sets = FlashcardSet.query.filter_by(user_id=user_id).all()
        
        total_sets = len(flashcard_sets)
        total_cards = 0
        total_mastered = 0
        total_study_time = 0
        total_sessions = 0
        
        for flashcard_set in flashcard_sets:
            # Parse cards data
            flashcards = []
            if flashcard_set.flashcards_data:
                if isinstance(flashcard_set.flashcards_data, str):
                    flashcards = json.loads(flashcard_set.flashcards_data)
                elif isinstance(flashcard_set.flashcards_data, list):
                    flashcards = flashcard_set.flashcards_data
            
            # Parse mastered cards
            mastered_cards = []
            if flashcard_set.mastered_cards:
                if isinstance(flashcard_set.mastered_cards, str):
                    mastered_cards = json.loads(flashcard_set.mastered_cards)
                elif isinstance(flashcard_set.mastered_cards, list):
                    mastered_cards = flashcard_set.mastered_cards
            
            total_cards += len(flashcards) if isinstance(flashcards, list) else 0
            total_mastered += len(mastered_cards) if isinstance(mastered_cards, list) else 0
            total_study_time += flashcard_set.total_study_time or 0
            total_sessions += flashcard_set.study_sessions or 0
        
        # Calculate statistics
        overall_mastery = (total_mastered / total_cards * 100) if total_cards > 0 else 0
        avg_study_time = (total_study_time / total_sessions) if total_sessions > 0 else 0
        
        # Recent activity (last 7 days)
        week_ago = datetime.now(UTC) - timedelta(days=7)
        recent_sets = FlashcardSet.query.filter_by(user_id=user_id).filter(
            FlashcardSet.updated_at >= week_ago
        ).count()
        
        stats = {
            'total_sets': total_sets,
            'total_cards': total_cards,
            'total_mastered': total_mastered,
            'overall_mastery': round(overall_mastery, 1),
            'total_study_time': total_study_time,
            'total_sessions': total_sessions,
            'avg_study_time': round(avg_study_time, 1),
            'recent_activity': recent_sets,
            'cards_per_set': round(total_cards / total_sets, 1) if total_sets > 0 else 0
        }
        
        return jsonify({
            'success': True,
            'stats': stats
        })
        
    except Exception as e:
        logger.exception("Error fetching flashcard statistics: %s", e)
        return jsonify({'error': 'Failed to fetch statistics'}), 500
    


# Update the get_flashcard_history route to match frontend expectations
@app.route('/get_flashcard_history', methods=['GET'])
def get_flashcard_history():
    """Get user's flashcard history - Enhanced version"""
    if 'loggedin' not in session:
        return jsonify({'error': 'Login required to view flashcard history.'}), 401
    
    user_id = session['id']
    
    try:
        flashcard_sets = FlashcardSet.query.filter_by(user_id=user_id).order_by(
            FlashcardSet.updated_at.desc()
        ).limit(50).all()
        
        set_list = []
        for flashcard_set in flashcard_sets:
            try:
                # Parse flashcards data
                flashcards = []
                if flashcard_set.flashcards_data:
                    if isinstance(flashcard_set.flashcards_data, str):
                        flashcards = json.loads(flashcard_set.flashcards_data)
                    elif isinstance(flashcard_set.flashcards_data, list):
                        flashcards = flashcard_set.flashcards_data
                
                # Parse mastered cards
                mastered_cards = []
                if flashcard_set.mastered_cards:
                    if isinstance(flashcard_set.mastered_cards, str):
                        mastered_cards = json.loads(flashcard_set.mastered_cards)
                    elif isinstance(flashcard_set.mastered_cards, list):
                        mastered_cards = flashcard_set.mastered_cards
                
                # Calculate statistics
                card_count = len(flashcards) if isinstance(flashcards, list) else 0
                mastered_count = len(mastered_cards) if isinstance(mastered_cards, list) else 0
                mastery_percentage = (mastered_count / card_count * 100) if card_count > 0 else 0
                
                # Format for frontend - matching the expected structure
                set_list.append({
                    'id': flashcard_set.id,
                    'title': flashcard_set.title,
                    'content': flashcard_set.content,
                    'flashcards': flashcards,
                    'masteredCards': mastered_cards,
                    'studySessions': flashcard_set.study_sessions or 0,
                    'totalStudyTime': flashcard_set.total_study_time or 0,
                    'cardCount': card_count,
                    'masteredCount': mastered_count,
                    'masteryPercentage': round(mastery_percentage, 1),
                    'created_at': flashcard_set.created_at.isoformat() + 'Z',
                    'updated_at': flashcard_set.updated_at.isoformat() + 'Z',
                    'is_recent': (datetime.now(UTC) - flashcard_set.updated_at).days < 3
                })
            except json.JSONDecodeError as e:
                logger.warning(f"Error parsing flashcard data for ID {flashcard_set.id}: {e}")
                continue
        
        logger.info(f"Returning {len(set_list)} flashcard sets for user {user_id}")
        
        # Return as flashcardSets to match frontend expectation
        return jsonify({
            'flashcardSets': set_list
        })
        
    except Exception as e:
        logger.exception("Error fetching flashcard history: %s", e)
        return jsonify({
            'flashcardSets': []
        }), 500
    
@app.route('/load_flashcards/<int:set_id>', methods=['GET'])
def load_flashcards(set_id):
    """Load a specific flashcard set from history"""
    if 'loggedin' not in session:
        return jsonify({'error': 'Login required to load flashcards.'}), 401
    
    user_id = session['id']
    
    try:
        flashcard_set = FlashcardSet.query.filter_by(id=set_id, user_id=user_id).first()
        
        if not flashcard_set:
            return jsonify({'error': 'Flashcard set not found or access denied'}), 404
        
        # Parse stored data
        flashcards = json.loads(flashcard_set.flashcards_data) if flashcard_set.flashcards_data else []
        mastered_cards = json.loads(flashcard_set.mastered_cards) if flashcard_set.mastered_cards else []
        
        return jsonify({
            'success': True,
            'flashcardSet': {
                'title': flashcard_set.title,
                'content': flashcard_set.content,
                'flashcards': flashcards,
                'masteredCards': mastered_cards,
                'studySessions': flashcard_set.study_sessions,
                'totalStudyTime': flashcard_set.total_study_time
            }
        })
        
    except Exception as e:
        logger.exception("Error loading flashcard set: %s", e)
        return jsonify({'error': 'Failed to load flashcard set'}), 500

@app.route('/update_flashcard_progress', methods=['POST'])
def update_flashcard_progress():
    """Update progress for a specific flashcard set"""
    if 'loggedin' not in session:
        return jsonify({'error': 'Login required to update progress.'}), 401
    
    user_id = session['id']
    data = request.get_json() or {}
    
    required_fields = ['set_id', 'masteredCards', 'studySessions', 'totalStudyTime']
    for field in required_fields:
        if field not in data:
            return jsonify({'error': f'Missing required field: {field}'}), 400
    
    try:
        flashcard_set = FlashcardSet.query.filter_by(id=data['set_id'], user_id=user_id).first()
        
        if not flashcard_set:
            return jsonify({'error': 'Flashcard set not found or access denied'}), 404
        
        # Update progress data
        flashcard_set.mastered_cards = json.dumps(data['masteredCards'])
        flashcard_set.study_sessions = data['studySessions']
        flashcard_set.total_study_time = data['totalStudyTime']
        flashcard_set.updated_at = datetime.now(UTC)
        
        # Update individual card progress records
        FlashcardProgress.query.filter_by(flashcard_set_id=data['set_id'], user_id=user_id).delete()
        
        for card_index in data['masteredCards']:
            progress = FlashcardProgress(
                flashcard_set_id=data['set_id'],
                user_id=user_id,
                card_index=card_index,
                mastered=True,
                last_reviewed=datetime.now(UTC),
                review_count=1
            )
            db.session.add(progress)
        
        db.session.commit()
        return jsonify({'success': True, 'message': 'Progress updated successfully!'})
        
    except Exception as e:
        db.session.rollback()
        logger.exception("Error updating flashcard progress: %s", e)
        return jsonify({'error': 'Failed to update progress'}), 500

@app.route('/delete_flashcards/<int:set_id>', methods=['DELETE'])
def delete_flashcards(set_id):
    """Delete a flashcard set from history"""
    if 'loggedin' not in session:
        return jsonify({'error': 'Login required to delete flashcards.'}), 401
    
    user_id = session['id']
    
    try:
        flashcard_set = FlashcardSet.query.filter_by(id=set_id, user_id=user_id).first()
        
        if not flashcard_set:
            return jsonify({'error': 'Flashcard set not found or access denied'}), 404
        
        # Delete associated progress records first
        FlashcardProgress.query.filter_by(flashcard_set_id=set_id).delete()
        
        # Delete the flashcard set
        db.session.delete(flashcard_set)
        db.session.commit()
        
        return jsonify({'success': True, 'message': 'Flashcard set deleted successfully!'})
        
    except Exception as e:
        db.session.rollback()
        logger.exception("Error deleting flashcard set: %s", e)
        return jsonify({'error': 'Failed to delete flashcard set'}), 500

# Enhanced flashcard analytics
@app.route('/flashcard_analytics', methods=['POST'])
def flashcard_analytics():
    """Analyze flashcard set and provide insights"""
    try:
        data = request.get_json()
        flashcards = data.get('flashcards', [])
        mastered_cards = data.get('masteredCards', [])
        user_id = session.get('id')
        
        if not flashcards:
            return jsonify({'error': 'No flashcards provided'}), 400
            
        # Basic analytics
        total_cards = len(flashcards)
        mastered_count = len(mastered_cards)
        mastery_rate = (mastered_count / total_cards) * 100 if total_cards > 0 else 0
        
        # Content analysis
        avg_question_length = sum(len(card.get('question', '')) for card in flashcards) / total_cards if total_cards > 0 else 0
        avg_answer_length = sum(len(card.get('answer', '')) for card in flashcards) / total_cards if total_cards > 0 else 0
        
        # Difficulty estimation based on content length and complexity
        complexity_score = min((avg_question_length + avg_answer_length) / 50 * 100, 100)
        
        analytics = {
            'totalCards': total_cards,
            'masteredCards': mastered_count,
            'masteryRate': round(mastery_rate, 1),
            'remainingCards': total_cards - mastered_count,
            'averageQuestionLength': round(avg_question_length, 1),
            'averageAnswerLength': round(avg_answer_length, 1),
            'complexityScore': round(complexity_score, 1),
            'estimatedStudyTime': total_cards * 2,  # 2 minutes per card estimate
            'recommendations': [],
            'studyTips': [
                "Review cards daily for best retention",
                "Focus on unmastered cards first",
                "Use spaced repetition for difficult cards"
            ]
        }
        
        # Generate recommendations
        if mastery_rate < 25:
            analytics['recommendations'].append('Focus on mastering basic concepts first')
        if avg_question_length > 100:
            analytics['recommendations'].append('Consider simplifying long questions')
        if avg_answer_length > 150:
            analytics['recommendations'].append('Break down complex answers into smaller parts')
            
        # If user is logged in, track analytics
        if user_id:
            try:
                logger.info(f"User {user_id} analyzed flashcard set with {total_cards} cards, {mastery_rate}% mastery")
            except Exception as e:
                logger.warning("Failed to track flashcard analytics: %s", e)
            
        return jsonify(analytics)
        
    except Exception as e:
        logger.exception("Flashcard analytics failed: %s", e)
        return jsonify({'error': 'Analytics generation failed'}), 500

# Website chatbot
@app.route('/website_chat', methods=['POST'])
def website_chat():
    if client is None:
        return jsonify({'answer': 'OpenAI API key missing.'}), 500
    if not WEBSITE_INFO:
        return jsonify({'answer': 'Website info unavailable.'}), 500
    data = request.get_json() or {}
    query = data.get('query', '').strip()
    if not query:
        return jsonify({'answer': 'Please enter a question.'}), 400
    context = json.dumps(WEBSITE_INFO, indent=2)
    prompt = f"Website Info:\n{context}\n\nQuestion: {query}\nAnswer concisely using only the info above."
    try:
        resp = client.chat.completions.create(
            model="gpt-4o-mini",
            messages=[{"role":"system","content":"You are a helpful website assistant."},
                      {"role":"user","content":prompt}],
            temperature=0.1,
            max_tokens=400
        )
        return jsonify({'answer': resp.choices[0].message.content.strip()})
    except RateLimitError as e:
        error_msg = e.response.json().get('error', {}).get('message', '') if e.response else str(e)
        wait_match = re.search(r'try again in ([\dhm\s.]+)s?\.?\s*$', error_msg, re.IGNORECASE)
        wait_time = wait_match.group(1).strip() if wait_match else "a few minutes"
        return jsonify({'error': f'API rate limit exceeded. Please wait {wait_time} and try again. Upgrade limits at https://platform.openai.com/account/billing.'}), 429
    except Exception as e:
        logger.exception("Website chat failed: %s", e)
        return jsonify({'answer': 'Error processing request.'}), 500

# -------------------- Database Table Check --------------------
def check_and_create_tables():
    """Ensure all database tables are created"""
    with app.app_context():
        try:
            inspector = db.inspect(db.engine)
            tables = inspector.get_table_names()
            logger.info("Available tables: %s", tables)
            
            # Check if all required tables exist
            required_tables = ['users', 'chat_sessions', 'chat_messages', 'roadmap_history', 'roadmap_progress', 'flashcard_sets', 'flashcard_progress']
            missing_tables = [table for table in required_tables if table not in tables]
            
            if missing_tables:
                logger.info("Creating missing database tables: %s", missing_tables)
                db.create_all()
                logger.info("Database tables created successfully")
            else:
                logger.info("All required database tables exist")
                
        except Exception as e:
            logger.exception("Error checking/creating database tables: %s", e)

# -------------------- App start --------------------
if __name__ == '__main__':
    # Check and create tables on startup
    check_and_create_tables()
    
    load_roadmap_data()
    load_website_info()
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=True)