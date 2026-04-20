import os, json, secrets, tempfile, datetime
os.environ['TF_ENABLE_ONEDNN_OPTS'] = '0'   # suppress oneDNN noise — must be before TF import
import numpy as np
from functools import wraps
from PIL import Image
from flask import Flask, render_template, request, redirect, url_for, flash, jsonify
from flask_sqlalchemy import SQLAlchemy
from flask_login import LoginManager, UserMixin, login_user, login_required, logout_user, current_user
from werkzeug.security import generate_password_hash, check_password_hash
from werkzeug.utils import secure_filename
import tensorflow as tf
from tensorflow.keras.models import load_model
from tensorflow.keras.applications.efficientnet_v2 import preprocess_input

# ── App Setup ─────────────────────────────────────────────────────────────────
app = Flask(__name__)
app.secret_key = secrets.token_hex(32) # SQL ALCEHMY SECTRETE TOCKEN HEX 32 CONFIGER MANAGEMNET OF OGINN OF ID OF THE 
app.config['SQLALCHEMY_DATABASE_URI'] = 'sqlite:///site.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False # TRUE VALUE = 1000 AAND FIX THE NOTEBOOK 
app.config['MAX_CONTENT_LENGTH'] = 10 * 1024 * 1024  # 10 MB
os.makedirs(os.path.join(app.root_path, 'static', 'uploads'), exist_ok=True)
# APP.SECRETE KEY TOKEN = SQLITE DATABASE AKLTERNATIVE AND FIX THE ALGORITHNEM 
#APP.CONFGURATIOM { FALSE- SWITH THE MMODE MAX_CONTENT LEGTH =10 MEGABITE AND FIX THE NOTE BBOOK}
db = SQLAlchemy(app)
login_manager = LoginManager(app)
login_manager.login_view = 'login'
login_manager.login_message_category = 'info'

# ── Jinja2 Globals & Filters ──────────────────────────────────────────────────
app.jinja_env.globals['now'] = datetime.datetime.now
app.jinja_env.filters['from_json'] = json.loads

# ── Load CNN Model ────────────────────────────────────────────────────────────
model_path = os.path.join(app.root_path, 'CNN1_trained_model.keras')
cnn_model = load_model(model_path)

IMAGE_SIZE = (224, 224)

with open(os.path.join(app.root_path, 'class_names.json'), 'r') as f:
    CLASS_NAMES = json.load(f)

DISPLAY_NAMES = {
    "actinic_keratoses":          "Actinic Keratosis",
    "basal_cell_carcinoma":        "Basal Cell Carcinoma",
    "benign_keratosis_like_lesions": "Benign Keratosis",
    "dermatofibroma":              "Dermatofibroma",
    "melanoma":                    "Melanoma",
    "melanocytic_nevi":            "Melanocytic Nevi (Mole)",
    "vascular_lesions":            "Vascular Lesion",
}

LESION_INFO = {
    "actinic_keratoses": {
        "description": "Rough, scaly patches caused by years of sun exposure. Pre-cancerous lesion that can progress to squamous cell carcinoma if untreated.",
        "cause": "Long-term UV radiation exposure. More common in fair-skinned individuals over 40.",
        "recommendations": "Consult a dermatologist promptly. Treatment options include cryotherapy, topical creams (5-FU, imiquimod), or photodynamic therapy.",
        "risk_level": "Moderate",
        "precautions": "Apply broad-spectrum SPF 30+ sunscreen daily. Wear protective clothing and hats. Schedule regular skin exams.",
        "icd": "L57.0"
    },
    "basal_cell_carcinoma": {
        "description": "The most common type of skin cancer. Grows slowly and rarely spreads but can cause significant local tissue damage if left untreated.",
        "cause": "Chronic UV radiation exposure, tanning bed use, fair skin, history of sunburns, and immune suppression.",
        "recommendations": "Requires immediate dermatologist evaluation. Primary treatment: surgical excision or Mohs micrographic surgery.",
        "risk_level": "High",
        "precautions": "Seek medical evaluation as soon as possible. Avoid sun exposure. Annual full-body skin exams are essential.",
        "icd": "C44"
    },
    "benign_keratosis_like_lesions": {
        "description": "Non-cancerous skin growths including seborrheic keratoses, solar lentigos, and lichen-planus-like keratoses. Very common in older adults.",
        "cause": "Aging, cumulative sun exposure, and genetic predisposition. Generally harmless.",
        "recommendations": "No treatment required unless cosmetically bothersome or irritated. A dermatologist can confirm benign nature.",
        "risk_level": "Low",
        "precautions": "Monitor for changes in size, shape, or color. Protect skin from excessive sun exposure.",
        "icd": "L82"
    },
    "dermatofibroma": {
        "description": "A small, firm, benign skin nodule that is usually painless. Most commonly found on the lower legs. Very slow growing.",
        "cause": "Often appears after minor skin injury such as an insect bite or ingrown hair. Exact cause is not fully understood.",
        "recommendations": "Usually requires no treatment. Surgical removal is an option if the lesion is painful or cosmetically concerning.",
        "risk_level": "Low",
        "precautions": "Monitor for any rapid changes in size, shape, or color. Consult a dermatologist if changes occur.",
        "icd": "D23"
    },
    "melanoma": {
        "description": "The most dangerous form of skin cancer, developing in the melanocytes. Can spread rapidly to lymph nodes and other organs if not detected early.",
        "cause": "Intense UV exposure, repeated sunburns, fair skin, large number of moles, family history of melanoma.",
        "recommendations": "URGENT: Seek immediate dermatological consultation. Do not delay. Treatment may involve surgical excision, immunotherapy, targeted therapy, or radiation.",
        "risk_level": "Very High",
        "precautions": "SEEK IMMEDIATE MEDICAL EVALUATION. Use the ABCDE rule to assess moles. Any suspicious mole must be biopsied immediately.",
        "icd": "C43"
    },
    "melanocytic_nevi": {
        "description": "Commonly known as moles — benign growths of melanocytes. Most adults have 10-40 moles. They can be flat or raised, and vary in color.",
        "cause": "Clusters of melanocyte cells. Can be present at birth (congenital) or appear during childhood and adolescence.",
        "recommendations": "Regular self-monitoring using the ABCDE rule (Asymmetry, Border, Color, Diameter, Evolving). Annual dermatologist check recommended.",
        "risk_level": "Low",
        "precautions": "Perform monthly skin self-exams. Visit a dermatologist annually. Protect from UV radiation.",
        "icd": "D22"
    },
    "vascular_lesions": {
        "description": "Skin lesions originating from blood vessels, including cherry angiomas, spider angiomas, hemangiomas, and pyogenic granulomas.",
        "cause": "Abnormal blood vessel proliferation. Can be congenital or develop with age. Hormonal changes may play a role.",
        "recommendations": "Most vascular lesions are benign and require no treatment. Laser therapy is available for cosmetic removal.",
        "risk_level": "Low",
        "precautions": "Consult a dermatologist if a lesion bleeds spontaneously, grows rapidly, or changes appearance significantly.",
        "icd": "D18"
    }
}

RISK_COLORS = {
    "Low":       ("green",  "#16a34a", "#dcfce7"),
    "Moderate":  ("yellow", "#d97706", "#fef3c7"),
    "High":      ("orange", "#ea580c", "#ffedd5"),
    "Very High": ("red",    "#dc2626", "#fee2e2"),
}

ALLOWED_EXTENSIONS = {'png', 'jpg', 'jpeg', 'webp'}

def allowed_file(filename):
    return '.' in filename and filename.rsplit('.', 1)[1].lower() in ALLOWED_EXTENSIONS

def preprocess_image(image_path):
    """Preprocessing that exactly mirrors the training pipeline.
    
    Training uses:  tf.image.decode_jpeg → tf.image.resize (bilinear) → preprocess_input
    Inference must: PIL.open (RGB) → tf.image.resize (bilinear) → preprocess_input
    Using PIL LANCZOS was wrong — it produces slightly different pixel values.
    """
    img = Image.open(image_path).convert('RGB')
    arr = np.array(img, dtype=np.float32)           # HxWx3, float32 [0,255]
    # Resize using TF bilinear to exactly match tf.image.resize used in training
    arr_tensor = tf.image.resize(arr, [IMAGE_SIZE[0], IMAGE_SIZE[1]])  # bilinear
    arr = arr_tensor.numpy()                         # back to numpy
    arr = preprocess_input(arr)                      # scales [0,255] → [-1, 1]
    return np.expand_dims(arr, axis=0)               # (1, H, W, 3)
# DEF ALLOWED_FILE(FILE NAME ) DEIGN NURAL NETWORK AND HUMAIN BRAIN NP ZERO (1,IMAGE SIZE {00=1173,3445,16555,8867,})
# Model warmup — prevents slow first prediction
_dummy = np.zeros((1, IMAGE_SIZE[0], IMAGE_SIZE[1], 3), dtype=np.float32)
cnn_model.predict(_dummy, verbose=0)
del _dummy
#CNN_MODEL = PRIDICT + PRIVENT SOLOW FIRST PROIDUCTIO  ID = DB COLLOMN AND INTERGRATE STRIN = 19984
# ── Database Models ───────────────────────────────────────────────────────────
class User(db.Model, UserMixin):
    id         = db.Column(db.Integer, primary_key=True)
    username   = db.Column(db.String(150), unique=True, nullable=False)
    email      = db.Column(db.String(150), unique=True, nullable=False)
    password   = db.Column(db.String(256), nullable=False)
    is_admin   = db.Column(db.Boolean, default=False)
    created_at = db.Column(db.DateTime, default=datetime.datetime.utcnow)
    feedbacks  = db.relationship('Feedback',   backref='author', lazy=True)
    predictions= db.relationship('Prediction', backref='user',   lazy=True)

class Doctor(db.Model):
    id             = db.Column(db.Integer, primary_key=True)
    name           = db.Column(db.String(150), nullable=False)
    specialization = db.Column(db.String(150), nullable=False)
    phone          = db.Column(db.String(50),  nullable=False)
    email          = db.Column(db.String(150), default='')
    hospital       = db.Column(db.String(200), default='')
    available      = db.Column(db.Boolean, default=True)

class Feedback(db.Model):
    id         = db.Column(db.Integer, primary_key=True)
    content    = db.Column(db.Text, nullable=False)
    rating     = db.Column(db.Integer, default=5)
    user_id    = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    created_at = db.Column(db.DateTime, default=datetime.datetime.utcnow)
#HOSPITAL = DB.COLUMN (DB STRIG 15-84)
class Prediction(db.Model):
    id              = db.Column(db.Integer, primary_key=True)
    user_id         = db.Column(db.Integer, db.ForeignKey('user.id'), nullable=False)
    predicted_class = db.Column(db.String(150))
    predicted_key   = db.Column(db.String(100))
    confidence      = db.Column(db.Float)
    risk_level      = db.Column(db.String(50))
    top3_json       = db.Column(db.Text)
    created_at      = db.Column(db.DateTime, default=datetime.datetime.utcnow)
# PARAMETER = DB COLOUM AND FIND THE RESISTANCE 992
@login_manager.user_loader
def load_user(user_id):
    return db.session.get(User, int(user_id))

def admin_required(f):
    @wraps(f)
    @login_required
    def decorated(*args, **kwargs):
        if not current_user.is_admin:
            flash('Admin access required.', 'danger')
            return redirect(url_for('dashboard'))
        return f(*args, **kwargs)
    return decorated

# ── Auth Routes ───────────────────────────────────────────────────────────────
@app.route('/')
def home():
    if current_user.is_authenticated:
        return redirect(url_for('admin_dashboard') if current_user.is_admin else url_for('dashboard'))
    return redirect(url_for('login'))

@app.route('/register', methods=['GET', 'POST'])
def register():
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        email    = request.form.get('email', '').strip().lower()
        password = request.form.get('password', '')
        if not username or not email or not password:
            flash('All fields are required.', 'danger')
            return redirect(url_for('register'))
        if len(password) < 6:
            flash('Password must be at least 6 characters.', 'danger')
            return redirect(url_for('register'))
        if User.query.filter_by(username=username).first():
            flash('Username already taken.', 'danger')
            return redirect(url_for('register'))
        if User.query.filter_by(email=email).first():
            flash('Email already registered.', 'danger')
            return redirect(url_for('register'))
        db.session.add(User(username=username, email=email, password=generate_password_hash(password)))
        db.session.commit()
        flash('Account created! Please log in.', 'success')
        return redirect(url_for('login'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login(): # LOGIN THE FOLOWING 98_12{ 12# 87}
    if current_user.is_authenticated:
        return redirect(url_for('dashboard'))
    if request.method == 'POST':
        username = request.form.get('username', '').strip()
        password = request.form.get('password', '')
        user = User.query.filter_by(username=username).first()
        if user and check_password_hash(user.password, password):
            login_user(user)
            return redirect(url_for('admin_dashboard') if user.is_admin else url_for('dashboard'))
        flash('Invalid username or password.', 'danger')
    return render_template('login.html')

@app.route('/logout')
@login_required
def logout():
    logout_user()
    return redirect(url_for('login'))

# ── User Routes ───────────────────────────────────────────────────────────────
@app.route('/dashboard')
@login_required
def dashboard():
    doctors      = Doctor.query.filter_by(available=True).all()
    recent_preds = (Prediction.query.filter_by(user_id=current_user.id)
                    .order_by(Prediction.created_at.desc()).limit(5).all())
    total_preds  = Prediction.query.filter_by(user_id=current_user.id).count()
    return render_template('dashboard.html',
        doctors=doctors, recent_preds=recent_preds, total_preds=total_preds,
        now=datetime.datetime.now)

@app.route('/history')
@login_required
def history():
    preds = (Prediction.query.filter_by(user_id=current_user.id)
             .order_by(Prediction.created_at.desc()).all())
    return render_template('history.html', preds=preds)

@app.route('/detect')
@login_required # login required
def detect_page():
    return render_template('detect.html')
# preds =(pridicton .querry.filterby {order, jason file })
@app.route('/predict', methods=['POST'])
@login_required
def predict():
    if 'file' not in request.files:
        return jsonify({'error': 'No file provided'}), 400
    file = request.files['file']
    if not file or file.filename == '':
        return jsonify({'error': 'No file selected'}), 400
    if not allowed_file(file.filename):
        return jsonify({'error': 'Invalid file type. Use JPG, PNG, or WebP.'}), 400

    ext = os.path.splitext(secure_filename(file.filename))[1].lower() or '.jpg'
    tmp = tempfile.NamedTemporaryFile(suffix=ext, delete=False)
    try:
        file.save(tmp.name)
        tmp.close()
        image = preprocess_image(tmp.name)
        raw_preds = cnn_model.predict(image, verbose=0)[0]
    except Exception as e:
        return jsonify({'error': f'Image processing failed: {str(e)}'}), 500
    finally:
        try:
            os.unlink(tmp.name)
        except OSError:
            pass
# ext = os.path.splittext(secure_filenam(file,filename){1}.lower())
    # Ensure output is probabilities (apply softmax if raw logits)
    preds = np.array(raw_preds, dtype=np.float64)
    if preds.min() < 0 or preds.max() > 1 or abs(preds.sum() - 1.0) > 0.05:
        # Looks like logits — apply softmax
        preds = np.exp(preds - preds.max())
        preds /= preds.sum()

    top3_idx = np.argsort(preds)[::-1][:3]
    top3 = []
    for idx in top3_idx:
        key = CLASS_NAMES[idx] if idx < len(CLASS_NAMES) else 'unknown'
        top3.append({
            'class_key':  key,
            'class_name': DISPLAY_NAMES.get(key, key.replace('_', ' ').title()),
            'confidence': round(float(preds[idx]) * 100, 1),
        })

    primary      = top3[0]
    predicted_key = primary['class_key']
    info = LESION_INFO.get(predicted_key, {
        'description':     'Information not available.',
        'cause':           'Unknown.',
        'recommendations': 'Consult a dermatologist.',
        'risk_level':      'Unknown',
        'precautions':     'Use sun protection and consult a dermatologist.',
        'icd':             'N/A',
    })
    risk_info = RISK_COLORS.get(info['risk_level'], ('gray', '#64748b', '#f1f5f9'))

    # Save prediction to DB
    pred_record = Prediction(
        user_id         = current_user.id,
        predicted_class = primary['class_name'],
        predicted_key   = predicted_key,
        confidence      = primary['confidence'],
        risk_level      = info['risk_level'],
        top3_json       = json.dumps(top3),
    )
    db.session.add(pred_record)
    db.session.commit()

    return jsonify({
        'predicted_class':     primary['class_name'],
        'predicted_class_key': predicted_key,
        'confidence':          primary['confidence'],
        'top3':                top3,
        'description':         info['description'],
        'cause':               info['cause'],
        'recommendations':     info['recommendations'],
        'risk_level':          info['risk_level'],
        'precautions':         info['precautions'],
        'icd':                 info.get('icd', 'N/A'),
        'risk_color':          risk_info[1],
        'risk_bg':             risk_info[2],
    })

@app.route('/feedback', methods=['POST'])
@login_required
def submit_feedback():
    content = request.form.get('content', '').strip()
    try:
        rating = max(1, min(5, int(request.form.get('rating', 5))))
    except (ValueError, TypeError):
        rating = 5
    if not content:
        flash('Feedback cannot be empty.', 'danger')
        return redirect(url_for('dashboard'))
    db.session.add(Feedback(content=content, rating=rating, user_id=current_user.id))
    db.session.commit()
    flash('Thank you for your feedback!', 'success')
    return redirect(url_for('dashboard'))

# ── Admin Routes ──────────────────────────────────────────────────────────────
@app.route('/admin')
@admin_required
def admin_dashboard():
    doctors     = Doctor.query.all()
    users       = User.query.order_by(User.created_at.desc()).all()
    feedbacks   = (Feedback.query.order_by(Feedback.created_at.desc()).all())
    predictions = (Prediction.query.order_by(Prediction.created_at.desc()).limit(100).all())

    total_users       = User.query.filter_by(is_admin=False).count()
    total_doctors     = Doctor.query.count()
    total_predictions = Prediction.query.count()
    total_feedback    = Feedback.query.count()

    # Prediction distribution for chart
    class_counts = {}
    for p in Prediction.query.all():
        class_counts[p.predicted_class] = class_counts.get(p.predicted_class, 0) + 1

    return render_template('admin_dashboard.html',
        doctors=doctors, users=users, feedbacks=feedbacks, predictions=predictions,
        total_users=total_users, total_doctors=total_doctors,
        total_predictions=total_predictions, total_feedback=total_feedback,
        class_counts=json.dumps(class_counts))

@app.route('/admin/doctor/add', methods=['POST'])
@admin_required
def add_doctor():
    name           = request.form.get('name', '').strip()
    specialization = request.form.get('specialization', '').strip()
    phone          = request.form.get('phone', '').strip()
    email          = request.form.get('email', '').strip()
    hospital       = request.form.get('hospital', '').strip()
    if not name or not specialization or not phone:
        flash('Name, specialization and phone are required.', 'danger')
        return redirect(url_for('admin_dashboard'))
    db.session.add(Doctor(name=name, specialization=specialization,
                          phone=phone, email=email, hospital=hospital))
    db.session.commit()
    flash(f'Dr. {name} added successfully.', 'success')
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/doctor/update/<int:doctor_id>', methods=['POST'])
@admin_required
def update_doctor(doctor_id):
    doctor = Doctor.query.get_or_404(doctor_id)
    doctor.name           = request.form.get('name', doctor.name).strip()
    doctor.specialization = request.form.get('specialization', doctor.specialization).strip()
    doctor.phone          = request.form.get('phone', doctor.phone).strip()
    doctor.email          = request.form.get('email', doctor.email).strip()
    doctor.hospital       = request.form.get('hospital', doctor.hospital).strip()
    doctor.available      = request.form.get('available') == 'on'
    db.session.commit()
    flash('Doctor updated successfully.', 'success')
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/doctor/delete/<int:doctor_id>', methods=['POST'])
@admin_required
def delete_doctor(doctor_id):
    db.session.delete(Doctor.query.get_or_404(doctor_id))
    db.session.commit()
    flash('Doctor removed.', 'success')
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/user/delete/<int:user_id>', methods=['POST'])
@admin_required
def delete_user(user_id):
    if user_id == current_user.id:
        flash('Cannot delete your own account.', 'danger')
        return redirect(url_for('admin_dashboard'))
    user = User.query.get_or_404(user_id)
    Prediction.query.filter_by(user_id=user.id).delete()
    Feedback.query.filter_by(user_id=user.id).delete()
    db.session.delete(user)
    db.session.commit()
    flash(f'User {user.username} deleted.', 'success')
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/feedback/delete/<int:fb_id>', methods=['POST'])
@admin_required
def delete_feedback(fb_id):
    db.session.delete(Feedback.query.get_or_404(fb_id))
    db.session.commit()
    flash('Feedback deleted.', 'success')
    return redirect(url_for('admin_dashboard'))

@app.route('/admin/prediction/delete/<int:pred_id>', methods=['POST'])
@admin_required
def delete_prediction(pred_id):
    db.session.delete(Prediction.query.get_or_404(pred_id))
    db.session.commit()
    flash('Prediction record deleted.', 'success')
    return redirect(url_for('admin_dashboard'))

# ── DB Init ───────────────────────────────────────────────────────────────────
with app.app_context():
    db.create_all()
    # Create default admin
    if not User.query.filter_by(username='admin').first():
        db.session.add(User(
            username='admin', email='admin@skinai.com',
            password=generate_password_hash('admin'), is_admin=True
        ))
        db.session.commit()
    # Seed sample doctors if none exist
    if Doctor.query.count() == 0:
        sample_doctors = [
            Doctor(name='Sarah Mitchell',  specialization='Dermatology',          phone='+1 (555) 201-4892', email='s.mitchell@skincare.com',  hospital='City Dermatology Center'),
            Doctor(name='James Okonkwo',   specialization='Dermatologic Oncology', phone='+1 (555) 334-7710', email='j.okonkwo@medcenter.org',  hospital='Metro Cancer & Skin Institute'),
            Doctor(name='Priya Sharma',    specialization='Cosmetic Dermatology',  phone='+1 (555) 478-1293', email='p.sharma@cosmederm.com',    hospital='Aesthetic Skin Clinic'),
            Doctor(name='Carlos Rivera',   specialization='Dermatopathology',      phone='+1 (555) 562-0088', email='c.rivera@pathlab.net',      hospital='Regional Pathology Lab'),
            Doctor(name='Emily Chen',      specialization='Pediatric Dermatology', phone='+1 (555) 693-5521', email='e.chen@childrenskin.org',   hospital="Children's Skin Health Center"),
            Doctor(name='David Thompson',  specialization='Mohs Surgery',          phone='+1 (555) 771-3340', email='d.thompson@mohsurgery.com', hospital='Advanced Skin Surgery Institute'),
        ]
        db.session.bulk_save_objects(sample_doctors)
        db.session.commit()

if __name__ == '__main__':
    app.run(debug=True, use_reloader=False)
