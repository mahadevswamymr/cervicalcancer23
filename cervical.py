import os
from dotenv import load_dotenv
import cv2
import numpy as np
from flask import Flask, request, render_template, redirect, url_for, session, send_file
from werkzeug.utils import secure_filename
from fpdf import FPDF
from tensorflow.keras.models import Sequential, load_model
from tensorflow.keras.layers import Conv2D, MaxPooling2D, Flatten, Dense, Dropout
from tensorflow.keras.utils import to_categorical
from sklearn.model_selection import train_test_split
from werkzeug.security import generate_password_hash, check_password_hash
from functools import wraps
from models import db, Patient, Report

load_dotenv()

app = Flask(__name__)
app.secret_key = os.getenv('SECRET_KEY', 'default_secret_key_for_dev_12345')

# Production Database Configuration
# Logic to handle Render/Heroku PostgreSQL naming quirks
database_url = os.getenv('DATABASE_URL')
if database_url and database_url.startswith("postgres://"):
    database_url = database_url.replace("postgres://", "postgresql://", 1)

app.config['SQLALCHEMY_DATABASE_URI'] = database_url or 'sqlite:///cervical_analysis.db'
app.config['SQLALCHEMY_TRACK_MODIFICATIONS'] = False

db.init_app(app)

UPLOAD_FOLDER = 'uploads'
PDF_FOLDER = 'pdf_reports'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(PDF_FOLDER, exist_ok=True)

# Symptoms Weightage
SYMPTOMS = {
    "Abnormal Vaginal Bleeding": 15,
    "Unusual Vaginal Discharge": 15,
    "Pelvic Pain": 20,
    "Pain During Intercourse": 10,
    "Lower Back Pain": 5,
    "Fatigue": 5,
    "Weight Loss": 5,
    "Leg Pain or Swelling": 5,
    "Loss of Appetite": 10,
    "Bleeding After Menopause": 10
}

# Image Loading & Model Preparation
def load_images(data_path):
    images = []
    labels = []
    if not os.path.exists(data_path):
        return np.array([]), np.array([]), []
    classes = sorted(os.listdir(data_path))
    for label_index, class_name in enumerate(classes):
        class_path = os.path.join(data_path, class_name)
        if not os.path.isdir(class_path):
            continue
        for img_name in os.listdir(class_path):
            img_path = os.path.join(class_path, img_name)
            img = cv2.imread(img_path)
            if img is not None:
                img = cv2.resize(img, (64, 64))
                images.append(img)
                labels.append(label_index)
    return np.array(images), np.array(labels), classes

# Global variable for class names
class_names = []

def get_model():
    global class_names
    model_path = "cervical_cancer_model.h5"
    if not os.path.exists(model_path):
        print("Training model...")
        X, y, class_names = load_images("dataset/train")
        if len(class_names) == 0:
            print("Error: No training data found.")
            return None
        X = X / 255.0
        y = to_categorical(y)
        X_train, X_val, y_train, y_val = train_test_split(X, y, test_size=0.2, random_state=42)

        model = Sequential([
            Conv2D(32, (3, 3), activation='relu', input_shape=(64, 64, 3)),
            MaxPooling2D(2, 2),
            Conv2D(64, (3, 3), activation='relu'),
            MaxPooling2D(2, 2),
            Flatten(),
            Dense(128, activation='relu'),
            Dropout(0.5),
            Dense(len(class_names), activation='softmax')
        ])

        model.compile(optimizer='adam', loss='categorical_crossentropy', metrics=['accuracy'])
        model.fit(X_train, y_train, epochs=10, validation_data=(X_val, y_val))
        model.save(model_path)
        return model
    else:
        print("Loading model...")
        X_ref, y_ref, class_names = load_images("dataset/train")
        return load_model(model_path)

model = get_model()

# Helper Functions
def predict_image(image_path):
    if not model or not os.path.exists(image_path):
        return None
    img = cv2.imread(image_path)
    if img is None:
        return None
    img = cv2.resize(img, (64, 64))
    img = img / 255.0
    img = np.expand_dims(img, axis=0)
    predictions = model.predict(img)
    predicted_index = np.argmax(predictions)
    confidence = predictions[0][predicted_index]
    
    label = class_names[predicted_index] if predicted_index < len(class_names) else "Unknown"
    
    result = {
        "label": label,
        "confidence": f"{confidence * 100:.2f}%",
        "condition": "Dangerous" if "Carcinoma" in label or "Dysplastic" in label else "Normal"
    }
    return result

def analyze_symptoms(selected):
    total = sum(SYMPTOMS.values())
    score = sum(weight for i, (symptom, weight) in enumerate(SYMPTOMS.items()) if selected.get(f'symptom_{i}') == 'yes')
    percent = round((score / total) * 100)
    risk = "Low" if percent < 30 else "Moderate" if percent < 60 else "High"
    return percent, risk

def generate_pdf(name, result):
    pdf = FPDF()
    pdf.add_page()
    pdf.set_font("Arial", 'B', size=16)
    pdf.cell(200, 10, txt="Cervical Cancer Analysis Report", ln=True, align="C")
    pdf.ln(10)
    
    pdf.set_font("Arial", size=12)
    pdf.cell(200, 10, txt=f"Patient Name: {name}", ln=True)
    pdf.cell(200, 10, txt=f"Risk Score: {result['symptom_percentage']}% ({result['symptom_risk']})", ln=True)
    
    if result.get("image_result"):
        pdf.ln(5)
        pdf.set_font("Arial", 'B', size=12)
        pdf.cell(200, 10, txt="AI Imaging Results:", ln=True)
        pdf.set_font("Arial", size=12)
        pdf.cell(200, 10, txt=f"Predicted Label: {result['image_result']['label']}", ln=True)
        pdf.cell(200, 10, txt=f"Confidence: {result['image_result']['confidence']}", ln=True)
        pdf.cell(200, 10, txt=f"Classification: {result['image_result']['condition']}", ln=True)
    
    pdf.ln(10)
    pdf.set_font("Arial", 'B', size=12)
    pdf.cell(200, 10, txt="Clinical Assessment:", ln=True)
    pdf.set_font("Arial", size=12)
    pdf.multi_cell(0, 10, txt=result['final_assessment'])
    
    pdf.ln(5)
    pdf.set_font("Arial", 'B', size=12)
    pdf.cell(200, 10, txt="Doctor's Recommendations:", ln=True)
    pdf.set_font("Arial", size=12)
    pdf.multi_cell(0, 10, txt=result['doctor_recommendation'])
    
    filename = secure_filename(f"{name.replace(' ', '_')}_{np.random.randint(1000, 9999)}.pdf")
    path = os.path.join(PDF_FOLDER, filename)
    pdf.output(path)
    return filename

# Routes
@app.route('/')
def index():
    user_id = session.get('user_id')
    patient = Patient.query.get(user_id) if user_id else None
    return render_template('index.html', symptoms=list(SYMPTOMS.keys()), patient=patient)

@app.route('/register', methods=['GET', 'POST'])
def register():
    if request.method == 'POST':
        name = request.form['name']
        email = request.form['email']
        password = request.form['password']
        
        if Patient.query.filter_by(email=email).first():
            return "Email already exists", 400
            
        hashed_pw = generate_password_hash(password)
        new_patient = Patient(name=name, email=email, password_hash=hashed_pw)
        db.session.add(new_patient)
        db.session.commit()
        session['user_id'] = new_patient.id
        return redirect(url_for('index'))
    return render_template('register.html')

@app.route('/login', methods=['GET', 'POST'])
def login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        patient = Patient.query.filter_by(email=email).first()
        
        if patient and check_password_hash(patient.password_hash, password):
            session['user_id'] = patient.id
            return redirect(url_for('dashboard'))
        return "Invalid credentials", 401
    return render_template('login.html')

@app.route('/logout')
def logout():
    session.clear()
    return redirect(url_for('index'))

@app.route('/dashboard')
def dashboard():
    user_id = session.get('user_id')
    if not user_id:
        return redirect(url_for('login'))
    patient = Patient.query.get(user_id)
    return render_template('dashboard.html', patient=patient, reports=patient.reports)

@app.route('/learn')
def education_hub():
    return render_template('education.html')

@app.route('/predict', methods=['POST'])
def predict():
    name = request.form['patient_name']
    symptoms_selected = request.form.to_dict()
    symptom_percentage, risk_level = analyze_symptoms(symptoms_selected)

    result = {
        "symptom_percentage": symptom_percentage,
        "symptom_risk": risk_level,
        "image_result": None
    }

    image_file = request.files.get('image')
    image_label = None
    confidence = None
    condition = None

    if image_file and image_file.filename:
        filename = secure_filename(image_file.filename)
        image_path = os.path.join(UPLOAD_FOLDER, filename)
        image_file.save(image_path)
        img_res = predict_image(image_path)
        result["image_result"] = img_res
        if img_res:
            image_label = img_res["label"]
            confidence = img_res["confidence"]
            condition = img_res["condition"]

    # Final logic
    if risk_level == "High" or (condition == "Dangerous"):
        final_assessment = "High risk detected. Immediate medical intervention is advised."
        doctor_recommendation = "Consult a gynecologist immediately. Early intervention is critical."
    elif risk_level == "Moderate":
        final_assessment = "Moderate risk detected. Medical consultation recommended."
        doctor_recommendation = "Schedule an appointment for detailed screening and evaluation."
    else:
        final_assessment = "Low risk detected. Routine check-ups advised."
        doctor_recommendation = "Continue annual health screenings and maintain a healthy lifestyle."

    result["final_assessment"] = final_assessment
    result["doctor_recommendation"] = doctor_recommendation
    pdf_filename = generate_pdf(name, result)
    result["pdf_filename"] = pdf_filename

    # Save to Database
    user_id = session.get('user_id')
    if user_id:
        patient = Patient.query.get(user_id)
    else:
        # For non-logged in users, we just create/update a patient by name
        patient = Patient.query.filter_by(name=name, email=None).first()
        if not patient:
            patient = Patient(name=name)
            db.session.add(patient)
            db.session.commit()
    
    new_report = Report(
        patient_id=patient.id,
        symptom_percentage=symptom_percentage,
        symptom_risk=risk_level,
        image_label=image_label,
        confidence=confidence,
        condition=condition,
        final_assessment=final_assessment,
        doctor_recommendation=doctor_recommendation,
        pdf_filename=pdf_filename
    )
    db.session.add(new_report)
    db.session.commit()

    return render_template('report.html', name=name, result=result)

@app.route('/admin/login', methods=['GET', 'POST'])
def admin_login():
    if request.method == 'POST':
        email = request.form['email']
        password = request.form['password']
        # Hardcoded for demo presentation as per plan
        if email == 'admin@cervicalai.org' and password == 'admin123':
            session['is_admin'] = True
            return redirect(url_for('admin_dashboard'))
        return "Invalid administrator credentials", 401
    return render_template('admin_login.html')

@app.route('/admin/logout')
def admin_logout():
    session.pop('is_admin', None)
    return redirect(url_for('index'))

@app.route('/admin')
def admin_dashboard():
    if not session.get('is_admin'):
        return redirect(url_for('admin_login'))
    reports = Report.query.order_by(Report.created_at.desc()).all()
    return render_template('admin.html', reports=reports)

@app.route('/delete/<int:report_id>')
def delete_report(report_id):
    report = Report.query.get(report_id)
    if report:
        try:
            pdf_path = os.path.join(PDF_FOLDER, report.pdf_filename)
            if os.path.exists(pdf_path):
                os.remove(pdf_path)
        except:
            pass
        db.session.delete(report)
        db.session.commit()
    return redirect(url_for('admin_dashboard'))

@app.route('/report/<filename>')
def serve_pdf(filename):
    return send_file(os.path.join(PDF_FOLDER, filename), as_attachment=True)

@app.route('/view_pdf/<filename>')
def view_pdf(filename):
    return send_file(os.path.join(PDF_FOLDER, filename), mimetype='application/pdf')

# SEO Routes
@app.route('/robots.txt')
def robots():
    return send_file('static/robots.txt')

@app.route('/sitemap.xml')
def sitemap():
    return send_file('static/sitemap.xml')

if __name__ == '__main__':
    with app.app_context():
        # db.drop_all() # Reset logic for schema updates
        db.create_all()
    
    port = int(os.environ.get('PORT', 5000))
    app.run(host='0.0.0.0', port=port, debug=False)