from flask_sqlalchemy import SQLAlchemy
from datetime import datetime

db = SQLAlchemy()

class Patient(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    name = db.Column(db.String(100), nullable=False)
    email = db.Column(db.String(120), unique=True, nullable=True) # Nullable for guest migration
    password_hash = db.Column(db.String(200), nullable=True)
    registration_date = db.Column(db.DateTime, default=datetime.utcnow)
    reports = db.relationship('Report', backref='patient', lazy=True, cascade="all, delete-orphan")

class Report(db.Model):
    id = db.Column(db.Integer, primary_key=True)
    patient_id = db.Column(db.Integer, db.ForeignKey('patient.id'), nullable=False)
    symptom_percentage = db.Column(db.Integer)
    symptom_risk = db.Column(db.String(20))
    image_label = db.Column(db.String(100))
    confidence = db.Column(db.String(20))
    condition = db.Column(db.String(50))
    final_assessment = db.Column(db.Text)
    doctor_recommendation = db.Column(db.Text)
    pdf_filename = db.Column(db.String(200))
    created_at = db.Column(db.DateTime, default=datetime.utcnow)
