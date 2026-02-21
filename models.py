# models.py - Database models for analytics
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, JSON, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import relationship
from datetime import datetime

Base = declarative_base()

class Infant(Base):
    """Store infant profiles and baselines"""
    __tablename__ = "infants"
    
    id = Column(Integer, primary_key=True, index=True)
    user_id = Column(String, index=True)
    infant_name = Column(String)
    date_of_birth = Column(DateTime)
    gender = Column(String)
    created_at = Column(DateTime, default=datetime.utcnow)
    
    baseline_heart_rate = Column(Float, nullable=True)
    baseline_temp = Column(Float, nullable=True)
    baseline_oxygen = Column(Float, nullable=True)
    baseline_sleep_duration = Column(Float, nullable=True)
    
    predictions = relationship("CryPrediction", back_populates="infant")
    health_records = relationship("HealthRecord", back_populates="infant")

class CryPrediction(Base):
    """Store all AI-based cry classifications with metadata"""
    __tablename__ = "cry_predictions"
    
    id = Column(Integer, primary_key=True, index=True)
    infant_id = Column(Integer, ForeignKey("infants.id"))
    
    predicted_label = Column(String)
    confidence_scores = Column(JSON)
    max_confidence = Column(Float)
    
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    recording_duration = Column(Float)
    
    mfcc_mean = Column(Float)
    spectral_centroid = Column(Float)
    
    infant = relationship("Infant", back_populates="predictions")
    health_context = relationship("HealthRecord", back_populates="prediction", uselist=False)

class HealthRecord(Base):
    """Store infant health parameters alongside predictions"""
    __tablename__ = "health_records"

    id = Column(Integer, primary_key=True, index=True)
    infant_id = Column(Integer, ForeignKey("infants.id"))
    prediction_id = Column(Integer, ForeignKey("cry_predictions.id"), nullable=True)

    heart_rate = Column(Float)
    body_temperature = Column(Float)
    oxygen_saturation = Column(Float)
    sleep_duration = Column(Float)

    height = Column(Float, nullable=True)
    weight = Column(Float, nullable=True)

    respiratory_rate = Column(Float, nullable=True)
    blood_pressure_systolic = Column(Float, nullable=True)
    blood_pressure_diastolic = Column(Float, nullable=True)

    feeding_status = Column(String, nullable=True)
    diaper_status = Column(String, nullable=True)

    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    notes = Column(String, nullable=True)

    infant = relationship("Infant", back_populates="health_records")
    prediction = relationship("CryPrediction", back_populates="health_context")

class AnalyticsInsight(Base):
    """Cache analytics computations for performance"""
    __tablename__ = "analytics_insights"
    
    id = Column(Integer, primary_key=True, index=True)
    infant_id = Column(Integer, ForeignKey("infants.id"))
    
    dominant_cry_pattern = Column(String)
    cry_frequency_daily = Column(Float)
    cry_frequency_weekly = Column(Float)
    
    anomalies = Column(JSON)
    anomaly_count_7d = Column(Integer)
    
    correlations = Column(JSON)
    
    summary = Column(String)
    
    computed_at = Column(DateTime, default=datetime.utcnow)
    period_start = Column(DateTime)
    period_end = Column(DateTime)