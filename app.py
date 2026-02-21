# app.py - Enhanced with analytics
from fastapi import FastAPI, File, UploadFile, HTTPException, Depends, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.security import HTTPBearer, HTTPAuthorizationCredentials
from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, JSON, ForeignKey
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, Session, relationship
from passlib.context import CryptContext
from jose import JWTError, jwt
from datetime import datetime, timedelta
from pydantic import BaseModel
from typing import Optional, Dict, List
import numpy as np
import librosa
import joblib
import uvicorn
import os
from tempfile import NamedTemporaryFile
import soundfile as sf
import json

# ==================== DATABASE MODELS ====================
DATABASE_URL = "sqlite:///./app.db"
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
Base = declarative_base()

class User(Base):
    __tablename__ = "users"
    id = Column(Integer, primary_key=True, index=True)
    username = Column(String, unique=True, index=True)
    hashed_password = Column(String)

class Infant(Base):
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
    __tablename__ = "health_records"
    id = Column(Integer, primary_key=True, index=True)
    infant_id = Column(Integer, ForeignKey("infants.id"))
    prediction_id = Column(Integer, ForeignKey("cry_predictions.id"), nullable=True)
    heart_rate = Column(Float)
    body_temperature = Column(Float)
    oxygen_saturation = Column(Float)
    sleep_duration = Column(Float)
    respiratory_rate = Column(Float, nullable=True)
    blood_pressure_systolic = Column(Float, nullable=True)
    blood_pressure_diastolic = Column(Float, nullable=True)
    feeding_status = Column(String, nullable=True)
    diaper_status = Column(String, nullable=True)
    timestamp = Column(DateTime, default=datetime.utcnow, index=True)
    notes = Column(String, nullable=True)
    infant = relationship("Infant", back_populates="health_records")
    prediction = relationship("CryPrediction", back_populates="health_context")

Base.metadata.create_all(bind=engine)

# ==================== PYDANTIC MODELS ====================
class UserCreate(BaseModel):
    username: str
    password: str

class UserLogin(BaseModel):
    username: str
    password: str

class Token(BaseModel):
    access_token: str
    token_type: str

class InfantProfile(BaseModel):
    infant_name: str
    date_of_birth: datetime
    gender: str

class HealthMetrics(BaseModel):
    heart_rate: float
    body_temperature: float
    oxygen_saturation: float
    sleep_duration: float
    respiratory_rate: Optional[float] = None
    blood_pressure_systolic: Optional[float] = None
    blood_pressure_diastolic: Optional[float] = None
    feeding_status: Optional[str] = None
    diaper_status: Optional[str] = None
    notes: Optional[str] = None

class PredictionResponse(BaseModel):
    label: str
    probabilities: Optional[Dict]
    max_confidence: float
    prediction_id: Optional[int] = None

# ==================== AUTH SETUP ====================
pwd_context = CryptContext(schemes=["pbkdf2_sha256"], deprecated="auto")
SECRET_KEY = "your-secret-key-change-in-production"
ALGORITHM = "HS256"
ACCESS_TOKEN_EXPIRE_MINUTES = 30

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

def verify_password(plain_password, hashed_password):
    return pwd_context.verify(plain_password, hashed_password)

def get_password_hash(password):
    if not isinstance(password, str):
        raise ValueError("Password must be a string")
    return pwd_context.hash(password)

def create_access_token(data: dict, expires_delta: timedelta = None):
    to_encode = data.copy()
    if expires_delta:
        expire = datetime.utcnow() + expires_delta
    else:
        expire = datetime.utcnow() + timedelta(minutes=15)
    to_encode.update({"exp": expire})
    encoded_jwt = jwt.encode(to_encode, SECRET_KEY, algorithm=ALGORITHM)
    return encoded_jwt

def authenticate_user(db: Session, username: str, password: str):
    user = db.query(User).filter(User.username == username).first()
    if not user:
        return False
    if not verify_password(password, user.hashed_password):
        return False
    return user

def get_current_user(credentials: HTTPAuthorizationCredentials = Depends(HTTPBearer(auto_error=False))):
    if credentials is None:
        return "guest"
    credentials_exception = HTTPException(
        status_code=status.HTTP_401_UNAUTHORIZED,
        detail="Could not validate credentials",
        headers={"WWW-Authenticate": "Bearer"},
    )
    try:
        payload = jwt.decode(credentials.credentials, SECRET_KEY, algorithms=[ALGORITHM])
        username: str = payload.get("sub")
        if username is None:
            raise credentials_exception
    except JWTError:
        raise credentials_exception
    return username

# ==================== FASTAPI APP ====================
app = FastAPI()

# Update this with your actual production domains
ALLOWED_ORIGINS = [
    "http://localhost:5173", 
    "http://127.0.0.1:5173", 
    "http://localhost:3000",
    "https://your-frontend-domain.vercel.app",  # Replace with your Vercel domain
    "https://your-frontend-domain.netlify.app",  # Replace with your Netlify domain
]

app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Load model files at startup
MODEL_PATH = os.path.join(os.path.dirname(__file__), "model_files", "model.joblib")
LABEL_PATH = os.path.join(os.path.dirname(__file__), "model_files", "label.joblib")

try:
    loaded_model = joblib.load(MODEL_PATH)
    loaded_le = joblib.load(LABEL_PATH)
except Exception as e:
    print("Failed to load model or label encoder:", e)
    loaded_model = None
    loaded_le = None

# Feature extraction hyperparameters
SR = 16000
N_MFCC = 40
N_FFT = 2048
HOP_LENGTH = 512
WIN_LENGTH = None
N_MELS = 128
N_BANDS = 8
FMIN = 50.0

def extract_features_from_signal(y, sr=SR):
    try:
        if y.ndim > 1:
            y = librosa.to_mono(y)

        y, _ = librosa.effects.trim(y)

        mfcc = np.mean(librosa.feature.mfcc(
            y=y, sr=sr, n_mfcc=N_MFCC, n_fft=N_FFT,
            hop_length=HOP_LENGTH, win_length=WIN_LENGTH
        ).T, axis=0)

        mel = np.mean(librosa.feature.melspectrogram(
            y=y, sr=sr, n_fft=N_FFT, hop_length=HOP_LENGTH,
            win_length=WIN_LENGTH, n_mels=N_MELS
        ).T, axis=0)

        stft = np.abs(librosa.stft(
            y, n_fft=N_FFT, hop_length=HOP_LENGTH, win_length=WIN_LENGTH
        ))

        chroma = np.mean(librosa.feature.chroma_stft(S=stft, sr=sr).T, axis=0)
        contrast = np.mean(librosa.feature.spectral_contrast(
            S=stft, sr=sr, n_bands=N_BANDS, fmin=FMIN
        ).T, axis=0)

        try:
            tonnetz = np.mean(librosa.feature.tonnetz(
                y=librosa.effects.harmonic(y), sr=sr
            ).T, axis=0)
        except Exception:
            tonnetz = np.zeros(6)

        features = np.concatenate((mfcc, chroma, mel, contrast, tonnetz))

        if features.shape[0] < 194:
            features = np.pad(features, (0, 194 - features.shape[0]))
        elif features.shape[0] > 194:
            features = features[:194]

        return features

    except Exception as e:
        print(f"Feature extraction error: {e}")
        return None

# ==================== ANALYTICS ENGINE ====================
class AnalyticsEngine:
    def __init__(self, db: Session):
        self.db = db
    
    def analyze_trends(self, infant_id: int, days: int = 7) -> Dict:
        from scipy import stats
        
        cutoff_date = datetime.utcnow() - timedelta(days=days)
        predictions = self.db.query(CryPrediction).filter(
            CryPrediction.infant_id == infant_id,
            CryPrediction.timestamp >= cutoff_date
        ).order_by(CryPrediction.timestamp).all()
        
        if not predictions:
            return {"message": "No data available", "trends": []}
        
        daily_patterns = {}
        for pred in predictions:
            day = pred.timestamp.date()
            cry_type = pred.predicted_label
            
            if day not in daily_patterns:
                daily_patterns[day] = {}
            daily_patterns[day][cry_type] = daily_patterns[day].get(cry_type, 0) + 1
        
        trends = []
        cry_types = set()
        for pattern in daily_patterns.values():
            cry_types.update(pattern.keys())
        
        sorted_days = sorted(daily_patterns.keys())
        for cry_type in cry_types:
            pattern_counts = [daily_patterns[day].get(cry_type, 0) for day in sorted_days]
            
            if len(pattern_counts) > 1:
                x = np.arange(len(pattern_counts))
                slope, _, _, _, _ = stats.linregress(x, pattern_counts)
                trend_direction = "increasing" if slope > 0 else "decreasing"
            else:
                slope = 0
                trend_direction = "stable"
            
            trends.append({
                "cry_type": cry_type,
                "counts": pattern_counts,
                "dates": [str(d) for d in sorted_days],
                "trend": trend_direction,
                "slope": float(slope),
                "average": float(np.mean(pattern_counts))
            })
        
        return {
            "period_days": days,
            "total_predictions": len(predictions),
            "trends": trends,
            "peak_day": str(max(daily_patterns.keys(), key=lambda k: sum(daily_patterns[k].values())))
        }
    
    def analyze_correlations(self, infant_id: int, days: int = 14) -> Dict:
        cutoff_date = datetime.utcnow() - timedelta(days=days)
        
        records = self.db.query(CryPrediction, HealthRecord).filter(
            CryPrediction.infant_id == infant_id,
            CryPrediction.timestamp >= cutoff_date,
            HealthRecord.prediction_id == CryPrediction.id
        ).all()
        
        if len(records) < 3:
            return {"message": "Insufficient data", "cry_type_correlations": {}}
        
        cry_health_map = {}
        for pred, health in records:
            cry_type = pred.predicted_label
            if cry_type not in cry_health_map:
                cry_health_map[cry_type] = {
                    "heart_rates": [], "temperatures": [], "oxygen_levels": [],
                    "sleep_durations": [], "confidence": []
                }
            
            cry_health_map[cry_type]["heart_rates"].append(health.heart_rate or 0)
            cry_health_map[cry_type]["temperatures"].append(health.body_temperature or 0)
            cry_health_map[cry_type]["oxygen_levels"].append(health.oxygen_saturation or 0)
            cry_health_map[cry_type]["sleep_durations"].append(health.sleep_duration or 0)
            cry_health_map[cry_type]["confidence"].append(pred.max_confidence or 0)
        
        correlations = {}
        for cry_type, metrics in cry_health_map.items():
            correlations[cry_type] = {
                "avg_heart_rate": float(np.mean(metrics["heart_rates"])) if metrics["heart_rates"] else None,
                "avg_temperature": float(np.mean(metrics["temperatures"])) if metrics["temperatures"] else None,
                "avg_oxygen": float(np.mean(metrics["oxygen_levels"])) if metrics["oxygen_levels"] else None,
                "avg_sleep": float(np.mean(metrics["sleep_durations"])) if metrics["sleep_durations"] else None,
                "count": len(metrics["heart_rates"])
            }
        
        return {"period_days": days, "cry_type_correlations": correlations}
    
    def detect_anomalies(self, infant_id: int, sensitivity: float = 2.0) -> Dict:
        cutoff_date = datetime.utcnow() - timedelta(days=30)
        predictions = self.db.query(CryPrediction).filter(
            CryPrediction.infant_id == infant_id,
            CryPrediction.timestamp >= cutoff_date
        ).all()
        
        health_records = self.db.query(HealthRecord).filter(
            HealthRecord.infant_id == infant_id,
            HealthRecord.timestamp >= cutoff_date
        ).all()
        
        anomalies = []
        
        if len(predictions) > 3:
            confidences = [p.max_confidence for p in predictions if p.max_confidence]
            if confidences:
                mean_conf = np.mean(confidences)
                std_conf = np.std(confidences)
                
                for pred in predictions:
                    if pred.max_confidence:
                        z_score = abs((pred.max_confidence - mean_conf) / std_conf) if std_conf > 0 else 0
                        if z_score > sensitivity:
                            anomalies.append({
                                "type": "confidence_anomaly",
                                "timestamp": pred.timestamp.isoformat(),
                                "cry_type": pred.predicted_label,
                                "confidence": float(pred.max_confidence),
                                "z_score": float(z_score),
                                "severity": "high" if z_score > 3 else "medium"
                            })
        
        if len(health_records) > 3:
            heart_rates = [h.heart_rate for h in health_records if h.heart_rate]
            if heart_rates:
                mean_hr = np.mean(heart_rates)
                std_hr = np.std(heart_rates)
                
                for health in health_records:
                    if health.heart_rate:
                        z_score = abs((health.heart_rate - mean_hr) / std_hr) if std_hr > 0 else 0
                        if z_score > sensitivity or health.heart_rate < 90 or health.heart_rate > 160:
                            anomalies.append({
                                "type": "abnormal_heart_rate",
                                "timestamp": health.timestamp.isoformat(),
                                "value": float(health.heart_rate),
                                "normal_range": f"{int(mean_hr - 2*std_hr)}-{int(mean_hr + 2*std_hr)}",
                                "severity": "high" if health.heart_rate < 80 or health.heart_rate > 180 else "medium"
                            })
            
            for health in health_records:
                if health.body_temperature:
                    if health.body_temperature > 38.5 or health.body_temperature < 36.0:
                        anomalies.append({
                            "type": "abnormal_temperature",
                            "timestamp": health.timestamp.isoformat(),
                            "value": float(health.body_temperature),
                            "severity": "high" if health.body_temperature > 39.0 else "medium"
                        })
            
            for health in health_records:
                if health.oxygen_saturation and health.oxygen_saturation < 95:
                    anomalies.append({
                        "type": "low_oxygen_saturation",
                        "timestamp": health.timestamp.isoformat(),
                        "value": float(health.oxygen_saturation),
                        "severity": "high" if health.oxygen_saturation < 93 else "medium"
                    })
        
        anomalies.sort(key=lambda x: x["timestamp"], reverse=True)
        return {
            "total_anomalies": len(anomalies),
            "anomalies_7d": len([a for a in anomalies if datetime.fromisoformat(a["timestamp"]) > datetime.utcnow() - timedelta(days=7)]),
            "high_severity": len([a for a in anomalies if a.get("severity") == "high"]),
            "anomalies": anomalies[:20]
        }
    
    def establish_baseline(self, infant_id: int) -> Dict:
        cutoff_date = datetime.utcnow() - timedelta(days=60)
        health_records = self.db.query(HealthRecord).filter(
            HealthRecord.infant_id == infant_id,
            HealthRecord.timestamp >= cutoff_date
        ).all()
        
        predictions = self.db.query(CryPrediction).filter(
            CryPrediction.infant_id == infant_id,
            CryPrediction.timestamp >= cutoff_date
        ).all()
        
        if not health_records or not predictions:
            return {"message": "Insufficient data"}
        
        heart_rates = [h.heart_rate for h in health_records if h.heart_rate]
        temps = [h.body_temperature for h in health_records if h.body_temperature]
        o2_levels = [h.oxygen_saturation for h in health_records if h.oxygen_saturation]
        sleep_durations = [h.sleep_duration for h in health_records if h.sleep_duration]
        
        baseline = {
            "heart_rate": {
                "mean": float(np.mean(heart_rates)) if heart_rates else None,
                "std": float(np.std(heart_rates)) if heart_rates else None,
                "min": float(np.min(heart_rates)) if heart_rates else None,
                "max": float(np.max(heart_rates)) if heart_rates else None,
            },
            "temperature": {
                "mean": float(np.mean(temps)) if temps else None,
                "std": float(np.std(temps)) if temps else None,
            },
            "oxygen_saturation": {
                "mean": float(np.mean(o2_levels)) if o2_levels else None,
                "min": float(np.min(o2_levels)) if o2_levels else None,
            },
            "sleep_duration": {
                "mean": float(np.mean(sleep_durations)) if sleep_durations else None,
            },
            "cry_distribution": {},
            "data_points": len(health_records),
            "period_days": 60
        }
        
        for pred in predictions:
            cry_type = pred.predicted_label
            baseline["cry_distribution"][cry_type] = baseline["cry_distribution"].get(cry_type, 0) + 1
        
        total_cries = sum(baseline["cry_distribution"].values())
        if total_cries > 0:
            baseline["cry_distribution"] = {k: v/total_cries for k, v in baseline["cry_distribution"].items()}
        
        return baseline
    
    def generate_insights(self, infant_id: int) -> Dict:
        trends = self.analyze_trends(infant_id, days=7)
        correlations = self.analyze_correlations(infant_id, days=14)
        anomalies = self.detect_anomalies(infant_id)
        baseline = self.establish_baseline(infant_id)
        
        insights = {
            "timestamp": datetime.utcnow().isoformat(),
            "infant_id": infant_id,
            "summary": "",
            "key_findings": [],
            "recommendations": [],
            "alerts": [],
            "trending_cry_types": [],
            "health_correlations": {},
            "recent_anomalies": anomalies.get("anomalies", [])[:5],
        }
        
        if trends.get("trends"):
            top_trend = max(trends["trends"], key=lambda x: x["average"])
            insights["trending_cry_types"].append({
                "type": top_trend["cry_type"],
                "trend": top_trend["trend"],
                "average_daily": top_trend["average"]
            })
            insights["key_findings"].append(
                f"Most common cry pattern: {top_trend['cry_type']} ({top_trend['average']:.1f} times/day, {top_trend['trend']})"
            )
        
        if correlations.get("cry_type_correlations"):
            insights["health_correlations"] = correlations["cry_type_correlations"]
        
        if anomalies.get("high_severity", 0) > 0:
            insights["alerts"].append({
                "level": "HIGH",
                "message": f"⚠️ {anomalies['high_severity']} high-severity anomalies detected"
            })
        
        if anomalies.get("anomalies_7d", 0) > 3:
            insights["alerts"].append({
                "level": "MEDIUM",
                "message": f"⚠️ {anomalies['anomalies_7d']} anomalies in last 7 days. Monitor closely."
            })
        
        if insights["trending_cry_types"]:
            cry_type = insights["trending_cry_types"][0]["type"]
            insights["recommendations"].append(
                f"More instances of {cry_type} observed. Consider consulting doctor if persistent."
            )
        
        if not anomalies.get("anomalies"):
            insights["recommendations"].append("✓ Vital signs and cry patterns appear normal.")
        
        summary_parts = []
        if insights["key_findings"]:
            summary_parts.append(insights["key_findings"][0])
        summary_parts.append(f"Total predictions: {trends.get('total_predictions', 0)}")
        insights["summary"] = " | ".join(summary_parts)
        
        return insights
    
@app.get("/health")
def health_check():
    return {"status": "healthy"}

# ==================== AUTH ENDPOINTS ====================
@app.post("/register", response_model=Token)
def register(user: UserCreate, db: Session = Depends(get_db)):
    db_user = db.query(User).filter(User.username == user.username).first()
    if db_user:
        raise HTTPException(status_code=400, detail="Username already registered")
    try:
        hashed_password = get_password_hash(user.password)
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
    
    db_user = User(username=user.username, hashed_password=hashed_password)
    db.add(db_user)
    db.commit()
    db.refresh(db_user)
    access_token = create_access_token(data={"sub": user.username})
    return {"access_token": access_token, "token_type": "bearer"}

@app.post("/login", response_model=Token)
def login(user: UserLogin, db: Session = Depends(get_db)):
    db_user = authenticate_user(db, user.username, user.password)
    if not db_user:
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Incorrect username or password",
            headers={"WWW-Authenticate": "Bearer"},
        )
    access_token = create_access_token(data={"sub": user.username})
    return {"access_token": access_token, "token_type": "bearer"}

# ==================== PREDICTION ENDPOINTS ====================
@app.post("/predict")
async def predict(file: UploadFile = File(...), current_user: str = Depends(get_current_user)):
    if loaded_model is None or loaded_le is None:
        raise HTTPException(status_code=500, detail="Model not loaded on server.")

    try:
        suffix = os.path.splitext(file.filename)[1] or ".wav"
        with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name

        if not tmp_path.endswith(".wav"):
            y_tmp, sr_tmp = librosa.load(tmp_path, sr=SR, mono=True)
            sf.write(tmp_path, y_tmp, sr_tmp)

    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File save error: {e}")

    try:
        y, sr = librosa.load(tmp_path, sr=SR, mono=True)
        features = extract_features_from_signal(y, sr)
        if features is None:
            raise HTTPException(status_code=500, detail="Feature extraction failed.")

        X = features.reshape(1, -1)
        pred = loaded_model.predict(X)
        label = loaded_le.inverse_transform(pred)[0]

        proba = None
        if hasattr(loaded_model, "predict_proba"):
            probs = loaded_model.predict_proba(X)[0].tolist()
            classes = loaded_model.classes_.tolist()
            proba = dict(zip([str(loaded_le.inverse_transform([c])[0]) for c in classes], probs))

        os.remove(tmp_path)
        return {"label": label, "probabilities": proba}

    except Exception as e:
        try:
            os.remove(tmp_path)
        except:
            pass
        raise HTTPException(status_code=500, detail=f"Prediction failed: {e}")

# ==================== INFANT ENDPOINTS ====================
@app.post("/infants")
def create_infant(profile: InfantProfile, current_user: str = Depends(get_current_user), db: Session = Depends(get_db)):
    infant = Infant(
        user_id=current_user,
        infant_name=profile.infant_name,
        date_of_birth=profile.date_of_birth,
        gender=profile.gender
    )
    db.add(infant)
    db.commit()
    db.refresh(infant)
    return {"id": infant.id, "name": infant.infant_name, "created_at": infant.created_at}

@app.get("/infants/{infant_id}")
def get_infant(infant_id: int, db: Session = Depends(get_db)):
    infant = db.query(Infant).filter(Infant.id == infant_id).first()
    if not infant:
        raise HTTPException(status_code=404, detail="Infant not found")
    return {"id": infant.id, "name": infant.infant_name, "gender": infant.gender}

@app.get("/infants")
def list_infants(current_user: str = Depends(get_current_user), db: Session = Depends(get_db)):
    infants = db.query(Infant).filter(Infant.user_id == current_user).all()
    return [{"id": i.id, "name": i.infant_name, "gender": i.gender} for i in infants]

# ==================== PREDICTION WITH HEALTH ENDPOINTS ====================
@app.post("/predictions/with-health")
async def save_prediction_with_health(
    file: UploadFile = File(...),
    health_data: Optional[str] = None,
    infant_id: Optional[int] = None,
    current_user: str = Depends(get_current_user),
    db: Session = Depends(get_db)
):
    if loaded_model is None or loaded_le is None:
        raise HTTPException(status_code=500, detail="Model not loaded")
    
    try:
        suffix = os.path.splitext(file.filename)[1] or ".wav"
        with NamedTemporaryFile(delete=False, suffix=suffix) as tmp:
            tmp.write(await file.read())
            tmp_path = tmp.name
        
        if not tmp_path.endswith(".wav"):
            y_tmp, sr_tmp = librosa.load(tmp_path, sr=SR, mono=True)
            sf.write(tmp_path, y_tmp, sr_tmp)
    
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"File save error: {e}")
    
    try:
        y, sr = librosa.load(tmp_path, sr=SR, mono=True)
        features = extract_features_from_signal(y, sr)
        
        if features is None:
            raise HTTPException(status_code=500, detail="Feature extraction failed")
        
        X = features.reshape(1, -1)
        pred = loaded_model.predict(X)
        label = loaded_le.inverse_transform(pred)[0]
        
        proba = None
        if hasattr(loaded_model, "predict_proba"):
            probs = loaded_model.predict_proba(X)[0].tolist()
            classes = loaded_model.classes_.tolist()
            proba = dict(zip([str(loaded_le.inverse_transform([c])[0]) for c in classes], probs))
        
        max_conf = max(proba.values()) if proba else 0
        
        os.remove(tmp_path)
        
        if infant_id:
            cry_pred = CryPrediction(
                infant_id=infant_id,
                predicted_label=label,
                confidence_scores=proba,
                max_confidence=max_conf,
                recording_duration=len(y) / sr,
                mfcc_mean=float(np.mean(features[:40])) if len(features) > 40 else 0,
                spectral_centroid=float(np.mean(features[40:60])) if len(features) > 40 else 0
            )
            db.add(cry_pred)
            db.flush()
            
            if health_data:
                health_dict = json.loads(health_data)
                health_record = HealthRecord(
                    infant_id=infant_id,
                    prediction_id=cry_pred.id,
                    heart_rate=health_dict.get("heart_rate", 0),
                    body_temperature=health_dict.get("body_temperature", 0),
                    oxygen_saturation=health_dict.get("oxygen_saturation", 0),
                    sleep_duration=health_dict.get("sleep_duration", 0),
                    respiratory_rate=health_dict.get("respiratory_rate"),
                    blood_pressure_systolic=health_dict.get("blood_pressure_systolic"),
                    blood_pressure_diastolic=health_dict.get("blood_pressure_diastolic"),
                    feeding_status=health_dict.get("feeding_status"),
                    diaper_status=health_dict.get("diaper_status"),
                    notes=health_dict.get("notes")
                )
                db.add(health_record)
            
            db.commit()
        
        return {
            "label": label,
            "probabilities": proba,
            "max_confidence": max_conf,
            "prediction_id": cry_pred.id if infant_id else None
        }
    
    except Exception as e:
        try:
            os.remove(tmp_path)
        except:
            pass
        raise HTTPException(status_code=500, detail=f"Prediction error: {e}")

# ==================== HEALTH RECORD ENDPOINTS ====================
@app.post("/health-records/{infant_id}")
def create_health_record(infant_id: int, metrics: HealthMetrics, db: Session = Depends(get_db)):
    try:
        health_record = HealthRecord(
            infant_id=infant_id,
            heart_rate=metrics.heart_rate,
            body_temperature=metrics.body_temperature,
            oxygen_saturation=metrics.oxygen_saturation,
            sleep_duration=metrics.sleep_duration,
            respiratory_rate=metrics.respiratory_rate,
            blood_pressure_systolic=metrics.blood_pressure_systolic,
            blood_pressure_diastolic=metrics.blood_pressure_diastolic,
            feeding_status=metrics.feeding_status,
            diaper_status=metrics.diaper_status,
            notes=metrics.notes
        )
        db.add(health_record)
        db.commit()
        db.refresh(health_record)
        return {"id": health_record.id, "timestamp": health_record.timestamp}
    except Exception as e:
        db.rollback()
        raise HTTPException(status_code=500, detail=f"Record creation failed: {e}")

@app.get("/predictions/{infant_id}")
def get_predictions(infant_id: int, limit: int = 50, db: Session = Depends(get_db)):
    predictions = db.query(CryPrediction).filter(
        CryPrediction.infant_id == infant_id
    ).order_by(CryPrediction.timestamp.desc()).limit(limit).all()
    
    return [
        {
            "id": p.id,
            "label": p.predicted_label,
            "confidence": p.max_confidence,
            "timestamp": p.timestamp,
            "duration": p.recording_duration
        }
        for p in predictions
    ]

# ==================== ANALYTICS ENDPOINTS ====================
@app.get("/analytics/trends/{infant_id}")
def get_trend_analysis(infant_id: int, days: int = 7, db: Session = Depends(get_db)):
    engine = AnalyticsEngine(db)
    try:
        trends = engine.analyze_trends(infant_id, days=days)
        return trends
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Trend analysis failed: {e}")

@app.get("/analytics/correlations/{infant_id}")
def get_correlations(infant_id: int, days: int = 14, db: Session = Depends(get_db)):
    engine = AnalyticsEngine(db)
    try:
        correlations = engine.analyze_correlations(infant_id, days=days)
        return correlations
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Correlation analysis failed: {e}")

@app.get("/analytics/anomalies/{infant_id}")
def get_anomalies(infant_id: int, sensitivity: float = 2.0, db: Session = Depends(get_db)):
    engine = AnalyticsEngine(db)
    try:
        anomalies = engine.detect_anomalies(infant_id, sensitivity=sensitivity)
        return anomalies
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Anomaly detection failed: {e}")

@app.get("/analytics/baseline/{infant_id}")
def get_baseline(infant_id: int, db: Session = Depends(get_db)):
    engine = AnalyticsEngine(db)
    try:
        baseline = engine.establish_baseline(infant_id)
        return baseline
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Baseline calculation failed: {e}")

@app.get("/analytics/insights/{infant_id}")
def get_insights(infant_id: int, db: Session = Depends(get_db)):
    engine = AnalyticsEngine(db)
    try:
        insights = engine.generate_insights(infant_id)
        return insights
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Insight generation failed: {e}")

@app.get("/analytics/health-trends/{infant_id}")
def get_health_trends(infant_id: int, days: int = 30, db: Session = Depends(get_db)):
    engine = AnalyticsEngine(db)
    try:
        trends = engine.analyze_health_trends(infant_id, days=days)
        return trends
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Health trend analysis failed: {e}")

@app.get("/analytics/cry-health-correlations/{infant_id}")
def get_cry_health_correlations(infant_id: int, days: int = 14, db: Session = Depends(get_db)):
    engine = AnalyticsEngine(db)
    try:
        correlations = engine.analyze_cry_health_correlations(infant_id, days=days)
        return correlations
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Cry-health correlation analysis failed: {e}")

@app.get("/analytics/health-anomalies/{infant_id}")
def get_health_anomalies(infant_id: int, days: int = 30, db: Session = Depends(get_db)):
    engine = AnalyticsEngine(db)
    try:
        anomalies = engine.detect_health_anomalies(infant_id, days=days)
        return anomalies
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Health anomaly detection failed: {e}")

@app.get("/analytics/infant-profile/{infant_id}")
def get_infant_profile(infant_id: int, db: Session = Depends(get_db)):
    engine = AnalyticsEngine(db)
    try:
        profile = engine.establish_infant_profile(infant_id)
        return profile
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Infant profile generation failed: {e}")

@app.get("/analytics/comprehensive-insights/{infant_id}")
def get_comprehensive_insights(infant_id: int, db: Session = Depends(get_db)):
    engine = AnalyticsEngine(db)
    try:
        insights = engine.generate_comprehensive_insights(infant_id)
        return insights
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Comprehensive insight generation failed: {e}")

# ==================== HEALTH RECORDS RETRIEVAL ====================
@app.get("/health-records/{infant_id}")
def get_health_records(infant_id: int, days: int = 7, db: Session = Depends(get_db)):
    cutoff = datetime.utcnow() - timedelta(days=days)
    records = db.query(HealthRecord).filter(
        HealthRecord.infant_id == infant_id,
        HealthRecord.timestamp >= cutoff
    ).order_by(HealthRecord.timestamp.desc()).all()
    
    return [
        {
            "id": r.id,
            "heart_rate": r.heart_rate,
            "temperature": r.body_temperature,
            "oxygen": r.oxygen_saturation,
            "sleep": r.sleep_duration,
            "timestamp": r.timestamp
        }
        for r in records
    ]

if __name__ == "__main__":
    uvicorn.run(app, host="0.0.0.0", port=8002)