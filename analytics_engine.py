# analytics_engine.py - Core analytics processing
from datetime import datetime, timedelta
from typing import List, Dict, Tuple
import numpy as np
from scipy import stats
from sqlalchemy.orm import Session
from models import CryPrediction, HealthRecord, Infant, AnalyticsInsight

class AnalyticsEngine:
    """Process predictions and health data for actionable insights"""
    
    def __init__(self, db: Session):
        self.db = db
    
    def analyze_trends(self, infant_id: int, days: int = 7) -> Dict:
        """Identify recurring cry patterns over time (daily, weekly)"""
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
                slope, intercept, r_value, _, _ = stats.linregress(x, pattern_counts)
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
            "peak_day": str(max(daily_patterns.keys(), 
                                 key=lambda k: sum(daily_patterns[k].values())))
        }
    
    def analyze_correlations(self, infant_id: int, days: int = 14) -> Dict:
        """Correlate cry categories with health parameters"""
        cutoff_date = datetime.utcnow() - timedelta(days=days)
        
        records = self.db.query(
            CryPrediction, HealthRecord
        ).filter(
            CryPrediction.infant_id == infant_id,
            CryPrediction.timestamp >= cutoff_date,
            HealthRecord.prediction_id == CryPrediction.id
        ).all()
        
        if len(records) < 3:
            return {"message": "Insufficient data for correlation analysis"}
        
        cry_health_map = {}
        
        for pred, health in records:
            cry_type = pred.predicted_label
            
            if cry_type not in cry_health_map:
                cry_health_map[cry_type] = {
                    "heart_rates": [],
                    "temperatures": [],
                    "oxygen_levels": [],
                    "sleep_durations": [],
                    "confidence": []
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
        
        return {
            "period_days": days,
            "cry_type_correlations": correlations
        }
    
    def detect_anomalies(self, infant_id: int, sensitivity: float = 2.0) -> Dict:
        """Flag sudden or unusual changes in crying or vitals (Z-score based)"""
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
                                "confidence": pred.max_confidence,
                                "z_score": float(z_score),
                                "severity": "high" if z_score > 3 else "medium"
                            })
        
        if len(health_records) > 3:
            heart_rates = [h.heart_rate for h in health_records if h.heart_rate]
            temps = [h.body_temperature for h in health_records if h.body_temperature]
            o2_levels = [h.oxygen_saturation for h in health_records if h.oxygen_saturation]
            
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
                                "value": health.heart_rate,
                                "normal_range": f"{int(mean_hr - 2*std_hr)}-{int(mean_hr + 2*std_hr)}",
                                "severity": "high" if health.heart_rate < 80 or health.heart_rate > 180 else "medium"
                            })
            
            if temps:
                for health in health_records:
                    if health.body_temperature:
                        if health.body_temperature > 38.5 or health.body_temperature < 36.0:
                            anomalies.append({
                                "type": "abnormal_temperature",
                                "timestamp": health.timestamp.isoformat(),
                                "value": health.body_temperature,
                                "severity": "high" if health.body_temperature > 39.0 else "medium"
                            })
            
            if o2_levels:
                for health in health_records:
                    if health.oxygen_saturation and health.oxygen_saturation < 95:
                        anomalies.append({
                            "type": "low_oxygen_saturation",
                            "timestamp": health.timestamp.isoformat(),
                            "value": health.oxygen_saturation,
                            "severity": "high" if health.oxygen_saturation < 93 else "medium"
                        })
        
        anomalies.sort(key=lambda x: x["timestamp"], reverse=True)
        
        return {
            "total_anomalies": len(anomalies),
            "anomalies_7d": len([a for a in anomalies if 
                                  (datetime.fromisoformat(a["timestamp"]) > 
                                   datetime.utcnow() - timedelta(days=7))]),
            "high_severity": len([a for a in anomalies if a.get("severity") == "high"]),
            "anomalies": anomalies[:20]
        }
    
    def establish_baseline(self, infant_id: int) -> Dict:
        """Establish normal behavioral baseline for the infant"""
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
            return {"message": "Insufficient data to establish baseline"}
        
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
            baseline["cry_distribution"] = {
                k: v/total_cries for k, v in baseline["cry_distribution"].items()
            }
        
        return baseline
    
    def analyze_health_trends(self, infant_id: int, days: int = 30) -> Dict:
        """Analyze health parameter trends over time (weight, height, temperature)"""
        cutoff_date = datetime.utcnow() - timedelta(days=days)

        health_records = self.db.query(HealthRecord).filter(
            HealthRecord.infant_id == infant_id,
            HealthRecord.timestamp >= cutoff_date
        ).order_by(HealthRecord.timestamp).all()

        if not health_records:
            return {"message": "No health data available", "trends": []}

        # Group by date
        daily_health = {}
        for record in health_records:
            day = record.timestamp.date()
            if day not in daily_health:
                daily_health[day] = {
                    "weights": [], "heights": [], "temperatures": [],
                    "heart_rates": [], "oxygen_levels": []
                }

            if record.weight:
                daily_health[day]["weights"].append(record.weight)
            if record.height:
                daily_health[day]["heights"].append(record.height)
            if record.body_temperature:
                daily_health[day]["temperatures"].append(record.body_temperature)
            if record.heart_rate:
                daily_health[day]["heart_rates"].append(record.heart_rate)
            if record.oxygen_saturation:
                daily_health[day]["oxygen_levels"].append(record.oxygen_saturation)

        trends = []
        sorted_days = sorted(daily_health.keys())

        for param in ["weights", "heights", "temperatures", "heart_rates", "oxygen_levels"]:
            param_name = param[:-1]  # Remove 's'
            values = []

            for day in sorted_days:
                day_values = daily_health[day][param]
                if day_values:
                    values.append(np.mean(day_values))
                else:
                    values.append(None)

            # Remove None values for trend calculation
            valid_values = [v for v in values if v is not None]
            valid_indices = [i for i, v in enumerate(values) if v is not None]

            if len(valid_values) > 1:
                x = np.array(valid_indices)
                y = np.array(valid_values)
                slope, intercept, r_value, _, _ = stats.linregress(x, y)
                trend_direction = "increasing" if slope > 0 else "decreasing"
            else:
                slope = 0
                trend_direction = "stable"

            trends.append({
                "parameter": param_name,
                "values": values,
                "dates": [str(d) for d in sorted_days],
                "trend": trend_direction,
                "slope": float(slope),
                "average": float(np.mean(valid_values)) if valid_values else None,
                "change_percent": float((slope * len(values)) / (np.mean(valid_values) or 1) * 100) if valid_values else 0
            })

        return {
            "period_days": days,
            "total_records": len(health_records),
            "trends": trends
        }

    def analyze_cry_health_correlations(self, infant_id: int, days: int = 14) -> Dict:
        """Analyze correlations between cry prediction categories and health parameters"""
        cutoff_date = datetime.utcnow() - timedelta(days=days)

        records = self.db.query(CryPrediction, HealthRecord).filter(
            CryPrediction.infant_id == infant_id,
            CryPrediction.timestamp >= cutoff_date,
            HealthRecord.prediction_id == CryPrediction.id
        ).all()

        if len(records) < 5:
            return {"message": "Insufficient data for correlation analysis"}

        cry_health_data = {}
        for pred, health in records:
            cry_type = pred.predicted_label
            if cry_type not in cry_health_data:
                cry_health_data[cry_type] = {
                    "weights": [], "heights": [], "temperatures": [],
                    "heart_rates": [], "oxygen_levels": [], "sleep_durations": []
                }

            if health.weight:
                cry_health_data[cry_type]["weights"].append(health.weight)
            if health.height:
                cry_health_data[cry_type]["heights"].append(health.height)
            if health.body_temperature:
                cry_health_data[cry_type]["temperatures"].append(health.body_temperature)
            if health.heart_rate:
                cry_health_data[cry_type]["heart_rates"].append(health.heart_rate)
            if health.oxygen_saturation:
                cry_health_data[cry_type]["oxygen_levels"].append(health.oxygen_saturation)
            if health.sleep_duration:
                cry_health_data[cry_type]["sleep_durations"].append(health.sleep_duration)

        correlations = {}
        for cry_type, data in cry_health_data.items():
            correlations[cry_type] = {}

            for param in ["weights", "heights", "temperatures", "heart_rates", "oxygen_levels", "sleep_durations"]:
                param_values = data[param]
                if len(param_values) > 3:
                    mean_val = np.mean(param_values)
                    std_val = np.std(param_values)
                    correlations[cry_type][param[:-1]] = {  # Remove 's'
                        "mean": float(mean_val),
                        "std": float(std_val),
                        "count": len(param_values),
                        "range": f"{min(param_values):.1f}-{max(param_values):.1f}"
                    }
                else:
                    correlations[cry_type][param[:-1]] = {"count": len(param_values)}

        return {
            "period_days": days,
            "cry_health_correlations": correlations,
            "total_cry_events": len(records)
        }

    def detect_health_anomalies(self, infant_id: int, days: int = 30) -> Dict:
        """Detect anomalies in health parameters and cry patterns"""
        cutoff_date = datetime.utcnow() - timedelta(days=days)

        health_records = self.db.query(HealthRecord).filter(
            HealthRecord.infant_id == infant_id,
            HealthRecord.timestamp >= cutoff_date
        ).all()

        predictions = self.db.query(CryPrediction).filter(
            CryPrediction.infant_id == infant_id,
            CryPrediction.timestamp >= cutoff_date
        ).all()

        anomalies = []

        # Health parameter anomalies
        if len(health_records) > 5:
            # Weight anomalies
            weights = [h.weight for h in health_records if h.weight]
            if len(weights) > 5:
                mean_w = np.mean(weights)
                std_w = np.std(weights)
                for health in health_records:
                    if health.weight:
                        z_score = abs((health.weight - mean_w) / std_w) if std_w > 0 else 0
                        if z_score > 2.5:
                            anomalies.append({
                                "type": "weight_anomaly",
                                "timestamp": health.timestamp.isoformat(),
                                "value": float(health.weight),
                                "expected_range": f"{mean_w - 2*std_w:.1f}-{mean_w + 2*std_w:.1f}",
                                "severity": "high" if z_score > 3 else "medium"
                            })

            # Height anomalies
            heights = [h.height for h in health_records if h.height]
            if len(heights) > 5:
                mean_h = np.mean(heights)
                std_h = np.std(heights)
                for health in health_records:
                    if health.height:
                        z_score = abs((health.height - mean_h) / std_h) if std_h > 0 else 0
                        if z_score > 2.5:
                            anomalies.append({
                                "type": "height_anomaly",
                                "timestamp": health.timestamp.isoformat(),
                                "value": float(health.height),
                                "expected_range": f"{mean_h - 2*std_h:.1f}-{mean_h + 2*std_h:.1f}",
                                "severity": "high" if z_score > 3 else "medium"
                            })

            # Temperature spikes
            for health in health_records:
                if health.body_temperature and health.body_temperature > 38.0:
                    anomalies.append({
                        "type": "fever_alert",
                        "timestamp": health.timestamp.isoformat(),
                        "value": float(health.body_temperature),
                        "severity": "high" if health.body_temperature > 39.0 else "medium"
                    })

        # Cry pattern anomalies
        if len(predictions) > 10:
            # Daily cry frequency anomalies
            daily_counts = {}
            for pred in predictions:
                day = pred.timestamp.date()
                daily_counts[day] = daily_counts.get(day, 0) + 1

            counts = list(daily_counts.values())
            if len(counts) > 7:
                mean_count = np.mean(counts)
                std_count = np.std(counts)
                for day, count in daily_counts.items():
                    z_score = abs((count - mean_count) / std_count) if std_count > 0 else 0
                    if z_score > 2.0:
                        anomalies.append({
                            "type": "cry_frequency_anomaly",
                            "timestamp": str(day),
                            "value": count,
                            "expected_range": f"{int(mean_count - 2*std_count)}-{int(mean_count + 2*std_count)}",
                            "severity": "medium"
                        })

        anomalies.sort(key=lambda x: x["timestamp"], reverse=True)

        return {
            "total_anomalies": len(anomalies),
            "anomalies_7d": len([a for a in anomalies if
                                  datetime.fromisoformat(a["timestamp"]) > datetime.utcnow() - timedelta(days=7)]),
            "high_severity": len([a for a in anomalies if a.get("severity") == "high"]),
            "anomalies": anomalies[:20]
        }

    def establish_infant_profile(self, infant_id: int) -> Dict:
        """Create infant-specific behavioral baseline and growth profile"""
        cutoff_date = datetime.utcnow() - timedelta(days=90)  # 3 months

        infant = self.db.query(Infant).filter(Infant.id == infant_id).first()
        health_records = self.db.query(HealthRecord).filter(
            HealthRecord.infant_id == infant_id,
            HealthRecord.timestamp >= cutoff_date
        ).all()

        predictions = self.db.query(CryPrediction).filter(
            CryPrediction.infant_id == infant_id,
            CryPrediction.timestamp >= cutoff_date
        ).all()

        if not infant or not health_records:
            return {"message": "Insufficient data for profiling"}

        # Calculate age in months
        age_days = (datetime.utcnow() - infant.date_of_birth).days
        age_months = age_days / 30.44

        # Health baselines
        weights = [h.weight for h in health_records if h.weight]
        heights = [h.height for h in health_records if h.height]
        temps = [h.body_temperature for h in health_records if h.body_temperature]
        heart_rates = [h.heart_rate for h in health_records if h.heart_rate]

        # Cry pattern baseline
        cry_distribution = {}
        for pred in predictions:
            cry_type = pred.predicted_label
            cry_distribution[cry_type] = cry_distribution.get(cry_type, 0) + 1

        total_cries = sum(cry_distribution.values())
        if total_cries > 0:
            cry_distribution = {k: v/total_cries for k, v in cry_distribution.items()}

        profile = {
            "infant_info": {
                "name": infant.infant_name,
                "age_months": float(age_months),
                "gender": infant.gender
            },
            "health_baselines": {
                "weight": {
                    "current": weights[-1] if weights else None,
                    "average": float(np.mean(weights)) if weights else None,
                    "growth_rate": float(np.polyfit(range(len(weights)), weights, 1)[0]) if len(weights) > 3 else None
                },
                "height": {
                    "current": heights[-1] if heights else None,
                    "average": float(np.mean(heights)) if heights else None,
                    "growth_rate": float(np.polyfit(range(len(heights)), heights, 1)[0]) if len(heights) > 3 else None
                },
                "temperature": {
                    "average": float(np.mean(temps)) if temps else None,
                    "normal_range": f"{np.percentile(temps, 25):.1f}-{np.percentile(temps, 75):.1f}" if len(temps) > 5 else None
                },
                "heart_rate": {
                    "average": float(np.mean(heart_rates)) if heart_rates else None,
                    "normal_range": f"{np.percentile(heart_rates, 25):.0f}-{np.percentile(heart_rates, 75):.0f}" if len(heart_rates) > 5 else None
                }
            },
            "behavioral_baseline": {
                "cry_distribution": cry_distribution,
                "daily_cry_frequency": total_cries / 90,  # Average per day over 90 days
                "most_common_cry": max(cry_distribution, key=cry_distribution.get) if cry_distribution else None
            },
            "data_quality": {
                "total_health_records": len(health_records),
                "total_cry_predictions": len(predictions),
                "data_period_days": 90
            }
        }

        return profile

    def generate_comprehensive_insights(self, infant_id: int) -> Dict:
        """Generate comprehensive summarized insights including health trends"""
        cry_trends = self.analyze_trends(infant_id, days=7)
        health_trends = self.analyze_health_trends(infant_id, days=30)
        correlations = self.analyze_cry_health_correlations(infant_id, days=14)
        anomalies = self.detect_health_anomalies(infant_id)
        profile = self.establish_infant_profile(infant_id)

        insights = {
            "timestamp": datetime.utcnow().isoformat(),
            "infant_id": infant_id,
            "summary": "",
            "key_findings": [],
            "recommendations": [],
            "alerts": [],
            "health_trends": health_trends.get("trends", []),
            "cry_health_correlations": correlations.get("cry_health_correlations", {}),
            "recent_anomalies": anomalies.get("anomalies", [])[:5],
            "infant_profile": profile
        }

        # Key findings
        if cry_trends.get("trends"):
            top_cry_trend = max(cry_trends["trends"], key=lambda x: x["average"])
            insights["key_findings"].append(
                f"Most common cry: **{top_cry_trend['cry_type']}** "
                f"({top_cry_trend['average']:.1f}/day, {top_cry_trend['trend']})"
            )

        if health_trends.get("trends"):
            weight_trend = next((t for t in health_trends["trends"] if t["parameter"] == "weight"), None)
            if weight_trend and weight_trend["average"]:
                insights["key_findings"].append(
                    f"Weight trend: {weight_trend['trend']} "
                    f"(avg: {weight_trend['average']:.1f}kg)"
                )

        # Alerts
        if anomalies.get("high_severity", 0) > 0:
            insights["alerts"].append({
                "level": "HIGH",
                "message": f"⚠️ {anomalies['high_severity']} critical health anomalies detected"
            })

        # Recommendations
        if profile.get("behavioral_baseline", {}).get("most_common_cry"):
            common_cry = profile["behavioral_baseline"]["most_common_cry"]
            insights["recommendations"].append(
                f"Monitor **{common_cry}** cries closely - this is the most common pattern"
            )

        if health_trends.get("trends"):
            height_trend = next((t for t in health_trends["trends"] if t["parameter"] == "height"), None)
            if height_trend and height_trend["trend"] == "stable":
                insights["recommendations"].append(
                    "Height growth appears stable - ensure proper nutrition for continued growth"
                )

        if not anomalies.get("anomalies"):
            insights["recommendations"].append("✓ Health parameters and cry patterns within normal ranges")

        # Summary
        summary_parts = []
        if insights["key_findings"]:
            summary_parts.extend(insights["key_findings"][:2])
        summary_parts.append(f"Analysis based on {cry_trends.get('total_predictions', 0)} cry events")

        insights["summary"] = " | ".join(summary_parts)

        return insights
