# services/agricultural_ai.py
import numpy as np
import pandas as pd
import os
import sys

# Add the models directory to Python path to import crop_model
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models'))

try:
    from crop_model import AdvancedCropYieldPredictor
    CROP_MODEL_AVAILABLE = True
    print("✅ Crop model successfully imported")
except ImportError as e:
    print(f"❌ Crop model not available: {e}")
    CROP_MODEL_AVAILABLE = False

class AgriculturalAI:
    def __init__(self):
        if CROP_MODEL_AVAILABLE:
            self.yield_predictor = AdvancedCropYieldPredictor()
        else:
            self.yield_predictor = None
        self.pest_detector = None
        self.is_trained = False
        self.training_in_progress = False
        
    def initialize_yield_predictor(self, n_samples=1000):
        """Initialize and train the yield prediction model"""
        try:
            if not CROP_MODEL_AVAILABLE or self.training_in_progress:
                return False
                
            self.training_in_progress = True
            print("Training yield prediction model...")
            
            success = self.yield_predictor.train_model(n_samples=n_samples)
            
            self.training_in_progress = False
            self.is_trained = success
            return success
            
        except Exception as e:
            print(f"Error training yield predictor: {e}")
            self.training_in_progress = False
            return False
    
    def quick_predict_yield(self, field_data):
        """Quick yield prediction with fallback"""
        if not self.is_trained or not CROP_MODEL_AVAILABLE:
            return self._fallback_yield_prediction(field_data)
        
        try:
            return self.yield_predictor.predict_yield(field_data)
        except Exception as e:
            print(f"Yield prediction error: {e}")
            return self._fallback_yield_prediction(field_data)
    
    def _fallback_yield_prediction(self, field_data):
        """Fallback yield prediction using simple rules"""
        base_yield = 4.5
        
        temp = field_data.get('temperature', 28)
        moisture = field_data.get('soil_moisture', 50)
        nutrients = field_data.get('nitrogen', 120)
        pests = field_data.get('pest_pressure', 1.0)
        
        temp_factor = 1.0 - abs(temp - 28) * 0.02
        moisture_factor = 1.0 - abs(moisture - 50) * 0.01
        nutrient_factor = min(1.2, nutrients / 100)
        pest_factor = max(0.5, 1.0 - (pests - 1) * 0.1)
        
        predicted_yield = base_yield * temp_factor * moisture_factor * nutrient_factor * pest_factor
        predicted_yield = max(2.0, min(7.0, predicted_yield))
        
        return {
            'predicted_yield': round(predicted_yield, 2),
            'confidence': 65,
            'key_factors': [
                "Using rule-based estimation",
                f"Temperature: {temp}°C",
                f"Soil moisture: {moisture}%",
                f"Pest pressure: {pests}"
            ],
            'is_fallback': True
        }
    
    def comprehensive_crop_analysis(self, field_data, symptom_data, pest_data, management_data):
        """Perform comprehensive crop analysis"""
        try:
            results = {}
            
            # Yield Prediction
            yield_prediction = self.quick_predict_yield(field_data)
            results['yield_prediction'] = yield_prediction
            
            # Pest Analysis (simplified)
            pest_analysis = self._fallback_pest_analysis(symptom_data)
            results['pest_analysis'] = pest_analysis
            
            # Risk Assessment
            results['risk_assessment'] = self._assess_overall_risk(yield_prediction, pest_analysis)
            
            # Recommendations
            results['recommendations'] = self._generate_recommendations(yield_prediction, pest_analysis, field_data)
            
            return results
            
        except Exception as e:
            print(f"Error in analysis: {e}")
            return self._fallback_analysis(field_data, symptom_data)
    
    def _fallback_pest_analysis(self, symptom_data):
        """Fallback pest analysis"""
        issues_detected = any(symptom_data.get(key, 0) == 1 for key in 
                            ['leaf_damage', 'yellowing', 'wilting', 'spots', 'stunting', 'mold'])
        
        return {
            'issues_detected': issues_detected,
            'detected_issues': [{
                'pest_type': 'General Plant Health',
                'specific_pest': 'Symptoms detected' if issues_detected else 'No major issues',
                'risk_level': 'Medium' if issues_detected else 'Low',
                'confidence': 60
            }] if issues_detected else []
        }
    
    def _fallback_analysis(self, field_data, symptom_data):
        """Complete fallback analysis"""
        return {
            'yield_prediction': self._fallback_yield_prediction(field_data),
            'pest_analysis': self._fallback_pest_analysis(symptom_data),
            'risk_assessment': {'level': 'Unknown', 'score': 0, 'action': 'System initializing'},
            'recommendations': ['System is initializing. Please train models for accurate analysis.']
        }
    
    def _assess_overall_risk(self, yield_pred, pest_analysis):
        """Assess overall crop risk"""
        risk_score = 0
        
        expected_yield = yield_pred.get('predicted_yield', 4.5)
        if expected_yield < 3.0:
            risk_score += 40
        elif expected_yield < 4.0:
            risk_score += 20
        
        if pest_analysis.get('issues_detected', False):
            risk_score += 25
        
        if risk_score >= 50:
            return {'level': 'High', 'score': risk_score, 'action': 'Immediate intervention needed'}
        elif risk_score >= 25:
            return {'level': 'Medium', 'score': risk_score, 'action': 'Monitor closely'}
        else:
            return {'level': 'Low', 'score': risk_score, 'action': 'Continue current practices'}
    
    def _generate_recommendations(self, yield_pred, pest_analysis, field_data):
        """Generate recommendations"""
        recommendations = []
        
        if yield_pred.get('predicted_yield', 0) < 4.0:
            recommendations.append("🌱 **Yield Improvement**: Consider soil amendments and optimized irrigation")
        
        if pest_analysis.get('issues_detected', False):
            recommendations.append("🐛 **Pest Control**: Implement monitoring and preventive measures")
        
        if field_data.get('temperature', 0) > 32:
            recommendations.append("🌡️ **Heat Management**: Provide shade or increase irrigation")
        
        if field_data.get('soil_moisture', 0) > 70:
            recommendations.append("💧 **Drainage**: Improve soil drainage")
        
        recommendations.extend([
            "📊 **Regular Monitoring**: Conduct weekly field inspections",
            "🌾 **Soil Testing**: Test soil nutrients every season",
            "🔄 **Crop Rotation**: Plan diverse cropping patterns"
        ])
        
        return recommendations
    
    def get_training_status(self):
        """Get current training status"""
        return {
            'is_trained': self.is_trained,
            'training_in_progress': self.training_in_progress,
            'yield_model_ready': self.is_trained and CROP_MODEL_AVAILABLE,
            'crop_model_available': CROP_MODEL_AVAILABLE
        }