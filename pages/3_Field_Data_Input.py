import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from datetime import datetime, date, timedelta
import numpy as np
from sklearn.ensemble import RandomForestClassifier, RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report, mean_absolute_error, precision_score
import joblib
import warnings
warnings.filterwarnings('ignore')

st.set_page_config(page_title="AI Field Analytics", page_icon="🤖", layout="wide")

st.title("🌾 AI-Powered Field Analytics with Random Forest")

def generate_enhanced_sensor_data(days=120):
    """Generate realistic sensor data"""
    dates = pd.date_range(end=datetime.now(), periods=days, freq='D')
    
    data = []
    for i, date_val in enumerate(dates):
        seasonal_factor = np.sin(2 * np.pi * i / 365)
        
        data.append({
            'date': date_val.date(),
            'temperature': max(20, min(38, 28 + 8 * seasonal_factor + np.random.normal(0, 2))),
            'humidity': max(40, min(95, 75 + 10 * seasonal_factor + np.random.normal(0, 5))),
            'soil_moisture': max(30, min(80, 45 + 15 * seasonal_factor + np.random.normal(0, 3))),
            'soil_temperature': max(15, min(35, 25 + 5 * seasonal_factor + np.random.normal(0, 1.5))),
            'ph_level': max(5.0, min(8.0, 6.5 + np.random.normal(0, 0.3))),
            'nitrogen': max(80, min(150, 120 + 20 * seasonal_factor + np.random.normal(0, 10))),
            'phosphorus': max(30, min(60, 40 + 5 * seasonal_factor + np.random.normal(0, 3))),
            'potassium': max(60, min(120, 80 + 10 * seasonal_factor + np.random.normal(0, 5))),
            'rainfall': max(0, np.random.exponential(3)),
            'solar_radiation': max(100, min(800, 400 + 200 * seasonal_factor + np.random.normal(0, 50)))
        })
    
    return pd.DataFrame(data)

# Enhanced session state with ML models
if 'field_observations' not in st.session_state:
    st.session_state.field_observations = []
    st.session_state.observation_id = 1

if 'ml_models' not in st.session_state:
    st.session_state.ml_models = {
        'pest_predictor': None,
        'disease_predictor': None,
        'yield_predictor': None,
        'growth_predictor': None,
        'is_trained': False
    }

if 'sensor_data' not in st.session_state:
    st.session_state.sensor_data = generate_enhanced_sensor_data(120)  # 120 days

if 'predictions' not in st.session_state:
    st.session_state.predictions = {}

class FieldML:
    def __init__(self):
        self.models = {}
        self.feature_importance = {}
        self.model_metrics = {}
    
    def generate_training_data(self, n_samples=5000):
        """Generate realistic training data for agricultural predictions"""
        np.random.seed(42)
        
        data = []
        for _ in range(n_samples):
            # Environmental factors
            temperature = np.random.normal(28, 4)
            humidity = np.random.normal(75, 10)
            soil_moisture = np.random.normal(45, 8)
            ph_level = np.random.normal(6.5, 0.5)
            nitrogen = np.random.normal(120, 20)
            phosphorus = np.random.normal(40, 8)
            potassium = np.random.normal(80, 15)
            rainfall = np.random.exponential(5)
            
            # Growth stage (1-5)
            growth_stage = np.random.choice([1, 2, 3, 4, 5], p=[0.15, 0.25, 0.3, 0.2, 0.1])
            days_since_planting = np.random.randint(30, 150)
            
            # Generate realistic symptoms based on conditions
            leaf_damage = self._symptom_probability(temperature > 30, humidity > 80, 0.6)
            yellowing = self._symptom_probability(nitrogen < 100, ph_level < 5.5, 0.4)
            brown_spots = self._symptom_probability(humidity > 85, rainfall > 10, 0.5)
            wilting = self._symptom_probability(soil_moisture < 35, temperature > 35, 0.3)
            
            # Pest presence logic
            pest_present = self._pest_presence_probability(
                temperature, humidity, leaf_damage, yellowing
            )
            
            # Disease presence logic
            disease_present = self._disease_presence_probability(
                humidity, rainfall, brown_spots, wilting
            )
            
            # Yield calculation (tons/hectare)
            base_yield = 5.0
            yield_factor = self._calculate_yield_factor(
                temperature, soil_moisture, nitrogen, phosphorus, potassium, 
                pest_present, disease_present
            )
            predicted_yield = base_yield * yield_factor + np.random.normal(0, 0.3)
            
            data.append({
                'temperature': temperature,
                'humidity': humidity,
                'soil_moisture': soil_moisture,
                'ph_level': ph_level,
                'nitrogen': nitrogen,
                'phosphorus': phosphorus,
                'potassium': potassium,
                'rainfall': rainfall,
                'growth_stage': growth_stage,
                'days_since_planting': days_since_planting,
                'leaf_damage': leaf_damage,
                'yellowing': yellowing,
                'brown_spots': brown_spots,
                'wilting': wilting,
                'pest_present': pest_present,
                'disease_present': disease_present,
                'predicted_yield': max(1.0, predicted_yield)
            })
        
        return pd.DataFrame(data)
    
    def _symptom_probability(self, condition1, condition2, base_prob):
        """Calculate symptom probability based on conditions"""
        prob = base_prob
        if condition1:
            prob += 0.2
        if condition2:
            prob += 0.2
        return 1 if np.random.random() < prob else 0
    
    def _pest_presence_probability(self, temp, humidity, leaf_damage, yellowing):
        """Calculate pest presence probability"""
        prob = 0.3
        if temp > 28:
            prob += 0.2
        if humidity > 75:
            prob += 0.2
        if leaf_damage:
            prob += 0.3
        if yellowing:
            prob += 0.1
        return 1 if np.random.random() < min(0.9, prob) else 0
    
    def _disease_presence_probability(self, humidity, rainfall, brown_spots, wilting):
        """Calculate disease presence probability"""
        prob = 0.2
        if humidity > 80:
            prob += 0.3
        if rainfall > 8:
            prob += 0.2
        if brown_spots:
            prob += 0.3
        if wilting:
            prob += 0.2
        return 1 if np.random.random() < min(0.9, prob) else 0
    
    def _calculate_yield_factor(self, temp, moisture, N, P, K, pest, disease):
        """Calculate yield reduction factor"""
        # Temperature effect (optimal around 28°C)
        temp_effect = 1 - 0.02 * abs(temp - 28)
        
        # Moisture effect
        moisture_effect = 1 - 0.015 * abs(moisture - 45)
        
        # Nutrient effect
        nutrient_effect = (
            min(1.0, N/100) * 0.4 +
            min(1.0, P/35) * 0.3 +
            min(1.0, K/70) * 0.3
        )
        
        # Pest and disease effects
        pest_effect = 0.7 if pest else 1.0
        disease_effect = 0.8 if disease else 1.0
        
        return temp_effect * moisture_effect * nutrient_effect * pest_effect * disease_effect
    
    def train_models(self):
        """Train all Random Forest models"""
        try:
            # Generate training data
            df = self.generate_training_data(3000)
            
            # Feature sets
            environmental_features = [
                'temperature', 'humidity', 'soil_moisture', 'ph_level', 
                'nitrogen', 'phosphorus', 'potassium', 'rainfall'
            ]
            
            symptom_features = ['leaf_damage', 'yellowing', 'brown_spots', 'wilting']
            
            all_features = environmental_features + symptom_features + ['growth_stage', 'days_since_planting']
            
            X = df[all_features]
            
            # 1. Pest Prediction Model
            y_pest = df['pest_present']
            X_train, X_test, y_train, y_test = train_test_split(X, y_pest, test_size=0.2, random_state=42)
            
            self.models['pest_predictor'] = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                random_state=42,
                class_weight='balanced'
            )
            self.models['pest_predictor'].fit(X_train, y_train)
            
            y_pred_pest = self.models['pest_predictor'].predict(X_test)
            pest_accuracy = accuracy_score(y_test, y_pred_pest)
            pest_precision = precision_score(y_test, y_pred_pest)
            self.model_metrics['pest_accuracy'] = pest_accuracy
            print(f"Pest Predictor Precision Score: {pest_precision:.4f}")
            
            # 2. Disease Prediction Model
            y_disease = df['disease_present']
            X_train, X_test, y_train, y_test = train_test_split(X, y_disease, test_size=0.2, random_state=42)
            
            self.models['disease_predictor'] = RandomForestClassifier(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                random_state=42,
                class_weight='balanced'
            )
            self.models['disease_predictor'].fit(X_train, y_train)
            
            y_pred_disease = self.models['disease_predictor'].predict(X_test)
            disease_accuracy = accuracy_score(y_test, y_pred_disease)
            disease_precision = precision_score(y_test, y_pred_disease)
            self.model_metrics['disease_accuracy'] = disease_accuracy
            print(f"Disease Predictor Precision Score: {disease_precision:.4f}")
            
            # 3. Yield Prediction Model
            y_yield = df['predicted_yield']
            X_train, X_test, y_train, y_test = train_test_split(X, y_yield, test_size=0.2, random_state=42)
            
            self.models['yield_predictor'] = RandomForestRegressor(
                n_estimators=100,
                max_depth=10,
                min_samples_split=5,
                random_state=42
            )
            self.models['yield_predictor'].fit(X_train, y_train)
            
            yield_mae = mean_absolute_error(y_test, self.models['yield_predictor'].predict(X_test))
            self.model_metrics['yield_mae'] = yield_mae
            
            # Store feature importance
            for model_name, model in self.models.items():
                if hasattr(model, 'feature_importances_'):
                    self.feature_importance[model_name] = dict(zip(all_features, model.feature_importances_))
            
            self.model_metrics['training_status'] = 'Completed'
            return True
            
        except Exception as e:
            st.error(f"Model training error: {e}")
            self.model_metrics['training_status'] = 'Failed'
            return False
    
    def predict_pest_risk(self, current_conditions):
        """Predict pest risk using Random Forest"""
        if not self.models.get('pest_predictor'):
            return {'risk_level': 'Unknown', 'confidence': 0, 'factors': []}
        
        try:
            # Prepare features
            features = self._prepare_features(current_conditions)
            prediction = self.models['pest_predictor'].predict(features)[0]
            probability = self.models['pest_predictor'].predict_proba(features)[0][1]
            
            risk_level = "High" if probability > 0.7 else "Medium" if probability > 0.4 else "Low"
            confidence = probability * 100
            
            # Key factors
            factors = self._get_key_factors(features[0], 'pest_predictor')
            
            return {
                'risk_level': risk_level,
                'confidence': round(confidence, 1),
                'probability': probability,
                'factors': factors,
                'prediction': bool(prediction)
            }
            
        except Exception as e:
            return {'risk_level': 'Error', 'confidence': 0, 'factors': []}
    
    def predict_disease_risk(self, current_conditions):
        """Predict disease risk using Random Forest"""
        if not self.models.get('disease_predictor'):
            return {'risk_level': 'Unknown', 'confidence': 0, 'factors': []}
        
        try:
            features = self._prepare_features(current_conditions)
            prediction = self.models['disease_predictor'].predict(features)[0]
            probability = self.models['disease_predictor'].predict_proba(features)[0][1]
            
            risk_level = "High" if probability > 0.7 else "Medium" if probability > 0.4 else "Low"
            confidence = probability * 100
            
            factors = self._get_key_factors(features[0], 'disease_predictor')
            
            return {
                'risk_level': risk_level,
                'confidence': round(confidence, 1),
                'probability': probability,
                'factors': factors,
                'prediction': bool(prediction)
            }
            
        except Exception as e:
            return {'risk_level': 'Error', 'confidence': 0, 'factors': []}
    
    def predict_yield(self, current_conditions):
        """Predict yield using Random Forest"""
        if not self.models.get('yield_predictor'):
            return {'predicted_yield': 0, 'confidence': 0, 'factors': []}
        
        try:
            features = self._prepare_features(current_conditions)
            prediction = self.models['yield_predictor'].predict(features)[0]
            
            # Calculate confidence based on feature similarity to training data
            confidence = self._calculate_prediction_confidence(features[0])
            
            factors = self._get_key_factors(features[0], 'yield_predictor')
            
            return {
                'predicted_yield': round(prediction, 2),
                'confidence': round(confidence, 1),
                'factors': factors
            }
            
        except Exception as e:
            return {'predicted_yield': 0, 'confidence': 0, 'factors': []}
    
    def _prepare_features(self, conditions):
        """Prepare feature array for prediction"""
        feature_template = {
            'temperature': 28, 'humidity': 75, 'soil_moisture': 45, 'ph_level': 6.5,
            'nitrogen': 120, 'phosphorus': 40, 'potassium': 80, 'rainfall': 5,
            'leaf_damage': 0, 'yellowing': 0, 'brown_spots': 0, 'wilting': 0,
            'growth_stage': 3, 'days_since_planting': 90
        }
        
        features = []
        for feature in feature_template.keys():
            features.append(conditions.get(feature, feature_template[feature]))
        
        return np.array([features])
    
    def _get_key_factors(self, features, model_name):
        """Get key factors influencing the prediction"""
        if model_name not in self.feature_importance:
            return []
        
        feature_names = list(self.feature_importance[model_name].keys())
        importances = list(self.feature_importance[model_name].values())
        
        # Get top 3 most important features
        top_indices = np.argsort(importances)[-3:][::-1]
        
        factors = []
        for idx in top_indices:
            feature_name = feature_names[idx]
            feature_value = features[idx]
            importance = importances[idx]
            
            # Create meaningful factor descriptions
            factor_desc = self._describe_factor(feature_name, feature_value, importance)
            factors.append(factor_desc)
        
        return factors
    
    def _describe_factor(self, feature, value, importance):
        """Create human-readable factor descriptions"""
        descriptions = {
            'temperature': f"Temperature: {value:.1f}°C",
            'humidity': f"Humidity: {value:.1f}%",
            'soil_moisture': f"Soil Moisture: {value:.1f}%",
            'ph_level': f"pH Level: {value:.1f}",
            'nitrogen': f"Nitrogen: {value:.0f} kg/ha",
            'leaf_damage': "Leaf damage observed" if value == 1 else "No leaf damage",
            'yellowing': "Yellowing symptoms" if value == 1 else "No yellowing"
        }
        
        return descriptions.get(feature, f"{feature}: {value}") + f" (Impact: {importance:.1%})"
    
    def _calculate_prediction_confidence(self, features):
        """Calculate prediction confidence based on feature normality"""
        normal_ranges = {
            'temperature': (20, 35),
            'humidity': (60, 90),
            'soil_moisture': (35, 65),
            'ph_level': (5.5, 7.5)
        }
        
        confidence = 85  # Base confidence
        
        for i, (feature, (min_val, max_val)) in enumerate(normal_ranges.items()):
            if feature in self.feature_importance.get('yield_predictor', {}):
                if features[i] < min_val or features[i] > max_val:
                    confidence -= 10
        
        return max(60, confidence)

# Initialize ML system
if 'ml_system' not in st.session_state:
    st.session_state.ml_system = FieldML()
    
    # Train models on app start
    with st.spinner("🤖 Training AI models... This may take a moment."):
        success = st.session_state.ml_system.train_models()
        if success:
            st.session_state.ml_models['is_trained'] = True

# Main application layout
tab1, tab2, tab3, tab4 = st.tabs(["🎯 AI Predictions", "📊 Field Data", "🔍 Model Insights", "⚙️ Configuration"])

with tab1:
    st.subheader("🎯 AI-Powered Predictions with Random Forest")
    
    if not st.session_state.ml_models['is_trained']:
        st.warning("AI models are still training. Predictions will be available shortly.")
    else:
        # Current conditions from latest sensor data
        latest_data = st.session_state.sensor_data.iloc[-1]
        
        # Manual overrides
        st.subheader("🔄 Current Conditions")
        col1, col2, col3 = st.columns(3)
        
        with col1:
            temperature = st.number_input("Temperature (°C)", value=float(latest_data['temperature']))
            humidity = st.number_input("Humidity (%)", value=float(latest_data['humidity']))
        
        with col2:
            soil_moisture = st.number_input("Soil Moisture (%)", value=float(latest_data['soil_moisture']))
            ph_level = st.number_input("pH Level", value=float(latest_data['ph_level']))
        
        with col3:
            growth_stage = st.slider("Growth Stage", 1, 5, 3)
            days_since_planting = st.number_input("Days Since Planting", min_value=1, value=90)
        
        # Symptom inputs
        st.subheader("🌿 Symptom Observations")
        col1, col2 = st.columns(2)
        
        with col1:
            leaf_damage = st.checkbox("Leaf Damage Observed")
            yellowing = st.checkbox("Yellowing Leaves")
        
        with col2:
            brown_spots = st.checkbox("Brown Spots")
            wilting = st.checkbox("Wilting Plants")
        
        # Prepare conditions for prediction
        current_conditions = {
            'temperature': temperature,
            'humidity': humidity,
            'soil_moisture': soil_moisture,
            'ph_level': ph_level,
            'nitrogen': latest_data['nitrogen'],
            'phosphorus': latest_data['phosphorus'],
            'potassium': latest_data['potassium'],
            'rainfall': latest_data['rainfall'],
            'leaf_damage': 1 if leaf_damage else 0,
            'yellowing': 1 if yellowing else 0,
            'brown_spots': 1 if brown_spots else 0,
            'wilting': 1 if wilting else 0,
            'growth_stage': growth_stage,
            'days_since_planting': days_since_planting
        }
        
        if st.button("🎯 Generate AI Predictions", type="primary"):
            with st.spinner("Analyzing field conditions with Random Forest..."):
                # Get predictions
                pest_prediction = st.session_state.ml_system.predict_pest_risk(current_conditions)
                disease_prediction = st.session_state.ml_system.predict_disease_risk(current_conditions)
                yield_prediction = st.session_state.ml_system.predict_yield(current_conditions)
                
                # Store predictions
                st.session_state.predictions = {
                    'pest': pest_prediction,
                    'disease': disease_prediction,
                    'yield': yield_prediction,
                    'timestamp': datetime.now()
                }
            
            st.success("AI analysis complete!")
    
    # Display predictions if available
    if st.session_state.predictions:
        st.subheader("📋 Prediction Results")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            pest = st.session_state.predictions['pest']
            color = "🔴" if pest['risk_level'] == 'High' else "🟡" if pest['risk_level'] == 'Medium' else "🟢"
            st.metric(
                "🐛 Pest Risk", 
                f"{pest['risk_level']}",
                f"{pest['confidence']}% confidence"
            )
            st.write(f"**Key Factors:**")
            for factor in pest['factors'][:2]:
                st.write(f"• {factor}")
        
        with col2:
            disease = st.session_state.predictions['disease']
            color = "🔴" if disease['risk_level'] == 'High' else "🟡" if disease['risk_level'] == 'Medium' else "🟢"
            st.metric(
                "🦠 Disease Risk", 
                f"{disease['risk_level']}",
                f"{disease['confidence']}% confidence"
            )
            st.write(f"**Key Factors:**")
            for factor in disease['factors'][:2]:
                st.write(f"• {factor}")
        
        with col3:
            yield_pred = st.session_state.predictions['yield']
            st.metric(
                "🌾 Predicted Yield", 
                f"{yield_pred['predicted_yield']} t/ha",
                f"{yield_pred['confidence']}% confidence"
            )
            st.write(f"**Key Factors:**")
            for factor in yield_pred['factors'][:2]:
                st.write(f"• {factor}")
        
        # Recommendations
        st.subheader("💡 AI Recommendations")
        
        recommendations = []
        
        # Pest recommendations
        if pest['risk_level'] == 'High':
            recommendations.append("🚨 **Immediate Action:** Apply preventive pest control measures")
        elif pest['risk_level'] == 'Medium':
            recommendations.append("⚠️ **Monitor Closely:** Increase pest surveillance frequency")
        
        # Disease recommendations
        if disease['risk_level'] == 'High':
            recommendations.append("🚨 **Disease Alert:** Consider fungicide application")
        elif disease['risk_level'] == 'Medium':
            recommendations.append("💧 **Manage Moisture:** Improve drainage and reduce humidity")
        
        # Yield optimization
        if yield_pred['predicted_yield'] < 4.0:
            recommendations.append("🌱 **Yield Boost:** Consider additional fertilization")
        elif yield_pred['predicted_yield'] > 5.5:
            recommendations.append("✅ **Optimal Conditions:** Maintain current practices")
        
        if not recommendations:
            recommendations.append("🎯 **All Systems Optimal:** Continue current management practices")
        
        for rec in recommendations:
            st.info(rec)

with tab2:
    st.subheader("📊 Field Data Analysis")
    
    # Real-time sensor dashboard
    latest_data = st.session_state.sensor_data.iloc[-1]
    
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        st.metric("Temperature", f"{latest_data['temperature']:.1f}°C")
    with col2:
        st.metric("Soil Moisture", f"{latest_data['soil_moisture']:.1f}%")
    with col3:
        st.metric("pH Level", f"{latest_data['ph_level']:.1f}")
    with col4:
        st.metric("Nitrogen", f"{latest_data['nitrogen']:.0f} kg/ha")
    
    # Sensor data trends
    st.subheader("📈 Environmental Trends")
    
    fig = px.line(st.session_state.sensor_data.tail(30), x='date', 
                  y=['temperature', 'soil_moisture', 'humidity'],
                  title='30-Day Environmental Trends')
    st.plotly_chart(fig, width='stretch')

with tab3:
    st.subheader("🔍 Random Forest Model Insights")
    
    if st.session_state.ml_models['is_trained']:
        metrics = st.session_state.ml_system.model_metrics
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            st.metric("Pest Detection Accuracy", f"{metrics.get('pest_accuracy', 0)*100:.1f}%")
        with col2:
            st.metric("Disease Detection Accuracy", f"{metrics.get('disease_accuracy', 0)*100:.1f}%")
        with col3:
            st.metric("Yield Prediction MAE", f"{metrics.get('yield_mae', 0):.2f} t/ha")
        
        # Feature importance visualization
        st.subheader("📊 Feature Importance")
        
        for model_name, importance_dict in st.session_state.ml_system.feature_importance.items():
            if importance_dict:
                df_importance = pd.DataFrame({
                    'feature': list(importance_dict.keys()),
                    'importance': list(importance_dict.values())
                }).sort_values('importance', ascending=True)
                
                fig = px.bar(df_importance.tail(10), x='importance', y='feature', 
                            title=f'Top 10 Features - {model_name.replace("_", " ").title()}',
                            orientation='h')
                st.plotly_chart(fig, width='stretch')
    
    else:
        st.info("🤖 Model insights will be available after training completes.")

with tab4:
    st.subheader("⚙️ AI Model Configuration")
    
    st.info("""
    **Random Forest Configuration:**
    - 100 decision trees per model
    - Maximum depth: 10 levels
    - Minimum samples per split: 5
    - Balanced class weights for classification
    """)
    
    if st.button("🔄 Retrain Models with New Data"):
        with st.spinner("Retraining models with latest data..."):
            success = st.session_state.ml_system.train_models()
            if success:
                st.session_state.ml_models['is_trained'] = True
                st.success("Models retrained successfully!")
            else:
                st.error("Model retraining failed.")

# Footer
st.markdown("---")
st.markdown("**🤖 AI-Powered Agriculture Analytics** | Using Ensemble Random Forest for accurate predictions")

# Add custom CSS
st.markdown("""
<style>
    .prediction-card {
        background-color: #f0f8ff;
        padding: 15px;
        border-radius: 10px;
        margin: 10px 0;
        border-left: 5px solid #4CAF50;
    }
    .high-risk {
        border-left-color: #ff4444;
        background-color: #ffe6e6;
    }
    .medium-risk {
        border-left-color: #ffaa00;
        background-color: #fff3cd;
    }
</style>
""", unsafe_allow_html=True)
