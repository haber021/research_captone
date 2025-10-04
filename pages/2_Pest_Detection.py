import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os
import numpy as np
from PIL import Image
import cv2
from datetime import datetime
import tensorflow as tf
from tensorflow.keras.applications import ResNet50
from tensorflow.keras.applications.resnet50 import preprocess_input
from tensorflow.keras.preprocessing.image import img_to_array
from sklearn.metrics.pairwise import cosine_similarity

# Import the EnhancedPestDiseaseSolutionEngine for more accurate solutions
import sys
sys.path.append(os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), 'models'))
from crop_model import DecisionTreeAI as EnhancedDecisionTreeAI

st.set_page_config(page_title="Pest Detection", page_icon="🔍", layout="wide")

st.title("🔍 AI Pest & Disease Detection")

# Enhanced Image Analyzer Class
class EnhancedImageAnalyzer:
    def __init__(self, solution_engine):
        self.solution_engine = solution_engine
        self.feature_model = self._load_feature_extraction_model()

        # Show progress for feature loading
        with st.spinner("🔍 Loading pest image database..."):
            self.pest_features = self._load_cached_pest_features()

        if self.pest_features:
            st.info(f"📊 Ready to analyze images from {len(self.pest_features)} pest categories")
    
    def _load_feature_extraction_model(self):
        """Load pre-trained ResNet50 model for feature extraction with optimizations"""
        model = ResNet50(weights='imagenet', include_top=False, pooling='avg')
        return model
    
    @st.cache_data
    def _extract_pest_database_features_cached(_self, pest_categories):
        """Extract features from pest images with caching and batch processing"""
        pest_features = {}

        total_pests = len(pest_categories)
        processed_count = 0

        for pest_name, pest_info in pest_categories.items():
            image_paths = pest_info.get('image_paths', [])

            # Process max 5 images per pest for speed (reduced from 10)
            selected_paths = image_paths[:5]

            if selected_paths:
                # Use batch processing for better performance
                image_features = _self._extract_batch_features(selected_paths)

                # Filter out None values
                valid_features = [f for f in image_features if f is not None]

                if valid_features:
                    # Average features for this pest
                    pest_features[pest_name] = {
                        'features': np.mean(valid_features, axis=0),
                        'feature_list': valid_features,
                        'image_count': len(valid_features),
                        'pest_info': pest_info
                    }

            processed_count += 1
            if processed_count % 10 == 0:  # Progress update every 10 pests
                print(f"📊 Processed {processed_count}/{total_pests} pests...")

        print(f"✅ Cached features extracted for {len(pest_features)} pests")
        return pest_features

    def _load_cached_pest_features(self):
        """Load cached pest features or extract if not cached"""
        if not self.solution_engine:
            return {}

        try:
            # Use cached version if available
            return self._extract_pest_database_features_cached(self.solution_engine.pest_categories)
        except Exception as e:
            print(f"Cache loading failed, extracting features: {e}")
            # Fallback to direct extraction
            return self._extract_pest_database_features_fallback()

    def _extract_pest_database_features_fallback(self):
        """Fallback method for feature extraction without caching"""
        pest_features = {}

        if not self.solution_engine:
            return pest_features

        for pest_name, pest_info in self.solution_engine.pest_categories.items():
            image_features = []
            image_paths = pest_info.get('image_paths', [])

            for img_path in image_paths[:3]:  # Even fewer for fallback
                try:
                    features = self._extract_image_features(img_path)
                    if features is not None:
                        image_features.append(features)
                except Exception as e:
                    continue

            if image_features:
                pest_features[pest_name] = {
                    'features': np.mean(image_features, axis=0),
                    'feature_list': image_features,
                    'image_count': len(image_features),
                    'pest_info': pest_info
                }

        print(f"✅ Fallback: Extracted features for {len(pest_features)} pests")
        return pest_features
    
    def _extract_image_features(self, image_path):
        """Extract features from a single image with optimizations"""
        try:
            # Use optimized image loading
            with Image.open(image_path) as image:
                # Convert and resize in one step for better performance
                if image.mode != 'RGB':
                    image = image.convert('RGB')

                # Use LANCZOS resampling for better quality
                image = image.resize((224, 224), Image.Resampling.LANCZOS)

                # Convert to array and preprocess
                img_array = img_to_array(image)
                img_array = np.expand_dims(img_array, axis=0)
                img_array = preprocess_input(img_array)

                # Extract features with optimized prediction to reduce retracing
                features = self.feature_model.predict(img_array, verbose=0, batch_size=1)
                return features.flatten()

        except Exception as e:
            print(f"Error extracting features from {image_path}: {e}")
            return None

    def _extract_batch_features(self, image_paths):
        """Extract features from multiple images in batch for better performance"""
        if not image_paths:
            return []

        valid_images = []
        valid_indices = []

        # Preprocess all images first with optimization
        for i, img_path in enumerate(image_paths):
            try:
                # Use optimized image loading
                with Image.open(img_path) as image:
                    # Convert and resize in one step for better performance
                    if image.mode != 'RGB':
                        image = image.convert('RGB')

                    # Use LANCZOS resampling for better quality
                    image = image.resize((224, 224), Image.Resampling.LANCZOS)
                    img_array = img_to_array(image)

                    valid_images.append(img_array)
                    valid_indices.append(i)

            except Exception as e:
                print(f"Error preprocessing {img_path}: {e}")
                continue

        if not valid_images:
            return []

        # Batch process with optimized settings
        try:
            batch_array = np.array(valid_images, dtype=np.float32)
            batch_array = preprocess_input(batch_array)

            # Extract features in batch with optimal batch size
            batch_size = min(32, len(valid_images))  # Increased batch size for better GPU utilization
            # Optimize prediction to reduce TensorFlow retracing warnings
            features_batch = self.feature_model.predict(batch_array, verbose=0, batch_size=batch_size)

            # Return features in original order, with None for failed images
            result = [None] * len(image_paths)
            for idx, features in zip(valid_indices, features_batch):
                result[idx] = features.flatten()

            return result

        except Exception as e:
            print(f"Batch processing failed: {e}")
            # Fallback to individual processing
            return [self._extract_image_features(path) for path in image_paths]
    
    def analyze_uploaded_image(self, uploaded_image):
        """Enhanced image analysis with feature matching"""
        try:
            # Convert uploaded image to features
            uploaded_features = self._extract_features_from_upload(uploaded_image)
            if uploaded_features is None:
                return {"error": "Could not process uploaded image"}
            
            # Find best matches in pest database
            matches = self._find_pest_matches(uploaded_features)
            
            # Enhanced analysis with multiple techniques
            enhanced_matches = self._enhance_matches_with_context(matches, uploaded_image)
            
            return {
                "identified_pests": enhanced_matches,
                "analysis_confidence": self._calculate_analysis_confidence(enhanced_matches),
                "total_pests_analyzed": len(self.pest_features),
                "feature_matching_used": True
            }
            
        except Exception as e:
            print(f"Error in enhanced image analysis: {e}")
            return {"error": f"Analysis error: {str(e)}"}
    
    def _extract_features_from_upload(self, image):
        """Extract features from uploaded image"""
        try:
            # Convert to RGB if needed
            if isinstance(image, Image.Image):
                image = image.convert('RGB')
            else:
                image = Image.fromarray(image).convert('RGB')
            
            # Resize and preprocess
            image = image.resize((224, 224))
            img_array = img_to_array(image)
            img_array = np.expand_dims(img_array, axis=0)
            img_array = preprocess_input(img_array)
            
            # Extract features with optimized prediction to reduce retracing
            features = self.feature_model.predict(img_array, verbose=0, batch_size=1)
            return features.flatten()
            
        except Exception as e:
            print(f"Error extracting features from uploaded image: {e}")
            return None
    
    def _find_pest_matches(self, uploaded_features, top_n=10):
        """Find best pest matches using cosine similarity"""
        matches = []
        
        for pest_name, pest_data in self.pest_features.items():
            db_features = pest_data['features']
            
            # Calculate similarity
            similarity = cosine_similarity(
                uploaded_features.reshape(1, -1), 
                db_features.reshape(1, -1)
            )[0][0]
            
            # Also check individual images for better matches
            max_similarity = similarity
            for individual_features in pest_data.get('feature_list', []):
                individual_sim = cosine_similarity(
                    uploaded_features.reshape(1, -1),
                    individual_features.reshape(1, -1)
                )[0][0]
                max_similarity = max(max_similarity, individual_sim)
            
            matches.append({
                'pest_name': pest_name,
                'similarity_score': float(max_similarity),
                'pest_info': pest_data['pest_info'],
                'image_count': pest_data['image_count']
            })
        
        # Sort by similarity and return top matches
        matches.sort(key=lambda x: x['similarity_score'], reverse=True)
        return matches[:top_n]
    
    def _enhance_matches_with_context(self, matches, uploaded_image):
        """Enhance matches with additional context and filtering"""
        enhanced_matches = []
        
        for match in matches:
            similarity = match['similarity_score']
            pest_info = match['pest_info']
            
            # Apply confidence thresholds
            if similarity > 0.15:  # Lower threshold for broader matching
                # Enhance with additional metadata
                enhanced_match = {
                    'pest_name': match['pest_name'],
                    'clean_name': pest_info.get('clean_name', match['pest_name']),
                    'scientific_name': pest_info.get('scientific_name', ''),
                    'similarity_score': similarity,
                    'pest_type': pest_info.get('pest_type', 'unknown'),
                    'severity': pest_info.get('severity', 'medium'),
                    'target_crops': pest_info.get('target_crops', []),
                    'image_count': match['image_count'],
                    'confidence_level': self._get_confidence_level(similarity),
                    'visual_similarity': self._assess_visual_similarity(pest_info, uploaded_image)
                }
                enhanced_matches.append(enhanced_match)
        
        return enhanced_matches
    
    def _get_confidence_level(self, similarity_score):
        """Convert similarity score to confidence level"""
        if similarity_score > 0.4:
            return 'high'
        elif similarity_score > 0.25:
            return 'medium'
        elif similarity_score > 0.15:
            return 'low'
        else:
            return 'very_low'
    
    def _assess_visual_similarity(self, pest_info, uploaded_image):
        """Assess visual similarity based on pest characteristics"""
        try:
            # Simple assessment based on color and texture
            uploaded_np = np.array(uploaded_image.convert('RGB'))
            pest_color_profile = self._get_average_color_profile(pest_info)
            
            if pest_color_profile is not None and len(pest_color_profile) > 0:
                uploaded_color = np.mean(uploaded_np, axis=(0, 1))
                color_similarity = 1.0 - (np.linalg.norm(uploaded_color - pest_color_profile) / 441.67)
                return max(0.0, color_similarity)
            
        except Exception as e:
            print(f"Error in visual similarity assessment: {e}")
        
        return 0.5
    
    def _get_average_color_profile(self, pest_info):
        """Get average color profile for a pest from its images"""
        try:
            color_profiles = []
            image_paths = pest_info.get('image_paths', [])[:5]
            
            for img_path in image_paths:
                if os.path.exists(img_path):
                    image = Image.open(img_path).convert('RGB')
                    img_array = np.array(image)
                    avg_color = np.mean(img_array, axis=(0, 1))
                    color_profiles.append(avg_color)
            
            if color_profiles:
                return np.mean(color_profiles, axis=0)
                
        except Exception as e:
            print(f"Error calculating color profile: {e}")
        
        return None
    
    def _calculate_analysis_confidence(self, matches):
        """Calculate overall analysis confidence"""
        if not matches:
            return "low"
        
        top_similarity = matches[0]['similarity_score'] if matches else 0
        high_confidence_matches = len([m for m in matches if m['similarity_score'] > 0.3])
        
        if top_similarity > 0.5 and high_confidence_matches >= 2:
            return "very_high"
        elif top_similarity > 0.35 and high_confidence_matches >= 1:
            return "high"
        elif top_similarity > 0.2:
            return "medium"
        else:
            return "low"

# Initialize the PestDiseaseSolutionEngine with enhanced pesticide loading
@st.cache_resource
def initialize_solution_engine():
    pest_dataset_path = r"C:\Users\PC\Desktop\research\DocuInsight\data\Pest_Dataset"
    pesticide_csv_path = r"C:\Users\PC\Desktop\research\DocuInsight\data\Pesticide_Dataset\Pesticides.csv"
    disease_solutions_path = r"C:\Users\PC\Desktop\research\DocuInsight\data\plant_disease_solutions.csv"
    pest_diseases_path = r"C:\Users\PC\Desktop\research\DocuInsight\data\deepseek_csv_20250927_82ba5a.csv"

    try:
        # Show initialization progress
        with st.spinner("🚀 Initializing AI Pest Detection System..."):
            ai_system = EnhancedDecisionTreeAI()

        if hasattr(ai_system, 'solution_engine') and hasattr(ai_system.solution_engine, 'pesticide_data'):
            pesticide_count = len(ai_system.solution_engine.pesticide_data)
            st.success(f"✅ Enhanced Solution Engine initialized successfully! Loaded {pesticide_count} pesticide entries.")
        else:
            st.warning("⚠️ Solution engine initialized but pesticide data may not be loaded properly.")

        return ai_system.solution_engine
    except Exception as e:
        st.error(f"Error initializing solution engine: {e}")
        return None

solution_engine = initialize_solution_engine()

# Load the CSV data from your specific directory
@st.cache_data
def load_pest_data():
    data_dir = r"C:\Users\PC\Desktop\research\DocuInsight\data"
    
    pest_file = os.path.join(data_dir, "deepseek_csv_20250927_82ba5a.csv")
    management_file = os.path.join(data_dir, "plant_disease_solutions.csv")
    
    try:
        pest_data = pd.read_csv(pest_file, engine='python', on_bad_lines='skip')
        management_data = pd.read_csv(management_file, engine='python', on_bad_lines='skip')
        
        pest_data.columns = pest_data.columns.str.strip()
        management_data.columns = management_data.columns.str.strip()
        st.success(f"✅ Successfully loaded data from {data_dir}")
        return pest_data, management_data
    except FileNotFoundError as e:
        st.error(f"❌ File not found: {e}")
        st.info(f"📁 Looking for files in: {data_dir}")
        return pd.DataFrame(), pd.DataFrame()
    except Exception as e:
        st.error(f"❌ Error loading files: {e}")
        return pd.DataFrame(), pd.DataFrame()

pest_data, management_data = load_pest_data()

# Check if data was loaded successfully
if pest_data.empty or management_data.empty:
    st.warning("⚠️ Some data files could not be loaded. The app will continue with limited functionality.")
    
    if pest_data.empty:
        pest_data = pd.DataFrame({
            'Pest_Type': ['Fungi', 'Insects'],
            'Specific_Pest_Problem': ['Powdery mildew', 'Aphids'],
            'Symptoms': ['White powdery growth on leaves', 'Curled leaves, honeydew'],
            'Possible_Solutions': ['Apply sulfur-based fungicides', 'Use insecticidal soap']
        })
    
    if management_data.empty:
        management_data = pd.DataFrame({
            'Management Strategy': ['Avoidance', 'Protection'],
            'Specific Control Measure': ['Crop Rotation', 'Chemical control'],
            'Description': ['Changing crops to break disease cycle', 'Apply pesticides as protective barrier'],
            'Examples': ['Rotate with non-host crops', 'Fungicides, bactericides as preventives']
        })

# DecisionTreeAI adapter class that uses the PestDiseaseSolutionEngine
class DecisionTreeAI:
    def __init__(self, solution_engine):
        self.ai_available = True
        self.solution_engine = solution_engine
    
    def analyze_symptoms_csv(self, symptoms_data, pest_data, management_data):
        """Adapt symptoms analysis to use PestDiseaseSolutionEngine"""
        if not self.solution_engine:
            return {
                "issues_detected": False, 
                "message": "Solution engine not available",
                "detected_issues": []
            }
        
        def _calculate_symptom_precision(diagnosis):
            all_issues = diagnosis.get('identified_diseases', []) + diagnosis.get('identified_pests', [])
            if not all_issues:
                return 0.0
            
            total_score = sum(issue.get('similarity_score', 0.0) for issue in all_issues)
            precision = total_score / len(all_issues)
            print(f"Symptom-Based Analysis Precision (Avg. Similarity): {precision:.4f}")
            return precision

        # Convert symptoms data to text
        symptom_list = []
        for key, value in symptoms_data.items():
            if value == 1 and key not in ['temperature', 'humidity', 'growth_stage', 'water_level', 'crop_type', 'soil_type']:
                symptom_list.append(key.replace('_', ' '))
        
        symptoms_text = " ".join(symptom_list)
        crop_type = symptoms_data.get('crop_type', 'Unknown')
        
        try:
            diagnosis = self.solution_engine.comprehensive_diagnosis(
                symptoms=symptoms_text,
                crop_type=crop_type
            )

            _calculate_symptom_precision(diagnosis)
            
            # Convert to expected format
            detected_issues = []
            
            # Add diseases
            for disease in diagnosis.get('identified_diseases', []):
                detected_issues.append({
                    "pest_type": disease.get('pest_type', 'Disease'),
                    "specific_pest": disease.get('specific_problem', 'Unknown'),
                    "confidence": disease.get('similarity_score', 50),
                    "risk_level": "Medium",
                    "matched_symptoms": disease.get('symptoms', 'Various symptoms'),
                    "possible_solutions": disease.get('solutions', 'Consult expert')
                })
            
            # Add pests
            for pest in diagnosis.get('identified_pests', []):
                detected_issues.append({
                    "pest_type": pest.get('pest_type', 'Pest'),
                    "specific_pest": pest.get('clean_name', 'Unknown'),
                    "confidence": pest.get('similarity_score', 50),
                    "risk_level": "High" if pest.get('severity') == 'high' else "Medium",
                    "matched_symptoms": f"Affects {', '.join(pest.get('target_crops', []))}",
                    "possible_solutions": "See pesticide recommendations"
                })
            
            if detected_issues:
                return {
                    "issues_detected": True,
                    "detected_issues": detected_issues
                }
            else:
                return {
                    "issues_detected": False,
                    "message": "No significant issues detected",
                    "detected_issues": []
                }
                
        except Exception as e:
            st.error(f"Error in symptom analysis: {e}")
            return {
                "issues_detected": False,
                "message": "Analysis error",
                "detected_issues": []
            }
    
    def get_treatment_plan_csv(self, analysis, field_conditions):
        """Adapt treatment plan generation to use PestDiseaseSolutionEngine"""
        if not self.solution_engine:
            return [{
                "problem_type": "General Advisory",
                "effectiveness": "Medium",
                "urgency": "Low", 
                "cost_level": "Low",
                "solutions": ["Consult agricultural expert"]
            }], "N/A"
        
        precision_score = "N/A"
        try:
            if hasattr(self.solution_engine, 'model_metrics') and 'pest_severity_precision' in self.solution_engine.model_metrics:
                raw_precision = self.solution_engine.model_metrics['pest_severity_precision']
                if raw_precision is not None:
                    precision_score = f"{raw_precision:.2%}"
                    print(f"Treatment Plan Precision Score: {precision_score}")
                else:
                    print("Treatment Plan Precision Score: Not available (None).")
        except Exception:
            precision_score = "N/A"

        treatment_plan = self.solution_engine.generate_treatment_plan(analysis)
        return treatment_plan, precision_score

# Initialize Decision Tree AI service
if 'decision_tree_ai' not in st.session_state:
    st.session_state.decision_tree_ai = DecisionTreeAI(solution_engine)
    st.session_state.ai_available = st.session_state.decision_tree_ai.solution_engine is not None

# Image Processing Functions
def preprocess_image(image):
    """Preprocess image for analysis"""
    try:
        img_array = np.array(image)
        img_resized = cv2.resize(img_array, (128, 128))
        img_normalized = img_resized / 255.0
        return img_normalized
    except Exception as e:
        st.error(f"Error preprocessing image: {e}")
        return None

def analyze_uploaded_image_enhanced(image, solution_engine):
    """Enhanced image analysis using the improved analyzer"""
    analyzer = EnhancedImageAnalyzer(solution_engine)
    return analyzer.analyze_uploaded_image(image)

def analyze_uploaded_image(image):
    """Analyze uploaded image using the solution engine"""
    try:
        temp_path = "temp_uploaded_image.jpg"
        image.save(temp_path)
        
        if solution_engine:
            diagnosis = solution_engine.comprehensive_diagnosis(image_path=temp_path)
            
            if os.path.exists(temp_path):
                os.remove(temp_path)
                
            return diagnosis
        else:
            return {"error": "Solution engine not available"}
            
    except Exception as e:
        st.error(f"Error analyzing image: {e}")
        return None

# Enhanced function to display pesticide recommendations
def display_pesticide_recommendations(pest_name, land_area=None):
    """Display detailed pesticide recommendations for a specific pest"""
    if not solution_engine:
        st.warning("Solution engine not available for pesticide recommendations.")
        return
    
    try:
        recommendations = solution_engine.get_pesticide_recommendations(pest_name)
        
        if not recommendations:
            st.info(f"No specific pesticide recommendations found for {pest_name}.")
            return
        
        st.subheader(f"💊 Pesticide Recommendations for {pest_name}")
        
        total_recommendations = len(recommendations)
        high_confidence = len([r for r in recommendations if r.get('confidence') == 'high'])
        
        col_sum1, col_sum2, col_sum3 = st.columns(3)
        with col_sum1:
            st.metric("Total Recommendations", total_recommendations)
        with col_sum2:
            st.metric("High Confidence", high_confidence)
        with col_sum3:
            if total_recommendations > 0:
                avg_confidence = sum(1 if r.get('confidence') == 'high' else 0.5 if r.get('confidence') == 'medium' else 0 for r in recommendations) / total_recommendations
                st.metric("Avg Confidence", f"{avg_confidence:.0%}")
        
        for i, rec in enumerate(recommendations[:5]):
            with st.container():
                confidence_color = {
                    'high': '🟢',
                    'medium': '🟡', 
                    'low': '🔴'
                }
                
                match_type_badge = {
                    'exact': '🎯 Exact Match',
                    'partial': '🔍 Partial Match', 
                    'general_type': '📊 Type-Based',
                    'general': '💡 General'
                }
                
                st.markdown(f"#### {rec['pesticide']}")
                
                col1, col2, col3 = st.columns([2, 1, 1])
                with col1:
                    st.write(f"**Application Method:** {rec.get('application_procedure', 'Foliar Spray')}")
                    st.write(f"**Area Basis:** {rec.get('land_area_basis', 'per_hectare').replace('_', ' ').title()}")
                with col2:
                    st.write(f"{confidence_color.get(rec['confidence'], '⚪')} **{rec['confidence'].title()} Confidence**")
                with col3:
                    st.write(f"**{match_type_badge.get(rec.get('match_type', 'general'), 'General')}**")
                
                if rec.get('source_pest'):
                    st.info(f"**Source Recommendation:** {rec['source_pest']}")
                
                if land_area:
                    area_basis = rec.get('land_area_basis', 'per_hectare')
                    
                    if area_basis == 'per_hectare':
                        dosage_multiplier = land_area
                        unit = "units"
                        area_text = f"{land_area} hectares"
                    else:
                        dosage_multiplier = land_area * 2.471
                        unit = "units"
                        area_text = f"{land_area} hectares ({dosage_multiplier:.1f} acres)"
                    
                    st.success(f"**Recommended Dosage for {area_text}:** {dosage_multiplier:.1f} {unit}")
                
                application_details = rec.get('application_details', {})
                with st.expander("📋 Detailed Application Procedure", expanded=False):
                    if application_details:
                        if application_details.get('description'):
                            st.markdown(f"**Description:** {application_details['description']}")
                        
                        st.markdown("**Application Steps:**")
                        steps = application_details.get('steps', [])
                        if steps:
                            for step_num, step in enumerate(steps, 1):
                                st.write(f"{step_num}. {step}")
                        else:
                            default_steps = [
                                "Mix pesticide according to label instructions",
                                "Fill sprayer tank with clean water",
                                "Add pesticide concentrate and mix thoroughly",
                                "Apply evenly to affected areas",
                                "Follow recommended safety intervals"
                            ]
                            for step_num, step in enumerate(default_steps, 1):
                                st.write(f"{step_num}. {step}")
                        
                        st.markdown("**Required Equipment:**")
                        equipment = application_details.get('equipment', ['Sprayer', 'Protective gear', 'Mixing container'])
                        for item in equipment:
                            st.write(f"• {item}")
                        
                        st.markdown("**Dosage Information:**")
                        dosage = application_details.get('dosage', 'Consult product label for specific dosage')
                        st.info(dosage)
                        
                        st.markdown("**Safety Measures:**")
                        safety_measures = application_details.get('safety_measures', [
                            'Wear gloves, mask, and protective clothing',
                            'Avoid contact with skin and eyes',
                            'Do not eat, drink, or smoke during application',
                            'Wash hands thoroughly after application',
                            'Keep away from children and pets'
                        ])
                        for safety in safety_measures:
                            st.write(f"⚠️ {safety}")
                    else:
                        st.info("Standard application procedure:")
                        st.write("1. Read and follow all label instructions carefully")
                        st.write("2. Mix pesticide in well-ventilated area")
                        st.write("3. Apply during calm weather conditions")
                        st.write("4. Use appropriate personal protective equipment")
                        st.write("5. Clean equipment thoroughly after use")
                
                col_btn1, col_btn2 = st.columns(2)
                with col_btn1:
                    if st.button("📝 Add to Treatment Plan", key=f"add_{pest_name}_{i}"):
                        st.success(f"Added {rec['pesticide']} to treatment plan!")
                
                with col_btn2:
                    if st.button("💰 Check Availability", key=f"check_{pest_name}_{i}"):
                        st.info(f"Checking local availability for {rec['pesticide']}...")
                
                st.markdown("---")
                
    except Exception as e:
        st.error(f"Error getting pesticide recommendations: {e}")

# Cost calculation function
def calculate_pesticide_cost(pesticide_name, land_area, land_basis, application_method):
    """Calculate cost estimates for pesticide application"""

    cost_factors = {
        'generic': 0.8,
        'standard': 1.0,
        'premium': 1.3
    }

    pesticide_type_cost = {
        'Imidacloprid': 25, 'Thiamethoxam': 28, 'Acetamiprid': 22,
        'Chlorpyrifos': 18, 'Carbaryl': 15, 'Bacillus thuringiensis': 35,
        'Cypermethrin': 20, 'Malathion': 16, 'Abamectin': 30,
        'Deltamethrin': 24, 'Lambda-cyhalothrin': 26, 'Spinosad': 32,
        'Emamectin benzoate': 28, 'Fipronil': 34, 'Diazinon': 19
    }

    base_cost_per_unit = pesticide_type_cost.get(pesticide_name, 20)

    if land_basis == 'per_hectare':
        area_multiplier = land_area
    else:
        area_multiplier = land_area * 2.471

    application_costs = {
        'Foliar Spray': 5,
        'Soil Drench': 8,
        'Seed Treatment': 3,
        'Soil Treatment': 10,
        'Bait Application': 6
    }

    application_cost = application_costs.get(application_method, 5) * area_multiplier
    equipment_cost = 15 * area_multiplier
    labor_cost = 25 * area_multiplier

    economy_cost = (base_cost_per_unit * cost_factors['generic'] * area_multiplier) + application_cost + equipment_cost + labor_cost
    standard_cost = (base_cost_per_unit * cost_factors['standard'] * area_multiplier) + application_cost + equipment_cost + labor_cost
    premium_cost = (base_cost_per_unit * cost_factors['premium'] * area_multiplier) + application_cost + equipment_cost + labor_cost

    return {
        'economy': round(economy_cost, 2),
        'standard': round(standard_cost, 2),
        'premium': round(premium_cost, 2),
        'base_cost': base_cost_per_unit * area_multiplier,
        'application_cost': application_cost,
        'equipment_cost': equipment_cost,
        'labor_cost': labor_cost
    }

# Enhanced treatment plan generation functions
def generate_enhanced_treatment_plan():
    """Generate enhanced treatment plan with AI-powered pesticide recommendations"""
    enhanced_plan = []
    
    # Get field conditions
    field_conditions = st.session_state.get('field_conditions', {})
    land_area = field_conditions.get('land_area', 1.0)
    
    # Collect pests from all available diagnoses
    all_pests = []
    
    # From symptom diagnosis
    if 'symptom_diagnosis' in st.session_state:
        symptom_diagnosis = st.session_state.symptom_diagnosis
        if symptom_diagnosis.get('issues_detected'):
            all_pests.extend(symptom_diagnosis.get('detected_issues', []))
    
    # From image diagnosis
    if 'image_diagnosis' in st.session_state:
        image_diagnosis = st.session_state.image_diagnosis
        if 'identified_pests' in image_diagnosis:
            all_pests.extend(image_diagnosis['identified_pests'])
    
    # From combined diagnosis
    if 'combined_diagnosis' in st.session_state:
        combined_diagnosis = st.session_state.combined_diagnosis
        if 'comprehensive' in combined_diagnosis:
            comp = combined_diagnosis['comprehensive']
            if 'identified_pests' in comp:
                all_pests.extend(comp['identified_pests'])
    
    # Generate enhanced recommendations for each pest
    for i, pest in enumerate(all_pests[:10]):  # Limit to top 10 pests
        try:
            # Extract pest information
            if 'specific_pest' in pest:  # From symptom diagnosis
                pest_name = pest['specific_pest']
                pest_type = pest.get('pest_type', 'Unknown')
                confidence = pest.get('confidence', 50) / 100  # Convert to 0-1 scale
                severity = 'high' if pest.get('risk_level') == 'High' else 'medium'
            else:  # From image diagnosis
                pest_name = pest.get('clean_name') or pest.get('pest_name', 'Unknown Pest')
                pest_type = pest.get('pest_type', 'Unknown')
                confidence = pest.get('similarity_score', 0.5)
                severity = pest.get('severity', 'medium')
            
            # Get pesticide recommendations
            if solution_engine:
                try:
                    # Try Random Forest first if available
                    if hasattr(solution_engine, 'get_pesticide_recommendations_with_rf'):
                        pesticide_recs = solution_engine.get_pesticide_recommendations_with_rf(
                            pest_name,
                            environmental_factors=field_conditions
                        )
                    else:
                        pesticide_recs = solution_engine.get_pesticide_recommendations(pest_name)
                    
                    if pesticide_recs:
                        for rec in pesticide_recs[:2]:  # Top 2 recommendations per pest
                            # Calculate cost estimate
                            cost_estimate = calculate_pesticide_cost(
                                rec['pesticide'],
                                land_area,
                                rec.get('land_area_basis', 'per_hectare'),
                                rec.get('application_procedure', 'Foliar Spray')
                            )
                            
                            # Get application details
                            application_details = rec.get('application_details', {})
                            if not application_details:
                                application_details = solution_engine._get_application_details(
                                    rec.get('application_procedure', 'Foliar Spray'),
                                    rec.get('land_area_basis', 'per_hectare')
                                )
                            
                            # Create enhanced treatment entry
                            enhanced_treatment = {
                                'plan_id': f"{pest_name}_{i}_{len(enhanced_plan)}",
                                'target_pest': pest_name,
                                'pesticide': rec['pesticide'],
                                'pest_type': pest_type,
                                'pest_severity': severity,
                                'confidence': rec.get('accuracy_score', confidence),
                                'match_type': rec.get('match_type', 'general'),
                                'application_method': rec.get('application_procedure', 'Foliar Spray'),
                                'land_area': land_area,
                                'cost_estimate': cost_estimate,
                                'application_details': application_details,
                                'safety_measures': application_details.get('safety_measures', [
                                    'Wear protective clothing',
                                    'Avoid contact with skin and eyes',
                                    'Do not eat, drink, or smoke during application'
                                ]),
                                'source': rec.get('source', 'ai_recommendation'),
                                'reasoning': rec.get('reasoning', f"AI-recommended for {pest_type} pest control")
                            }
                            
                            enhanced_plan.append(enhanced_treatment)
                
                except Exception as e:
                    print(f"Error getting pesticide recommendations for {pest_name}: {e}")
                    # Add fallback treatment
                    enhanced_plan.append(create_fallback_treatment(pest_name, pest_type, severity, land_area))
        
        except Exception as e:
            print(f"Error processing pest {pest}: {e}")
            continue
    
    # If no specific pests found, create general recommendations
    if not enhanced_plan:
        enhanced_plan = create_general_recommendations(land_area)
    
    return enhanced_plan

def create_fallback_treatment(pest_name, pest_type, severity, land_area):
    """Create fallback treatment when specific recommendations fail"""
    # Default pesticide based on pest type
    default_pesticides = {
        'Insect': 'Broad-spectrum insecticide',
        'Fungi': 'Copper-based fungicide',
        'Bacterial': 'Bactericide',
        'Viral': 'Systemic pesticide',
        'Mite': 'Miticide'
    }
    
    pesticide = default_pesticides.get(pest_type, 'General pesticide')
    
    cost_estimate = calculate_pesticide_cost(pesticide, land_area, 'per_hectare', 'Foliar Spray')
    
    return {
        'plan_id': f"fallback_{pest_name}",
        'target_pest': pest_name,
        'pesticide': pesticide,
        'pest_type': pest_type,
        'pest_severity': severity,
        'confidence': 0.3,
        'match_type': 'fallback',
        'application_method': 'Foliar Spray',
        'land_area': land_area,
        'cost_estimate': cost_estimate,
        'application_details': {
            'description': 'General pesticide application',
            'steps': [
                'Mix according to manufacturer instructions',
                'Apply evenly to affected areas',
                'Follow safety precautions'
            ],
            'equipment': ['Sprayer', 'Protective gear'],
            'dosage': 'Consult product label',
            'safety_measures': [
                'Wear protective clothing',
                'Avoid contact with skin and eyes'
            ]
        },
        'safety_measures': [
            'Wear protective clothing',
            'Avoid contact with skin and eyes'
        ],
        'source': 'fallback',
        'reasoning': f'General recommendation for {pest_type} type pest'
    }

def create_general_recommendations(land_area):
    """Create general recommendations when no specific pests are identified"""
    general_treatments = [
        {
            'pesticide': 'Neem oil',
            'description': 'Organic pest control',
            'pest_types': ['General insects', 'Mites'],
            'cost': calculate_pesticide_cost('Neem oil', land_area, 'per_hectare', 'Foliar Spray')
        },
        {
            'pesticide': 'Copper fungicide',
            'description': 'Fungal disease prevention',
            'pest_types': ['Fungi', 'Bacterial'],
            'cost': calculate_pesticide_cost('Copper fungicide', land_area, 'per_hectare', 'Foliar Spray')
        },
        {
            'pesticide': 'Balanced fertilizer',
            'description': 'Plant health improvement',
            'pest_types': ['Nutritional deficiencies'],
            'cost': {'economy': land_area * 15, 'standard': land_area * 25, 'premium': land_area * 35}
        }
    ]
    
    enhanced_plan = []
    for i, treatment in enumerate(general_treatments):
        enhanced_plan.append({
            'plan_id': f"general_{i}",
            'target_pest': 'General plant health',
            'pesticide': treatment['pesticide'],
            'pest_type': 'Preventive',
            'pest_severity': 'low',
            'confidence': 0.5,
            'match_type': 'preventive',
            'application_method': 'Foliar Spray',
            'land_area': land_area,
            'cost_estimate': treatment['cost'],
            'application_details': {
                'description': treatment['description'],
                'steps': [
                    'Mix according to product instructions',
                    'Apply as preventive measure',
                    'Monitor plant response'
                ],
                'equipment': ['Sprayer', 'Protective gear'],
                'dosage': 'Follow manufacturer guidelines',
                'safety_measures': ['Use basic protective equipment']
            },
            'safety_measures': ['Use basic protective equipment'],
            'source': 'general_recommendation',
            'reasoning': f'Preventive measure for {treatment["pest_types"][0]}'
        })
    
    return enhanced_plan

def display_enhanced_treatment_details(treatment):
    """Display detailed treatment information in an organized format"""
    
    # Header section
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.markdown(f"**🎯 Target Pest:** {treatment['target_pest']}")
        st.markdown(f"**💊 Pesticide:** {treatment['pesticide']}")
        st.markdown(f"**🔬 Application:** {treatment['application_method']}")
        st.markdown(f"**📊 Source:** {treatment['source'].replace('_', ' ').title()}")
        
        if treatment.get('reasoning'):
            st.info(f"**AI Reasoning:** {treatment['reasoning']}")
    
    with col2:
        confidence = treatment.get('confidence', 0.5)
        if isinstance(confidence, (int, float)):
            if confidence > 0.8:
                st.success(f"🎯 Confidence: {confidence:.0%}")
            elif confidence > 0.6:
                st.warning(f"⚠️ Confidence: {confidence:.0%}")
            else:
                st.info(f"🔍 Confidence: {confidence:.0%}")
        
        severity_color = {
            'high': '🔴',
            'medium': '🟡', 
            'low': '🟢',
            'severe': '🔴',
            'unknown': '⚪'
        }
        
        st.metric("Severity", f"{severity_color.get(treatment['pest_severity'], '⚪')} {treatment['pest_severity'].title()}")
        st.metric("Match Type", treatment['match_type'].replace('_', ' ').title())

    # Cost breakdown section
    st.markdown("**💰 Cost Estimates:**")
    cost_cols = st.columns(3)
    with cost_cols[0]:
        st.metric("Economy", f"${treatment['cost_estimate']['economy']:.0f}")
    with cost_cols[1]:
        st.metric("Standard", f"${treatment['cost_estimate']['standard']:.0f}")
    with cost_cols[2]:
        st.metric("Premium", f"${treatment['cost_estimate']['premium']:.0f}")

    # Application details section
    if treatment.get('application_details'):
        with st.expander("📋 Detailed Application Procedure", expanded=False):
            app_details = treatment['application_details']
            
            if app_details.get('description'):
                st.markdown(f"**Description:** {app_details['description']}")
            
            st.markdown("**Application Steps:**")
            steps = app_details.get('steps', [])
            if steps:
                for i, step in enumerate(steps, 1):
                    st.write(f"{i}. {step}")
            else:
                default_steps = [
                    "Mix pesticide according to label instructions",
                    "Prepare application equipment",
                    "Apply evenly to affected areas",
                    "Clean equipment after use",
                    "Follow safety intervals"
                ]
                for i, step in enumerate(default_steps, 1):
                    st.write(f"{i}. {step}")
            
            if app_details.get('equipment'):
                st.markdown("**Required Equipment:**")
                for item in app_details['equipment']:
                    st.write(f"• {item}")
            
            if app_details.get('dosage'):
                st.markdown("**Dosage Information:**")
                st.info(app_details['dosage'])

    # Safety measures section
    if treatment.get('safety_measures'):
        with st.expander("⚠️ Safety Measures", expanded=False):
            for measure in treatment['safety_measures']:
                st.write(f"• {measure}")

    # Timing and scheduling section
    with st.expander("📅 Application Timing", expanded=False):
        severity_timing = {
            'high': 'Apply immediately (within 24 hours)',
            'severe': 'Apply immediately (within 24 hours)',
            'medium': 'Apply within 3-5 days',
            'low': 'Apply as needed or during next scheduled treatment',
            'unknown': 'Monitor and apply as needed'
        }
        
        timing = severity_timing.get(treatment['pest_severity'], 'Apply as needed')
        st.info(f"**Recommended Timing:** {timing}")
        
        st.markdown("**Optimal Conditions:**")
        st.write("• Apply during calm weather (wind < 15 km/h)")
        st.write("• Avoid application during hot midday hours")
        st.write("• Do not apply if rain is expected within 4 hours")
        st.write("• Follow product-specific temperature guidelines")

    # Action buttons section
    st.markdown("### 🎯 Action Plan")
    action_cols = st.columns(4)
    
    with action_cols[0]:
        if st.button("✅ Approve Treatment", key=f"approve_{treatment['plan_id']}", type="primary"):
            st.session_state.approved_treatments = st.session_state.get('approved_treatments', [])
            st.session_state.approved_treatments.append(treatment)
            st.success(f"✅ Approved {treatment['pesticide']} for application!")
    
    with action_cols[1]:
        if st.button("📅 Schedule", key=f"schedule_{treatment['plan_id']}"):
            st.info(f"📅 {treatment['pesticide']} scheduled for application")
            # Here you could integrate with a calendar system
    
    with action_cols[2]:
        if st.button("📋 View Alternatives", key=f"alternatives_{treatment['plan_id']}"):
            # Show alternative pesticides for the same pest
            if solution_engine:
                try:
                    alt_recommendations = solution_engine.get_pesticide_recommendations(treatment['target_pest'])
                    if alt_recommendations:
                        st.markdown("**Alternative Pesticides:**")
                        for alt in alt_recommendations[1:3]:  # Show next 2 alternatives
                            st.write(f"• {alt['pesticide']} ({alt.get('confidence', 'medium')} confidence)")
                except Exception as e:
                    st.warning("Alternative recommendations not available")
    
    with action_cols[3]:
        if st.button("🔄 Regenerate", key=f"regenerate_{treatment['plan_id']}"):
            st.info("🔄 Regenerating recommendations...")
            # Clear and regenerate treatment plan
            if 'enhanced_treatment_plan' in st.session_state:
                del st.session_state.enhanced_treatment_plan
            st.rerun()

    # Additional information section
    with st.expander("📊 Additional Information", expanded=False):
        col_info1, col_info2 = st.columns(2)
        
        with col_info1:
            st.markdown("**Treatment Details:**")
            st.write(f"• **Pest Type:** {treatment['pest_type']}")
            st.write(f"• **Land Area:** {treatment['land_area']} hectares")
            st.write(f"• **Match Quality:** {treatment['match_type'].replace('_', ' ').title()}")
            
            # Effectiveness estimation
            effectiveness_map = {
                'exact': 'Very High (90-95%)',
                'partial': 'High (80-90%)',
                'general_type': 'Medium (70-80%)',
                'general': 'Moderate (60-70%)',
                'fallback': 'Variable (50-70%)',
                'preventive': 'Preventive'
            }
            effectiveness = effectiveness_map.get(treatment['match_type'], 'Variable')
            st.write(f"• **Expected Effectiveness:** {effectiveness}")
        
        with col_info2:
            st.markdown("**Environmental Considerations:**")
            st.write("• Follow local pesticide regulations")
            st.write("• Consider impact on beneficial insects")
            st.write("• Proper disposal of containers")
            st.write("• Record keeping for compliance")

    # Separator
    st.markdown("---")

# Enhanced analysis function
def _enhance_with_deep_analysis(diagnosis, image, solution_engine):
    """Add deep analysis features"""
    try:
        diagnosis['deep_analysis'] = {
            'analysis_timestamp': datetime.now().isoformat(),
            'image_dimensions': image.size,
            'color_analysis': _analyze_image_colors(image),
            'texture_features': _extract_texture_features(image),
            'database_coverage': f"{len(solution_engine.pest_categories)} pests"
        }
        
        if 'identified_pests' in diagnosis:
            for pest in diagnosis['identified_pests']:
                pest_name = pest['pest_name']
                pest_info = solution_engine.pest_categories.get(pest_name, {})
                
                pest['database_images'] = len(pest_info.get('image_paths', []))
                pest['common_crops'] = pest_info.get('target_crops', [])
                pest['seasonality'] = _estimate_seasonality(pest_info)
                
    except Exception as e:
        print(f"Deep analysis enhancement failed: {e}")
    
    return diagnosis

def _analyze_image_colors(image):
    """Analyze dominant colors in image"""
    try:
        img_array = np.array(image.convert('RGB'))
        avg_color = np.mean(img_array, axis=(0, 1))
        return {
            'average_rgb': avg_color.tolist(),
            'color_variance': np.var(img_array).item()
        }
    except:
        return {}

def _extract_texture_features(image):
    """Extract basic texture features"""
    try:
        img_array = np.array(image.convert('L'))
        return {
            'contrast': np.std(img_array).item(),
            'brightness': np.mean(img_array).item()
        }
    except:
        return {}

def _estimate_seasonality(pest_info):
    """Estimate pest seasonality based on name and type"""
    pest_name = pest_info.get('clean_name', '').lower()
    
    if any(term in pest_name for term in ['aphid', 'mite', 'whitefly']):
        return 'Spring-Summer'
    elif any(term in pest_name for term in ['worm', 'caterpillar', 'borer']):
        return 'Summer'
    elif any(term in pest_name for term in ['beetle', 'weevil']):
        return 'Year-round'
    else:
        return 'Varies'

# Main Interface
st.subheader("🔍 Multi-Modal Pest & Disease Detection")

# Create tabs for different detection methods
tab1, tab2, tab3 = st.tabs(["📝 Symptom-Based Analysis", "🖼️ Image-Based Analysis", "🔬 Combined Analysis"])

with tab1:
    st.subheader("📋 Symptom-Based Detection")
    
    with st.form("symptom_analysis_form"):
        st.info("💡 Describe the symptoms you're observing in your crops")
        
        col1, col2 = st.columns(2)
        
        with col1:
            st.markdown("**🐛 Common Symptoms:**")
            
            all_symptoms = []
            for symptoms in pest_data['Symptoms']:
                if pd.notna(symptoms):
                    symptom_list = [s.strip().lower() for s in str(symptoms).split(',')]
                    all_symptoms.extend(symptom_list)
            
            common_symptoms = list(set([s for s in all_symptoms if len(s) > 3]))[:10]
            
            symptom_checkboxes = {}
            for symptom in common_symptoms:
                symptom_checkboxes[symptom] = st.checkbox(symptom.title())
            
            st.markdown("**🔍 Additional Observations:**")
            unusual_growth = st.checkbox("Unusual growth patterns")
            discoloration = st.checkbox("Discoloration beyond normal")
            plant_collapse = st.checkbox("Plant collapse or death")
        
        with col2:
            st.markdown("**🌡️ Environmental Conditions:**")
            temperature = st.slider("Current Temperature (°C)", 10, 40, 25)
            humidity = st.slider("Current Humidity (%)", 20, 100, 65)
            
            land_area = st.number_input("Land Area (hectares)", min_value=0.1, max_value=1000.0, value=1.0, step=0.1)
            
            crop_options = ["Tomato", "Rice", "Corn", "Wheat", "Potato", "Vegetables", "Fruits", "Other"]
            crop_type = st.selectbox("Crop Type", crop_options)
            
            growth_stage = st.selectbox("Growth Stage", [1, 2, 3, 4], 
                                       format_func=lambda x: ["Seedling", "Vegetative", "Flowering", "Maturity"][x-1],
                                       index=1)
            water_level = st.selectbox("Water Level", [1, 2, 3], 
                                      format_func=lambda x: ["Low", "Normal", "High"][x-1],
                                      index=1)
            soil_type = st.selectbox("Soil Type", ["Loamy", "Sandy", "Clay", "Silty"])
        
        analyze_symptoms = st.form_submit_button("🤖 Analyze Symptoms", type="primary", width='stretch')
        
        if analyze_symptoms:
            with st.spinner("Analyzing symptoms with AI model..."):
                symptoms_data = {}
                
                for symptom, checked in symptom_checkboxes.items():
                    symptoms_data[symptom.replace(' ', '_')] = 1 if checked else 0
                
                symptoms_data['unusual_growth'] = 1 if unusual_growth else 0
                symptoms_data['discoloration'] = 1 if discoloration else 0
                symptoms_data['plant_collapse'] = 1 if plant_collapse else 0
                
                symptoms_data.update({
                    'temperature': temperature,
                    'humidity': humidity,
                    'land_area': land_area,
                    'growth_stage': growth_stage,
                    'water_level': water_level,
                    'crop_type': crop_type,
                    'soil_type': soil_type
                })
                
                field_conditions = {
                    "temperature": temperature,
                    "humidity": humidity,
                    "land_area": land_area,
                    "growth_stage": growth_stage,
                    "crop_type": crop_type,
                    "soil_type": soil_type,
                    "water_level": water_level
                }
                
                analysis = st.session_state.decision_tree_ai.analyze_symptoms_csv(
                    symptoms_data, pest_data, management_data
                )
                
                st.session_state.symptom_diagnosis = analysis
                st.session_state.field_conditions = field_conditions
                st.session_state.symptoms_data = symptoms_data
                st.success("Symptom analysis complete!")

                # Generate enhanced treatment plan automatically
                with st.spinner("Generating treatment recommendations..."):
                    enhanced_plan = generate_enhanced_treatment_plan()
                    st.session_state.enhanced_treatment_plan = enhanced_plan

with tab2:
    st.subheader("🖼️ Enhanced Image-Based Pest Detection")
    
    col1, col2 = st.columns([2, 1])
    
    with col1:
        st.info("💡 Upload clear images of affected plants for AI-powered pest identification")
        
        uploaded_file = st.file_uploader(
            "Choose an image of the affected plant", 
            type=['jpg', 'jpeg', 'png'],
            help="Upload clear, well-lit images of leaves, stems, or fruits showing symptoms"
        )
        
        if uploaded_file is not None:
            image = Image.open(uploaded_file)
            st.image(image, caption="Uploaded Image", width='stretch')
            
            col3, col4, col5 = st.columns(3)
            with col3:
                analyze_image = st.button("🔍 Basic Analysis", type="secondary", width='stretch')
            with col4:
                enhanced_analysis = st.button("🔬 AI Enhanced Analysis", type="primary", width='stretch')
            with col5:
                deep_analysis = st.button("🧠 Deep Analysis", type="secondary", width='stretch')
            
            if analyze_image or enhanced_analysis or deep_analysis:
                with st.spinner("🔍 Analyzing image with AI..."):
                    try:
                        if enhanced_analysis or deep_analysis:
                            diagnosis = analyze_uploaded_image_enhanced(image, solution_engine)

                            if deep_analysis:
                                try:
                                    diagnosis = _enhance_with_deep_analysis(diagnosis, image, solution_engine)
                                except NameError:
                                    st.warning("⚠️ Deep analysis temporarily unavailable")
                                
                        else:
                            diagnosis = {
                                "image_analysis": {
                                    "status": "Basic analysis completed",
                                    "recommendation": "Use Enhanced Analysis for better results"
                                }
                            }
                        
                        st.session_state.image_diagnosis = diagnosis
                        st.success("✅ Image analysis complete!")

                        # Generate enhanced treatment plan automatically
                        with st.spinner("Generating treatment recommendations..."):
                            enhanced_plan = generate_enhanced_treatment_plan()
                            st.session_state.enhanced_treatment_plan = enhanced_plan
                        
                    except Exception as e:
                        st.error(f"❌ Analysis error: {str(e)}")
                        st.session_state.image_diagnosis = {"error": str(e)}
    
    with col2:
        st.markdown("**📸 Image Guidelines:**")
        st.info("""
        **For Best Results:**
        - 🎯 **Close-up** of affected areas
        - 💡 **Natural lighting**
        - 📏 **Multiple angles**
        - 🍃 **Include healthy parts** for comparison
        - 🔍 **Clear focus** on symptoms
        
        **Supported Pests:** 50+ species in database
        """)
        
        if solution_engine:
            total_pests = len(solution_engine.pest_categories)
            total_images = sum(len(info.get('image_paths', [])) for info in solution_engine.pest_categories.values())
            st.metric("📊 Pest Database", f"{total_pests} species")
            st.metric("🖼️ Reference Images", f"{total_images} images")

    # Display Enhanced Analysis Results
    if 'image_diagnosis' in st.session_state:
        st.markdown("---")
        st.subheader("📊 Image Analysis Results")
        
        image_diagnosis = st.session_state.image_diagnosis
        
        if 'error' in image_diagnosis:
            st.error(f"❌ Analysis Error: {image_diagnosis['error']}")
            st.info("💡 Try uploading a different image or use symptom-based analysis")
            
        elif 'identified_pests' in image_diagnosis and image_diagnosis['identified_pests']:
            pests_found = image_diagnosis['identified_pests']
            total_found = len(pests_found)
            confidence = image_diagnosis.get('analysis_confidence', 'medium')
            
            confidence_icons = {
                'very_high': '🎯',
                'high': '✅', 
                'medium': '⚠️',
                'low': '🔍'
            }
            
            st.success(f"""
            {confidence_icons.get(confidence, '🔍')} **Analysis Complete!**
            **Found {total_found} potential pest matches** with **{confidence.replace('_', ' ').title()}** confidence
            """)
            
            st.subheader("🎯 Top Pest Matches")
            
            for i, pest in enumerate(pests_found[:5]):
                with st.container():
                    col1, col2 = st.columns([3, 1])
                    
                    with col1:
                        similarity = pest.get('similarity_score', 0)
                        confidence_level = pest.get('confidence_level', 'low')
                        
                        st.markdown(f"**{pest.get('clean_name', pest['pest_name'])}**")
                        if pest.get('scientific_name'):
                            st.caption(f"*{pest['scientific_name']}*")
                        
                        st.progress(float(similarity), text=f"Match: {similarity:.1%}")
                        
                        col_info1, col_info2, col_info3 = st.columns(3)
                        with col_info1:
                            st.caption(f"**Type:** {pest.get('pest_type', 'Unknown')}")
                        with col_info2:
                            st.caption(f"**Severity:** {pest.get('severity', 'Medium')}")
                        with col_info3:
                            st.caption(f"**Confidence:** {confidence_level.title()}")
                        
                        target_crops = pest.get('target_crops', [])
                        if target_crops:
                            st.caption(f"**Targets:** {', '.join(target_crops)}")
                    
                    with col2:
                        if st.button("💊 Treatments", key=f"treat_{i}"):
                            st.session_state.selected_pest = pest['pest_name']
                            st.rerun()
                    
                    st.markdown("---")
            
            # Show database images for top matches
            st.subheader("🖼️ Reference Images from Database")
            
            for i, pest in enumerate(pests_found[:3]):
                pest_name = pest['pest_name']
                pest_info = solution_engine.pest_categories.get(pest_name, {})
                image_paths = pest_info.get('image_paths', [])
                
                if image_paths:
                    st.markdown(f"**{pest.get('clean_name', pest_name)}**")
                    
                    cols = st.columns(min(3, len(image_paths)))
                    for idx, img_path in enumerate(image_paths[:3]):
                        if os.path.exists(img_path):
                            try:
                                with cols[idx]:
                                    pest_image = Image.open(img_path)
                                    st.image(pest_image, 
                                            caption=f"Ref {idx+1}",
                                            width='stretch')
                            except Exception as e:
                                st.error(f"Error loading image: {e}")
                    
                    st.markdown("---")
            
            # Enhanced Automatic Treatment Recommendations with Random Forest
            st.subheader("🤖 AI-Powered Treatment Recommendations")

            # Display Random Forest model status
            if hasattr(solution_engine, 'pesticide_rf_model') and solution_engine.pesticide_rf_model.is_trained:
                rf_accuracy = solution_engine.pesticide_rf_model.accuracy_score
                st.info(f"🎯 **Random Forest Model Active** - Accuracy: {rf_accuracy:.1%} | Features: {len(solution_engine.pesticide_rf_model.feature_importance)} factors")

            land_area = st.session_state.get('field_conditions', {}).get('land_area', 1.0)

            for i, pest in enumerate(pests_found[:3]):
                if pest.get('confidence_level') in ['high', 'medium']:
                    pest_name = pest['pest_name']
                    clean_name = pest.get('clean_name', pest_name)

                    st.markdown(f"#### 🎯 AI Treatment Analysis for: **{clean_name}**")

                    # Display pest characteristics
                    pest_info_cols = st.columns(4)
                    with pest_info_cols[0]:
                        st.metric("Type", pest.get('pest_type', 'Unknown').title())
                    with pest_info_cols[1]:
                        st.metric("Severity", pest.get('severity', 'Medium').title())
                    with pest_info_cols[2]:
                        st.metric("Confidence", pest.get('confidence_level', 'Medium').title())
                    with pest_info_cols[3]:
                        st.metric("Images", pest.get('image_count', 0))

                    try:
                        # Get enhanced Random Forest recommendations
                        try:
                            pesticide_recommendations = solution_engine.get_pesticide_recommendations_with_rf(
                                pest_name,
                                environmental_factors={
                                    'temperature': st.session_state.get('field_conditions', {}).get('temperature'),
                                    'humidity': st.session_state.get('field_conditions', {}).get('humidity'),
                                    'crop_type': st.session_state.get('field_conditions', {}).get('crop_type')
                                }
                            )
                        except AttributeError:
                            # Fallback to basic recommendations if RF method not available
                            st.warning(f"⚠️ Random Forest model not available, using basic recommendations for {clean_name}")
                            pesticide_recommendations = solution_engine.get_pesticide_recommendations(pest_name)

                        if pesticide_recommendations:
                            st.markdown("**🎯 Top AI Recommendations:**")

                            for j, rec in enumerate(pesticide_recommendations[:2]):
                                with st.container():
                                    # Enhanced recommendation display
                                    rec_header_cols = st.columns([3, 1])
                                    with rec_header_cols[0]:
                                        st.markdown(f"### 🏆 {rec['pesticide']}")
                                        if 'reasoning' in rec:
                                            st.info(f"**AI Reasoning:** {rec['reasoning']}")
                                    with rec_header_cols[1]:
                                        confidence_score = float(rec.get('confidence', 0.5))
                                        if confidence_score > 0.8:
                                            st.success(f"🎯 {confidence_score:.0%}")
                                        elif confidence_score > 0.6:
                                            st.warning(f"⚠️ {confidence_score:.0%}")
                                        else:
                                            st.info(f"🔍 {confidence_score:.0%}")

                                    # Detailed information
                                    detail_cols = st.columns(2)
                                    with detail_cols[0]:
                                        st.markdown(f"**Application:** {rec.get('application_procedure', 'Foliar Spray')}")
                                        st.markdown(f"**Pest Type:** {rec.get('pest_type', 'Unknown').title()}")
                                        if 'model_accuracy' in rec:
                                            st.caption(f"Model Accuracy: {rec['model_accuracy']:.1%}")

                                    with detail_cols[1]:
                                        # Cost estimates
                                        cost_estimate = calculate_pesticide_cost(
                                            rec['pesticide'],
                                            land_area,
                                            rec.get('land_area_basis', 'per_hectare'),
                                            rec.get('application_procedure', 'Foliar Spray')
                                        )

                                        st.markdown("**Cost Estimates:**")
                                        cost_mini_cols = st.columns(3)
                                        with cost_mini_cols[0]:
                                            st.caption(f"💰 Eco: ${cost_estimate['economy']:.0f}")
                                        with cost_mini_cols[1]:
                                            st.caption(f"📊 Std: ${cost_estimate['standard']:.0f}")
                                        with cost_mini_cols[2]:
                                            st.caption(f"⭐ Prem: ${cost_estimate['premium']:.0f}")

                                    # Action buttons
                                    action_cols = st.columns(3)
                                    with action_cols[0]:
                                        if st.button(f"📋 Details", key=f"rf_details_{i}_{j}"):
                                            with st.expander(f"📖 Detailed Information: {rec['pesticide']}", expanded=True):
                                                display_pesticide_recommendations(pest_name, land_area)
                                    with action_cols[1]:
                                        if st.button(f"✅ Select", key=f"rf_select_{i}_{j}"):
                                            st.success(f"Selected {rec['pesticide']} for {clean_name}")
                                    with action_cols[2]:
                                        if st.button(f"🛒 Add to Plan", key=f"rf_add_{i}_{j}"):
                                            st.session_state.selected_treatments = st.session_state.get('selected_treatments', [])
                                            st.session_state.selected_treatments.append({
                                                'pest': clean_name,
                                                'pesticide': rec['pesticide'],
                                                'confidence': confidence_score,
                                                'cost': cost_estimate
                                            })
                                            st.success(f"Added {rec['pesticide']} to treatment plan!")

                                    st.markdown("---")
                        else:
                            st.warning(f"🤖 AI could not generate specific recommendations for {clean_name}. Using general approach.")
                            # Fallback to basic recommendations
                            basic_recs = solution_engine.get_pesticide_recommendations(pest_name)
                            if basic_recs:
                                st.markdown("**📋 General Recommendations:**")
                                for rec in basic_recs[:1]:
                                    st.info(f"• {rec['pesticide']} ({rec.get('application_procedure', 'Foliar Spray')})")

                    except Exception as e:
                        st.error(f"⚠️ AI treatment analysis failed for {clean_name}: {str(e)}")
                        # Fallback to basic recommendations
                        try:
                            basic_recs = solution_engine.get_pesticide_recommendations(pest_name)
                            if basic_recs:
                                st.markdown("**📋 Basic Recommendations (AI unavailable):**")
                                for rec in basic_recs[:1]:
                                    st.info(f"• {rec['pesticide']} ({rec.get('application_procedure', 'Foliar Spray')})")
                        except:
                            st.warning(f"⚠️ No treatment recommendations available for {clean_name}")
            
        else:
            st.warning("""
            🔍 **No specific pests identified with high confidence**
            
            **This could be because:**
            - The image doesn't show clear pest symptoms
            - The pest is not in our database yet
            - Image quality needs improvement
            """)
            
            col_guide1, col_guide2 = st.columns(2)
            
            with col_guide1:
                st.markdown("**🎯 Image Improvement Tips:**")
                st.info("""
                1. **Get Closer**: Focus on affected areas
                2. **Better Lighting**: Use natural light
                3. **Multiple Angles**: Top, side, and close-ups
                4. **Include Scale**: Show affected area size
                5. **Background**: Simple, contrasting background
                """)
            
            with col_guide2:
                st.markdown("**🔍 Alternative Approaches:**")
                st.info("""
                1. **Try Symptom Analysis** in Tab 1
                2. **Upload Multiple Images**
                3. **Describe Symptoms** in detail
                4. **Contact Expert** for unknown pests
                5. **Check Plant Health** factors
                """)
            
            st.markdown("**🔄 Quick Actions:**")
            col_retry1, col_retry2, col_retry3 = st.columns(3)
            with col_retry1:
                if st.button("📸 Upload New Image", width='stretch'):
                    st.rerun()
            with col_retry2:
                if st.button("🔍 Try Enhanced Analysis", width='stretch'):
                    if uploaded_file:
                        with st.spinner("Running enhanced analysis..."):
                            try:
                                diagnosis = analyze_uploaded_image_enhanced(image, solution_engine)
                                st.session_state.image_diagnosis = diagnosis
                                st.rerun()
                            except Exception as e:
                                st.error(f"Enhanced analysis failed: {e}")
            with col_retry3:
                if st.button("📋 Switch to Symptoms", width='stretch'):
                    st.session_state.active_tab = "Symptom Analysis"
                    st.rerun()

with tab3:
    st.subheader("🔬 Combined Analysis")
    
    st.info("💡 Get the most accurate diagnosis by combining symptoms and image analysis with AI-powered pesticide recommendations")
    
    if st.button("🚀 Run Comprehensive Analysis", type="primary", width='stretch'):
        if 'symptom_diagnosis' in st.session_state or 'image_diagnosis' in st.session_state:
            with st.spinner("Performing comprehensive analysis with AI pesticide optimization..."):
                combined_diagnosis = {}
                
                if 'symptom_diagnosis' in st.session_state:
                    combined_diagnosis['symptom_based'] = st.session_state.symptom_diagnosis
                
                if 'image_diagnosis' in st.session_state:
                    combined_diagnosis['image_based'] = st.session_state.image_diagnosis
                
                if solution_engine and 'symptoms_data' in st.session_state:
                    symptoms_text = " ".join([
                        f"{k}" for k, v in st.session_state.symptoms_data.items()
                        if v == 1 and k not in ['temperature', 'humidity', 'land_area', 'growth_stage', 'water_level', 'crop_type', 'soil_type']
                    ])
                    crop_type = st.session_state.field_conditions.get('crop_type', 'Unknown')
                    
                    comprehensive = solution_engine.comprehensive_diagnosis(
                        symptoms=symptoms_text,
                        crop_type=crop_type
                    )
                    
                    if comprehensive.get('identified_pests'):
                        for pest in comprehensive['identified_pests']:
                            pest_name = pest.get('pest_name')
                            if pest_name:
                                try:
                                    pesticide_recs = solution_engine.get_pesticide_recommendations(pest_name)
                                    if pesticide_recs:
                                        pest['ai_pesticide_recommendations'] = pesticide_recs[:3]
                                except Exception as e:
                                    print(f"AI pesticide optimization error for {pest_name}: {e}")
                    
                    combined_diagnosis['comprehensive'] = comprehensive
                    combined_diagnosis['ai_enhanced'] = True
                
                st.session_state.combined_diagnosis = combined_diagnosis
                st.success("Comprehensive analysis complete with AI pesticide optimization!")

# Display Results Section
st.markdown("---")
st.subheader("📋 Analysis Results")

# Symptom Analysis Results with Automatic AI Pesticide Recommendations
if 'symptom_diagnosis' in st.session_state:
    st.subheader("📝 Symptom-Based Results")
    diagnosis = st.session_state.symptom_diagnosis
    
    issues_found = diagnosis.get('issues_detected', False)
    
    if issues_found:
        detected_issues = diagnosis.get('detected_issues', [])
        
        st.markdown("### 🎯 AI-Powered Pesticide Recommendations")
        
        all_ai_recommendations = []
        land_area = st.session_state.get('field_conditions', {}).get('land_area', 1.0)
        
        for issue in detected_issues:
            specific_pest = issue.get('specific_pest', '')
            if specific_pest and solution_engine:
                try:
                    pesticide_recs = solution_engine.get_pesticide_recommendations(specific_pest)
                    if pesticide_recs:
                        for rec in pesticide_recs:
                            rec['target_pest'] = specific_pest
                            rec['pest_confidence'] = issue.get('confidence', 50)
                        all_ai_recommendations.extend(pesticide_recs[:2])
                except Exception as e:
                    print(f"AI pesticide error for {specific_pest}: {e}")
        
        if all_ai_recommendations:
            unique_recommendations = {}
            for rec in all_ai_recommendations:
                key = rec['pesticide']
                if key not in unique_recommendations or rec.get('confidence', 'low') == 'high':
                    unique_recommendations[key] = rec
            
            st.success(f"🤖 AI recommends {len(unique_recommendations)} targeted pesticides")
            
            summary_cols = st.columns(min(3, len(unique_recommendations)))
            
            for idx, (pesticide_name, rec) in enumerate(list(unique_recommendations.items())[:3]):
                with summary_cols[idx]:
                    with st.container():
                        st.markdown(f"**{pesticide_name}**")
                        
                        confidence = rec.get('confidence', 'medium')
                        if confidence == 'high':
                            st.success("🟢 High Confidence")
                        elif confidence == 'medium':
                            st.warning("🟡 Medium Confidence")
                        else:
                            st.info("🔴 General")
                        
                        st.caption(f"For: {rec.get('target_pest', 'Various pests')}")
                        st.caption(f"Method: {rec.get('application_procedure', 'Foliar Spray')}")
                        
                        if land_area:
                            area_basis = rec.get('land_area_basis', 'per_hectare')
                            dosage = land_area if area_basis == 'per_hectare' else land_area * 2.471
                            st.caption(f"Dosage: {dosage:.1f} units")
        else:
            st.info("🤖 AI is analyzing pesticide options...")
        
        st.markdown("---")
        
        for i, issue in enumerate(detected_issues):
            col1, col2 = st.columns([3, 1])
            
            with col1:
                pest_type = issue.get('pest_type', 'Unknown')
                specific_pest = issue.get('specific_pest', 'Unknown')
                confidence = issue.get('confidence', 0)
                
                st.error(f"**{pest_type}: {specific_pest}**")
                st.write(f"**Symptoms:** {issue.get('matched_symptoms', 'N/A')}")
                
                solutions = issue.get('possible_solutions', '')
                if solutions:
                    st.write(f"**Recommended Solutions:** {solutions}")
            
            with col2:
                st.metric("Confidence", f"{confidence}%")
                st.write(f"**Risk Level:** {issue.get('risk_level', 'Medium')}")
            
            if solution_engine:
                try:
                    pesticide_recommendations = solution_engine.get_pesticide_recommendations(specific_pest)
                    
                    if pesticide_recommendations:
                        st.markdown("#### 💊 AI-Recommended Pesticides")
                        
                        for j, rec in enumerate(pesticide_recommendations[:3]):
                            with st.container():
                                confidence_color = {
                                    'high': '🟢',
                                    'medium': '🟡', 
                                    'low': '🔴'
                                }
                                
                                col_header1, col_header2 = st.columns([3, 1])
                                with col_header1:
                                    st.markdown(f"**{rec['pesticide']}**")
                                    st.caption(f"Application: {rec.get('application_procedure', 'Foliar Spray')}")
                                with col_header2:
                                    st.write(f"{confidence_color.get(rec['confidence'], '⚪')} **{rec['confidence'].title()}**")
                                
                                col_info1, col_info2 = st.columns(2)
                                with col_info1:
                                    st.caption(f"Match: {rec.get('match_type', 'general').replace('_', ' ').title()}")
                                with col_info2:
                                    if rec.get('source_pest'):
                                        st.caption(f"Source: {rec['source_pest']}")
                                
                                if st.session_state.get('field_conditions', {}).get('land_area'):
                                    land_area = st.session_state.field_conditions['land_area']
                                    area_basis = rec.get('land_area_basis', 'per_hectare')
                                    
                                    if area_basis == 'per_hectare':
                                        dosage = land_area
                                        unit = "units/hectare"
                                    else:
                                        dosage = land_area * 2.471
                                        unit = "units/acre"
                                    
                                    st.success(f"**Recommended Dosage for {land_area}ha:** {dosage:.1f} {unit}")
                                
                                with st.expander("📋 Application Procedure", expanded=False):
                                    app_details = rec.get('application_details', {})
                                    if app_details:
                                        st.markdown("**Application Steps:**")
                                        steps = app_details.get('steps', [
                                            'Mix pesticide according to label instructions',
                                            'Apply evenly using appropriate equipment',
                                            'Follow safety precautions'
                                        ])
                                        for step_num, step in enumerate(steps, 1):
                                            st.write(f"{step_num}. {step}")
                                        
                                        st.markdown("**Required Equipment:**")
                                        equipment = app_details.get('equipment', ['Sprayer', 'Protective gear'])
                                        for item in equipment:
                                            st.write(f"• {item}")
                                        
                                        st.markdown("**Safety Measures:**")
                                        safety_measures = app_details.get('safety_measures', [
                                            'Wear protective clothing',
                                            'Avoid contact with skin and eyes',
                                            'Do not eat, drink, or smoke during application'
                                        ])
                                        for safety in safety_measures:
                                            st.write(f"⚠️ {safety}")
                                    else:
                                        st.info("Standard application procedure:")
                                        st.write("1. Mix according to manufacturer's instructions")
                                        st.write("2. Apply evenly to affected areas")
                                        st.write("3. Wear appropriate protective equipment")
                                        st.write("4. Follow recommended waiting periods")
                                
                                col_btn1, col_btn2 = st.columns(2)
                                with col_btn1:
                                    if st.button("Add to Plan", key=f"add_{specific_pest}_{i}_{j}"):
                                        st.success(f"Added {rec['pesticide']} to treatment plan!")
                                with col_btn2:
                                    if st.button("View Details", key=f"details_{specific_pest}_{i}_{j}"):
                                        with st.expander(f"Detailed View: {rec['pesticide']}", expanded=True):
                                            display_pesticide_recommendations(specific_pest, land_area)
                                
                                st.markdown("---")
                    else:
                        st.info("🔍 No specific pesticide recommendations found for this pest.")
                        
                except Exception as e:
                    st.warning(f"⚠️ AI pesticide analysis temporarily unavailable for {specific_pest}")
            
            st.markdown("---")
            
    else:
        st.success("✅ **No major pest or disease issues detected from symptoms!**")
        st.info("💡 **Preventive Recommendations:**")
        col_prev1, col_prev2 = st.columns(2)
        with col_prev1:
            st.write("• Regular crop monitoring")
            st.write("• Maintain soil health")
            st.write("• Proper irrigation practices")
        with col_prev2:
            st.write("• Crop rotation")
            st.write("• Natural pest predators")
            st.write("• Balanced fertilization")

# Combined Analysis Results
if 'combined_diagnosis' in st.session_state:
    st.subheader("🔬 Comprehensive Analysis Results")
    
    combined = st.session_state.combined_diagnosis
    
    if combined.get('ai_enhanced') and 'comprehensive' in combined:
        comp = combined['comprehensive']
        identified_pests = comp.get('identified_pests', [])
        if identified_pests:
            st.markdown("### 💊 AI-Powered Pesticide Suggestions")
            for pest in identified_pests:
                pest_label = pest.get('clean_name') or pest.get('pest_name') or 'Unknown Pest'
                recs = pest.get('ai_pesticide_recommendations', [])
                if recs:
                    st.write(f"**{pest_label}:**")
                    for rec in recs:
                        st.write(f"• {rec.get('pesticide', 'N/A')}")
            st.markdown("---")
    
    if st.button("Generate Integrated Treatment Plan", type="primary"):
        with st.spinner("Creating comprehensive treatment plan..."):
            # Generate enhanced treatment plan
            enhanced_plan = generate_enhanced_treatment_plan()
            st.session_state.enhanced_treatment_plan = enhanced_plan

            # Also keep the old plan for backward compatibility
            treatment_plan, precision_score = st.session_state.decision_tree_ai.get_treatment_plan_csv(
                combined.get('comprehensive', {}),
                st.session_state.get('field_conditions', {})
            )
            st.session_state.treatment_plan = treatment_plan
            st.session_state.precision_score = precision_score

            st.success(f"Enhanced treatment plan generated with {len(enhanced_plan)} targeted pesticide recommendations!")

# Display Enhanced Treatment Plan
if 'treatment_plan' in st.session_state or 'symptom_diagnosis' in st.session_state or 'image_diagnosis' in st.session_state:
    st.markdown("---")
    st.subheader("💊 Enhanced Treatment Plan")

    # Generate enhanced treatment plan if not already generated
    if 'enhanced_treatment_plan' not in st.session_state:
        with st.spinner("Generating comprehensive treatment plan..."):
            enhanced_plan = generate_enhanced_treatment_plan()
            st.session_state.enhanced_treatment_plan = enhanced_plan

    enhanced_plan = st.session_state.enhanced_treatment_plan

    if not enhanced_plan:
        # Fallback to original plan
        if 'treatment_plan' in st.session_state:
            plan = st.session_state.treatment_plan
            if plan:
                for i, p in enumerate(plan):
                    with st.expander(f"📋 Plan #{i+1}: {p.get('problem_type', 'General Treatment')}", expanded=True):
                        col1, col2, col3, col4 = st.columns(4)
                        with col1:
                            st.metric("Effectiveness", str(p.get('effectiveness', 'High')))
                        with col2:
                            st.metric("Urgency", p.get('urgency', 'Medium'))
                        with col3:
                            st.metric("Cost Level", p.get('cost_level', 'Low'))
                        with col4:
                            precision_score = st.session_state.get('precision_score', 'N/A')
                            if precision_score != 'N/A':
                                st.metric("Precision Score", precision_score)
                            else:
                                st.metric("AI Confidence", "High" if solution_engine else "Medium")

                        if st.session_state.get('field_conditions', {}).get('land_area'):
                            land_area = st.session_state.field_conditions['land_area']
                            st.info(f"**Field Area:** {land_area} hectares")

                        st.markdown("### 🎯 Recommended Actions")
                        for solution in p.get('solutions', []):
                            st.info(f"• {solution}")
            else:
                st.info("No specific treatment plan generated. Monitor crops and maintain good practices.")
        else:
            st.info("Complete symptom or image analysis to generate a treatment plan.")
    else:
        # Display enhanced treatment plan
        st.success(f"🎯 **Comprehensive Treatment Plan Generated** - {len(enhanced_plan)} targeted pesticide recommendations")

        # Summary metrics
        total_cost_economy = sum(p['cost_estimate']['economy'] for p in enhanced_plan)
        total_cost_standard = sum(p['cost_estimate']['standard'] for p in enhanced_plan)
        total_cost_premium = sum(p['cost_estimate']['premium'] for p in enhanced_plan)

        summary_cols = st.columns(4)
        with summary_cols[0]:
            st.metric("Total Pesticides", len(enhanced_plan))
        with summary_cols[1]:
            st.metric("Field Area", f"{enhanced_plan[0]['land_area']:.1f} ha")
        with summary_cols[2]:
            st.metric("Economy Cost", f"${total_cost_economy:.0f}")
        with summary_cols[3]:
            st.metric("Standard Cost", f"${total_cost_standard:.0f}")

        # Treatment schedule
        st.markdown("### 📅 Treatment Schedule & Recommendations")

        # Group by pest type and urgency
        high_priority = [p for p in enhanced_plan if p['pest_severity'] in ['high', 'severe']]
        medium_priority = [p for p in enhanced_plan if p['pest_severity'] == 'medium']
        low_priority = [p for p in enhanced_plan if p['pest_severity'] in ['low', 'unknown']]

        if high_priority:
            st.markdown("#### 🚨 **Immediate Action Required**")
            for i, treatment in enumerate(high_priority):
                with st.expander(f"🔴 Priority #{i+1}: {treatment['pesticide']} for {treatment['target_pest']}", expanded=True):
                    display_enhanced_treatment_details(treatment)

        if medium_priority:
            st.markdown("#### ⚠️ **Schedule Within 3-5 Days**")
            for i, treatment in enumerate(medium_priority):
                with st.expander(f"🟡 Medium #{i+1}: {treatment['pesticide']} for {treatment['target_pest']}", expanded=False):
                    display_enhanced_treatment_details(treatment)

        if low_priority:
            st.markdown("#### 📅 **Monitor & Schedule as Needed**")
            for i, treatment in enumerate(low_priority):
                with st.expander(f"🟢 Low #{i+1}: {treatment['pesticide']} for {treatment['target_pest']}", expanded=False):
                    display_enhanced_treatment_details(treatment)

        # Overall monitoring recommendations
        st.markdown("### 👁️ **Monitoring & Follow-up**")
        st.info("""
        **📊 Post-Treatment Monitoring:**
        - Inspect treated areas 24-48 hours after application
        - Monitor for pest resurgence weekly for 2-3 weeks
        - Track crop health improvement and yield impact
        - Document effectiveness for future reference

        **🔄 Follow-up Actions:**
        - Reapply if pest pressure persists after 7-10 days
        - Rotate pesticides if resistance is suspected
        - Maintain field records for regulatory compliance
        - Consult extension services for persistent issues
        """)

# Pest Database Browser
st.markdown("---")
st.subheader("📚 Pest & Disease Database")

db_tab1, db_tab2, db_tab3 = st.tabs(["Pest Reference", "Management Strategies", "Advanced Search"])

with db_tab1:
    st.subheader("Comprehensive Pest & Disease Reference")
    
    col1, col2 = st.columns(2)
    with col1:
        pest_type_filter = st.selectbox("Filter by Type", 
                                      ["All"] + list(pest_data['Pest_Type'].unique()))
    with col2:
        search_term = st.text_input("Search symptoms or problems")
    
    filtered_data = pest_data.copy()
    if pest_type_filter != "All":
        filtered_data = filtered_data[filtered_data['Pest_Type'] == pest_type_filter]
    if search_term:
        filtered_data = filtered_data[filtered_data.apply(lambda row: 
            search_term.lower() in str(row).lower(), axis=1)]
    
    st.write(f"**Found {len(filtered_data)} records:**")
    
    for _, row in filtered_data.iterrows():
        with st.expander(f"{row['Pest_Type']}: {row['Specific_Pest_Problem']}"):
            col1, col2 = st.columns(2)
            with col1:
                st.write(f"**Symptoms:** {row['Symptoms']}")
            with col2:
                st.write(f"**Solutions:** {row['Possible_Solutions']}")

with db_tab2:
    st.subheader("Disease Management Strategies")
    
    strategy_type = st.selectbox("Management Approach", 
                               management_data['Management Strategy'].unique())
    
    strategy_data = management_data[management_data['Management Strategy'] == strategy_type]
    
    for _, row in strategy_data.iterrows():
        st.info(f"**{row['Specific Control Measure']}**")
        st.write(f"*{row['Description']}*")
        st.write(f"**Examples:** {row['Examples']}")
        st.markdown("---")

with db_tab3:
    st.subheader("🔍 Advanced Search")
    
    search_query = st.text_area("Describe symptoms or upload images for detailed search:")
    
    if st.button("Search Database", key="advanced_search"):
        if search_query and solution_engine:
            with st.spinner("Searching database..."):
                pest_results = solution_engine.search_pests_by_name(search_query)
                disease_results = solution_engine.search_diseases_by_symptoms(search_query)
                
                if pest_results or disease_results:
                    st.success("Search results found!")
                    
                    if pest_results:
                        st.subheader("Matching Pests:")
                        for pest in pest_results[:3]:
                            st.write(f"**{pest['clean_name']}** (Confidence: {pest['similarity_score']})")
                    
                    if disease_results:
                        st.subheader("Matching Diseases:")
                        for disease in disease_results[:3]:
                            st.write(f"**{disease['specific_problem']}** (Confidence: {disease['similarity_score']})")
                else:
                    st.warning("No matches found. Try different keywords.")

# Footer
st.markdown("---")
st.markdown("*Advanced AI Pest & Disease Detection System*")