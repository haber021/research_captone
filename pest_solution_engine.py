import pandas as pd
import numpy as np
import os
import cv2
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import joblib
from datetime import datetime
import json
from PIL import Image
import re
import streamlit as st

class FixedPestDiseaseSolutionEngine:
    def __init__(self, pest_dataset_path, pesticide_csv_path, disease_solutions_csv_path, pest_diseases_csv_path):
        self.pest_dataset_path = pest_dataset_path
        self.pesticide_csv_path = pesticide_csv_path
        self.disease_solutions_csv_path = disease_solutions_csv_path
        self.pest_diseases_csv_path = pest_diseases_csv_path
        
        # Load all datasets with proper error handling
        self.pest_categories = self._load_pest_categories_with_images()
        self.pesticide_data = self._load_pesticide_data_fixed()
        self.disease_solutions_data = self._load_disease_solutions_data_fixed()
        self.pest_diseases_data = self._load_pest_diseases_data_fixed()
        
        # Build search engines
        self.pest_search_engine = self._build_pest_search_engine()
        self.disease_search_engine = self._build_disease_search_engine()
        self.symptom_search_engine = self._build_symptom_search_engine()
        
        print("Fixed Pest Disease Solution Engine initialized successfully!")
        print(f"Loaded: {len(self.pest_categories)} pest categories, "
              f"{len(self.pesticide_data)} pesticide entries, "
              f"{len(self.disease_solutions_data)} disease solutions, "
              f"{len(self.pest_diseases_data)} pest-disease records")
    
    def _load_pesticide_data_fixed(self):
        """Load pesticide data with proper CSV handling"""
        try:
            # Try different delimiters and encoding
            try:
                df = pd.read_csv(self.pesticide_csv_path, encoding='utf-8')
            except:
                df = pd.read_csv(self.pesticide_csv_path, encoding='latin-1')
            
            # Clean column names and handle different formats
            if len(df.columns) >= 2:
                df = df.iloc[:, :2]  # Take first two columns
                df.columns = ['Pest_Name', 'Most_Commonly_Used_Pesticides']
                
                # Clean data
                df = df.dropna()
                df['Pest_Name'] = df['Pest_Name'].astype(str).str.strip()
                df['Most_Commonly_Used_Pesticides'] = df['Most_Commonly_Used_Pesticides'].astype(str).str.strip()
                
                return df
            else:
                print("Pesticide CSV doesn't have enough columns")
                return pd.DataFrame(columns=['Pest_Name', 'Most_Commonly_Used_Pesticides'])
                
        except Exception as e:
            print(f"Error loading pesticide data: {e}")
            # Return fallback data
            return pd.DataFrame({
                'Pest_Name': ['Aphids', 'Whiteflies', 'Spider Mites', 'Caterpillars'],
                'Most_Commonly_Used_Pesticides': [
                    'Imidacloprid, Neem Oil, Pyrethrin',
                    'Thiamethoxam, Acetamiprid, Spirotetramat',
                    'Abamectin, Bifenazate, Hexythiazox',
                    'Bacillus thuringiensis, Spinosad, Chlorantraniliprole'
                ]
            })
    
    def _load_disease_solutions_data_fixed(self):
        """Load disease solutions data with proper handling"""
        try:
            try:
                df = pd.read_csv(self.disease_solutions_csv_path, encoding='utf-8')
            except:
                df = pd.read_csv(self.disease_solutions_csv_path, encoding='latin-1')
            
            # Handle different column structures
            if len(df.columns) >= 4:
                df = df.iloc[:, :4]  # Take first four columns
                expected_columns = ['Management Strategy', 'Specific Control Measure', 'Description', 'Examples']
                df.columns = expected_columns[:len(df.columns)]
                
                return df.dropna()
            else:
                print("Disease solutions CSV doesn't have enough columns")
                return self._create_fallback_disease_solutions()
                
        except Exception as e:
            print(f"Error loading disease solutions data: {e}")
            return self._create_fallback_disease_solutions()
    
    def _create_fallback_disease_solutions(self):
        """Create fallback disease solutions data"""
        return pd.DataFrame({
            'Management Strategy': ['Cultural Control', 'Biological Control', 'Chemical Control', 'Physical Control'],
            'Specific Control Measure': [
                'Crop rotation and sanitation',
                'Beneficial insects and natural predators',
                'Targeted pesticide application',
                'Barriers and traps'
            ],
            'Description': [
                'Prevent disease spread through cultural practices',
                'Use natural enemies to control pests',
                'Apply pesticides when necessary',
                'Physical methods to prevent pest access'
            ],
            'Examples': [
                'Rotate crops, remove infected plants',
                'Ladybugs, lacewings, parasitic wasps',
                'Fungicides, bactericides, insecticides',
                'Row covers, sticky traps, barriers'
            ]
        })
    
    def _load_pest_diseases_data_fixed(self):
        """Load pest diseases data with robust CSV parsing"""
        try:
            # Try reading with different parameters
            try:
                df = pd.read_csv(self.pest_diseases_csv_path, encoding='utf-8', on_bad_lines='skip')
            except:
                try:
                    df = pd.read_csv(self.pest_diseases_csv_path, encoding='latin-1', on_bad_lines='skip')
                except:
                    # If CSV is problematic, try with error_bad_lines=False
                    df = pd.read_csv(self.pest_diseases_csv_path, encoding='latin-1', error_bad_lines=False)
            
            # Clean and standardize the dataframe
            if len(df.columns) >= 4:
                df = df.iloc[:, :4]  # Take first four columns
                df.columns = ['Pest_Type', 'Specific_Pest_Problem', 'Symptoms', 'Possible_Solutions'][:len(df.columns)]
                
                # Clean the data
                df = df.dropna()
                for col in df.columns:
                    df[col] = df[col].astype(str).str.strip()
                
                return df
            else:
                print("Pest diseases CSV doesn't have enough columns")
                return self._create_fallback_pest_diseases()
                
        except Exception as e:
            print(f"Error loading pest diseases data: {e}")
            return self._create_fallback_pest_diseases()
    
    def _create_fallback_pest_diseases(self):
        """Create comprehensive fallback pest-disease data"""
        return pd.DataFrame({
            'Pest_Type': ['Insect', 'Fungal', 'Bacterial', 'Viral', 'Mite'],
            'Specific_Pest_Problem': [
                'Aphid Infestation',
                'Powdery Mildew',
                'Bacterial Blight',
                'Mosaic Virus',
                'Spider Mite Damage'
            ],
            'Symptoms': [
                'Yellowing leaves, sticky residue, stunted growth',
                'White powdery spots on leaves and stems',
                'Water-soaked lesions, leaf spots, wilting',
                'Mottled leaves, yellow patterns, stunted growth',
                'Fine webbing, yellow stippling on leaves'
            ],
            'Possible_Solutions': [
                'Neem oil, insecticidal soap, beneficial insects',
                'Sulfur spray, potassium bicarbonate, proper air circulation',
                'Copper fungicide, remove infected plants, avoid overhead watering',
                'Remove infected plants, control insect vectors, resistant varieties',
                'Miticide, increase humidity, predatory mites'
            ]
        })
    
    def _load_pest_categories_with_images(self):
        """Load pest categories with image information"""
        pest_categories = {}
        
        if not os.path.exists(self.pest_dataset_path):
            print(f"Pest dataset path not found: {self.pest_dataset_path}")
            return self._create_fallback_pest_categories()
        
        for folder_name in os.listdir(self.pest_dataset_path):
            folder_path = os.path.join(self.pest_dataset_path, folder_name)
            if os.path.isdir(folder_path):
                jpg_files = [f for f in os.listdir(folder_path) 
                           if f.lower().endswith(('.jpg', '.jpeg', '.png'))]
                
                if jpg_files:
                    pest_categories[folder_name] = {
                        'name': folder_name,
                        'clean_name': self._clean_pest_name(folder_name),
                        'scientific_name': self._extract_scientific_name(folder_name),
                        'common_name': self._extract_common_name(folder_name),
                        'image_count': len(jpg_files),
                        'image_paths': [os.path.join(folder_path, f) for f in jpg_files],
                        'pest_type': self._classify_pest_type(folder_name),
                        'target_crops': self._identify_target_crops(folder_name),
                        'severity': self._estimate_severity(folder_name)
                    }
        
        if not pest_categories:
            return self._create_fallback_pest_categories()
        
        return pest_categories
    
    def _create_fallback_pest_categories(self):
        """Create fallback pest categories when dataset is not available"""
        fallback_pests = {
            'Aphids': {
                'name': 'Aphids',
                'clean_name': 'Aphids',
                'scientific_name': 'Aphidoidea',
                'common_name': 'Aphids',
                'image_count': 0,
                'image_paths': [],
                'pest_type': 'sucking_insect',
                'target_crops': ['vegetables', 'fruits', 'ornamentals'],
                'severity': 'high'
            },
            'Whiteflies': {
                'name': 'Whiteflies',
                'clean_name': 'Whiteflies',
                'scientific_name': 'Aleyrodidae',
                'common_name': 'Whiteflies',
                'image_count': 0,
                'image_paths': [],
                'pest_type': 'sucking_insect',
                'target_crops': ['vegetables', 'fruits'],
                'severity': 'medium'
            },
            'Spider_Mites': {
                'name': 'Spider Mites',
                'clean_name': 'Spider Mites',
                'scientific_name': 'Tetranychidae',
                'common_name': 'Spider Mites',
                'image_count': 0,
                'image_paths': [],
                'pest_type': 'mite',
                'target_crops': ['vegetables', 'fruits', 'ornamentals'],
                'severity': 'high'
            }
        }
        return fallback_pests

    # Keep all your existing methods for name cleaning, classification, etc.
    def _clean_pest_name(self, pest_name):
        """Clean pest name by removing author names and special characters"""
        clean_name = re.sub(r'\([^)]*\)', '', pest_name)
        author_indicators = ['Vander', 'Goot', 'Maskell', 'Pascoe', 'Hendel', 
                           'McGregor', 'Lucus', 'Guerr', 'Stainton', 'ashmead', 'Kuwana']
        words = clean_name.split()
        filtered_words = [word for word in words if word not in author_indicators]
        return ' '.join(filtered_words).strip()
    
    def _extract_scientific_name(self, folder_name):
        """Extract scientific name from folder name"""
        if '(' in folder_name and ')' in folder_name:
            scientific_match = re.search(r'\((.*?)\)', folder_name)
            if scientific_match:
                return scientific_match.group(1)
        return ""
    
    def _extract_common_name(self, folder_name):
        """Extract common name from folder name"""
        return self._clean_pest_name(folder_name)
    
    def _classify_pest_type(self, pest_name):
        """Classify pest type based on name patterns"""
        pest_name_lower = pest_name.lower()
        
        if any(term in pest_name_lower for term in ['aphid', 'hopper', 'whitefly', 'bug']):
            return 'sucking_insect'
        elif any(term in pest_name_lower for term in ['worm', 'caterpillar', 'borer', 'moth']):
            return 'chewing_insect'
        elif any(term in pest_name_lower for term in ['beetle', 'weevil']):
            return 'beetle'
        elif any(term in pest_name_lower for term in ['mite', 'spider']):
            return 'mite'
        elif any(term in pest_name_lower for term in ['fly', 'midge']):
            return 'fly'
        elif any(term in pest_name_lower for term in ['cricket', 'grasshopper', 'locust']):
            return 'orthoptera'
        else:
            return 'other'
    
    def _identify_target_crops(self, pest_name):
        """Identify target crops based on pest name patterns"""
        pest_name_lower = pest_name.lower()
        crops = []
        
        crop_mappings = {
            'rice': ['rice', 'paddy'],
            'wheat': ['wheat', 'grain'],
            'corn': ['corn', 'maize'],
            'alfalfa': ['alfalfa'],
            'jute': ['jute'],
            'beet': ['beet'],
            'fruit': ['fruit', 'peach', 'mango', 'citrus', 'apple'],
            'vegetables': ['cabbage', 'tomato', 'potato']
        }
        
        for crop, keywords in crop_mappings.items():
            if any(keyword in pest_name_lower for keyword in keywords):
                crops.append(crop)
        
        return crops if crops else ['multiple_crops']
    
    def _estimate_severity(self, pest_name):
        """Estimate pest severity based on name patterns"""
        pest_name_lower = pest_name.lower()
        
        high_severity_terms = ['army', 'borer', 'worm', 'hopper']
        medium_severity_terms = ['aphid', 'mite', 'beetle', 'bug', 'fly']
        
        if any(term in pest_name_lower for term in high_severity_terms):
            return 'high'
        elif any(term in pest_name_lower for term in medium_severity_terms):
            return 'medium'
        else:
            return 'low'

    def _build_pest_search_engine(self):
        """Build TF-IDF search engine for pest names"""
        pest_descriptions = []
        pest_names = []
        
        for pest_name, pest_info in self.pest_categories.items():
            text_data = f"{pest_name} {pest_info['clean_name']} {pest_info['common_name']} "
            text_data += f"{pest_info['scientific_name']} {' '.join(pest_info['target_crops'])}"
            
            pest_descriptions.append(text_data)
            pest_names.append(pest_name)
        
        if not pest_descriptions:
            return None
        
        vectorizer = TfidfVectorizer(stop_words='english', max_features=500)
        tfidf_matrix = vectorizer.fit_transform(pest_descriptions)
        
        return {
            'vectorizer': vectorizer,
            'tfidf_matrix': tfidf_matrix,
            'pest_names': pest_names
        }
    
    def _build_disease_search_engine(self):
        """Build TF-IDF search engine for diseases"""
        if self.pest_diseases_data.empty:
            return None
        
        disease_descriptions = []
        disease_names = []
        
        for _, row in self.pest_diseases_data.iterrows():
            text_data = f"{row['Pest_Type']} {row['Specific_Pest_Problem']} {row['Symptoms']} {row['Possible_Solutions']}"
            disease_descriptions.append(text_data)
            disease_names.append(row['Specific_Pest_Problem'])
        
        vectorizer = TfidfVectorizer(stop_words='english', max_features=500)
        tfidf_matrix = vectorizer.fit_transform(disease_descriptions)
        
        return {
            'vectorizer': vectorizer,
            'tfidf_matrix': tfidf_matrix,
            'disease_names': disease_names,
            'disease_data': self.pest_diseases_data
        }
    
    def _build_symptom_search_engine(self):
        """Build TF-IDF search engine for symptoms"""
        if self.pest_diseases_data.empty:
            return None
        
        symptom_descriptions = []
        symptom_sources = []
        
        for _, row in self.pest_diseases_data.iterrows():
            text_data = f"{row['Symptoms']} {row['Specific_Pest_Problem']}"
            symptom_descriptions.append(text_data)
            symptom_sources.append({
                'pest_type': row['Pest_Type'],
                'specific_problem': row['Specific_Pest_Problem'],
                'symptoms': row['Symptoms'],
                'solutions': row['Possible_Solutions']
            })
        
        vectorizer = TfidfVectorizer(stop_words='english', max_features=500)
        tfidf_matrix = vectorizer.fit_transform(symptom_descriptions)
        
        return {
            'vectorizer': vectorizer,
            'tfidf_matrix': tfidf_matrix,
            'symptom_sources': symptom_sources
        }

    def search_pests_by_name(self, query, top_n=5):
        """Search pests by name using text similarity"""
        if not self.pest_search_engine:
            return []
        
        vectorizer = self.pest_search_engine['vectorizer']
        tfidf_matrix = self.pest_search_engine['tfidf_matrix']
        pest_names = self.pest_search_engine['pest_names']
        
        query_vector = vectorizer.transform([query])
        similarities = cosine_similarity(query_vector, tfidf_matrix).flatten()
        
        top_indices = similarities.argsort()[-top_n:][::-1]
        
        results = []
        for idx in top_indices:
            if similarities[idx] > 0.1:
                pest_name = pest_names[idx]
                pest_info = self.pest_categories[pest_name]
                results.append({
                    'pest_name': pest_name,
                    'clean_name': pest_info['clean_name'],
                    'scientific_name': pest_info['scientific_name'],
                    'similarity_score': round(similarities[idx], 3),
                    'pest_type': pest_info['pest_type'],
                    'severity': pest_info['severity'],
                    'target_crops': pest_info['target_crops']
                })
        
        return results
    
    def search_diseases_by_symptoms(self, symptoms_text, top_n=5):
        """Search diseases by symptoms"""
        if not self.symptom_search_engine:
            return []
        
        vectorizer = self.symptom_search_engine['vectorizer']
        tfidf_matrix = self.symptom_search_engine['tfidf_matrix']
        symptom_sources = self.symptom_search_engine['symptom_sources']
        
        query_vector = vectorizer.transform([symptoms_text])
        similarities = cosine_similarity(query_vector, tfidf_matrix).flatten()
        
        top_indices = similarities.argsort()[-top_n:][::-1]
        
        results = []
        for idx in top_indices:
            if similarities[idx] > 0.1:
                source = symptom_sources[idx]
                results.append({
                    'pest_type': source['pest_type'],
                    'specific_problem': source['specific_problem'],
                    'symptoms': source['symptoms'],
                    'similarity_score': round(similarities[idx], 3),
                    'solutions': source['solutions']
                })
        
        return results
    
    def get_pesticide_recommendations(self, pest_name):
        """Get accurate pesticide recommendations based on available data"""
        recommendations = []
        pest_name_clean = self._clean_pest_name(pest_name)
        
        if self.pesticide_data.empty:
            return self._get_fallback_pesticide_recommendations(pest_name_clean)
        
        # Exact match first
        exact_match = self.pesticide_data[
            self.pesticide_data['Pest_Name'].str.lower() == pest_name.lower()
        ]
        
        if not exact_match.empty:
            pesticides = exact_match.iloc[0]['Most_Commonly_Used_Pesticides']
            if pd.notna(pesticides) and pesticides != 'nan':
                pesticide_list = [p.strip() for p in str(pesticides).split(',')]
                for pesticide in pesticide_list:
                    if pesticide and len(pesticide) > 2:  # Valid pesticide name
                        recommendations.append({
                            'pesticide': pesticide,
                            'match_type': 'exact',
                            'confidence': 'high',
                            'source': 'database'
                        })
        
        # Fuzzy match if no exact match found
        if not recommendations:
            for _, row in self.pesticide_data.iterrows():
                db_pest_name = str(row['Pest_Name']).lower()
                search_name = pest_name_clean.lower()
                
                if (search_name in db_pest_name or db_pest_name in search_name or
                    self._calculate_similarity(search_name, db_pest_name) > 0.6):
                    
                    pesticides = row['Most_Commonly_Used_Pesticides']
                    if pd.notna(pesticides) and pesticides != 'nan':
                        pesticide_list = [p.strip() for p in str(pesticides).split(',')]
                        for pesticide in pesticide_list[:2]:
                            if pesticide and len(pesticide) > 2:
                                recommendations.append({
                                    'pesticide': pesticide,
                                    'match_type': 'fuzzy',
                                    'confidence': 'medium',
                                    'source': 'database'
                                })
                    break
        
        # If still no recommendations, use fallback
        if not recommendations:
            return self._get_fallback_pesticide_recommendations(pest_name_clean)
        
        return recommendations
    
    def _calculate_similarity(self, str1, str2):
        """Calculate simple string similarity"""
        str1, str2 = str1.lower(), str2.lower()
        common_chars = set(str1) & set(str2)
        return len(common_chars) / max(len(set(str1)), len(set(str2)))
    
    def _get_fallback_pesticide_recommendations(self, pest_name):
        """Provide accurate fallback pesticide recommendations"""
        pest_type = self._classify_pest_type(pest_name)
        
        pesticide_mapping = {
            'sucking_insect': ['Imidacloprid', 'Thiamethoxam', 'Acetamiprid', 'Neem Oil', 'Insecticidal Soap'],
            'chewing_insect': ['Bacillus thuringiensis', 'Spinosad', 'Chlorantraniliprole', 'Carbaryl'],
            'beetle': ['Cypermethrin', 'Malathion', 'Carbaryl', 'Lambda-cyhalothrin'],
            'mite': ['Abamectin', 'Bifenazate', 'Spiromesifen', 'Hexythiazox'],
            'fly': ['Malathion', 'Diazinon', 'Methomyl', 'Pyrethrin'],
            'orthoptera': ['Bifenthrin', 'Carbaryl', 'Malathion'],
            'other': ['Broad-spectrum insecticide', 'Neem Oil', 'Pyrethrin']
        }
        
        pesticides = pesticide_mapping.get(pest_type, ['General Purpose Insecticide'])
        
        return [{
            'pesticide': pesticide,
            'match_type': 'general',
            'confidence': 'medium',
            'source': 'expert_knowledge'
        } for pesticide in pesticides[:3]]
    
    def get_disease_solutions(self, disease_name_or_symptoms):
        """Get accurate disease solutions based on available data"""
        solutions = []
        
        # Search by disease name first
        if not self.pest_diseases_data.empty:
            exact_match = self.pest_diseases_data[
                self.pest_diseases_data['Specific_Pest_Problem'].str.lower() == disease_name_or_symptoms.lower()
            ]
            
            if not exact_match.empty:
                for _, row in exact_match.iterrows():
                    solutions.append({
                        'pest_type': row['Pest_Type'],
                        'specific_problem': row['Specific_Pest_Problem'],
                        'symptoms': row['Symptoms'],
                        'solutions': row['Possible_Solutions'],
                        'match_type': 'exact',
                        'confidence': 'high',
                        'source': 'database'
                    })
        
        # Search by symptoms if no exact match
        if not solutions:
            symptom_results = self.search_diseases_by_symptoms(disease_name_or_symptoms, top_n=3)
            for result in symptom_results:
                solutions.append({
                    'pest_type': result['pest_type'],
                    'specific_problem': result['specific_problem'],
                    'symptoms': result['symptoms'],
                    'solutions': result['solutions'],
                    'match_type': 'symptom_based',
                    'confidence': 'medium',
                    'similarity_score': result['similarity_score'],
                    'source': 'symptom_analysis'
                })
        
        # General disease management strategies
        if not solutions and not self.disease_solutions_data.empty:
            general_strategies = self.disease_solutions_data.head(3)
            for _, row in general_strategies.iterrows():
                solutions.append({
                    'management_strategy': row['Management Strategy'],
                    'specific_measure': row['Specific Control Measure'],
                    'description': row['Description'],
                    'examples': row['Examples'],
                    'match_type': 'general_strategy',
                    'confidence': 'low',
                    'source': 'general_knowledge'
                })
        
        # Final fallback
        if not solutions:
            solutions.append({
                'pest_type': 'General',
                'specific_problem': disease_name_or_symptoms,
                'symptoms': 'Various symptoms',
                'solutions': 'Consult agricultural expert for accurate diagnosis',
                'match_type': 'fallback',
                'confidence': 'low',
                'source': 'fallback'
            })
        
        return solutions
    
    def comprehensive_diagnosis(self, symptoms=None, pest_name=None, image_path=None, crop_type=None):
        """Provide comprehensive and accurate diagnosis"""
        diagnosis_results = {
            'identified_pests': [],
            'identified_diseases': [],
            'pesticide_recommendations': [],
            'disease_solutions': [],
            'ipm_recommendations': {},
            'confidence_scores': {},
            'data_sources': []
        }
        
        # Pest identification
        if pest_name:
            pest_results = self.search_pests_by_name(pest_name)
            diagnosis_results['identified_pests'] = pest_results
            diagnosis_results['data_sources'].append('pest_database')
            
            if pest_results:
                top_pest = pest_results[0]['pest_name']
                pesticide_recs = self.get_pesticide_recommendations(top_pest)
                diagnosis_results['pesticide_recommendations'] = pesticide_recs
                diagnosis_results['data_sources'].append('pesticide_database')
        
        # Disease identification from symptoms
        if symptoms:
            disease_results = self.search_diseases_by_symptoms(symptoms)
            diagnosis_results['identified_diseases'] = disease_results
            diagnosis_results['data_sources'].append('disease_database')
            
            if disease_results:
                top_disease = disease_results[0]['specific_problem']
                disease_solutions = self.get_disease_solutions(top_disease)
                diagnosis_results['disease_solutions'] = disease_solutions
        
        # Integrated Pest Management recommendations
        if diagnosis_results['identified_pests']:
            top_pest_info = diagnosis_results['identified_pests'][0]
            diagnosis_results['ipm_recommendations'] = self._get_ipm_recommendations(
                top_pest_info, crop_type
            )
        
        # Calculate confidence scores
        diagnosis_results = self._calculate_confidence_scores(diagnosis_results)
        
        return diagnosis_results
    
    def _get_ipm_recommendations(self, pest_info, crop_type=None):
        """Get Integrated Pest Management recommendations"""
        ipm_recommendations = {
            'cultural_practices': [],
            'biological_control': [],
            'chemical_control': [],
            'prevention_strategies': []
        }
        
        pest_type = pest_info.get('pest_type', 'unknown')
        
        # Cultural practices based on pest type
        cultural_practices = {
            'sucking_insect': [
                'Remove weed hosts around field boundaries',
                'Use reflective mulches to deter pests',
                'Practice crop rotation with non-host plants',
                'Maintain proper plant spacing for air circulation'
            ],
            'chewing_insect': [
                'Hand-pick larvae during early infestation',
                'Use floating row covers',
                'Practice deep plowing to expose overwintering stages',
                'Install pheromone traps for monitoring'
            ],
            'mite': [
                'Avoid water stress on plants',
                'Use overhead irrigation to disrupt mites',
                'Maintain proper humidity levels',
                'Remove and destroy heavily infested leaves'
            ]
        }
        
        ipm_recommendations['cultural_practices'] = cultural_practices.get(pest_type, [
            'Practice crop rotation',
            'Maintain field sanitation',
            'Use resistant varieties when available'
        ])
        
        # Biological control
        biological_controls = {
            'sucking_insect': ['Lady beetles', 'Lacewings', 'Parasitic wasps', 'Predatory bugs'],
            'chewing_insect': ['Birds', 'Parasitic nematodes', 'Ground beetles', 'Spiders'],
            'mite': ['Predatory mites', 'Stethorus beetles', 'Minute pirate bugs']
        }
        
        ipm_recommendations['biological_control'] = biological_controls.get(pest_type, [
            'Conserve natural enemies',
            'Avoid broad-spectrum pesticides',
            'Provide habitat for beneficial insects'
        ])
        
        return ipm_recommendations
    
    def _calculate_confidence_scores(self, diagnosis):
        """Calculate accurate confidence scores"""
        confidence_scores = {}
        
        if diagnosis['identified_pests']:
            pest_score = diagnosis['identified_pests'][0]['similarity_score']
            confidence_scores['pest_identification'] = min(0.95, pest_score * 1.1)
        
        if diagnosis['identified_diseases']:
            disease_score = diagnosis['identified_diseases'][0]['similarity_score']
            confidence_scores['disease_identification'] = min(0.95, disease_score * 1.05)
        
        # Base confidence on data sources
        source_bonus = len(diagnosis['data_sources']) * 0.1
        overall_confidence = (sum(confidence_scores.values()) / max(1, len(confidence_scores))) + source_bonus
        confidence_scores['overall_confidence'] = min(0.95, overall_confidence)
        
        diagnosis['confidence_scores'] = confidence_scores
        return diagnosis

# Fixed adapter class
class DecisionTreeAI:
    def __init__(self):
        self.ai_available = True
        
        # Initialize the fixed solution engine
        pest_dataset_path = r"C:\Users\PC\Desktop\research\DocuInsight\data\Pest_Dataset"
        pesticide_csv_path = r"C:\Users\PC\Desktop\research\DocuInsight\data\Pesticide_Dataset\Pesticides.csv"
        disease_solutions_path = r"C:\Users\PC\Desktop\research\DocuInsight\data\plant_disease_solutions.csv"
        pest_diseases_path = r"C:\Users\PC\Desktop\research\DocuInsight\data\deepseek_csv_20250927_82ba5a.csv"
        
        try:
            self.solution_engine = FixedPestDiseaseSolutionEngine(
                pest_dataset_path,
                pesticide_csv_path,
                disease_solutions_path,
                pest_diseases_path
            )
            st.success("✅ Pest Disease Solution Engine initialized successfully!")
        except Exception as e:
            st.error(f"❌ Error initializing Solution Engine: {e}")
            self.solution_engine = None
    
    def analyze_symptoms_csv(self, symptoms_data, pest_data, management_data):
        """Accurate symptoms analysis with proper error handling"""
        if not self.solution_engine:
            return {
                "issues_detected": False, 
                "message": "Solution engine not available",
                "detected_issues": []
            }
        
        try:
            # Convert symptoms data to text
            symptom_list = []
            for key, value in symptoms_data.items():
                if value == 1 and key not in ['temperature', 'humidity', 'growth_stage', 'water_level', 'crop_type', 'soil_type']:
                    symptom_list.append(key.replace('_', ' '))
            
            symptoms_text = " ".join(symptom_list)
            crop_type = symptoms_data.get('crop_type', 'Unknown')
            
            # Get comprehensive diagnosis
            diagnosis = self.solution_engine.comprehensive_diagnosis(
                symptoms=symptoms_text,
                crop_type=crop_type
            )
            
            # Convert to expected format
            detected_issues = []
            
            # Add diseases
            for disease in diagnosis.get('identified_diseases', []):
                detected_issues.append({
                    "pest_type": disease.get('pest_type', 'Disease'),
                    "specific_pest": disease.get('specific_problem', 'Unknown'),
                    "confidence": round(disease.get('similarity_score', 0.5) * 100),
                    "risk_level": "High" if 'severe' in disease.get('symptoms', '').lower() else "Medium",
                    "matched_symptoms": disease.get('symptoms', 'Various symptoms'),
                    "possible_solutions": disease.get('solutions', 'Consult expert'),
                    "data_source": disease.get('source', 'database')
                })
            
            # Add pests
            for pest in diagnosis.get('identified_pests', []):
                detected_issues.append({
                    "pest_type": pest.get('pest_type', 'Pest'),
                    "specific_pest": pest.get('clean_name', 'Unknown'),
                    "confidence": round(pest.get('similarity_score', 0.5) * 100),
                    "risk_level": "High" if pest.get('severity') == 'high' else "Medium",
                    "matched_symptoms": f"Affects {', '.join(pest.get('target_crops', []))}",
                    "possible_solutions": "See pesticide recommendations below",
                    "data_source": "pest_database"
                })
            
            if detected_issues:
                return {
                    "issues_detected": True,
                    "detected_issues": detected_issues,
                    "diagnosis_quality": "high" if diagnosis['confidence_scores']['overall_confidence'] > 0.7 else "medium",
                    "data_sources": diagnosis.get('data_sources', [])
                }
            else:
                return {
                    "issues_detected": False,
                    "message": "No significant issues detected with high confidence",
                    "detected_issues": [],
                    "suggestions": [
                        "Check if symptoms are accurately described",
                        "Consider environmental factors like temperature and humidity",
                        "Consult agricultural expert for precise diagnosis"
                    ]
                }
                
        except Exception as e:
            st.error(f"Error in symptoms analysis: {e}")
            return {
                "issues_detected": False,
                "message": f"Analysis error: {str(e)}",
                "detected_issues": []
            }
    
    def get_treatment_plan_csv(self, analysis, field_conditions, pest_data, management_data):
        """Generate accurate treatment plans"""
        if not self.solution_engine:
            return [{
                "problem_type": "System Error",
                "effectiveness": "Low",
                "urgency": "Low", 
                "cost_level": "Low",
                "solutions": ["System initialization failed - please restart the application"]
            }]
        
        try:
            plans = []
            
            # Pest treatment plans
            if analysis.get('issues_detected') and analysis.get('detected_issues'):
                for issue in analysis['detected_issues']:
                    if issue['pest_type'].lower() != 'statistical insights':
                        pest_name = issue['specific_pest']
                        
                        # Get pesticide recommendations
                        pesticide_recs = self.solution_engine.get_pesticide_recommendations(pest_name)
                        
                        if pesticide_recs:
                            solutions = [f"Apply {rec['pesticide']} ({rec['confidence']} confidence)" 
                                       for rec in pesticide_recs[:2]]
                            
                            plans.append({
                                "problem_type": f"{issue['pest_type']} Treatment",
                                "effectiveness": "High" if issue['confidence'] > 70 else "Medium",
                                "urgency": issue['risk_level'],
                                "cost_level": "Medium",
                                "solutions": solutions,
                                "data_source": issue.get('data_source', 'expert_knowledge')
                            })
            
            # General IPM recommendations
            if not plans:
                plans.append({
                    "problem_type": "Preventive Care",
                    "effectiveness": "Medium",
                    "urgency": "Low",
                    "cost_level": "Low",
                    "solutions": [
                        "Implement regular monitoring program",
                        "Maintain proper plant nutrition",
                        "Use cultural control methods",
                        "Consider biological control options"
                    ],
                    "data_source": "integrated_pest_management"
                })
            
            return plans
            
        except Exception as e:
            st.error(f"Error generating treatment plan: {e}")
            return [{
                "problem_type": "Error Recovery",
                "effectiveness": "Medium",
                "urgency": "Low",
                "cost_level": "Low",
                "solutions": [
                    "System encountered an error but recovered",
                    "Basic recommendations: Monitor plants regularly",
                    "Maintain optimal growing conditions",
                    "Consult local agricultural extension for specific advice"
                ]
            }]