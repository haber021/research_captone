import os
import cv2
import numpy as np
import pandas as pd
from sklearn.metrics.pairwise import cosine_similarity
from sklearn.feature_extraction.text import TfidfVectorizer
import tensorflow as tf
from tensorflow.keras.applications import VGG16
from tensorflow.keras.applications.vgg16 import preprocess_input
from tensorflow.keras.preprocessing import image
from PIL import Image as PILImage
import streamlit as st
import matplotlib.pyplot as plt

class ImagePestSearchEngine:
    def __init__(self, pest_dataset_path):
        self.pest_dataset_path = pest_dataset_path
        self.pest_image_database = {}
        self.feature_vectors = {}
        self.image_features = {}
        self.model = None
        
        # Initialize the engine
        self._initialize_model()
        self._build_image_database()
        self._build_search_engines()
        
        st.success(f"✅ Image Pest Engine loaded: {len(self.pest_image_database)} pest categories with images")
    
    def _initialize_model(self):
        """Initialize the pre-trained CNN model for feature extraction"""
        try:
            self.model = VGG16(weights='imagenet', include_top=False, pooling='avg')
            st.info("✅ VGG16 model loaded for image feature extraction")
        except Exception as e:
            st.warning(f"⚠️ Could not load VGG16: {e}. Using alternative feature extraction.")
            self.model = None
    
    def _extract_features_alternative(self, img_array):
        """Alternative feature extraction when VGG16 is not available"""
        # Simple color and texture features
        features = []
        
        # Color features (mean and std of each channel)
        for channel in range(3):
            features.append(np.mean(img_array[:, :, channel]))
            features.append(np.std(img_array[:, :, channel]))
        
        # Texture features (simple edge detection)
        gray = cv2.cvtColor(img_array, cv2.COLOR_RGB2GRAY)
        edges = cv2.Canny(gray, 50, 150)
        features.append(np.mean(edges))
        features.append(np.std(edges))
        
        # Shape features (aspect ratio, area)
        height, width = img_array.shape[:2]
        features.append(width / height if height > 0 else 1.0)
        features.append(width * height)
        
        return np.array(features)
    
    def _extract_image_features(self, image_path):
        """Extract features from an image"""
        try:
            # Load and preprocess image
            img = PILImage.open(image_path)
            img = img.convert('RGB')
            img = img.resize((224, 224))
            
            img_array = np.array(img)
            
            if self.model:
                # Use VGG16 for feature extraction
                img_array = preprocess_input(img_array)
                img_array = np.expand_dims(img_array, axis=0)
                features = self.model.predict(img_array, verbose=0)
                return features.flatten()
            else:
                # Use alternative feature extraction
                return self._extract_features_alternative(img_array)
                
        except Exception as e:
            st.warning(f"⚠️ Error processing image {image_path}: {e}")
            return np.zeros(100)  # Return zero features on error
    
    def _build_image_database(self):
        """Build database of pest images and their features"""
        if not os.path.exists(self.pest_dataset_path):
            st.error(f"❌ Pest dataset path not found: {self.pest_dataset_path}")
            return
        
        pest_categories = {}
        
        for folder_name in os.listdir(self.pest_dataset_path):
            folder_path = os.path.join(self.pest_dataset_path, folder_name)
            if os.path.isdir(folder_path):
                # Get all image files
                image_files = []
                for ext in ['*.jpg', '*.jpeg', '*.png', '*.bmp', '*.tiff']:
                    image_files.extend([f for f in os.listdir(folder_path) if f.lower().endswith(ext[1:])])
                
                if image_files:
                    pest_info = {
                        'name': folder_name,
                        'clean_name': self._clean_pest_name(folder_name),
                        'scientific_name': self._extract_scientific_name(folder_name),
                        'image_count': len(image_files),
                        'image_paths': [os.path.join(folder_path, f) for f in image_files],
                        'pest_type': self._classify_pest_type(folder_name),
                        'target_crops': self._identify_target_crops(folder_name),
                        'severity': self._estimate_severity(folder_name)
                    }
                    
                    pest_categories[folder_name] = pest_info
                    
                    # Extract features from first few images (for efficiency)
                    sample_images = image_files[:3]  # Use first 3 images for features
                    category_features = []
                    
                    for img_file in sample_images:
                        img_path = os.path.join(folder_path, img_file)
                        features = self._extract_image_features(img_path)
                        category_features.append(features)
                    
                    # Store average features for the category
                    if category_features:
                        self.image_features[folder_name] = np.mean(category_features, axis=0)
        
        self.pest_image_database = pest_categories
        st.info(f"📁 Processed {len(pest_categories)} pest categories with images")
    
    def _build_search_engines(self):
        """Build text and image search engines"""
        # Text search engine for pest names
        pest_descriptions = []
        pest_names = []
        
        for pest_name, pest_info in self.pest_image_database.items():
            text_data = f"{pest_name} {pest_info['clean_name']} {pest_info['scientific_name']}"
            pest_descriptions.append(text_data)
            pest_names.append(pest_name)
        
        if pest_descriptions:
            self.text_vectorizer = TfidfVectorizer(stop_words='english', max_features=500)
            self.text_tfidf_matrix = self.text_vectorizer.fit_transform(pest_descriptions)
            self.pest_names = pest_names
    
    def _clean_pest_name(self, pest_name):
        """Clean pest name"""
        import re
        clean_name = re.sub(r'\([^)]*\)', '', pest_name)
        author_indicators = ['Vander', 'Goot', 'Maskell', 'Pascoe', 'Hendel']
        words = clean_name.split()
        filtered_words = [word for word in words if word not in author_indicators]
        return ' '.join(filtered_words).strip()
    
    def _extract_scientific_name(self, folder_name):
        """Extract scientific name from folder name"""
        import re
        if '(' in folder_name and ')' in folder_name:
            scientific_match = re.search(r'\((.*?)\)', folder_name)
            if scientific_match:
                return scientific_match.group(1)
        return ""
    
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
        else:
            return 'other'
    
    def _identify_target_crops(self, pest_name):
        """Identify target crops"""
        pest_name_lower = pest_name.lower()
        crops = []
        crop_mappings = {
            'rice': ['rice', 'paddy'], 'wheat': ['wheat', 'grain'],
            'corn': ['corn', 'maize'], 'fruit': ['fruit', 'peach', 'mango', 'citrus'],
            'vegetables': ['cabbage', 'tomato', 'potato', 'lettuce']
        }
        for crop, keywords in crop_mappings.items():
            if any(keyword in pest_name_lower for keyword in keywords):
                crops.append(crop)
        return crops if crops else ['multiple_crops']
    
    def _estimate_severity(self, pest_name):
        """Estimate pest severity"""
        pest_name_lower = pest_name.lower()
        high_severity_terms = ['army', 'borer', 'worm', 'hopper']
        return 'high' if any(term in pest_name_lower for term in high_severity_terms) else 'medium'
    
    def search_by_text(self, query, top_n=5):
        """Search pests by text description"""
        if not hasattr(self, 'text_tfidf_matrix'):
            return []
        
        query_vector = self.text_vectorizer.transform([query])
        similarities = cosine_similarity(query_vector, self.text_tfidf_matrix).flatten()
        
        top_indices = similarities.argsort()[-top_n:][::-1]
        
        results = []
        for idx in top_indices:
            if similarities[idx] > 0.1:
                pest_name = self.pest_names[idx]
                pest_info = self.pest_image_database[pest_name]
                results.append({
                    'pest_name': pest_name,
                    'clean_name': pest_info['clean_name'],
                    'scientific_name': pest_info['scientific_name'],
                    'similarity_score': round(similarities[idx], 3),
                    'pest_type': pest_info['pest_type'],
                    'severity': pest_info['severity'],
                    'target_crops': pest_info['target_crops'],
                    'image_count': pest_info['image_count'],
                    'sample_images': pest_info['image_paths'][:2]  # First 2 images
                })
        
        return results
    
    def search_by_image(self, uploaded_image, top_n=5):
        """Search pests by image similarity"""
        if not self.image_features:
            return []
        
        try:
            # Save uploaded image to temporary file
            temp_path = "temp_uploaded_image.jpg"
            with open(temp_path, "wb") as f:
                f.write(uploaded_image.getvalue())
            
            # Extract features from uploaded image
            uploaded_features = self._extract_image_features(temp_path)
            
            # Calculate similarity with all pest categories
            similarities = {}
            for pest_name, features in self.image_features.items():
                # Ensure feature vectors have same length
                min_len = min(len(uploaded_features), len(features))
                sim = cosine_similarity(
                    [uploaded_features[:min_len]], 
                    [features[:min_len]]
                )[0][0]
                similarities[pest_name] = sim
            
            # Get top matches
            sorted_pests = sorted(similarities.items(), key=lambda x: x[1], reverse=True)[:top_n]
            
            results = []
            for pest_name, similarity in sorted_pests:
                if similarity > 0.1:  # Minimum similarity threshold
                    pest_info = self.pest_image_database[pest_name]
                    results.append({
                        'pest_name': pest_name,
                        'clean_name': pest_info['clean_name'],
                        'scientific_name': pest_info['scientific_name'],
                        'similarity_score': round(similarity, 3),
                        'pest_type': pest_info['pest_type'],
                        'severity': pest_info['severity'],
                        'target_crops': pest_info['target_crops'],
                        'image_count': pest_info['image_count'],
                        'sample_images': pest_info['image_paths'][:3],
                        'match_type': 'image_similarity'
                    })
            
            # Clean up temporary file
            if os.path.exists(temp_path):
                os.remove(temp_path)
            
            return results
            
        except Exception as e:
            st.error(f"❌ Error processing uploaded image: {e}")
            return []
    
    def display_pest_images(self, pest_name, max_images=6):
        """Display images for a specific pest"""
        if pest_name not in self.pest_image_database:
            return None
        
        pest_info = self.pest_image_database[pest_name]
        image_paths = pest_info['image_paths'][:max_images]
        
        return image_paths
    
    def get_pest_statistics(self):
        """Get statistics about the pest database"""
        stats = {
            'total_categories': len(self.pest_image_database),
            'total_images': sum(pest['image_count'] for pest in self.pest_image_database.values()),
            'pest_types': {},
            'avg_images_per_category': 0
        }
        
        # Count pest types
        for pest_info in self.pest_image_database.values():
            pest_type = pest_info['pest_type']
            stats['pest_types'][pest_type] = stats['pest_types'].get(pest_type, 0) + 1
        
        if stats['total_categories'] > 0:
            stats['avg_images_per_category'] = stats['total_images'] / stats['total_categories']
        
        return stats


class AdvancedPestAnalysis:
    """Advanced analysis combining image and text search"""
    
    def __init__(self, pest_dataset_path):
        self.image_engine = ImagePestSearchEngine(pest_dataset_path)
        st.success("✅ Advanced Pest Analysis Engine initialized!")
    
    def comprehensive_search(self, text_query=None, uploaded_image=None, top_n=5):
        """Perform comprehensive search using both text and image"""
        results = {}
        
        # Text-based search
        if text_query and text_query.strip():
            text_results = self.image_engine.search_by_text(text_query, top_n)
            results['text_results'] = text_results
        else:
            results['text_results'] = []
        
        # Image-based search
        if uploaded_image:
            image_results = self.image_engine.search_by_image(uploaded_image, top_n)
            results['image_results'] = image_results
        else:
            results['image_results'] = []
        
        # Combined results (merge and deduplicate)
        combined_results = self._combine_results(results)
        results['combined_results'] = combined_results
        
        return results
    
    def _combine_results(self, results):
        """Combine text and image results intelligently"""
        combined = {}
        
        # Add text results
        for result in results['text_results']:
            pest_name = result['pest_name']
            if pest_name not in combined:
                combined[pest_name] = result
                combined[pest_name]['confidence_sources'] = ['text']
            else:
                # Update with better score
                if result['similarity_score'] > combined[pest_name]['similarity_score']:
                    combined[pest_name] = result
                    combined[pest_name]['confidence_sources'] = ['text']
        
        # Add image results
        for result in results['image_results']:
            pest_name = result['pest_name']
            if pest_name not in combined:
                combined[pest_name] = result
                combined[pest_name]['confidence_sources'] = ['image']
            else:
                # Update with better score and add source
                if result['similarity_score'] > combined[pest_name]['similarity_score']:
                    combined[pest_name] = result
                combined[pest_name]['confidence_sources'].append('image')
        
        # Calculate combined confidence
        for pest_name, result in combined.items():
            base_score = result['similarity_score']
            source_bonus = len(result.get('confidence_sources', [])) * 0.1
            result['combined_confidence'] = min(1.0, base_score + source_bonus)
        
        # Sort by combined confidence
        sorted_results = sorted(combined.values(), key=lambda x: x['combined_confidence'], reverse=True)
        
        return sorted_results
    
    def analyze_pest_details(self, pest_name):
        """Get detailed analysis for a specific pest"""
        if pest_name not in self.image_engine.pest_image_database:
            return None
        
        pest_info = self.image_engine.pest_image_database[pest_name]
        
        analysis = {
            'basic_info': pest_info,
            'risk_assessment': self._assess_risk(pest_info),
            'management_strategies': self._get_management_strategies(pest_info),
            'visual_analysis': self._get_visual_characteristics(pest_info)
        }
        
        return analysis
    
    def _assess_risk(self, pest_info):
        """Assess risk level based on pest characteristics"""
        severity = pest_info['severity']
        target_crops = len(pest_info['target_crops'])
        
        risk_factors = {
            'severity_weight': 0.6,
            'crop_range_weight': 0.3,
            'image_evidence_weight': 0.1
        }
        
        # Severity score (high=3, medium=2, low=1)
        severity_scores = {'high': 3, 'medium': 2, 'low': 1}
        severity_score = severity_scores.get(severity, 1)
        
        # Crop range score (more crops = higher risk)
        crop_score = min(3, target_crops)
        
        # Image evidence score (more images = more confidence)
        image_score = min(2, pest_info['image_count'] / 10)
        
        total_risk = (
            severity_score * risk_factors['severity_weight'] +
            crop_score * risk_factors['crop_range_weight'] +
            image_score * risk_factors['image_evidence_weight']
        )
        
        if total_risk >= 2.5:
            risk_level = "High"
        elif total_risk >= 1.5:
            risk_level = "Medium"
        else:
            risk_level = "Low"
        
        return {
            'risk_level': risk_level,
            'risk_score': round(total_risk, 2),
            'factors': {
                'severity': severity,
                'crop_range': f"{target_crops} crop types",
                'image_evidence': f"{pest_info['image_count']} images"
            }
        }
    
    def _get_management_strategies(self, pest_info):
        """Get management strategies based on pest type"""
        pest_type = pest_info['pest_type']
        
        strategies = {
            'sucking_insect': {
                'chemical': ['Systemic insecticides', 'Contact insecticides'],
                'biological': ['Ladybugs', 'Lacewings', 'Parasitic wasps'],
                'cultural': ['Reflective mulch', 'Companion planting', 'Row covers']
            },
            'chewing_insect': {
                'chemical': ['Bt (Bacillus thuringiensis)', 'Spinosad'],
                'biological': ['Birds', 'Parasitic nematodes'],
                'cultural': ['Hand picking', 'Traps', 'Crop rotation']
            },
            'mite': {
                'chemical': ['Miticide sprays', 'Horticultural oil'],
                'biological': ['Predatory mites'],
                'cultural': ['Increase humidity', 'Water sprays']
            },
            'default': {
                'chemical': ['Appropriate insecticides'],
                'biological': ['Natural predators'],
                'cultural': ['Good agricultural practices']
            }
        }
        
        return strategies.get(pest_type, strategies['default'])
    
    def _get_visual_characteristics(self, pest_info):
        """Get typical visual characteristics"""
        pest_type = pest_info['pest_type']
        
        characteristics = {
            'sucking_insect': [
                "Small, soft-bodied insects",
                "Often found on undersides of leaves",
                "May produce honeydew (sticky substance)",
                "Leaves may yellow or curl"
            ],
            'chewing_insect': [
                "Visible feeding damage (holes in leaves)",
                "Larvae or caterpillars often present",
                "Frass (droppings) may be visible",
                "Skeletonized leaves"
            ],
            'mite': [
                "Very small (often microscopic)",
                "Fine webbing on plants",
                "Yellow stippling on leaves",
                "Leaf drop in severe cases"
            ],
            'default': [
                "Check for unusual insects or damage",
                "Look for eggs or larvae",
                "Monitor plant health changes"
            ]
        }
        
        return characteristics.get(pest_type, characteristics['default'])