import streamlit as st
from utils.database import DatabaseManager
from models.crop_model import AdvancedCropYieldPredictor

@st.cache_resource
def get_db_manager():
    """Returns a single, cached database manager instance for the entire app."""
    return DatabaseManager()

@st.cache_resource
def get_yield_predictor_cached():
    """Cache the yield predictor model"""
    predictor = AdvancedCropYieldPredictor()
    predictor.train_model()
    return predictor

@st.cache_resource(show_spinner=False)
def get_yield_predictor():
    """Get or create the yield predictor model with error handling"""
    try:
        predictor = AdvancedCropYieldPredictor()
        success = predictor.train_model(n_samples=2000)  # Start with smaller dataset
        
        if not success:
            st.error("Model training failed. Using demo mode.")
            # You could return a mock predictor here for demo purposes
        
        return predictor
    except Exception as e:
        st.error(f"Error initializing predictor: {e}")
        # Return a basic predictor that won't crash
        predictor = AdvancedCropYieldPredictor()
        predictor.is_trained = False
        return predictor