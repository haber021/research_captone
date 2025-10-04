import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import os
from datetime import datetime
import json
from PIL import Image
import base64

# Import the enhanced AI engine
try:
    from random_forest_ai import PestDiseaseSolutionEngine, DecisionTreeAI
    RANDOM_FOREST_AVAILABLE = True
except ImportError as e:
    st.error(f"Random Forest AI engine not available: {e}")
    RANDOM_FOREST_AVAILABLE = False

# Optional: Import image analysis engine if available
try:
    from image_pest_engine import AdvancedPestAnalysis
    IMAGE_ANALYSIS_AVAILABLE = True
except ImportError as e:
    IMAGE_ANALYSIS_AVAILABLE = False

# Page configuration
st.set_page_config(
    page_title="Smart Agricultural AI", 
    page_icon="🌾", 
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS for better styling
st.markdown("""
<style>
    .main-header {
        font-size: 2.5rem;
        color: #2E8B57;
        text-align: center;
        margin-bottom: 2rem;
    }
    .metric-card {
        background-color: #f0f2f6;
        padding: 1rem;
        border-radius: 10px;
        margin: 0.5rem 0;
    }
    .training-status {
        padding: 1rem;
        border-radius: 10px;
        margin: 1rem 0;
    }
    .pest-card {
        border-left: 4px solid #ff6b6b;
        padding: 1rem;
        margin: 0.5rem 0;
        background-color: #fff5f5;
    }
    .disease-card {
        border-left: 4px solid #4ecdc4;
        padding: 1rem;
        margin: 0.5rem 0;
        background-color: #f0fff8;
    }
    .solution-card {
        border-left: 4px solid #45aaf2;
        padding: 1rem;
        margin: 0.5rem 0;
        background-color: #f0f8ff;
    }
    .pesticide-card {
        border-left: 4px solid #ffa502;
        padding: 1rem;
        margin: 0.5rem 0;
        background-color: #fff9f0;
    }
    .procedure-card {
        border-left: 4px solid #2ed573;
        padding: 1rem;
        margin: 0.5rem 0;
        background-color: #f0fff5;
    }
    .pest-image {
        border-radius: 10px;
        margin: 0.5rem 0;
        box-shadow: 0 4px 8px rgba(0,0,0,0.1);
    }
    .pest-grid {
        display: grid;
        grid-template-columns: repeat(auto-fill, minmax(200px, 1fr));
        gap: 1rem;
        margin: 1rem 0;
    }
    .pest-item {
        text-align: center;
        padding: 1rem;
        border: 1px solid #ddd;
        border-radius: 10px;
        cursor: pointer;
        transition: all 0.3s ease;
    }
    .pest-item:hover {
        transform: translateY(-2px);
        box-shadow: 0 6px 12px rgba(0,0,0,0.15);
        border-color: #4ecdc4;
    }
    .area-badge {
        background-color: #4ecdc4;
        color: white;
        padding: 0.3rem 0.6rem;
        border-radius: 15px;
        font-size: 0.8rem;
        margin-left: 0.5rem;
    }
</style>
""", unsafe_allow_html=True)

def get_available_pest_names(pest_categories):
    """Get list of available pest names from the dataset"""
    pest_names = []
    for pest_name, pest_info in pest_categories.items():
        clean_name = pest_info.get('clean_name', pest_name)
        scientific_name = pest_info.get('scientific_name', '')
        
        display_name = clean_name
        if scientific_name:
            display_name = f"{clean_name} ({scientific_name})"
        
        pest_names.append({
            'original_name': pest_name,
            'display_name': display_name,
            'clean_name': clean_name,
            'scientific_name': scientific_name,
            'image_paths': pest_info.get('image_paths', [])
        })
    
    return sorted(pest_names, key=lambda x: x['clean_name'])

def display_pest_image(image_path, pest_name, width=200):
    """Display pest image with error handling"""
    try:
        if os.path.exists(image_path):
            image = Image.open(image_path)
            st.image(image, caption=pest_name, width=width)
            return True
        else:
            st.warning(f"Image not found: {os.path.basename(image_path)}")
            return False
    except Exception as e:
        st.error(f"Error loading image: {e}")
        return False

def get_pest_image_grid(pest_categories, max_display=20):
    """Create a grid of pest images for selection"""
    pest_names = get_available_pest_names(pest_categories)
    
    st.subheader("🖼️ Available Pests in Database")
    st.info(f"Showing {min(len(pest_names), max_display)} of {len(pest_names)} available pests")
    
    # Search filter
    search_term = st.text_input("🔍 Filter pests by name:", placeholder="Type to filter pests...", key="pest_search")
    
    filtered_pests = pest_names
    if search_term:
        filtered_pests = [p for p in pest_names if search_term.lower() in p['clean_name'].lower() or 
                         (p['scientific_name'] and search_term.lower() in p['scientific_name'].lower())]

    # If search results in a single pest, show all its images
    if search_term and len(filtered_pests) == 1:
        pest = filtered_pests[0]
        st.subheader(f"🖼️ Images for {pest['clean_name']}")
        if pest['scientific_name']:
            st.markdown(f"*{pest['scientific_name']}*")

        if pest['image_paths']:
            st.info(f"Showing all {len(pest['image_paths'])} images for this pest.")
            # Create a grid for all images of the selected pest
            img_cols = st.columns(5)
            for idx, img_path in enumerate(pest['image_paths']):
                with img_cols[idx % 5]:
                    display_pest_image(img_path, pest['clean_name'], width=150)
        else:
            st.warning("No images found for this pest in the database.")

    else:
        # Display the standard pest grid for multiple results or no search
        cols = st.columns(4)
        for idx, pest in enumerate(filtered_pests[:max_display]):
            col_idx = idx % 4
            with cols[col_idx]:
                with st.container():
                    st.markdown(f'<div class="pest-item">', unsafe_allow_html=True)
                    
                    # Display first available image
                    image_displayed = False
                    if pest['image_paths']:
                        image_path = pest['image_paths'][0]
                        image_displayed = display_pest_image(image_path, pest['clean_name'], width=150)
                    
                    if not image_displayed:
                        st.markdown("🖼️ *No image*")
                    
                    st.markdown(f"**{pest['clean_name']}**")
                    if pest['scientific_name']:
                        st.markdown(f"*{pest['scientific_name']}*")
                    
                    # Add select button
                    if st.button("Select", key=f"select_{pest['original_name']}", width='stretch'):
                        st.session_state.selected_pest = pest['original_name']
                        st.rerun()
                    
                    st.markdown('</div>', unsafe_allow_html=True)

# Initialize the agricultural AI system with Random Forest
if 'agricultural_ai' not in st.session_state:
    from services.agricultural_ai import AgriculturalAI
    st.session_state.agricultural_ai = AgriculturalAI()
    st.session_state.models_initialized = False
    st.session_state.training_started = False

# Initialize Random Forest AI if available
if RANDOM_FOREST_AVAILABLE and 'pest_solution_engine' not in st.session_state:
    try:
        # Define data paths
        data_dir = r"C:\Users\PC\Desktop\research\DocuInsight\data"
        pest_dataset_path = os.path.join(data_dir, "Pest_Dataset")
        pesticide_csv_path = os.path.join(data_dir, "Pesticide_Dataset", "Pesticides.csv")
        disease_solutions_path = os.path.join(data_dir, "plant_disease_solutions.csv")
        pest_diseases_path = os.path.join(data_dir, "deepseek_csv_20250927_82ba5a.csv")
        
        # Initialize the solution engine
        st.session_state.pest_solution_engine = PestDiseaseSolutionEngine(
            pest_dataset_path,
            pesticide_csv_path,
            disease_solutions_path,
            pest_diseases_path
        )
        st.session_state.random_forest_initialized = True
        st.sidebar.success("✅ Random Forest AI Loaded")
        
        # Preload available pest names
        st.session_state.available_pests = get_available_pest_names(
            st.session_state.pest_solution_engine.pest_categories
        )
    except Exception as e:
        st.error(f"❌ Failed to initialize Random Forest AI: {e}")
        st.session_state.random_forest_initialized = False

# Load additional data
if 'pest_data' not in st.session_state:
    try:
        data_dir = r"C:\Users\PC\Desktop\research\DocuInsight\data"
        pest_file = os.path.join(data_dir, "deepseek_csv_20250927_82ba5a.csv")
        management_file = os.path.join(data_dir, "plant_disease_solutions.csv")
        
        pest_data = pd.read_csv(pest_file, engine='python', on_bad_lines='skip',
                              encoding='utf-8', quoting=3)
        management_data = pd.read_csv(management_file, engine='python', on_bad_lines='skip',
                                    encoding='utf-8', quoting=3)
        
        # Basic data cleaning
        if not pest_data.empty:
            pest_data = pest_data.dropna(how='all')
            pest_data = pest_data.loc[pest_data.notna().sum(axis=1) > 1]
            
        if not management_data.empty:
            management_data = management_data.dropna(how='all')
            management_data = management_data.loc[management_data.notna().sum(axis=1) > 1]
        
        st.session_state.pest_data = pest_data
        st.session_state.management_data = management_data
        
    except Exception as e:
        st.error(f"❌ Error loading data files: {e}")
        # Create fallback data
        st.session_state.pest_data = pd.DataFrame({
            'Pest Type': ['Aphids', 'Fungal Infection', 'Bacterial Blight', 'Spider Mites', 'Caterpillars'],
            'Symptoms': ['yellowing leaves, stunted growth', 'spots on leaves, mold', 'wilting, leaf spots', 'webbing on leaves', 'chewed leaves'],
            'Solutions': ['Neem oil, insecticidal soap', 'Fungicide, proper ventilation', 'Copper-based bactericide', 'Miticide, increase humidity', 'Bacillus thuringiensis'],
            'Risk Level': ['Medium', 'High', 'High', 'Low', 'Medium']
        })
        st.session_state.management_data = pd.DataFrame({
            'Disease': ['General Prevention', 'Nutrient Deficiency', 'Water Stress'],
            'Solution': ['Crop rotation, proper irrigation', 'Soil testing, balanced fertilization', 'Consistent watering schedule'],
            'Prevention': ['Regular monitoring', 'Soil amendments', 'Mulching']
        })

# Main app
st.markdown('<div class="main-header">🌾 Smart Agricultural AI System</div>', unsafe_allow_html=True)
st.markdown("Complete crop management with AI-powered yield prediction and pest detection")

# Sidebar for model status
with st.sidebar:
    st.header("🤖 AI Model Management")
    
    # Training status
    status = st.session_state.agricultural_ai.get_training_status()
    
    if status['training_in_progress']:
        st.warning("🔄 Training in progress...")
        st.progress(50)
    elif status['is_trained']:
        st.success("✅ Yield Models Ready")
    else:
        st.info("⏳ Yield Models Not Trained")
    
    # Random Forest status
    if st.session_state.get('random_forest_initialized'):
        st.success("✅ Random Forest AI Ready")
        pest_count = len(st.session_state.pest_solution_engine.pest_categories)
        st.info(f"📊 {pest_count} pest categories loaded")
        
        # Show pest database info
        with st.expander("Pest Database Info"):
            st.write(f"Total pests: {pest_count}")
            if pest_count > 0:
                sample_pests = list(st.session_state.pest_solution_engine.pest_categories.keys())[:5]
                st.write("Sample pests:")
                for pest in sample_pests:
                    st.write(f"• {pest}")
    else:
        st.warning("⚠️ Random Forest AI Not Available")
    
    # Training controls
    if not status['is_trained'] and not status['training_in_progress']:
        if st.button("🚀 Train Yield Models", width='stretch'):
            st.session_state.training_started = True
            with st.spinner("Training yield prediction model..."):
                success = st.session_state.agricultural_ai.initialize_yield_predictor(n_samples=1000)
                if success:
                    st.session_state.models_initialized = True
                    st.rerun()
                else:
                    st.error("Training failed. Using fallback mode.")
    
    if status['is_trained']:
        st.info("**Model Performance**")
        try:
            perf = st.session_state.agricultural_ai.yield_predictor.get_model_performance()
            st.metric("R² Score", f"{perf.get('r_squared', 0):.3f}")
            st.metric("MAE", f"{perf.get('mean_absolute_error', 0):.3f} tons/ha")
        except:
            st.metric("Model Status", "Trained")
    
    st.markdown("---")
    st.header("📊 Quick Actions")
    
    if st.button("🔄 Reset Analysis", width='stretch'):
        for key in ['current_analysis', 'pest_analysis_result', 'treatment_plan', 'selected_pest', 'pest_search_results']:
            if key in st.session_state:
                del st.session_state[key]
        st.rerun()
    
    # Add navigation to Image Pest Analysis if available
    if IMAGE_ANALYSIS_AVAILABLE:
        if st.button("📷 Go to Image Pest Analysis", width='stretch'):
            st.switch_page("pages/image_pest_app.py")

# Main tabs for different functionalities
tab1, tab2, tab3, tab4, tab5 = st.tabs(["🌱 Crop Analysis", "📈 Yield Prediction", "🐛 Pest Detection", "💊 Treatment Plans", "📊 Dashboard"])

with tab1:
    st.header("Comprehensive Crop Analysis")
    
    with st.form("crop_analysis_form"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("Field Conditions")
            temperature = st.slider("Temperature (°C)", 15, 40, 28)
            humidity = st.slider("Humidity (%)", 30, 100, 75)
            rainfall = st.slider("Rainfall (mm/day)", 0, 20, 4)
            soil_moisture = st.slider("Soil Moisture (%)", 10, 90, 50)
            soil_ph = st.slider("Soil pH", 4.0, 9.0, 6.5)
            crop_type = st.selectbox("Crop Type", ["rice", "wheat", "corn", "vegetables", "fruits", "multiple_crops"])
            
            # ADDED: Land area input
            land_area = st.number_input("Land Area (hectares)", min_value=0.1, max_value=1000.0, value=1.0, step=0.1, 
                                      help="Enter the total area of your field for accurate pesticide dosage calculations")
        
        with col2:
            st.subheader("Crop & Nutrient Status")
            nitrogen = st.slider("Nitrogen (kg/ha)", 50, 200, 120)
            phosphorus = st.slider("Phosphorus (kg/ha)", 20, 100, 40)
            potassium = st.slider("Potassium (kg/ha)", 40, 150, 80)
            crop_stage = st.selectbox("Crop Stage", [1, 2, 3, 4, 5], 
                                    format_func=lambda x: ["Germination", "Seedling", "Vegetative", "Reproductive", "Maturity"][x-1])
            pest_pressure = st.slider("Pest Pressure (1-10 scale)", 1, 10, 3)
        
        # Symptom observations
        st.subheader("Symptom Observations")
        col3, col4 = st.columns(2)
        with col3:
            leaf_damage = st.checkbox("Leaf damage")
            yellowing = st.checkbox("Yellowing leaves")
            wilting = st.checkbox("Wilting")
            spots = st.checkbox("Spots on leaves")
        with col4:
            stunting = st.checkbox("Stunted growth")
            mold = st.checkbox("Mold presence")
            holes = st.checkbox("Holes in leaves")
            curling = st.checkbox("Leaf curling")
        
        analyze_btn = st.form_submit_button("🌾 Analyze Complete Crop Health", type="primary", width='stretch')
    
    if analyze_btn:
        # Prepare data for analysis
        field_data = {
            'temperature': temperature,
            'humidity': humidity,
            'rainfall': rainfall,
            'soil_moisture': soil_moisture,
            'soil_ph': soil_ph,
            'nitrogen': nitrogen,
            'phosphorus': phosphorus,
            'potassium': potassium,
            'crop_stage': crop_stage,
            'pest_pressure': pest_pressure,
            'planting_date': 150,
            'land_area': land_area  # ADDED: Include land area
        }
        
        symptom_data = {
            'leaf_damage': 1 if leaf_damage else 0,
            'yellowing': 1 if yellowing else 0,
            'wilting': 1 if wilting else 0,
            'spots': 1 if spots else 0,
            'stunting': 1 if stunting else 0,
            'mold': 1 if mold else 0,
            'holes': 1 if holes else 0,
            'curling': 1 if curling else 0,
            'temperature': temperature,
            'humidity': humidity,
            'crop_type': crop_type,
            'land_area': land_area  # ADDED: Include land area
        }
        
        with st.spinner("Performing comprehensive analysis..."):
            # Use Random Forest for enhanced analysis if available
            if st.session_state.get('random_forest_initialized'):
                # Convert symptoms to text for Random Forest analysis
                symptom_list = []
                for key, value in symptom_data.items():
                    if value == 1 and key not in ['temperature', 'humidity', 'crop_type', 'land_area']:
                        symptom_list.append(key.replace('_', ' '))
                
                symptoms_text = " ".join(symptom_list)
                
                # Get comprehensive diagnosis from Random Forest with land area
                rf_diagnosis = st.session_state.pest_solution_engine.comprehensive_diagnosis(
                    symptoms=symptoms_text,
                    crop_type=crop_type,
                    land_area=land_area  # ADDED: Pass land area
                )
                
                # Generate treatment plan with land area
                treatment_plan = st.session_state.pest_solution_engine.generate_treatment_plan(
                    rf_diagnosis, 
                    land_area=land_area,  # ADDED: Pass land area
                    crop_type=crop_type
                )
                
                st.session_state.rf_diagnosis = rf_diagnosis
                st.session_state.treatment_plan = treatment_plan
            
            # Original analysis
            analysis = st.session_state.agricultural_ai.comprehensive_crop_analysis(
                field_data, symptom_data, 
                st.session_state.pest_data, 
                st.session_state.management_data
            )
            
            # Merge Random Forest results if available
            if st.session_state.get('rf_diagnosis'):
                analysis['random_forest_diagnosis'] = st.session_state.rf_diagnosis
                analysis['ai_treatment_plan'] = st.session_state.treatment_plan
            
            st.session_state.current_analysis = analysis
            st.success("Analysis complete!")
            st.rerun()

with tab2:
    st.header("Yield Prediction & Optimization")
    
    # Quick yield prediction
    st.subheader("Quick Yield Estimate")
    
    col1, col2, col3 = st.columns(3)
    with col1:
        quick_temp = st.number_input("Avg Temperature (°C)", value=28.0)
        quick_rain = st.number_input("Rainfall (mm/day)", value=4.0)
    with col2:
        quick_ph = st.number_input("Soil pH", value=6.5)
        quick_n = st.number_input("Nitrogen (kg/ha)", value=120)
    with col3:
        quick_stage = st.slider("Growth Stage", 1, 5, 3, key="quick_stage")
        quick_pest = st.slider("Pest Level", 1, 10, 3, key="quick_pest")
        # ADDED: Land area for yield prediction
        quick_land_area = st.number_input("Land Area (hectares)", min_value=0.1, value=1.0, step=0.1, key="yield_land_area")
    
    if st.button("Predict Yield", key="quick_predict"):
        quick_data = {
            'temperature': quick_temp,
            'humidity': 75,
            'rainfall': quick_rain,
            'soil_moisture': 50,
            'soil_ph': quick_ph,
            'nitrogen': quick_n,
            'phosphorus': 40,
            'potassium': 80,
            'crop_stage': quick_stage,
            'pest_pressure': quick_pest,
            'planting_date': 150,
            'land_area': quick_land_area  # ADDED: Include land area
        }
        
        try:
            prediction = st.session_state.agricultural_ai.quick_predict_yield(quick_data)
            
            # Display results
            col1, col2, col3 = st.columns(3)  # ADDED: Extra column for area info
            with col1:
                st.metric("Predicted Yield", f"{prediction['predicted_yield']:.2f} tons/ha")
            with col2:
                st.metric("Confidence Level", f"{prediction['confidence']}%")
            with col3:  # ADDED: Area information
                st.metric("Total Area", f"{quick_land_area} hectares")
            
            # Show key factors
            st.subheader("Key Influencing Factors")
            for factor in prediction.get('key_factors', []):
                st.write(f"• {factor}")
                
        except Exception as e:
            st.error(f"Prediction error: {e}")

with tab3:
    st.header("Advanced Pest & Disease Detection")
    st.info("Powered by Random Forest AI with comprehensive pest database")
    
    if not st.session_state.get('random_forest_initialized'):
        st.warning("Random Forest AI not available. Using basic analysis.")
    else:
        # Display pest image gallery
        get_pest_image_grid(st.session_state.pest_solution_engine.pest_categories)
    
    # Move the pest selection handling outside the form
    if st.session_state.get('selected_pest'):
        selected_pest_info = st.session_state.pest_solution_engine.pest_categories.get(
            st.session_state.selected_pest, {}
        )
        st.success(f"Selected: **{selected_pest_info.get('clean_name', st.session_state.selected_pest)}**")
        if st.button("Clear Selection", key="clear_selection"):
            del st.session_state.selected_pest
            st.rerun()
    
    with st.form("advanced_pest_detection"):
        col1, col2 = st.columns(2)
        
        with col1:
            st.subheader("🔍 Pest Search")
            
            # Pest search with autocomplete
            available_pest_names = [p['display_name'] for p in st.session_state.get('available_pests', [])]
            pest_query = st.selectbox(
                "Search for specific pest:",
                options=[""] + available_pest_names,
                format_func=lambda x: "Type or select a pest..." if x == "" else x,
                index=0
            )
            
            # Manual search input
            manual_search = st.text_input("Or type pest name manually:", placeholder="e.g., aphids, armyworm, beetle")
            
            # Use selected pest or manual search
            search_term = ""
            if st.session_state.get('selected_pest'):
                search_term = st.session_state.selected_pest
            elif pest_query:
                # Extract original name from display name
                for pest in st.session_state.get('available_pests', []):
                    if pest['display_name'] == pest_query:
                        search_term = pest['original_name']
                        break
            elif manual_search:
                search_term = manual_search
        
        with col2:
            st.subheader("🌡️ Environmental Context")
            pest_temp = st.slider("Temperature (°C)", 10, 40, 25, key="pest_temp")
            pest_humidity = st.slider("Humidity (%)", 20, 100, 65, key="pest_humidity")
            current_crop = st.selectbox("Affected Crop", ["rice", "wheat", "corn", "vegetables", "fruits", "unknown"])
            
            # ADDED: Land area input for pest analysis
            pest_land_area = st.number_input("Land Area (hectares)", min_value=0.1, max_value=1000.0, value=1.0, step=0.1, 
                                           key="pest_land_area",
                                           help="Enter field area for accurate pesticide dosage recommendations")
        
        st.subheader("📝 Detailed Symptom Description")
        symptom_description = st.text_area(
            "Describe symptoms in detail:",
            placeholder="e.g., yellow spots on leaves, stunted growth, webbing on underside of leaves...",
            height=100
        )
        
        # Form submit buttons
        col_btn1, col_btn2 = st.columns(2)
        with col_btn1:
            search_btn = st.form_submit_button("🔍 Search Pest Database")
        with col_btn2:
            analyze_btn = st.form_submit_button("🔬 Advanced Pest Analysis")
    
    # Handle form submissions
    if search_btn and search_term:
        with st.spinner("Searching pest database..."):
            pest_results = st.session_state.pest_solution_engine.search_pests_by_name(search_term)
            st.session_state.pest_search_results = pest_results
            
            # Get detailed information for the top result
            if pest_results:
                top_pest_name = pest_results[0]['pest_name']
                st.session_state.detailed_pest_info = st.session_state.pest_solution_engine.pest_categories.get(top_pest_name, {})
    
    # Display detailed pest information with images
    if st.session_state.get('detailed_pest_info'):
        pest_info = st.session_state.detailed_pest_info
        st.subheader("📋 Detailed Pest Information")
        
        col1, col2 = st.columns([1, 2])
        
        with col1:
            # Display pest images
            if pest_info.get('image_paths'):
                st.markdown("### 🖼️ Pest Images")
                for img_path in pest_info['image_paths'][:3]:  # Show max 3 images
                    display_pest_image(img_path, pest_info.get('clean_name', ''), width=250)
            else:
                st.info("No images available for this pest")
        
        with col2:
            st.markdown("### ℹ️ Pest Details")
            st.markdown(f"**Name:** {pest_info.get('clean_name', 'N/A')}")
            if pest_info.get('scientific_name'):
                st.markdown(f"**Scientific Name:** *{pest_info['scientific_name']}*")
            st.markdown(f"**Type:** {pest_info.get('pest_type', 'N/A')}")
            st.markdown(f"**Severity:** {pest_info.get('severity', 'N/A')}")
            st.markdown(f"**Target Crops:** {', '.join(pest_info.get('target_crops', ['Multiple']))}")
            st.markdown(f"**Images in Database:** {pest_info.get('image_count', 0)}")
            
            # Get pesticide recommendations with land area
            if st.button("Get Pesticide Recommendations"):
                pesticide_recs = st.session_state.pest_solution_engine.get_pesticide_recommendations(
                    pest_info.get('clean_name', '')
                )
                st.session_state.pesticide_recommendations = pesticide_recs
                
                # ADDED: Get application procedures
                if pesticide_recs:
                    application_procedures = []
                    for rec in pesticide_recs:
                        procedure_info = st.session_state.pest_solution_engine._get_application_details(
                            rec.get('application_procedure', 'Foliar Spray'),
                            rec.get('land_area_basis', 'per_hectare')
                        )
                        application_procedures.append({
                            'pesticide': rec['pesticide'],
                            'procedure_info': procedure_info,
                            'land_area_basis': rec.get('land_area_basis', 'per_hectare')
                        })
                    st.session_state.application_procedures = application_procedures
    
    # Display pesticide recommendations with procedures
    if st.session_state.get('pesticide_recommendations'):
        st.subheader("💊 Recommended Pesticides")
        
        # Calculate overall accuracy statistics
        all_recommendations = st.session_state.pesticide_recommendations
        if all_recommendations:
            avg_accuracy = sum(rec.get('accuracy_score', 0) for rec in all_recommendations) / len(all_recommendations)
            max_accuracy = max(rec.get('accuracy_score', 0) for rec in all_recommendations)
            match_type = all_recommendations[0].get('match_type', 'unknown')
            
            # Display accuracy summary
            col1, col2, col3 = st.columns(3)
            with col1:
                st.metric("Average Accuracy", f"{avg_accuracy:.1%}")
            with col2:
                st.metric("Best Match Score", f"{max_accuracy:.1%}")
            with col3:
                st.metric("Match Type", match_type.replace('_', ' ').title())
        
        for rec in st.session_state.pesticide_recommendations[:5]:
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
            
            # Color code based on accuracy score
            accuracy_score = rec.get('accuracy_score', 0)
            if accuracy_score >= 0.8:
                accuracy_color = "🟢"
            elif accuracy_score >= 0.5:
                accuracy_color = "🟡"
            else:
                accuracy_color = "🔴"
            
            with st.container():
                st.markdown(f'<div class="pesticide-card">', unsafe_allow_html=True)
                
                col1, col2, col3 = st.columns([2, 1, 1])
                with col1:
                    st.markdown(f"<span style='color:#d00000'><strong>{rec['pesticide']}</strong></span>", unsafe_allow_html=True)
                    st.markdown(f"*Application:* {rec.get('application_procedure', 'Foliar Spray')}")
                    st.markdown(f"*Area Basis:* {rec.get('land_area_basis', 'per_hectare').replace('_', ' ').title()}")
                    
                    # Show source information
                    if rec.get('source_pest'):
                        st.markdown(f"*Source:* {rec['source_pest']}")
                
                with col2:
                    st.markdown(f"{confidence_color.get(rec['confidence'], '⚪')} {rec['confidence'].title()} confidence")
                    st.markdown(f"{accuracy_color} Accuracy: {accuracy_score:.1%}")
                with col3:
                    st.markdown(f"*{match_type_badge.get(rec.get('match_type', 'general'), 'General')}*")
                
                # Show dosage based on land area
                if st.session_state.get('pest_land_area'):
                    land_area = st.session_state.pest_land_area
                    area_basis = rec.get('land_area_basis', 'per_hectare')
                    
                    if area_basis == 'per_hectare':
                        dosage_multiplier = land_area
                        unit = "hectares"
                    else:  # per_acre
                        dosage_multiplier = land_area * 2.471  # Convert hectares to acres
                        unit = "acres"
                    
                    st.info(f"**Dosage for {land_area} hectares:** Apply approximately {dosage_multiplier:.1f} units")
                
                st.markdown('</div>', unsafe_allow_html=True)
        
        # ADDED: Display application procedures
        if st.session_state.get('application_procedures'):
            st.subheader("🛠️ Application Procedures")
            
            for app_proc in st.session_state.application_procedures[:3]:
                with st.container():
                    st.markdown(f'<div class="procedure-card">', unsafe_allow_html=True)
                    
                    st.markdown(f"### <span style='color:#d00000'>{app_proc['pesticide']}</span> - {app_proc['procedure_info']['description']}", unsafe_allow_html=True)
                    
                    col1, col2 = st.columns(2)
                    
                    with col1:
                        st.markdown("**Required Equipment:**")
                        for equipment in app_proc['procedure_info'].get('equipment', []):
                            st.markdown(f"• {equipment}")
                        
                        st.markdown("**Application Steps:**")
                        for i, step in enumerate(app_proc['procedure_info'].get('steps', []), 1):
                            st.markdown(f"{i}. {step}")
                    
                    with col2:
                        st.markdown("**Dosage Information:**")
                        st.info(app_proc['procedure_info'].get('dosage', 'Consult product label'))
                        
                        st.markdown("**Safety Measures:**")
                        for safety in app_proc['procedure_info'].get('safety_measures', []):
                            st.markdown(f"⚠️ {safety}")
                    
                    st.markdown('</div>', unsafe_allow_html=True)
    
    # Display pest search results
    if st.session_state.get('pest_search_results'):
        st.subheader("🔍 Pest Search Results")
        for result in st.session_state.pest_search_results[:5]:
            with st.container():
                col1, col2 = st.columns([3, 1])
                
                with col1:
                    st.markdown(f"**{result['clean_name']}**")
                    if result['scientific_name']:
                        st.markdown(f"*Scientific name:* {result['scientific_name']}")
                    st.markdown(f"*Type:* {result['pest_type']} | *Severity:* {result['severity']}")
                    st.markdown(f"*Target crops:* {', '.join(result['target_crops'])}")
                
                with col2:
                    similarity_score = result['similarity_score']
                    if similarity_score > 0.7:
                        st.success(f"Match: {similarity_score}")
                    elif similarity_score > 0.4:
                        st.warning(f"Match: {similarity_score}")
                    else:
                        st.info(f"Match: {similarity_score}")
                
                st.markdown("---")
    
    if analyze_btn and symptom_description:
        with st.spinner("Performing advanced pest analysis..."):
            if st.session_state.get('random_forest_initialized'):
                # Use Random Forest for comprehensive analysis with land area
                diagnosis = st.session_state.pest_solution_engine.comprehensive_diagnosis(
                    symptoms=symptom_description,
                    crop_type=current_crop,
                    land_area=st.session_state.get('pest_land_area', 1.0)  # ADDED: Pass land area
                )
                
                st.session_state.advanced_diagnosis = diagnosis
                st.success("Advanced analysis complete!")
            else:
                # Fallback to basic analysis
                symptoms_data = {'symptom_description': symptom_description}
                pest_analysis = st.session_state.agricultural_ai._fallback_pest_analysis(symptoms_data)
                st.session_state.pest_analysis_result = pest_analysis
                st.info("Basic analysis complete (Random Forest not available)")
    
    # Display advanced diagnosis results
    if st.session_state.get('advanced_diagnosis'):
        diagnosis = st.session_state.advanced_diagnosis
        
        st.subheader("🎯 Diagnosis Results")
        
        # Display identified pests
        if diagnosis.get('identified_pests'):
            st.markdown("### 🐛 Identified Pests")
            for pest in diagnosis['identified_pests'][:3]:
                with st.container():
                    st.markdown(f'<div class="pest-card">', unsafe_allow_html=True)
                    st.markdown(f"**{pest['clean_name']}** (Confidence: {pest['similarity_score']})")
                    if pest['scientific_name']:
                        st.markdown(f"*Scientific name:* {pest['scientific_name']}")
                    st.markdown(f"*Type:* {pest['pest_type']} | *Severity:* {pest['severity']}")
                    st.markdown(f"*Target crops:* {', '.join(pest['target_crops'])}")
                    st.markdown('</div>', unsafe_allow_html=True)
        
        # Display identified diseases
        if diagnosis.get('identified_diseases'):
            st.markdown("### 🦠 Identified Diseases")
            for disease in diagnosis['identified_diseases'][:3]:
                with st.container():
                    st.markdown(f'<div class="disease-card">', unsafe_allow_html=True)
                    st.markdown(f"**{disease['specific_problem']}** (Confidence: {disease['similarity_score']})")
                    st.markdown(f"*Pest type:* {disease['pest_type']}")
                    st.markdown(f"*Symptoms:* {disease['symptoms'][:200]}...")
                    st.markdown('</div>', unsafe_allow_html=True)
        
        # Display pesticide recommendations with area basis
        if diagnosis.get('pesticide_recommendations'):
            st.markdown("### 💊 Pesticide Recommendations")
            for pesticide in diagnosis['pesticide_recommendations'][:5]:
                confidence_color = {
                    'high': '🟢',
                    'medium': '🟡', 
                    'low': '🔴'
                }
                
                col1, col2, col3 = st.columns([2, 1, 1])
                with col1:
                    emoji = confidence_color.get(pesticide['confidence'], '⚪')
                    st.markdown(f"{emoji} <span style='color:#d00000'><strong>{pesticide['pesticide']}</strong></span>", unsafe_allow_html=True)
                    st.markdown(f"*Application:* {pesticide.get('application_procedure', 'Foliar Spray')}")
                with col2:
                    st.markdown(f"*{pesticide['confidence']} confidence*")
                with col3:
                    st.markdown(f"*Area:* {pesticide.get('land_area_basis', 'per_hectare').replace('_', ' ').title()}")

with tab4:
    st.header("💊 AI-Powered Treatment Plans")
    
    # ADDED: Land area input for treatment plans
    if st.session_state.get('random_forest_initialized'):
        st.subheader("Field Information")
        col1, col2 = st.columns(2)
        with col1:
            treatment_land_area = st.number_input("Land Area for Treatment (hectares)", 
                                                min_value=0.1, max_value=1000.0, 
                                                value=st.session_state.get('pest_land_area', 1.0), 
                                                step=0.1, key="treatment_land_area")
        with col2:
            treatment_crop_type = st.selectbox("Crop Type for Treatment", 
                                             ["rice", "wheat", "corn", "vegetables", "fruits", "unknown"],
                                             key="treatment_crop_type")
    
    if st.session_state.get('treatment_plan'):
        st.success("Treatment plan generated based on comprehensive analysis")
        
        treatment_plan = st.session_state.treatment_plan
        
        for plan in treatment_plan:
            with st.container():
                st.markdown(f'<div class="solution-card">', unsafe_allow_html=True)
                
                # Header with urgency indicator
                urgency_emoji = {
                    "High": "🔴",
                    "Medium": "🟡", 
                    "Low": "🟢"
                }
                
                st.markdown(f"### {urgency_emoji.get(plan['urgency'], '⚪')} {plan['problem_type']}")
                
                # Metrics - ADDED: Area basis if available
                col1, col2, col3, col4 = st.columns(4)
                with col1:
                    st.metric("Effectiveness", plan['effectiveness'])
                with col2:
                    st.metric("Urgency", plan['urgency'])
                with col3:
                    st.metric("Cost Level", plan['cost_level'])
                with col4:
                    if plan.get('area_basis'):
                        st.metric("Area Basis", plan['area_basis'].replace('_', ' ').title())
                
                # Solutions with area-specific calculations
                st.markdown("**Recommended Solutions:**")
                for solution in plan['solutions']:
                    # ADDED: Highlight area-specific recommendations
                    if 'hectare' in solution.lower() or 'acre' in solution.lower() or 'area' in solution.lower():
                        st.markdown(f"• 📏 {solution}")
                    else:
                        st.markdown(f"• {solution}")
                
                # ADDED: Area-specific cost calculation
                if treatment_land_area and plan.get('cost_level'):
                    cost_estimate = {
                        'Low': 50,
                        'Medium': 150,
                        'High': 300
                    }
                    estimated_cost = cost_estimate.get(plan['cost_level'], 100) * treatment_land_area
                    st.info(f"💵 Estimated cost for {treatment_land_area} hectares: ${estimated_cost:.2f}")
                
                st.markdown('</div>', unsafe_allow_html=True)
                st.markdown("")
    
    elif st.session_state.get('advanced_diagnosis'):
        st.info("Generate treatment plan based on current diagnosis")
        if st.button("🔄 Generate Treatment Plan"):
            diagnosis = st.session_state.advanced_diagnosis
            # ADDED: Generate treatment plan with land area
            treatment_plan = st.session_state.pest_solution_engine.generate_treatment_plan(
                diagnosis, 
                land_area=treatment_land_area,
                crop_type=treatment_crop_type
            )
            st.session_state.treatment_plan = treatment_plan
            st.rerun()
    else:
        st.info("Run a pest analysis first to generate treatment plans")
        
        # ADDED: Quick treatment plan generator
        st.subheader("Quick Treatment Plan Generator")
        with st.form("quick_treatment_form"):
            col1, col2 = st.columns(2)
            with col1:
                quick_pest = st.text_input("Pest Name", placeholder="e.g., aphids, caterpillars")
                quick_area = st.number_input("Field Area (hectares)", min_value=0.1, value=1.0, step=0.1)
            with col2:
                quick_crop = st.selectbox("Crop", ["rice", "wheat", "corn", "vegetables", "fruits"])
                quick_severity = st.select_slider("Infestation Severity", options=["Low", "Medium", "High"])
            
            if st.form_submit_button("Generate Quick Treatment"):
                if quick_pest:
                    with st.spinner("Generating treatment plan..."):
                        # Get pesticide recommendations
                        pesticide_recs = st.session_state.pest_solution_engine.get_pesticide_recommendations(quick_pest)
                        if pesticide_recs:
                            # Create simple treatment plan
                            quick_plan = [{
                                "problem_type": f"{quick_severity} {quick_pest.title()} Infestation",
                                "effectiveness": "High",
                                "urgency": "High" if quick_severity == "High" else "Medium",
                                "cost_level": "Medium",
                                "area_basis": "per_hectare",
                                "solutions": [
                                    f"Apply {rec['pesticide']} using {rec.get('application_procedure', 'Foliar Spray')}",
                                    f"Dosage: {quick_area} units for {quick_area} hectares",
                                    "Monitor crop for 7-10 days after application",
                                    "Repeat if necessary after 14 days"
                                ]
                            } for rec in pesticide_recs[:1]]  # Use first recommendation
                            
                            st.session_state.treatment_plan = quick_plan
                            st.success("Quick treatment plan generated!")
                            st.rerun()
                        else:
                            st.error("No pesticide recommendations found for this pest.")

with tab5:
    st.header("Agricultural Dashboard")
    
    if st.session_state.get('current_analysis'):
        analysis = st.session_state.current_analysis
        
        # Create a comprehensive dashboard
        col1, col2, col3, col4 = st.columns(4)
        
        with col1:
            yield_pred = analysis.get('yield_prediction', {})
            st.metric("Predicted Yield", f"{yield_pred.get('predicted_yield', 0):.2f} tons/ha")
        
        with col2:
            risk_assessment = analysis.get('risk_assessment', {})
            risk_level = risk_assessment.get('level', 'Unknown')
            risk_color = {"High": "🔴", "Medium": "🟡", "Low": "🟢"}
            st.metric("Risk Level", f"{risk_color.get(risk_level, '⚪')} {risk_level}")
        
        with col3:
            if analysis.get('random_forest_diagnosis'):
                pests_count = len(analysis['random_forest_diagnosis'].get('identified_pests', []))
                diseases_count = len(analysis['random_forest_diagnosis'].get('identified_diseases', []))
                st.metric("Pests Identified", pests_count)
            else:
                st.metric("Pest Issues", len(analysis.get('pest_analysis', {}).get('detected_issues', [])))
        
        with col4:
            # ADDED: Land area information
            land_area = analysis.get('field_data', {}).get('land_area', 'N/A')
            if land_area != 'N/A':
                st.metric("Land Area", f"{land_area} hectares")
            else:
                st.metric("Recommendations", len(analysis.get('recommendations', [])))
        
        # Random Forest Insights if available
        if analysis.get('random_forest_diagnosis'):
            st.subheader("🤖 Random Forest AI Insights")
            
            rf_diagnosis = analysis['random_forest_diagnosis']
            
            # Confidence scores
            if rf_diagnosis.get('confidence_scores'):
                conf_col1, conf_col2 = st.columns(2)
                with conf_col1:
                    pest_conf = rf_diagnosis['confidence_scores'].get('pest_identification', 0)
                    st.metric("Pest ID Confidence", f"{pest_conf:.3f}")
                with conf_col2:
                    disease_conf = rf_diagnosis['confidence_scores'].get('disease_identification', 0)
                    st.metric("Disease ID Confidence", f"{disease_conf:.3f}")
            
            # IPM Recommendations with area considerations
            if rf_diagnosis.get('ipm_recommendations'):
                st.subheader("🌱 Integrated Pest Management")
                ipm = rf_diagnosis['ipm_recommendations']
                
                col1, col2 = st.columns(2)
                with col1:
                    st.markdown("**Cultural Practices**")
                    for practice in ipm.get('cultural_practices', [])[:3]:
                        st.markdown(f"• {practice}")
                
                with col2:
                    st.markdown("**Biological Control**")
                    for control in ipm.get('biological_control', [])[:3]:
                        st.markdown(f"• {control}")
                
                # ADDED: Area-specific recommendations
                if ipm.get('area_specific_recommendations'):
                    st.subheader("📏 Area-Specific Recommendations")
                    area_recs = ipm['area_specific_recommendations']
                    rec_col1, rec_col2 = st.columns(2)
                    with rec_col1:
                        st.markdown(f"**Treatment Area:** {area_recs.get('treatment_area', 'N/A')}")
                        st.markdown(f"**Recommended Pesticide:** {area_recs.get('recommended_pesticide', 'N/A')}")
                    with rec_col2:
                        st.markdown(f"**Application Method:** {area_recs.get('application_method', 'N/A')}")
                        st.markdown(f"**Estimated Quantity:** {area_recs.get('estimated_quantity', 'N/A')}")
        
        # Original recommendations
        st.subheader("📋 AI Recommendations")
        for i, recommendation in enumerate(analysis.get('recommendations', [])):
            # ADDED: Highlight area-related recommendations
            if 'hectare' in recommendation.lower() or 'acre' in recommendation.lower():
                st.info(f"📏 {i+1}. {recommendation}")
            else:
                st.info(f"{i+1}. {recommendation}")
    
    else:
        st.info("Run a crop analysis to see dashboard data")

# Feature importance visualization
if st.session_state.get('models_initialized', False):
    with st.sidebar:
        st.subheader("📊 Model Insights")
        if st.button("Show Feature Importance"):
            importance_df = st.session_state.agricultural_ai.yield_predictor.get_feature_importance()
            fig = px.bar(importance_df, x='importance_percent', y='feature', 
                        title='Yield Prediction Feature Importance')
            st.plotly_chart(fig, width='stretch')

st.markdown("---")
st.markdown("**🌾 Smart Agriculture AI** • Yield Prediction + Pest Detection + Crop Management • Powered by Random Forest")