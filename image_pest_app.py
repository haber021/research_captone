import streamlit as st
import os
from image_pest_engine import AdvancedPestAnalysis
import tempfile

# Page configuration
st.set_page_config(
    page_title="Pest Image Analysis - PestDoc AI",
    page_icon="📷",
    layout="wide",
    initial_sidebar_state="expanded"
)

def main():
    st.title("📷 Pest Image Analysis Engine")
    st.markdown("### AI-Powered Pest Identification from Images")
    
    # Initialize the analysis engine
    @st.cache_resource
    def load_analysis_engine():
        pest_dataset_path = r"C:\Users\PC\Desktop\research\DocuInsight\data\Pest_Dataset"
        return AdvancedPestAnalysis(pest_dataset_path)
    
    analysis_engine = load_analysis_engine()
    
    # Display database statistics
    stats = analysis_engine.image_engine.get_pest_statistics()
    
    col1, col2, col3, col4 = st.columns(4)
    with col1:
        st.metric("Pest Categories", stats['total_categories'])
    with col2:
        st.metric("Total Images", stats['total_images'])
    with col3:
        st.metric("Avg Images/Category", f"{stats['avg_images_per_category']:.1f}")
    with col4:
        st.metric("Pest Types", len(stats['pest_types']))
    
    # Main analysis tabs
    tab1, tab2, tab3, tab4 = st.tabs(["🔍 Image Search", "📝 Text Search", "🎯 Combined Analysis", "📊 Database Explorer"])
    
    with tab1:
        st.header("🖼️ Image-Based Pest Search")
        st.markdown("Upload an image of a pest or plant damage for identification")
        
        uploaded_image = st.file_uploader(
            "Choose a pest image", 
            type=['jpg', 'jpeg', 'png', 'bmp'],
            help="Upload clear images of pests or plant damage for best results"
        )
        if uploaded_image:
            # Display uploaded image
            col1, col2 = st.columns([1, 2])
            
            with col1:
                st.write(f"**File:** {uploaded_image.name}")
                st.write(f"**Size:** {uploaded_image.size} bytes")
            
            with col2:
                if st.button("🔍 Analyze Image", type="primary"):
                    pass
                                with col_a:
                                    # Display sample images
                                    sample_images = result.get('sample_images', [])[:2]
                                    if sample_images:
                                        for img_path in sample_images:
                                            if os.path.exists(img_path):
                                                st.image(img_path, width='stretch')
                                
                                with col_b:
                                    st.write(f"**Scientific Name:** {result['scientific_name']}")
                                    st.write(f"**Pest Type:** {result['pest_type']}")
                                    st.write(f"**Severity:** {result['severity']}")
                        with col1:
                            # Display sample images
                            sample_images = result.get('sample_images', [])[:3]
                            if sample_images:
                                for img_path in sample_images:
                                    if os.path.exists(img_path):
                                        st.image(img_path, width='stretch')
                        
                        with col2:
                            st.write(f"**Scientific Name:** {result['scientific_name']}")
                            st.write(f"**Pest Type:** {result['pest_type']}")
                            st.write(f"**Severity:** {result['severity']}")
                            with col1:
                                # Display multiple sample images
                                sample_images = result.get('sample_images', [])[:4]
                                if sample_images:
                                    for img_path in sample_images:
                                        if os.path.exists(img_path):
                                            st.image(img_path, width='stretch')
                            
                            with col2:
                                # Detailed analysis
                                detailed_analysis = analysis_engine.analyze_pest_details(result['pest_name'])
                # Display pest images
                st.subheader("🖼️ Sample Images")
                image_paths = analysis_engine.image_engine.display_pest_images(selected_pest, max_images=6)
                if image_paths:
                    for img_path in image_paths:
                            st.image(img_path, width='stretch')
                else:
                    st.info("No images available for this pest category")

if __name__ == "__main__":
    main()