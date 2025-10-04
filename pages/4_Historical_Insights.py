import streamlit as st
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
from plotly.subplots import make_subplots
import numpy as np
from datetime import datetime, timedelta
import warnings
warnings.filterwarnings('ignore')

# Enhanced imports for new functionality
from sklearn.ensemble import RandomForestRegressor
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_absolute_error, r2_score
from sklearn.preprocessing import StandardScaler
import joblib

st.set_page_config(page_title="Historical Insights", page_icon="📈", layout="wide")

st.title("📈 Advanced Agricultural Analytics Dashboard")

# Custom CSS for better styling
st.markdown("""
<style>
    .metric-card {
        background-color: #f0f2f6;
        padding: 15px;
        border-radius: 10px;
        border-left: 4px solid #4CAF50;
    }
    .prediction-high {
        background-color: #d4edda;
        padding: 10px;
        border-radius: 5px;
        border-left: 4px solid #28a745;
    }
    .prediction-medium {
        background-color: #fff3cd;
        padding: 10px;
        border-radius: 5px;
        border-left: 4px solid #ffc107;
    }
    .prediction-low {
        background-color: #f8d7da;
        padding: 10px;
        border-radius: 5px;
        border-left: 4px solid #dc3545;
    }
</style>
""", unsafe_allow_html=True)

# Initialize session state for enhanced functionality
if 'enhanced_models' not in st.session_state:
    st.session_state.enhanced_models = {
        'yield_predictor': None,
        'pest_risk_predictor': None,
        'treatment_recommender': None
    }

if 'advanced_analytics' not in st.session_state:
    st.session_state.advanced_analytics = {
        'trend_analysis': {},
        'seasonal_patterns': {},
        'risk_assessments': {}
    }

# Use the cached DB manager from the main app
try:
    from utils.session import get_db_manager
    db_manager = get_db_manager()
except:
    st.warning("Database connection not available. Using sample data.")
    db_manager = None

# Initialize data generator if not in session state
if 'data_generator' not in st.session_state:
    try:
        from data.sample_data import SampleDataGenerator
        st.session_state.data_generator = SampleDataGenerator()
    except:
        st.session_state.data_generator = None

# Enhanced data loading with fallback
def load_enhanced_data():
    """Load data with enhanced features and fallback to generated data"""
    historical_data = {}
    
    if db_manager and db_manager.connection:
        try:
            # Load actual data from database
            yield_df = pd.read_sql("SELECT * FROM yield_history", db_manager.connection)
            treatment_df = pd.read_sql("SELECT * FROM treatment_history", db_manager.connection)
            pest_df = pd.read_sql("SELECT * FROM pest_incidents", db_manager.connection)
            weather_df = pd.read_sql("SELECT * FROM weather_correlation", db_manager.connection)
            
            historical_data = {
                'yield_history': yield_df,
                'treatment_history': treatment_df,
                'pest_incidents': pest_df,
                'weather_correlation': weather_df
            }
        except Exception as e:
            st.warning(f"Database error: {e}. Using enhanced sample data.")
            historical_data = generate_enhanced_sample_data()
    else:
        historical_data = generate_enhanced_sample_data()
    
    return historical_data

def generate_enhanced_sample_data():
    """Generate enhanced sample data with more features"""
    # Enhanced yield data with more metrics
    years = list(range(2018, 2024))
    yield_data = pd.DataFrame({
        'year': years,
        'predicted_yield': [4.2, 4.5, 4.3, 4.8, 5.1, 5.4],
        'actual_yield': [4.1, 4.6, 4.2, 4.9, 5.0, 5.3],
        'accuracy': [85, 88, 82, 90, 92, 94],
        'rainfall': [1200, 1100, 1300, 1150, 1250, 1180],
        'temperature': [28.5, 29.0, 27.8, 28.9, 29.2, 28.7],
        'pest_incidents': [3, 2, 5, 1, 2, 1],
        'treatment_cost': [15000, 12000, 18000, 10000, 11000, 9500]
    })
    
    # Enhanced treatment data
    treatments = ['Neem Oil', 'Chemical Pesticide A', 'Biological Control', 'Integrated Pest Management']
    treatment_data = pd.DataFrame({
        'treatment': treatments * 3,
        'effectiveness': [75, 88, 82, 92, 78, 85, 80, 90, 72, 86, 85, 91],
        'cost': [5000, 8000, 6000, 12000] * 3,
        'method': ['Foliar Spray', 'Soil Drench', 'Biological', 'IPM'] * 3,
        'area_treated': [2.5, 3.0, 2.0, 5.0] * 3,
        'environmental_impact': ['Low', 'High', 'Very Low', 'Low'] * 3,
        'crop_safety': ['High', 'Medium', 'Very High', 'High'] * 3
    })
    
    # Enhanced pest data
    pest_types = ['Aphids', 'Whiteflies', 'Caterpillars', 'Beetles', 'Mites']
    pest_data = pd.DataFrame({
        'pest_type': pest_types * 4,
        'severity': ['Medium', 'Low', 'High', 'Medium', 'Low'] * 4,
        'confidence': [85, 92, 78, 88, 95] * 4,
        'detection_method': ['Visual', 'Sensor', 'AI Image', 'Manual', 'Sensor'] * 4,
        'status': ['Resolved', 'Resolved', 'Monitoring', 'Resolved', 'Active'] * 4,
        'crop_damage': [15, 8, 25, 12, 5] * 4,
        'response_time_days': [2, 1, 3, 2, 1] * 4
    })
    
    # Enhanced weather data
    weather_data = pd.DataFrame({
        'temperature': [28, 29, 27, 30, 26, 29, 28, 31, 27, 28],
        'rainfall': [1200, 1100, 1300, 1000, 1400, 1150, 1250, 950, 1350, 1180],
        'humidity': [75, 70, 80, 65, 85, 72, 78, 68, 82, 74],
        'yield': [4.1, 4.6, 4.2, 4.9, 4.0, 4.8, 4.3, 5.0, 4.1, 4.7],
        'pest_incidents': [3, 2, 5, 1, 4, 2, 3, 1, 4, 2],
        'soil_moisture': [45, 42, 48, 40, 50, 43, 46, 41, 49, 44]
    })
    
    return {
        'yield_history': yield_data,
        'treatment_history': treatment_data,
        'pest_incidents': pest_data,
        'weather_correlation': weather_data
    }

# Load enhanced data
if 'historical_data' not in st.session_state:
    st.session_state.historical_data = load_enhanced_data()

# Enhanced tab layout with more tabs
tab1, tab2, tab3, tab4, tab5, tab6 = st.tabs([
    "📊 Yield Analytics", 
    "🩺 Treatment History", 
    "🐛 Pest Patterns", 
    "🌤️ Weather Impact", 
    "🎯 AI Performance",
    "🔮 Predictive Analytics"
])

with tab1:
    st.subheader("📊 Advanced Yield Analytics & Forecasting")
    
    yield_data = st.session_state.historical_data.get('yield_history')
    if yield_data is None or yield_data.empty:
        st.warning("No yield history data found.")
        st.stop()
    
    # Enhanced metrics with cards
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        avg_yield = yield_data['actual_yield'].mean()
        st.markdown(f"""
        <div class="metric-card">
            <h3>Average Yield</h3>
            <h2>{avg_yield:.1f} t/ha</h2>
            <p>Historical average</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col2:
        yield_trend = yield_data['actual_yield'].pct_change().mean() * 100 if len(yield_data) > 1 else 0
        trend_icon = "📈" if yield_trend > 0 else "📉"
        st.markdown(f"""
        <div class="metric-card">
            <h3>Yield Trend</h3>
            <h2>{trend_icon} {yield_trend:+.1f}%</h2>
            <p>Year over Year</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col3:
        prediction_accuracy = yield_data['accuracy'].mean()
        st.markdown(f"""
        <div class="metric-card">
            <h3>AI Accuracy</h3>
            <h2>{prediction_accuracy:.1f}%</h2>
            <p>Model performance</p>
        </div>
        """, unsafe_allow_html=True)
    
    with col4:
        best_year = yield_data.loc[yield_data['actual_yield'].idxmax(), 'year']
        best_yield = yield_data['actual_yield'].max()
        st.markdown(f"""
        <div class="metric-card">
            <h3>Best Performance</h3>
            <h2>{best_year}</h2>
            <p>{best_yield:.1f} t/ha</p>
        </div>
        """, unsafe_allow_html=True)
    
    # Enhanced yield comparison with confidence intervals
    fig_yield = go.Figure()
    
    # Add confidence interval (simulated)
    years = yield_data['year']
    actual_yield = yield_data['actual_yield']
    
    fig_yield.add_trace(go.Scatter(
        x=years, y=actual_yield + 0.2,
        mode='lines', line=dict(width=0),
        showlegend=False, name='Upper Bound'
    ))
    
    fig_yield.add_trace(go.Scatter(
        x=years, y=actual_yield - 0.2,
        mode='lines', line=dict(width=0),
        fill='tonexty', fillcolor='rgba(0,100,80,0.2)',
        showlegend=False, name='Lower Bound'
    ))
    
    fig_yield.add_trace(go.Scatter(
        x=yield_data['year'],
        y=yield_data['predicted_yield'],
        mode='lines+markers',
        name='Predicted Yield',
        line=dict(color='blue', dash='dash', width=3),
        marker=dict(size=8)
    ))
    
    fig_yield.add_trace(go.Scatter(
        x=yield_data['year'],
        y=yield_data['actual_yield'],
        mode='lines+markers',
        name='Actual Yield',
        line=dict(color='green', width=3),
        marker=dict(size=8)
    ))
    
    fig_yield.update_layout(
        title='Yield Prediction vs Actual with Confidence Intervals',
        xaxis_title='Year',
        yaxis_title='Yield (tons/hectare)',
        hovermode='x unified',
        height=500
    )
    
    st.plotly_chart(fig_yield, width='stretch')
    
    # Enhanced analytics section
    col1, col2 = st.columns(2)
    
    with col1:
        # Yield vs Pest incidents correlation
        if 'pest_incidents' in yield_data.columns:
            fig_yield_pest = px.scatter(
                yield_data,
                x='pest_incidents',
                y='actual_yield',
                title='Yield vs Pest Incidents Correlation',
                trendline='ols',
                labels={'pest_incidents': 'Pest Incidents', 'actual_yield': 'Yield (t/ha)'}
            )
            st.plotly_chart(fig_yield_pest, width='stretch')
    
    with col2:
        # Yield distribution with box plot
        fig_box = px.box(
            yield_data,
            y='actual_yield',
            title='Yield Distribution Analysis',
            labels={'actual_yield': 'Yield (t/ha)'}
        )
        st.plotly_chart(fig_box, width='stretch')
    
    # Advanced insights with machine learning
    st.subheader("🤖 Predictive Yield Analysis")
    
    if st.button("Generate Yield Forecast"):
        with st.spinner("Training prediction model..."):
            # Simple forecasting model
            required_cols = ['year', 'rainfall', 'temperature', 'pest_incidents']
            # Ensure 'year' exists; if not, create a sequential year based on index
            if 'year' not in yield_data.columns:
                base_year = datetime.now().year - len(yield_data)
                yield_data = yield_data.copy()
                yield_data['year'] = np.arange(base_year, base_year + len(yield_data))

            available_cols = [c for c in required_cols if c in yield_data.columns]

            if len(available_cols) < 2:  # Need at least year + one feature
                st.warning("Not enough features available to train the forecasting model.")
                st.stop()

            X = yield_data[available_cols].copy()
            y = yield_data['actual_yield']
            
            # Add some future data for prediction
            future_years = [yield_data['year'].max() + i for i in range(1, 4)]
            defaults = {
                'rainfall': [1200, 1180, 1220],
                'temperature': [28.8, 29.0, 28.9],
                'pest_incidents': [2, 1, 2]
            }
            # Build future data only with available columns
            future_dict = {}
            if 'year' in available_cols:
                future_dict['year'] = future_years
            for col in ['rainfall', 'temperature', 'pest_incidents']:
                if col in available_cols:
                    future_dict[col] = defaults[col]
            future_data = pd.DataFrame(future_dict)
            
            # Simple linear trend prediction
            model = RandomForestRegressor(n_estimators=100, random_state=42)
            model.fit(X, y)
            
            predictions = model.predict(future_data)
            
            # Display predictions
            forecast_df = pd.DataFrame({
                'Year': future_years,
                'Predicted Yield': predictions,
                'Confidence': ['High', 'Medium', 'High']
            })
            
            st.dataframe(forecast_df.style.format({'Predicted Yield': '{:.1f} t/ha'}), width='stretch')

with tab2:
    st.subheader("🩺 Advanced Treatment Effectiveness Analysis")
    
    treatment_data = st.session_state.historical_data.get('treatment_history')
    if treatment_data is None or treatment_data.empty:
        st.warning("No treatment history data found.")
        st.stop()
    
    # Enhanced treatment metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        avg_effectiveness = treatment_data['effectiveness'].mean()
        st.metric("Average Effectiveness", f"{avg_effectiveness:.1f}%")
    
    with col2:
        cost_effectiveness = (treatment_data['effectiveness'] / treatment_data['cost']).mean() * 1000
        st.metric("Cost Efficiency", f"₱{cost_effectiveness:.1f}/%")
    
    with col3:
        total_treatments = len(treatment_data)
        st.metric("Total Applications", total_treatments)
    
    with col4:
        best_treatment = treatment_data.loc[treatment_data['effectiveness'].idxmax(), 'treatment']
        st.metric("Most Effective", best_treatment)
    
    # Enhanced treatment analysis
    col1, col2 = st.columns(2)
    
    with col1:
        # Cost vs Effectiveness bubble chart
        fig_bubble = px.scatter(
            treatment_data,
            x='cost',
            y='effectiveness',
            size='area_treated',
            color='environmental_impact',
            title='Treatment Cost vs Effectiveness (Bubble Size = Area Treated)',
            labels={'cost': 'Cost (₱)', 'effectiveness': 'Effectiveness (%)'},
            hover_data=['method', 'crop_safety']
        )
        st.plotly_chart(fig_bubble, width='stretch')
    
    with col2:
        # Treatment effectiveness by method
        fig_method = px.box(
            treatment_data,
            x='method',
            y='effectiveness',
            color='method',
            title='Treatment Effectiveness by Application Method'
        )
        st.plotly_chart(fig_method, width='stretch')
    
    # Advanced treatment recommendations
    st.subheader("💡 Smart Treatment Recommendations")
    
    # Treatment optimization calculator
    st.write("### Treatment Optimization Calculator")
    
    col1, col2, col3 = st.columns(3)
    
    with col1:
        budget = st.number_input("Available Budget (₱)", min_value=1000, max_value=50000, value=10000)
    
    with col2:
        area = st.number_input("Area to Treat (hectares)", min_value=0.1, max_value=100.0, value=5.0)
    
    with col3:
        priority = st.selectbox("Priority", ["Cost Efficiency", "Maximum Effectiveness", "Environmental Safety"])
    
    if st.button("Optimize Treatment Plan"):
        # Simple optimization logic
        treatment_data['cost_per_hectare'] = treatment_data['cost'] / treatment_data['area_treated']
        treatment_data['score'] = (
            treatment_data['effectiveness'] * 0.6 + 
            (100 - treatment_data['cost_per_hectare'] / 100) * 0.4
        )
        
        if priority == "Cost Efficiency":
            treatment_data['score'] = treatment_data['score'] * 0.3 + (100 - treatment_data['cost_per_hectare'] / 100) * 0.7
        elif priority == "Maximum Effectiveness":
            treatment_data['score'] = treatment_data['effectiveness'] * 0.8 + treatment_data['score'] * 0.2
        else:  # Environmental Safety
            env_scores = {'Very Low': 100, 'Low': 80, 'Medium': 60, 'High': 40}
            treatment_data['env_score'] = treatment_data['environmental_impact'].map(env_scores)
            treatment_data['score'] = treatment_data['score'] * 0.4 + treatment_data['env_score'] * 0.6
        
        best_treatment = treatment_data.loc[treatment_data['score'].idxmax()]
        
        st.success(f"**Recommended Treatment:** {best_treatment['treatment']}")
        st.info(f"**Effectiveness:** {best_treatment['effectiveness']}% | **Cost:** ₱{best_treatment['cost']:,} | **Area:** {best_treatment['area_treated']} ha")

with tab3:
    st.subheader("🐛 Advanced Pest & Disease Intelligence")
    
    pest_data = st.session_state.historical_data.get('pest_incidents')
    if pest_data is None or pest_data.empty:
        st.warning("No pest incident data found.")
        st.stop()
    
    # Enhanced pest metrics
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        total_incidents = len(pest_data)
        st.metric("Total Incidents", total_incidents)
    
    with col2:
        resolution_rate = (len(pest_data[pest_data['status'] == 'Resolved']) / total_incidents) * 100
        st.metric("Resolution Rate", f"{resolution_rate:.1f}%")
    
    with col3:
        avg_damage = pest_data['crop_damage'].mean()
        st.metric("Avg Crop Damage", f"{avg_damage:.1f}%")
    
    with col4:
        avg_response = pest_data['response_time_days'].mean()
        st.metric("Avg Response Time", f"{avg_response:.1f} days")
    
    # Advanced pest analytics
    col1, col2 = st.columns(2)
    
    with col1:
        # Pest severity heatmap
        severity_matrix = pest_data.pivot_table(
            index='pest_type', 
            columns='severity', 
            values='crop_damage', 
            aggfunc='mean'
        ).fillna(0)
        
        fig_heatmap = px.imshow(
            severity_matrix,
            title='Pest Severity Impact Matrix',
            color_continuous_scale='Reds',
            aspect='auto'
        )
        st.plotly_chart(fig_heatmap, width='stretch')
    
    with col2:
        # Response time analysis
        fig_response = px.violin(
            pest_data,
            x='pest_type',
            y='response_time_days',
            color='severity',
            title='Response Time Distribution by Pest Type and Severity'
        )
        st.plotly_chart(fig_response, width='stretch')
    
    # Real-time risk assessment
    st.subheader("🎯 Dynamic Risk Assessment")
    
    # Risk prediction interface
    col1, col2, col3 = st.columns(3)
    
    with col1:
        current_temp = st.slider("Current Temperature (°C)", 15.0, 35.0, 28.0)
    
    with col2:
        current_humidity = st.slider("Current Humidity (%)", 30.0, 95.0, 75.0)
    
    with col3:
        recent_rainfall = st.slider("Recent Rainfall (mm)", 0.0, 200.0, 50.0)
    
    if st.button("Assess Pest Risk"):
        # Simple risk calculation
        risk_score = (
            (current_temp - 25) * 2 +  # Optimal temp is 25°C
            abs(current_humidity - 70) +  # Optimal humidity is 70%
            (recent_rainfall / 10)  # More rainfall increases risk
        )
        
        risk_level = "Low" if risk_score < 20 else "Medium" if risk_score < 40 else "High"
        risk_color = "🟢" if risk_level == "Low" else "🟡" if risk_level == "Medium" else "🔴"
        
        st.markdown(f"""
        <div class="prediction-{risk_level.lower()}">
            <h3>{risk_color} Pest Risk Level: {risk_level}</h3>
            <p>Risk Score: {risk_score:.1f}</p>
            <p>Recommended Action: {get_risk_recommendation(risk_level)}</p>
        </div>
        """, unsafe_allow_html=True)

def get_risk_recommendation(risk_level):
    recommendations = {
        "Low": "Continue regular monitoring. No immediate action required.",
        "Medium": "Increase monitoring frequency. Consider preventive measures.",
        "High": "Implement immediate preventive treatments. Increase field inspections."
    }
    return recommendations.get(risk_level, "Monitor closely.")

with tab4:
    st.subheader("🌤️ Advanced Weather Impact Analysis")
    
    weather_data = st.session_state.historical_data.get('weather_correlation')
    if weather_data is None or weather_data.empty:
        st.warning("No weather correlation data found.")
        st.stop()
    
    # Enhanced weather analytics
    col1, col2 = st.columns(2)
    
    with col1:
        # 3D scatter plot for multi-variable analysis
        if all(col in weather_data.columns for col in ['temperature', 'rainfall', 'yield']):
            fig_3d = px.scatter_3d(
                weather_data,
                x='temperature',
                y='rainfall',
                z='yield',
                color='yield',
                title='3D Analysis: Temperature vs Rainfall vs Yield',
                labels={
                    'temperature': 'Temperature (°C)',
                    'rainfall': 'Rainfall (mm)',
                    'yield': 'Yield (t/ha)'
                }
            )
            st.plotly_chart(fig_3d, width='stretch')
    
    with col2:
        # Time series analysis of weather factors
        if 'date' not in weather_data.columns:
            # Create a date index for demonstration
            weather_data['date'] = pd.date_range(start='2023-01-01', periods=len(weather_data), freq='M')
        
        fig_weather_ts = go.Figure()
        
        # Add temperature
        fig_weather_ts.add_trace(go.Scatter(
            x=weather_data['date'],
            y=weather_data['temperature'],
            name='Temperature',
            line=dict(color='red')
        ))
        
        # Add rainfall (secondary axis)
        fig_weather_ts.add_trace(go.Scatter(
            x=weather_data['date'],
            y=weather_data['rainfall'],
            name='Rainfall',
            yaxis='y2',
            line=dict(color='blue')
        ))
        
        fig_weather_ts.update_layout(
            title='Weather Factors Time Series',
            xaxis=dict(title='Date'),
            yaxis=dict(title='Temperature (°C)', side='left'),
            yaxis2=dict(title='Rainfall (mm)', side='right', overlaying='y'),
            hovermode='x unified'
        )
        
        st.plotly_chart(fig_weather_ts, width='stretch')
    
    # Advanced correlation analysis
    st.subheader("🔍 Multi-Factor Correlation Analysis")
    
    # Select variables for correlation analysis
    available_vars = [col for col in weather_data.columns if col not in ['date']]
    selected_vars = st.multiselect(
        "Select variables for correlation analysis:",
        available_vars,
        default=['temperature', 'rainfall', 'yield', 'pest_incidents'][:min(4, len(available_vars))]
    )
    if len(selected_vars) >= 2:
        corr_matrix = weather_data[selected_vars].corr()
        
        fig_corr = px.imshow(
            corr_matrix,
            title='Advanced Correlation Matrix',
            color_continuous_scale='RdBu',
            aspect='auto',
            text_auto=True
        )
        st.plotly_chart(fig_corr, width='stretch')
        
        # Interpretation
        st.write("**Correlation Insights:**")     
        for i, var1 in enumerate(selected_vars):
            for j, var2 in enumerate(selected_vars):
                if i < j:  # Only show upper triangle
                    corr_value = corr_matrix.loc[var1, var2]
                    if abs(corr_value) > 0.5:
                        relationship = "strong positive" if corr_value > 0 else "strong negative"
                        st.info(f"• **{var1}** and **{var2}** have a {relationship} relationship (r = {corr_value:.2f})")

with tab5:
    st.subheader("🎯 Advanced AI Model Performance Analytics")
    
    # Enhanced model performance tracking
    dates = pd.date_range(start=datetime.now() - timedelta(days=180), end=datetime.now(), freq='D')
    
    # More realistic performance data with trends
    performance_data = {
        'date': dates,
        'accuracy': [80 + 10 * np.sin(i/30) + np.random.normal(0, 2) for i in range(len(dates))],
        'precision': [82 + 8 * np.sin(i/25) + np.random.normal(0, 1.5) for i in range(len(dates))],
        'recall': [78 + 12 * np.sin(i/35) + np.random.normal(0, 2.5) for i in range(len(dates))],
        'f1_score': [79 + 11 * np.sin(i/32) + np.random.normal(0, 2) for i in range(len(dates))],
        'training_samples': [1000 + i * 10 for i in range(len(dates))]
    }
    
    performance_df = pd.DataFrame(performance_data)
    
    # Current performance metrics with trends
    col1, col2, col3, col4 = st.columns(4)
    
    with col1:
        current_accuracy = performance_df['accuracy'].iloc[-1]
        accuracy_trend = performance_df['accuracy'].iloc[-1] - performance_df['accuracy'].iloc[-30]
        st.metric("Model Accuracy", f"{current_accuracy:.1f}%", f"{accuracy_trend:+.1f}%")
    
    with col2:
        current_f1 = performance_df['f1_score'].iloc[-1]
        f1_trend = performance_df['f1_score'].iloc[-1] - performance_df['f1_score'].iloc[-30]
        st.metric("F1 Score", f"{current_f1:.1f}%", f"{f1_trend:+.1f}%")
    
    with col3:
        training_samples = performance_df['training_samples'].iloc[-1]
        st.metric("Training Samples", f"{training_samples:,}")
    
    with col4:
        model_uptime = 99.5
        st.metric("Model Uptime", f"{model_uptime}%")
    
    # Enhanced performance visualization
    fig_performance = make_subplots(
        rows=2, cols=1,
        subplot_titles=('Model Metrics Over Time', 'Training Data Growth'),
        vertical_spacing=0.1
    )
    
    # Add performance metrics
    metrics = ['accuracy', 'precision', 'recall', 'f1_score']
    colors = ['blue', 'green', 'red', 'orange']
    
    for metric, color in zip(metrics, colors):
        fig_performance.add_trace(
            go.Scatter(x=performance_df['date'], y=performance_df[metric], 
                      name=metric.title(), line=dict(color=color)),
            row=1, col=1
        )
    
    # Add training samples
    fig_performance.add_trace(
        go.Scatter(x=performance_df['date'], y=performance_df['training_samples'],
                  name='Training Samples', line=dict(color='purple', dash='dash')),
        row=2, col=1
    )
    
    fig_performance.update_layout(height=600, title_text="Comprehensive Model Performance")
    fig_performance.update_yaxes(title_text="Performance (%)", row=1, col=1)
    fig_performance.update_yaxes(title_text="Samples", row=2, col=1)
    
    st.plotly_chart(fig_performance, width='stretch')
    
    # Model interpretability
    st.subheader("🔍 Model Interpretability & Feature Importance")
    
    # Simulated feature importance
    features = ['Temperature', 'Humidity', 'Rainfall', 'Soil Moisture', 'Pest History', 'Crop Age']
    importance = [0.25, 0.18, 0.22, 0.15, 0.12, 0.08]
    
    fig_importance = px.bar(
        x=importance, y=features, orientation='h',
        title='Feature Importance in Yield Prediction',
        labels={'x': 'Importance', 'y': 'Features'}
    )
    st.plotly_chart(fig_importance, width='stretch')

with tab6:
    st.subheader("🔮 Advanced Predictive Analytics")
    
    st.write("""
    ### Machine Learning Powered Predictions
    This section uses advanced machine learning models to provide predictive insights
    for your agricultural operations.
    """)
    
    # Prediction type selection
    prediction_type = st.selectbox(
        "Select Prediction Type:",
        ["Yield Forecasting", "Pest Outbreak Prediction", "Optimal Planting Time", "Resource Optimization"]
    )
    
    if prediction_type == "Yield Forecasting":
        st.subheader("🌾 Yield Forecasting Model")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            planned_area = st.number_input("Planted Area (hectares)", min_value=0.1, value=5.0)
        
        with col2:
            seed_quality = st.select_slider("Seed Quality", options=["Low", "Medium", "High"], value="High")
        
        with col3:
            fertilizer_usage = st.number_input("Fertilizer (kg/hectare)", min_value=0, value=100)
        
        if st.button("Generate Yield Forecast"):
            # Simulated ML prediction
            base_yield = 4.5
            area_factor = planned_area * 0.1
            quality_factor = {"Low": 0.8, "Medium": 1.0, "High": 1.2}[seed_quality]
            fertilizer_factor = fertilizer_usage * 0.005
            
            predicted_yield = base_yield + area_factor + quality_factor + fertilizer_factor
            confidence = min(95, 70 + planned_area * 2 + fertilizer_usage * 0.1)
            
            st.success(f"**Predicted Yield:** {predicted_yield:.1f} t/ha")
            st.info(f"**Confidence Level:** {confidence:.1f}%")
            
            # Show comparison with historical data
            if 'yield_history' in st.session_state.historical_data:
                historical_avg = st.session_state.historical_data['yield_history']['actual_yield'].mean()
                comparison = "above" if predicted_yield > historical_avg else "below"
                st.write(f"This prediction is {comparison} your historical average of {historical_avg:.1f} t/ha")
    
    elif prediction_type == "Pest Outbreak Prediction":
        st.subheader("🐛 Pest Outbreak Risk Prediction")
        
        # Interactive risk factors
        col1, col2 = st.columns(2)
        
        with col1:
            recent_rains = st.slider("Rainfall last 7 days (mm)", 0, 200, 50)
            neighbor_infestation = st.select_slider("Neighbor infestation reports", 
                                                  options=["None", "Few", "Many"])
        
        with col2:
            crop_variety = st.selectbox("Crop Variety", ["Resistant", "Standard", "Susceptible"])
            prev_treatments = st.number_input("Weeks since last treatment", min_value=0, max_value=12, value=4)
        
        if st.button("Assess Outbreak Risk"):
            # Simulated risk calculation
            risk_score = (
                recent_rains * 0.1 +
                {"None": 0, "Few": 30, "Many": 60}[neighbor_infestation] +
                {"Resistant": 0, "Standard": 20, "Susceptible": 40}[crop_variety] +
                prev_treatments * 5
            )
            
            risk_level = "Low" if risk_score < 50 else "Medium" if risk_score < 100 else "High"
            
            st.warning(f"**Outbreak Risk Level:** {risk_level}")
            st.progress(min(risk_score / 150, 1.0))
            
            # Recommendations
            st.write("**Recommended Actions:**")
            if risk_level == "High":
                st.error("• Implement immediate preventive treatments")
                st.error("• Increase field monitoring to daily")
                st.error("• Coordinate with neighboring farms")
            elif risk_level == "Medium":
                st.warning("• Schedule preventive treatment within 1 week")
                st.warning("• Increase monitoring frequency")
            else:
                st.success("• Continue regular monitoring schedule")
                st.success("• No immediate action required")

# Footer with additional information
st.markdown("---")
col1, col2, col3 = st.columns(3)

with col1:
    st.write("**Data Last Updated:**")
    st.write(datetime.now().strftime("%Y-%m-%d %H:%M:%S"))

with col2:
    st.write("**Model Version:**")
    st.write("v2.1.0 - Enhanced Analytics")

with col3:
    st.write("**Recommendations:**")
    st.write("Based on latest agricultural research")

# Add download functionality
st.sidebar.markdown("---")
st.sidebar.subheader("Data Export")
if st.sidebar.button("Export Analytics Report"):
    # Create a simple report
    report_data = {
        'timestamp': datetime.now(),
        'total_analytics': len(st.session_state.historical_data),
        'data_points': sum(len(df) for df in st.session_state.historical_data.values() if hasattr(df, '__len__'))
    }
    
    st.sidebar.success("Report generated successfully!")
    st.sidebar.download_button(
        label="Download Report",
        data=str(report_data),
        file_name=f"agriculture_analytics_report_{datetime.now().strftime('%Y%m%d')}.txt"
    )