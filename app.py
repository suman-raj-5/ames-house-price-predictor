import streamlit as st
import pandas as pd
import numpy as np
import joblib

# -----------------------------------------------------------------------------
# 1. App Configuration & Premium UI Styling
# -----------------------------------------------------------------------------
st.set_page_config(page_title="Ames House Price Predictor", page_icon="🏠", layout="wide")

# Custom CSS for a dynamic, premium look
st.markdown("""
<style>
    /* Main background gradient */
    .stApp {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
    }
    
    /* Style the main title */
    h1 {
        color: #1E3A8A;
        font-family: 'Inter', sans-serif;
        text-shadow: 1px 1px 2px rgba(0,0,0,0.1);
        text-align: center;
        padding-bottom: 20px;
    }
    
    /* Style the metric boxes */
    [data-testid="stMetricValue"] {
        font-size: 3rem !important;
        color: #059669 !important;
        font-weight: 800 !important;
    }
    [data-testid="stMetricDelta"] {
        font-size: 1.2rem !important;
    }
    
    /* Add a subtle hover effect to containers */
    .css-1r6slb0, .css-12oz5g7 {
        transition: transform 0.3s ease, box-shadow 0.3s ease;
    }
    .css-1r6slb0:hover, .css-12oz5g7:hover {
        transform: translateY(-2px);
        box-shadow: 0 10px 15px -3px rgba(0, 0, 0, 0.1);
    }
</style>
""", unsafe_allow_html=True)

# -----------------------------------------------------------------------------
# 2. Load the Serialized Model
# -----------------------------------------------------------------------------
@st.cache_resource # Cache it so we don't reload the file on every slider click
def load_model():
    return joblib.load('model.pkl')

try:
    model_data = load_model()
    pipeline = model_data['pipeline']
    residual_std = model_data['residual_std']
    expected_features = model_data['features']
except FileNotFoundError:
    st.error("🚨 `model.pkl` not found! Please make sure you have successfully completed Phase 4 to generate the model file.")
    st.stop()

# -----------------------------------------------------------------------------
# 3. Sidebar UI - User Inputs
# -----------------------------------------------------------------------------
st.sidebar.image("https://images.unsplash.com/photo-1518780664697-55e3ad937233?ixlib=rb-4.0.3&auto=format&fit=crop&w=800&q=80", use_column_width=True)
st.sidebar.title("🏠 Property Details")
st.sidebar.markdown("Adjust the sliders and dropdowns below to instantly predict the sale price of a home.")

# Feature Definitions
quality_options = ['Po', 'Fa', 'TA', 'Gd', 'Ex']
neighborhoods = ['NAmes', 'CollgCr', 'OldTown', 'Edwards', 'Somerst', 'NridgHt', 'Gilbert', 'Sawyer', 'NWAmes', 'SawyerW', 'Mitchel', 'BrkSide', 'Crawfor', 'IDOTRR', 'Timber', 'NoRidge', 'StoneBr', 'SWISU', 'ClearCr', 'MeadowV', 'BrDale', 'Blmngtn', 'Veenker', 'NPkVill', 'Blueste', 'Greens']
house_styles = ['1Story', '2Story', '1.5Fin', 'SLvl', 'SFoyer', '1.5Unf', '2.5Unf', '2.5Fin']
bldg_types = ['1Fam', 'TwnhsE', 'Duplex', 'Twnhs', '2fmCon']

# Input Widgets
with st.sidebar.expander("🏗️ Core Metrics", expanded=True):
    gr_liv_area = st.slider("Above Ground Living Area (sq ft)", 300, 5000, 1500)
    first_flr_sf = st.slider("1st Floor Square Feet", 300, 4000, 1000)
    total_bsmt_sf = st.slider("Total Basement Square Feet", 0, 4000, 1000)
    garage_cars = st.slider("Garage Capacity (Cars)", 0, 5, 2)
    year_built = st.slider("Year Built", 1870, 2010, 1990)

with st.sidebar.expander("⭐ Quality Ratings", expanded=True):
    st.markdown("*Scale: Po (Poor) -> Ex (Excellent)*")
    overall_qual = st.slider("Overall Material & Finish Quality", 1, 10, 6)
    exter_qual = st.selectbox("Exterior Quality", quality_options, index=2)
    kitchen_qual = st.selectbox("Kitchen Quality", quality_options, index=2)
    bsmt_qual = st.selectbox("Basement Height/Quality", quality_options, index=2)

with st.sidebar.expander("📍 Location & Style", expanded=True):
    neighborhood = st.selectbox("Neighborhood", neighborhoods, index=0)
    house_style = st.selectbox("House Style", house_styles, index=0)
    bldg_type = st.selectbox("Building Type", bldg_types, index=0)

# -----------------------------------------------------------------------------
# 4. Prediction Logic
# -----------------------------------------------------------------------------
# Pack inputs into a 1-row DataFrame exactly matching training data
input_dict = {
    'Overall Qual': [overall_qual],
    'Gr Liv Area': [gr_liv_area],
    'Garage Cars': [garage_cars],
    'Total Bsmt SF': [total_bsmt_sf],
    '1st Flr SF': [first_flr_sf],
    'Year Built': [year_built],
    'Exter Qual': [exter_qual],
    'Kitchen Qual': [kitchen_qual],
    'Bsmt Qual': [bsmt_qual],
    'Neighborhood': [neighborhood],
    'House Style': [house_style],
    'Bldg Type': [bldg_type]
}
input_df = pd.DataFrame(input_dict)

# The model predicts LOG sale price
predicted_log_price = pipeline.predict(input_df)[0]

# Exponentiate to get back to dollars
predicted_price = np.expm1(predicted_log_price)

# Calculate 90% Prediction Interval (using Z-score of 1.645 for 90%)
# Lower bound: exp(log_price - 1.645 * std)
# Upper bound: exp(log_price + 1.645 * std)
z_score = 1.645
lower_bound_log = predicted_log_price - (z_score * residual_std)
upper_bound_log = predicted_log_price + (z_score * residual_std)

lower_bound_price = np.expm1(lower_bound_log)
upper_bound_price = np.expm1(upper_bound_log)

# -----------------------------------------------------------------------------
# 5. Main Dashboard Display
# -----------------------------------------------------------------------------
st.title("Ames House Price Predictor")
st.markdown("This machine learning model utilizes Ridge Regression and Scikit-learn Pipelines to instantly estimate house values based on your inputs in the sidebar.")

st.divider()

col1, col2, col3 = st.columns([1, 2, 1])

with col2:
    st.markdown("<h3 style='text-align: center; color: #4B5563;'>Estimated Sale Price</h3>", unsafe_allow_html=True)
    
    # We display the +/- range as the delta
    interval_range = upper_bound_price - predicted_price
    
    st.metric(
        label="", 
        value=f"${predicted_price:,.0f}", 
        delta=f"± ${interval_range:,.0f} (90% Interval)",
        delta_color="off"
    )

st.divider()

st.markdown("### 📊 Model Confidence Bounds")
st.markdown(f"Based on the historical variance of our model, we are **90% confident** that a house with these specific features will sell between **${lower_bound_price:,.0f}** and **${upper_bound_price:,.0f}**.")

# Visualize the interval
st.progress(0.5) # Just a static visual indicator representing the mean
colA, colB, colC = st.columns(3)
colA.caption(f"📉 Lower Bound: ${lower_bound_price:,.0f}")
colB.caption("<div style='text-align: center;'>🎯 Predicted Mean</div>", unsafe_allow_html=True)
colC.caption(f"<div style='text-align: right;'>📈 Upper Bound: ${upper_bound_price:,.0f}</div>", unsafe_allow_html=True)
