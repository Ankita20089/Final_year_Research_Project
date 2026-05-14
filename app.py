import streamlit as st  # type: ignore
import pandas as pd
import matplotlib.pyplot as plt  # type: ignore
import leafmap.foliumap as leafmap  # type: ignore
import plotly.express as px  # type: ignore
from fpdf import FPDF
from geopy.geocoders import Nominatim
import ee
from sklearn.ensemble import RandomForestRegressor

# ---------------------------------------------------
# EARTH ENGINE INITIALIZATION
# ---------------------------------------------------

ee.Initialize(project='tree-monitor-project-494706')

# ---------------------------------------------------
# PAGE CONFIG
# ---------------------------------------------------

st.set_page_config(
    page_title="Silvanus",
    page_icon="🌳",
    layout="wide"
)

# ---------------------------------------------------
# CUSTOM CSS
# ---------------------------------------------------

st.markdown("""
<style>

/* MAIN APP BACKGROUND */
.stApp {
    background: linear-gradient(to bottom right, #f4fbe8, #dff6e4);
    color: #1b4332;
    font-family: 'Segoe UI', sans-serif;
}

/* SIDEBAR */
[data-testid="stSidebar"] {
    background-color: #cdeac0;
}

/* METRIC CARDS */
div[data-testid="metric-container"] {
    background-color: #ffffff;
    border: 2px solid #95d5b2;
    padding: 15px;
    border-radius: 18px;
    box-shadow: 2px 2px 10px rgba(0,0,0,0.08);
}

/* METRIC LABELS */
div[data-testid="metric-container"] label {
    color: #2d6a4f !important;
    font-size: 18px !important;
    font-weight: 600;
}

/* METRIC VALUES */
div[data-testid="metric-container"] div {
    color: #1b4332 !important;
    font-size: 28px !important;
    font-weight: bold;
}

/* MAIN TITLE */
h1 {
    color: #2d6a4f;
    text-align: center;
    font-weight: 800;
}

/* SUBHEADINGS */
h2 {
    color: #40916c;
    border-left: 6px solid #74c69d;
    padding-left: 10px;
}

/* SMALL HEADINGS */
h3 {
    color: #588157;
}

/* NORMAL TEXT */
p, li {
    color: #344e41;
    font-size: 16px;
}

/* BUTTONS */
.stButton>button {
    background-color: #74c69d;
    color: white;
    border-radius: 12px;
    border: none;
    padding: 10px 20px;
    font-weight: bold;
}

.stButton>button:hover {
    background-color: #40916c;
    color: white;
}

</style>
""", unsafe_allow_html=True)

# ---------------------------------------------------
# HEADER
# ---------------------------------------------------

st.title("🌳 SILVANUS")

st.subheader("Geospatial AI Framework for Tree Health Monitoring")

st.markdown("""
### 🌍 Motto
*"Using Satellite Intelligence to Protect Nature."*

Silvanus uses Satellite Imagery, NDVI Analysis,
and Artificial Intelligence to monitor vegetation health,
detect stress zones, and forecast future greenery trends.
""")

st.info("🌱 'The Earth is what we all have in common.' – Wendell Berry")

# ---------------------------------------------------
# SIDEBAR
# ---------------------------------------------------

st.sidebar.title("📌 Controls")

selected_year = st.sidebar.selectbox(
    "Select Year",
    [2021, 2022, 2023, 2024, 2025]
)

st.sidebar.subheader("📍 Custom Location")

latitude = st.sidebar.number_input(
    "Latitude",
    value=18.5204
)

longitude = st.sidebar.number_input(
    "Longitude",
    value=73.8567
)

# ---------------------------------------------------
# REVERSE GEOCODING
# ---------------------------------------------------

geolocator = Nominatim(user_agent="silvanus_app")

try:
    location = geolocator.reverse((latitude, longitude))

    if location:
        detected_address = location.address
    else:
        detected_address = "Unknown Location"

except:
    detected_address = "Unknown Location"

# ---------------------------------------------------
# DYNAMIC NDVI FUNCTION
# ---------------------------------------------------

@st.cache_data
def get_dynamic_ndvi(lat, lon):

    roi = ee.Geometry.Point([lon, lat]).buffer(10000)

    collection = (
        ee.ImageCollection("COPERNICUS/S2_SR_HARMONIZED")
        .filterBounds(roi)
        .filterDate('2021-01-01', '2025-12-31')
        .filter(ee.Filter.lt('CLOUDY_PIXEL_PERCENTAGE', 40))
    )

    # NDVI Function
    def add_ndvi(image):

        ndvi = image.normalizedDifference(
            ['B8', 'B4']
        ).rename('NDVI')

        return image.addBands(ndvi)

    collection = collection.map(add_ndvi)

    data = []

    years = range(2021, 2026)
    months = range(1, 13)

    for year in years:

        for month in months:

            try:

                start = ee.Date.fromYMD(year, month, 1)
                end = start.advance(1, 'month')

                monthly = collection.filterDate(start, end)

                mean_image = monthly.select('NDVI').mean()

                stats = mean_image.reduceRegion(
                    reducer=ee.Reducer.mean(),
                    geometry=roi,
                    scale=10,
                    bestEffort=True
                )

                ndvi_value = stats.get('NDVI')

                if ndvi_value is not None:

                    ndvi = ndvi_value.getInfo()

                    if ndvi is not None:

                        data.append({
                            'Year': year,
                            'Month': month,
                            'NDVI': ndvi
                        })

            except:
                pass

    df = pd.DataFrame(data)

    # Safety Check
    if df.empty:

        st.error("❌ No satellite data found for this location.")

        st.stop()

    return df

# ---------------------------------------------------
# LOAD DATA
# ---------------------------------------------------

with st.spinner("🛰️ Fetching Satellite Data..."):

    df = get_dynamic_ndvi(
        latitude,
        longitude
    )

# ---------------------------------------------------
# METRICS
# ---------------------------------------------------

metric1, metric2, metric3 = st.columns(3)

metric1.metric(
    "🌳 Avg NDVI",
    round(df['NDVI'].mean(), 2)
)

metric2.metric(
    "📍 Monitoring Area",
    detected_address[:30] + "..."
)

metric3.metric(
    "🤖 AI Status",
    "Active"
)

# ---------------------------------------------------
# FILTER DATA
# ---------------------------------------------------

filtered_df = df[df['Year'] == selected_year]

# ---------------------------------------------------
# MAIN DASHBOARD
# ---------------------------------------------------

col1, col2 = st.columns([1, 1])

# ---------------------------------------------------
# MAP
# ---------------------------------------------------

with col1:

    st.subheader("🛰️ Real-Time NDVI Satellite Map")

    m = leafmap.Map(
        center=[latitude, longitude],
        zoom=10
    )

    m.add_basemap("SATELLITE")

    m.add_marker(
        location=[latitude, longitude],
        popup=detected_address
    )

    st.markdown("""
    ### 🌈 NDVI Color Interpretation

    - 🟥 Red → Low Vegetation  
    - 🟨 Yellow → Moderate Vegetation  
    - 🟩 Green → Healthy Vegetation  
    """)

    m.to_streamlit(height=500)

# ---------------------------------------------------
# NDVI GRAPH
# ---------------------------------------------------

with col2:

    st.subheader("📈 NDVI Trend Analysis")

    fig = px.line(
        filtered_df,
        x='Month',
        y='NDVI',
        markers=True,
        title=f"NDVI Trend - {selected_year}"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

# ---------------------------------------------------
# AI PREDICTION
# ---------------------------------------------------

st.subheader("🤖 AI Vegetation Prediction")

try:

    df['Time'] = range(len(df))

    X = df[['Time']]
    y = df['NDVI']

    model = RandomForestRegressor()

    model.fit(X, y)

    future = pd.DataFrame({
        'Time': range(len(df), len(df) + 12)
    })

    predictions = model.predict(future)

    pred_df = pd.DataFrame({
        'Future_Month': range(1, 13),
        'Predicted_NDVI': predictions
    })

    pred_fig = px.line(
        pred_df,
        x='Future_Month',
        y='Predicted_NDVI',
        markers=True,
        title="Future NDVI Prediction"
    )

    st.plotly_chart(
        pred_fig,
        use_container_width=True
    )

except:
    st.warning("Prediction model unavailable.")

# ---------------------------------------------------
# CSV DATA
# ---------------------------------------------------

st.subheader("📊 NDVI CSV Dataset")

st.dataframe(filtered_df)

csv = filtered_df.to_csv(index=False)

st.download_button(
    label="⬇️ Download NDVI CSV",
    data=csv,
    file_name='ndvi_data.csv',
    mime='text/csv'
)

# ---------------------------------------------------
# PDF REPORT
# ---------------------------------------------------

def create_pdf():

    pdf = FPDF()

    pdf.add_page()

    pdf.set_font("Arial", size=16)

    pdf.cell(
        200,
        10,
        txt="Silvanus NDVI Report",
        ln=True
    )

    pdf.set_font("Arial", size=12)

    pdf.multi_cell(
        0,
        10,
        txt=f"""
Average NDVI: {df['NDVI'].mean():.2f}

Location:
{detected_address}

Project:
Silvanus - AI Tree Health Monitoring

This report summarizes vegetation health
using satellite imagery and AI prediction.
"""
    )

    pdf.output("Silvanus_Report.pdf")

if st.button("📄 Generate PDF Report"):

    create_pdf()

    with open("Silvanus_Report.pdf", "rb") as f:

        st.download_button(
            "⬇️ Download PDF",
            f,
            file_name="Silvanus_Report.pdf"
        )

# ---------------------------------------------------
# STRESS ZONE DETECTION
# ---------------------------------------------------

st.subheader("🚨 Forest Stress Zone Analysis")

latest_ndvi = df['NDVI'].mean()

if latest_ndvi > 0.6:

    st.success("🌳 Forest Region is Healthy")

elif latest_ndvi > 0.3:

    st.warning("🌿 Moderate Vegetation Health")

else:

    st.error("🚨 Stress Zone Detected")

# ---------------------------------------------------
# NDVI EXPLANATION
# ---------------------------------------------------

st.subheader("🧠 What is NDVI?")

st.markdown("""
NDVI (Normalized Difference Vegetation Index)
measures vegetation health using satellite imagery.

- High NDVI → Healthy Trees 🌳
- Medium NDVI → Moderate Vegetation 🌿
- Low NDVI → Dry/Unhealthy Area 🍂

NDVI Formula:

(NIR - RED) / (NIR + RED)
""")

# ---------------------------------------------------
# FOOTER
# ---------------------------------------------------

st.markdown("---")

st.success("""
✅ Silvanus combines Remote Sensing,
Artificial Intelligence, and Environmental Analytics
to monitor forest health in real time.
""")