import pandas as pd
import streamlit as st
import plotly.express as px
from sklearn.linear_model import LinearRegression
import numpy as np

# Load dataset
data_path = 'C:/Users/HP/MNT/Combined ZO 2015-24(Sheet1).csv'
df = pd.read_csv(data_path, encoding='ISO-8859-1')

# Rename columns
df.rename(columns={
    'Planning plant': 'Region',
    'MaintPlant': 'Substation',
    'Functional Loc.': 'Equipment',
    'Coding': 'Reason',
    'Malfunct. start': 'Malfunction Start',
    'Malfunct.end': 'Malfunction End',
    'Start Malfn (T)': 'Start Malfunction',
    'Malfunction end': 'End Malfunction',
    'Breakdown dur.': 'Breakdown Duration'
}, inplace=True)

# Convert date columns to datetime
date_cols = ['Malfunction Start', 'Malfunction End', 'Start Malfunction', 'End Malfunction']
df[date_cols] = df[date_cols].apply(pd.to_datetime, errors='coerce')

# Drop missing values
df = df.dropna(subset=['Malfunction Start', 'Malfunction End'])

# Sort by malfunction start date
df = df.sort_values(by='Malfunction Start')

# Select first 10 valid regions (excluding 1100 if necessary)
valid_regions = df.groupby('Region').filter(lambda x: len(x) >= 5)['Region'].unique()[:10]
if "1100" in valid_regions:
    valid_regions = [r for r in valid_regions if r != "1100"]
df = df[df['Region'].isin(valid_regions)]

# Compute time between outages in hours
df['Time Between Outages'] = df.groupby(['Region', 'Substation', 'Equipment'])['Malfunction Start'].diff().dt.total_seconds() / 3600

# Streamlit UI
st.set_page_config(layout="wide")

# Centered Title
st.markdown("""
    <div style="text-align: center;">
        <h1 style="color: #1F4E79;">⚡🔌 Substation Outage Prediction and Analysis</h1>
    </div>
""", unsafe_allow_html=True)

# Layout: Filters on the left, results in the center
col1, col2 = st.columns([1, 2])

with col1:
    region = st.selectbox('🌍 Select Region:', options=df['Region'].unique())

    substation_options = df[df['Region'] == region]['Substation'].unique()
    substation = st.selectbox('🏢 Select Substation:', options=substation_options)

    equipment_options = df[(df['Region'] == region) & (df['Substation'] == substation)]['Equipment'].unique()
    equipment = st.selectbox('🛠️ Select Equipment:', options=equipment_options)

# Filter data
filtered_df = df[(df['Region'] == region) & (df['Substation'] == substation) & (df['Equipment'] == equipment)]

# Check if enough data exists
if not filtered_df.empty and filtered_df['Time Between Outages'].notnull().sum() >= 2:
    X = np.arange(len(filtered_df['Time Between Outages'].dropna())).reshape(-1, 1)
    y = filtered_df['Time Between Outages'].dropna().values

    model = LinearRegression()
    model.fit(X, y)
    predicted_next_outage_hours = model.predict([[len(X)]])[0]

    last_outage = filtered_df['Malfunction Start'].max()

    # Ensure next outage is in the future
    if predicted_next_outage_hours < 0:
        predicted_next_outage_hours = filtered_df['Time Between Outages'].mean()

    # Ensure next outage is AFTER the last outage
    predicted_next_outage_time = last_outage + pd.Timedelta(hours=predicted_next_outage_hours)

    # Format both timestamps correctly
    last_outage_str = last_outage.strftime("%Y-%m-%d %H:%M:%S")
    predicted_next_outage_str = predicted_next_outage_time.strftime("%Y-%m-%d %H:%M:%S")

    # Compute average interval
    avg_interval = f"{filtered_df['Time Between Outages'].mean():.2f} hours"
else:
    last_outage_str = "No Data Available"
    avg_interval = "No Data Available"
    predicted_next_outage_str = "No Data Available"

# Display results
with col2:
    st.subheader("📌 Outage Predictions")

    colA, colB, colC = st.columns(3)

    with colA:
        st.markdown("#### ⏳ Last Outage")
        st.write(f"📅 {last_outage_str}")

    with colB:
        st.markdown("#### ⏲️ Interval Between Breakdowns")
        st.write(avg_interval)

    with colC:
        st.markdown("#### 🔮 Predicted Next Outage")
        st.write(f"📅 {predicted_next_outage_str}")

    # Plot outages over time
    if not filtered_df.empty:
        fig = px.line(filtered_df, x='Malfunction Start', y='Breakdown Duration', title='📊 Outage Breakdown Duration Over Time')
        st.plotly_chart(fig)

    # Display filtered data
    st.write("📋 Filtered Data:")
    st.dataframe(filtered_df[['Region', 'Substation', 'Equipment', 'Reason', 'Breakdown Duration']])
