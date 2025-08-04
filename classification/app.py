import streamlit as st
import pickle
import numpy as np
import pandas as pd
import seaborn as sns
from sklearn.preprocessing import StandardScaler,LabelEncoder
from sklearn.tree import DecisionTreeClassifier
import os

os.chdir("C://Users/ponti/Videos/Data-Science/classification")

# Load the trained model
model = pickle.load(open("C:/Users/ponti/Videos/Data-Science/classification/model.pkl", "rb"))
enc1 = pickle.load(open("C:/Users/ponti/Videos/Data-Science/classification/enc1.pkl", "rb"))
enc2 = pickle.load(open("C:/Users/ponti/Videos/Data-Science/classification/enc2.pkl", "rb"))
enc3 = pickle.load(open("C:/Users/ponti/Videos/Data-Science/classification/enc3.pkl", "rb"))
#enc4 = pickle.load(open("C:/Users/ponti/Videos/Data-Science/classification/enc4.pkl", "rb"))
sc_s = pickle.load(open("C:/Users/ponti/Videos/Data-Science/classification/sc_s.pkl", "rb"))

# If you used a scaler, load it as well
# scaler = pickle.load(open("scaler.pkl", "rb"))

st.title("🌤️ Weather Type Prediction")
st.write("Enter the current weather values to predict the Weather Type:")

# Input fields for all features
temperature = st.number_input("Temperature (°C)", step=0.1)
humidity = st.number_input("Humidity (%)", step=0.1)
wind_speed = st.number_input("Wind Speed (km/h)", step=0.1)
pressure = st.number_input("Atmospheric Pressure (hPa)", step=0.1)
visibility = st.number_input("Visibility (km)", step=0.1)
Precipitation = st.slider("Enter the Precipition value", 0, 110, 55)
Cloud_Cover = st.selectbox("Enter the Cloud Cover", ['partly cloudy', 'clear', 'overcast', 'cloudy'])
UV_Index = st.slider("Enter the UV Indecx value", 0, 15, 55)
Season = st.selectbox("Enter the Season", ['Automn', 'Spring', 'Summer', 'Winter'])
Location = st.selectbox("Enter the Location", ['coastal', 'inland', 'mountain'])


# Predict button
if st.button("Predict Weather Type"):
    column_names = ['Temperature', 'Humidity', 'Wind Speed', 'Precipitation (%)',
       'Cloud Cover', 'Atmospheric Pressure', 'UV Index', 'Season',
       'Visibility (km)', 'Location']
    input_data = [[temperature, humidity, wind_speed,Precipitation,Cloud_Cover, pressure,UV_Index,Season, visibility,Location]]
    new_df = pd.DataFrame(input_data,columns=column_names)
    st.write(new_df)
    new_df["Cloud Cover"]=enc1.transform(new_df[["Cloud Cover"]])
    new_df["Season"]=enc2.transform(new_df[["Season"]])
    new_df["Location"]=enc3.transform(new_df[["Location"]])
   # new_df_Scaled=sc_s.transform(input_data)
   #new_df["Weather Type"]=enc4.fit_transform(new_df[["Weather Type"]])
    # If scaling was used during training
    # input_data = scaler.transform(input_data)


    prediction = model.predict(new_df)
    st.success(f"🌦️ Predicted Weather Type: **{prediction[0]}**")