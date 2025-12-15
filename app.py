import pandas as pd
import numpy as np
import joblib 
import streamlit as st

#Load the trained pipeline
model=joblib.load("knn_california_pipeline.pkl")

#page configuration
st.set_page_config(page_title="House Price Prediction",layout="wide")

#Sidebar Layout
with st.sidebar:
    st.image("house.png",width=300)
    st.title("House Price Prediction")
    st.sidebar.write("**Model:** K-Nearest Neighbors (KNN)")
    st.sidebar.write("**Dataset:** California Housing Dataset")
    st.sidebar.write("**Target:** Median house value (in $100,000s)")


    st.sidebar.subheader("Model Performance")
      # Replace these values with your actual evaluation metrics
    st.sidebar.metric(label="R² Score", value="0.73")
    st.sidebar.metric(label="RMSE", value="$58,000")
    st.markdown("""
    This app predicts the **California House Prices** based on various features using a K-Nearest Neighbors model.
    """)
    st.markdown("## About")
    st.markdown("""
    This application utilizes a pre-trained KNN model to estimate house prices in California. 
    Users can input various features of the house, and the model will provide a price prediction.
    """)
#Main page content
st.title("California House Price Prediction")
st.write(
    "Enter housing features below to predict the **median house value**."
    "The prediction is generated using a K-Nearest Neighbors model trained on the California Housing Dataset."
)
#User input section
st.subheader("Input Housing Features")
col1,col2=st.columns(2)
with col1:
    MedInc=st.number_input("Median Income",0.0,15.0,3.0)
    HouseAge=st.number_input("House Age",0.0,60.0,20.0)
    AveRooms=st.number_input("Average Rooms",0.0,20.0,5.0)
    AveBedrms=st.number_input("Average Bedrooms",0.5,5.0,1.0)

with col2:
    population=st.number_input("Population",1.0,50000.0,1000.0)
    AveOccup=st.number_input("Average Occupancy",0.5,10.0,3.0)
    Latitude=st.number_input("Latitude",32.0,42.0,36.0)
    Longitude=st.number_input("Longitude",-125.0,-114.0,-118.0)

    #Prepare input for prediction
    input_data = pd.DataFrame([{
    "MedInc": MedInc,
    "HouseAge": HouseAge,
    "AveRooms": AveRooms,
    "AveBedrms": AveBedrms,
    "Population": population,
    "AveOccup": AveOccup,
    "Latitude": Latitude,
    "Longitude": Longitude
}])

    #Predict button
    if st.button("Predict House Price"):
        prediction=model.predict(input_data)
        st.success(f"The predicted median house value is: ${prediction[0]*100000:,.2f}")

    #Footer
    # st.markdown("---")
    st.markdown("Developed by Bonney Omondi")
    st.caption("End-to-end Machine Learning Deployment using Streamlit") 