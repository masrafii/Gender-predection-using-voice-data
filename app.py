import streamlit as st
import pickle
import pandas as pd

# Load the model
filename = './voice_model.pickle'
try:
    with st.spinner('Loading model...'):
        loaded_model = pickle.load(open(filename, 'rb'))
except Exception as e:
    st.error(f"Error loading model: {e}")

# Feature names (as in training data)
feature_names = ['sd', 'median', 'Q25', 'Q75', 'IQR', 'skew', 'sp.ent', 'mode', 'centroid', 'meanfun', 'minfun', 
                 'maxfun', 'mindom', 'maxdom', 'modindx']

# Streamlit app structure
st.title("Voice Gender Prediction")

# Input fields for features using the sidebar
input_data = {}
with st.sidebar:
    for feature in feature_names:
        input_data[feature] = st.number_input(f"Enter {feature}", value=0.0, format="%.2f")

# Create a prediction button
if st.button("Predict"):
    try:
        # Get values in the correct order
        input_values = [input_data[feature] for feature in feature_names]

        # Create DataFrame with matching column names
        input_df = pd.DataFrame([input_values], columns=feature_names)

        # Prediction
        prediction = loaded_model.predict(input_df)[0]

        # Display result
        if prediction == 1:
            st.success("Predicted Gender: Male")
        else:
            st.success("Predicted Gender: Female")
    except Exception as e:
        st.error(f"Error during prediction: {e}")