import streamlit as st
import requests


# ==========================================
# Page Configuration
# ==========================================

st.set_page_config(
    page_title="Vehicle Environmental Risk Prediction",
    page_icon="🚗",
    layout="wide"
)


# ==========================================
# Title
# ==========================================

st.title("🚗 Vehicle Environmental Risk Prediction System")

st.write(
    "Enter a vehicle number to predict its environmental risk."
)


# ==========================================
# Vehicle Number Input
# ==========================================

vehicle_number = st.text_input(
    "Enter Vehicle Number",
    placeholder="TN01AB1234"
)


# ==========================================
# Prediction
# ==========================================

if st.button("Predict Risk"):

    if not vehicle_number:

        st.warning("Please enter a vehicle number.")

    else:

        try:

            # Send request to FastAPI
            response = requests.post(
                "http://127.0.0.1:8000/predict",
                json={
                    "vehicle_number": vehicle_number
                }
            )


            # Vehicle not found
            if response.status_code == 404:

                st.error("Vehicle Number Not Found")


            # Successful prediction
            elif response.status_code == 200:

                result = response.json()

                st.success("Prediction Completed Successfully!")

                st.subheader("Vehicle Details")

                col1, col2 = st.columns(2)

                with col1:

                    st.write(
                        f"**Vehicle Number:** "
                        f"{result['vehicle_number']}"
                    )

                    st.write(
                        f"**Manufacturer:** "
                        f"{result['manufacturer']}"
                    )

                    st.write(
                        f"**Model:** "
                        f"{result['model']}"
                    )


                with col2:

                    st.write(
                        f"**Vehicle Type:** "
                        f"{result['vehicle_type']}"
                    )

                    st.write(
                        f"**Fuel Type:** "
                        f"{result['fuel_type']}"
                    )

                    st.write(
                        f"**Risk Level:** "
                        f"{result['risk_level']}"
                    )


            else:

                st.error(
                    f"API Error: {response.status_code}"
                )


        except requests.exceptions.ConnectionError:

            st.error(
                "Could not connect to FastAPI. "
                "Please make sure the API is running."
            )