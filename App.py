import streamlit as st
import pandas as pd
import numpy as np
import time
import joblib
import pickle

# Page configuration
st.set_page_config(
    page_title="Activity Prediction App",
    page_icon="🏃",
    layout="wide"
)

# Title and description
st.title("Human Activity Recognition")
st.markdown("Predict activities using sensor data from the UCI HAR Dataset")

# Sidebar for model selection and settings
st.sidebar.header("⚙️ Settings")

# Model selection
model_choice = st.sidebar.selectbox(
    "Select Model",
    ["Random Forest", "Logistic Regression"]
)

# Activity labels mapping
ACTIVITY_LABELS = {
    1: "WALKING",
    2: "WALKING_UPSTAIRS",
    3: "WALKING_DOWNSTAIRS",
    4: "SITTING",
    5: "STANDING",
    6: "LAYING"
}


# Load models and preprocessors
@st.cache_resource
def load_models():
    try:
        # Try pickle first (for compatibility with example)
        try:
            with open('rf_model.pkl', 'rb') as f:
                rf_model = pickle.load(f)
            with open('log_model.pkl', 'rb') as f:
                lr_model = pickle.load(f)
            with open('scaler.pkl', 'rb') as f:
                scaler = pickle.load(f)
            with open('pca.pkl', 'rb') as f:
                pca = pickle.load(f)
        except:
            # Fall back to joblib with your file names
            rf_model = joblib.load('rf_model.pkl')
            lr_model = joblib.load('log_model.pkl')
            scaler = joblib.load('scaler.pkl')
            pca = joblib.load('pca.pkl')

        st.sidebar.success("✅ Models loaded successfully!")
        return rf_model, lr_model, scaler, pca
    except Exception as e:
        st.sidebar.error(f"❌ Error loading models: {str(e)}")
        st.sidebar.info("""
        Required files:
        - rf_model.pkl (or random_forest_model.pkl)
        - log_model.pkl (or logistic_regression_model.pkl)  
        - scaler.pkl
        - pca.pkl
        """)
        return None, None, None, None


rf_model, lr_model, scaler, pca = load_models()

# Select current model
if rf_model is not None and lr_model is not None:
    current_model = rf_model if model_choice == "Random Forest" else lr_model

    # Display model info
    st.sidebar.markdown("---")
    st.sidebar.subheader("📊 Model Info")
    if model_choice == "Random Forest":
        st.sidebar.write(f"**Estimators:** {rf_model.n_estimators}")
        if hasattr(rf_model, 'min_samples_split'):
            st.sidebar.write(f"**Min Samples Split:** {rf_model.min_samples_split}")
    else:
        st.sidebar.write(f"**Max Iterations:** {lr_model.max_iter}")
        if hasattr(lr_model, 'solver'):
            st.sidebar.write(f"**Solver:** {lr_model.solver}")

    if pca is not None:
        st.sidebar.write(f"**PCA Components:** {pca.n_components_}")

# Input method selection
st.sidebar.markdown("---")
st.sidebar.header("📥 Input Method")
input_method = st.sidebar.radio(
    "Choose input method:",
    ["Upload CSV", "Simulated Sensor Data", "Manual Sliders"]
)


# Prediction function
def predict_activity(X_input):
    """Make predictions with the current model"""
    if scaler is not None and pca is not None:
        X_scaled = scaler.transform(X_input)
        X_pca = pca.transform(X_scaled)
        predictions = current_model.predict(X_pca)
        pred_proba = current_model.predict_proba(X_pca)
        return predictions, pred_proba
    else:
        # Fallback if no PCA
        predictions = current_model.predict(X_input)
        pred_proba = current_model.predict_proba(X_input)
        return predictions, pred_proba


# Main content area
if rf_model is None or lr_model is None or scaler is None:
    st.error("Models not loaded. Make sure all model files are in the correct location.")
    st.info("""
    Please run your training script (HARproject.py) first to generate the model files.
    Required files:
    1. rf_model.pkl
    2. log_model.pkl
    3. scaler.pkl
    4. pca.pkl
    """)
else:
    col1, col2 = st.columns([2, 1])

    with col1:
        st.header(f"📤 Input: {input_method}")

        if input_method == "Upload CSV":
            st.markdown("""
            Upload your test data file with 561 features

            **Expected format:**
            - 561 columns sensor features
            - Each row = one sample
            - Space or comma separated
            """)

            uploaded_file = st.file_uploader(
                "Choose a file",
                type=["csv", "txt", "data"],
                help="Upload files like X_test.txt from UCI HAR Dataset"
            )

            if uploaded_file is not None:
                try:
                    # Read the file - UCI HAR format
                    try:
                        uploaded_file.seek(0)
                        df = pd.read_csv(uploaded_file, delim_whitespace=True, header=None)
                    except:
                        try:
                            uploaded_file.seek(0)
                            df = pd.read_csv(uploaded_file, header=None)
                        except:
                            uploaded_file.seek(0)
                            df = pd.read_csv(uploaded_file, sep='\t', header=None)

                    st.success(f"✅ File uploaded successfully! Shape: {df.shape}")

                    st.subheader("📋 Data Preview")
                    st.dataframe(df.head(10), use_container_width=True)

                    if st.button("🔮 Predict Activities", type="primary", use_container_width=True):
                        with st.spinner("Making predictions..."):
                            if df.shape[1] == 561:
                                X = df.values

                                # Make predictions
                                predictions, pred_proba = predict_activity(X)

                                # Create results dataframe
                                results_df = pd.DataFrame({
                                    'Sample_ID': range(1, len(predictions) + 1),
                                    'Predicted_Activity': [ACTIVITY_LABELS[p + 1] for p in predictions],
                                    'Confidence (%)': [f"{max(proba) * 100:.2f}" for proba in pred_proba]
                                })

                                # Add probability for each activity
                                for i in range(1, 7):  # 6 activities
                                    activity_name = ACTIVITY_LABELS[i]
                                    results_df[f'Prob_{activity_name} (%)'] = [
                                        f"{proba[i - 1] * 100:.2f}" for proba in pred_proba]

                                st.success("✅ Predictions Complete!")
                                st.subheader("📊 Results")
                                st.dataframe(results_df, use_container_width=True, height=400)

                                st.subheader("📈 Summary")
                                col_s1, col_s2, col_s3 = st.columns(3)

                                with col_s1:
                                    st.metric("Total Samples", len(predictions))

                                with col_s2:
                                    avg_confidence = np.mean([max(proba) for proba in pred_proba]) * 100
                                    st.metric("Avg Confidence", f"{avg_confidence:.2f}%")

                                with col_s3:
                                    most_common = results_df['Predicted_Activity'].mode()[0]
                                    st.metric("Most Common", most_common)

                                st.subheader("📊 Activity Distribution")
                                activity_counts = results_df['Predicted_Activity'].value_counts()
                                st.bar_chart(activity_counts)

                                # Download button
                                csv = results_df.to_csv(index=False)
                                st.download_button(
                                    "📥 Download Results",
                                    csv,
                                    "predictions.csv",
                                    "text/csv",
                                    type="primary",
                                    use_container_width=True
                                )
                            else:
                                st.error(f"❌ Expected 561 features, got {df.shape[1]} columns")
                except Exception as e:
                    st.error(f"❌ Error reading file: {str(e)}")
                    st.info("Make sure file has 561 columns separated by whitespace")

        elif input_method == "Simulated Sensor Data":
            st.markdown("Test with simulated sensor data")

            col_sim1, col_sim2, col_sim3 = st.columns(3)
            with col_sim1:
                num_samples = st.number_input("Number of samples", 1, 100, 10)

            with col_sim2:
                update_speed = st.slider("Update speed (seconds)", 0.1, 2.0, 0.5)

            with col_sim3:
                activity_sim = st.selectbox(
                    "Simulate activity",
                    list(ACTIVITY_LABELS.values())
                )

            if st.button("▶️ Start Simulation", type="primary", use_container_width=True):
                st.subheader("🔄 Real-time Predictions")

                result_placeholder = st.empty()
                metrics_placeholder = st.empty()
                progress_bar = st.progress(0)

                predictions_list = []

                for i in range(num_samples):
                    # Generate simulated data (561 features)
                    simulated_data = np.random.randn(1, 561) * 0.5

                    # Add realistic patterns for each activity
                    if activity_sim == "WALKING":
                        simulated_data[:, :3] += np.array([0.05, -0.2, -0.9])
                        simulated_data[:, 3:6] += 0.3
                    elif activity_sim == "WALKING_UPSTAIRS":
                        simulated_data[:, :3] += np.array([0.1, -0.15, -0.85])
                        simulated_data[:, 3:6] += 0.4
                    elif activity_sim == "WALKING_DOWNSTAIRS":
                        simulated_data[:, :3] += np.array([0.08, -0.25, -0.95])
                        simulated_data[:, 3:6] += 0.35
                    elif activity_sim == "SITTING":
                        simulated_data[:, :3] += np.array([0, 0, -0.98])
                        simulated_data[:, 3:6] *= 0.1
                    elif activity_sim == "STANDING":
                        simulated_data[:, :3] += np.array([0, 0, -0.97])
                        simulated_data[:, 3:6] *= 0.15
                    elif activity_sim == "LAYING":
                        simulated_data[:, :3] += np.array([0, -0.98, 0])
                        simulated_data[:, 3:6] *= 0.05

                    # Make prediction
                    predictions, pred_proba = predict_activity(simulated_data)
                    confidence = max(pred_proba[0]) * 100
                    predicted_activity = ACTIVITY_LABELS[predictions[0] + 1]

                    predictions_list.append({
                        'Sample': i + 1,
                        'Predicted': predicted_activity,
                        'Confidence': f"{confidence:.2f}%",
                        'Match': '✓' if predicted_activity == activity_sim else '✗'
                    })

                    with result_placeholder.container():
                        df_results = pd.DataFrame(predictions_list)
                        st.dataframe(df_results, use_container_width=True)

                    with metrics_placeholder.container():
                        col_m1, col_m2, col_m3 = st.columns(3)
                        with col_m1:
                            st.metric("Sample", f"{i + 1}/{num_samples}")
                        with col_m2:
                            st.metric("Latest", predicted_activity)
                        with col_m3:
                            accuracy = sum([1 for p in predictions_list if p['Match'] == '✓']) / len(
                                predictions_list) * 100
                            st.metric("Accuracy", f"{accuracy:.1f}%")

                    progress_bar.progress((i + 1) / num_samples)
                    time.sleep(update_speed)

                st.success("✅ Simulation Complete")

                st.subheader("📊 Final Stats")
                accuracy = sum([1 for p in predictions_list if p['Match'] == '✓']) / len(predictions_list) * 100
                st.info(f"**Accuracy:** {accuracy:.2f}% (predictions matching target activity)")

        else:  # Manual Sliders
            st.markdown("Adjust sensor features to see predictions")

            st.info("These sliders control the first 12 features. Remaining features are set to zero.")

            st.subheader("📊 Body Accelerometer")
            col_acc1, col_acc2, col_acc3 = st.columns(3)

            with col_acc1:
                acc_x_mean = st.slider("Mean Body Acc X", -1.0, 1.0, 0.0, 0.01, key="acc_x_mean")
                acc_x_std = st.slider("Std Body Acc X", -1.0, 1.0, 0.0, 0.01, key="acc_x_std")

            with col_acc2:
                acc_y_mean = st.slider("Mean Body Acc Y", -1.0, 1.0, 0.0, 0.01, key="acc_y_mean")
                acc_y_std = st.slider("Std Body Acc Y", -1.0, 1.0, 0.0, 0.01, key="acc_y_std")

            with col_acc3:
                acc_z_mean = st.slider("Mean Body Acc Z", -1.0, 1.0, 0.0, 0.01, key="acc_z_mean")
                acc_z_std = st.slider("Std Body Acc Z", -1.0, 1.0, 0.0, 0.01, key="acc_z_std")

            st.subheader("📊 Body Gyroscope")
            col_gyro1, col_gyro2, col_gyro3 = st.columns(3)

            with col_gyro1:
                gyro_x_mean = st.slider("Mean Body Gyro X", -1.0, 1.0, 0.0, 0.01, key="gyro_x_mean")
                gyro_x_std = st.slider("Std Body Gyro X", -1.0, 1.0, 0.0, 0.01, key="gyro_x_std")

            with col_gyro2:
                gyro_y_mean = st.slider("Mean Body Gyro Y", -1.0, 1.0, 0.0, 0.01, key="gyro_y_mean")
                gyro_y_std = st.slider("Std Body Gyro Y", -1.0, 1.0, 0.0, 0.01, key="gyro_y_std")

            with col_gyro3:
                gyro_z_mean = st.slider("Mean Body Gyro Z", -1.0, 1.0, 0.0, 0.01, key="gyro_z_mean")
                gyro_z_std = st.slider("Std Body Gyro Z", -1.0, 1.0, 0.0, 0.01, key="gyro_z_std")

            col_btn1, col_btn2 = st.columns([1, 4])
            with col_btn1:
                predict_btn = st.button("🔮 Predict", type="primary", use_container_width=True)
            with col_btn2:
                if st.button("🔄 Reset", use_container_width=True):
                    st.rerun()

            if predict_btn:
                # Create feature array with 561 features
                features = np.zeros((1, 561))
                features[0, 0] = acc_x_mean
                features[0, 1] = acc_y_mean
                features[0, 2] = acc_z_mean
                features[0, 3] = acc_x_std
                features[0, 4] = acc_y_std
                features[0, 5] = acc_z_std
                features[0, 6] = gyro_x_mean
                features[0, 7] = gyro_y_mean
                features[0, 8] = gyro_z_mean
                features[0, 9] = gyro_x_std
                features[0, 10] = gyro_y_std
                features[0, 11] = gyro_z_std

                # Make prediction
                predictions, pred_proba = predict_activity(features)
                prediction = predictions[0]
                proba = pred_proba[0]

                st.session_state.manual_prediction = prediction
                st.session_state.manual_proba = proba

    with col2:
        st.header("📊 Results")

        if input_method == "Manual Sliders" and hasattr(st.session_state, 'manual_prediction'):
            predicted_activity = ACTIVITY_LABELS[st.session_state.manual_prediction + 1]
            confidence = max(st.session_state.manual_proba) * 100

            st.success("✅ Prediction Complete!")
            st.metric("🏷️ Activity", predicted_activity)
            st.metric("🎯 Confidence", f"{confidence:.2f}%")

            st.subheader("📈 Probability Distribution")
            prob_df = pd.DataFrame({
                'Activity': [ACTIVITY_LABELS[i] for i in range(1, 7)],
                'Probability (%)': st.session_state.manual_proba * 100
            })

            for idx, row in prob_df.iterrows():
                st.write(f"**{row['Activity']}**")
                st.progress(row['Probability (%)'] / 100)
                st.caption(f"{row['Probability (%)']:.2f}%")

        elif input_method == "Simulated Sensor Data":
            st.info("Run the simulation to see results here")

        elif input_method == "Upload CSV":
            st.info("Upload a file and click 'Predict Activities' to see results")

        else:
            st.info("Select input method and make predictions to see results")

            st.subheader("ℹ️ How to Use")
            st.markdown("""
            **📂 Upload CSV:**
            - Upload test file (X_test.txt format)
            - Get predictions for all samples
            - Download results as CSV

            **🔄 Simulated Data:**
            - Test with generated sensor data
            - Watch real-time predictions
            - Check model performance

            **🎚️ Manual Sliders:**
            - Adjust sensor values manually
            - Explore how features affect predictions
            - Test different activity patterns
            """)

# Sidebar footer
st.sidebar.markdown("---")
st.sidebar.info(
    """
    **💡 Quick Tips:**

    • **CSV Upload**: Best for batch predictions

    • **Simulated Data**: Test real-time performance

    • **Manual Sliders**: Explore feature importance

    **📁 Sample Files:**
    Use `UCI HAR Dataset/test/X_test.txt`
    """
)

# Add some styling
st.markdown("""
<style>
    .stButton>button {
        width: 100%;
    }
    .stDownloadButton>button {
        width: 100%;
    }
</style>
""", unsafe_allow_html=True)