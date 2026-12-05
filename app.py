
import streamlit as st
import pandas as pd
import pickle
import tensorflow as tf

# --------------------------------
# 1. Page Configuration
# --------------------------------

st.set_page_config(
    page_title="Diabetes Prediction",
    page_icon="🩺",
    layout="wide"
)

# --------------------------------
# 2. Load ANN Model and Preprocessor
# --------------------------------

@st.cache_resource
def load_artifacts():

    model = tf.keras.models.load_model("architecture.keras")

    with open("preprocessor.pkl", "rb") as file:
        preprocessor = pickle.load(file)

    return model, preprocessor


try:
    model, preprocessor = load_artifacts()
except Exception as e:
    st.error(f"Error loading model or preprocessor: {e}")
    st.stop()


# --------------------------------
# 3. Application Heading
# --------------------------------

st.title("🩺 Diabetes Prediction System")

st.write(
    "An Artificial Neural Network (ANN) based "
    "Diabetes Prediction Application."
)

st.info(
    "Enter the health indicators below to get a model prediction."
)

st.divider()


# --------------------------------
# 4. User Input Features
# --------------------------------

st.subheader("Personal Information")

col1, col2, col3 = st.columns(3)

with col1:
    BMI = st.number_input(
        "BMI",
        min_value=10,
        max_value=100,
        value=26
    )

with col2:
    Sex = st.selectbox(
        "Sex (dataset code)",
        [0, 1]
    )

with col3:
    Age = st.selectbox(
        "Age Category",
        list(range(1, 14)),
        index=3
    )

Education = st.selectbox(
    "Education Level",
    list(range(1, 7)),
    index=5
)

Income = st.selectbox(
    "Income Category",
    list(range(1, 9)),
    index=7
)

st.divider()

st.subheader("Health Indicators")

col1, col2 = st.columns(2)

with col1:

    HighBP = st.selectbox("High Blood Pressure", [0, 1])

    HighChol = st.selectbox("High Cholesterol", [0, 1])

    CholCheck = st.selectbox("Cholesterol Check", [0, 1])

    Smoker = st.selectbox("Smoker", [0, 1])

    Stroke = st.selectbox("History of Stroke", [0, 1])

    HeartDiseaseorAttack = st.selectbox(
        "Heart Disease or Attack",
        [0, 1]
    )

    PhysActivity = st.selectbox(
        "Physical Activity",
        [0, 1]
    )

    Fruits = st.selectbox("Consumes Fruits", [0, 1])

    Veggies = st.selectbox("Consumes Vegetables", [0, 1])

    HvyAlcoholConsump = st.selectbox(
        "Heavy Alcohol Consumption",
        [0, 1]
    )


with col2:

    AnyHealthcare = st.selectbox(
        "Has Healthcare Coverage",
        [0, 1]
    )

    NoDocbcCost = st.selectbox(
        "Unable to Visit Doctor Due to Cost",
        [0, 1]
    )

    GenHlth = st.selectbox(
        "General Health (1-5)",
        [1, 2, 3, 4, 5],
        index=2
    )

    MentHlth = st.number_input(
        "Mental Health (Days: 0-30)",
        min_value=0,
        max_value=30,
        value=0
    )

    PhysHlth = st.number_input(
        "Physical Health (Days: 0-30)",
        min_value=0,
        max_value=30,
        value=0
    )

    DiffWalk = st.selectbox(
        "Difficulty Walking",
        [0, 1]
    )


# --------------------------------
# 5. Prediction Button
# --------------------------------

st.divider()

if st.button(
    "Predict Diabetes",
    type="primary",
    use_container_width=True
):

    # Create input dataframe
    input_data = pd.DataFrame([{

        "HighBP": HighBP,
        "HighChol": HighChol,
        "CholCheck": CholCheck,
        "BMI": BMI,
        "Smoker": Smoker,
        "Stroke": Stroke,
        "HeartDiseaseorAttack": HeartDiseaseorAttack,
        "PhysActivity": PhysActivity,
        "Fruits": Fruits,
        "Veggies": Veggies,
        "HvyAlcoholConsump": HvyAlcoholConsump,
        "AnyHealthcare": AnyHealthcare,
        "NoDocbcCost": NoDocbcCost,
        "GenHlth": GenHlth,
        "MentHlth": MentHlth,
        "PhysHlth": PhysHlth,
        "DiffWalk": DiffWalk,
        "Sex": Sex,
        "Age": Age,
        "Education": Education,
        "Income": Income

    }])

    # --------------------------------
    # 6. Preprocessing
    # --------------------------------

    try:

        processed_data = preprocessor.transform(input_data)

        # --------------------------------
        # 7. ANN Prediction
        # --------------------------------

        prediction = model.predict(
            processed_data,
            verbose=0
        )

        probability = float(prediction[0][0])

        # --------------------------------
        # 8. Display Results
        # --------------------------------

        st.subheader("Prediction Results")

        st.metric(
            "Predicted Diabetes Probability",
            f"{probability * 100:.2f}%"
        )

        if probability >= 0.5:

            st.error(
                "Prediction: Diabetes (Class 1)"
            )

        else:

            st.success(
                "Prediction: No Diabetes (Class 0)"
            )

        st.progress(probability)

        st.caption(
            "The probability is the ANN model's estimated output, "
            "not a clinical diagnosis. This tool is for educational "
            "purposes and should not replace medical testing."
        )

    except Exception as e:

        st.error(f"Prediction error: {e}")
