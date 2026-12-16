from textwrap import dedent
import joblib
import numpy as np
import pandas as pd
import streamlit as st

# PAGE CONFIGURATION
st.set_page_config(
    page_title="Customer Churn Predictor",
    page_icon="📊",
    layout="wide",
    initial_sidebar_state="expanded",
)

# BURGUNDY AND BEIGE CUSTOMIZATION
st.markdown(
    """
    <style>
        @import url('https://fonts.googleapis.com/css2?family=DM+Sans:wght@400;500;600;700&family=Playfair+Display:wght@600;700&display=swap');

        html, body, [class*="css"] {
            font-family: 'DM Sans', sans-serif;
        }

        .stApp {
            background-color: #F5EFE4;
            color: #240811;
        }

        [data-testid="stSidebar"] {
            background-color: #3D0C1B;
            border-right: 3px solid #240811;
        }

        [data-testid="stSidebar"] * {
            color: #F5EFE4 !important;
        }

        [data-testid="stSidebar"] div[role="radiogroup"] > label {
            background-color: #4E1225;
            border: 1px solid #7A2B43;
            border-radius: 999px;
            padding: 0.55rem 1rem;
            margin-bottom: 0.5rem;
            font-weight: 600;
            transition: all 0.2s ease;
        }

        [data-testid="stSidebar"] div[role="radiogroup"] > label:hover {
            background-color: #F5EFE4;
            border-color: #F5EFE4;
        }

        [data-testid="stSidebar"] div[role="radiogroup"] > label:hover * {
            color: #3D0C1B !important;
        }

        [data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) {
            background-color: #F5EFE4 !important;
            border-color: #F5EFE4 !important;
        }

        [data-testid="stSidebar"] div[role="radiogroup"] > label:has(input:checked) * {
            color: #3D0C1B !important;
        }

        .hero-banner {
            background-color: #3D0C1B;
            color: #F5EFE4;
            padding: 2rem 2.2rem;
            border-radius: 14px;
            margin-bottom: 1.5rem;
            border: 1px solid #240811;
        }

        .hero-kicker {
            font-size: 0.78rem;
            letter-spacing: 0.14em;
            text-transform: uppercase;
            color: #241914 !important
            opacity: 1 !important;
            font-weight: 800 !important;
            margin-bottom: 0.45rem;
            font-weight: 600;
        }

        .hero-title {
            font-family: 'Playfair Display', Georgia, serif;
            font-size: 2.2rem;
            font-weight: 800 !important;
            line-height: 1.15;
            color: #1F1410;
            margin: 0 0 0.5rem 0;
        }

        .hero-sub {
            color: #2d211b !important;
            opacity: 1 !important;
            font-size: 0.98rem;
            margin: 0;
        }

        .section-pill {
            display: inline-block;
            background-color: #3D0C1B;
            color: #F5EFE4;
            font-family: 'Playfair Display', Georgia, serif;
            font-size: 1.05rem;
            font-weight: 600;
            padding: 0.35rem 1rem;
            border-radius: 999px;
            margin-bottom: 0.8rem;
        }

        .editorial-card {
            background-color: #FFFFFF;
            border: 1.5px solid #3D0C1B;
            border-radius: 12px;
            padding: 1.3rem 1.5rem;
            margin-bottom: 1rem;
            color: #240811;
        }

        .burgundy-card {
            background-color: #3D0C1B;
            border: 1.5px solid #240811;
            border-radius: 12px;
            padding: 1.5rem 1.7rem;
            margin-top: 1rem;
            color: #F5EFE4;
        }

        .burgundy-card h3 {
            font-family: 'Playfair Display', Georgia, serif;
            color: #F5EFE4;
            margin: 0 0 0.4rem 0;
            font-size: 1.65rem;
        }

        label[data-testid="stWidgetLabel"] p {
            color: #3D0C1B !important;
            font-weight: 600 !important;
            font-size: 0.9rem !important;
        }

        div[data-baseweb="select"] > div,
        div[data-baseweb="input"] > div {
            background-color: #FFFFFF !important;
            border: 1.5px solid #3D0C1B !important;
            border-radius: 8px !important;
            color: #240811 !important;
        }

        .stFormSubmitButton > button,
        .stButton > button {
            background-color: #3D0C1B !important;
            color: #F5EFE4 !important;
            border: 2px solid #3D0C1B !important;
            border-radius: 999px !important;
            padding: 0.65rem 2rem !important;
            font-weight: 700 !important;
            letter-spacing: 0.04em;
            width: 100%;
        }

        .stFormSubmitButton > button:hover,
        .stButton > button:hover {
            background-color: #F5EFE4 !important;
            color: #3D0C1B !important;
        }

        .stProgress > div > div > div > div {
            background-color: #3D0C1B;
        }

    </style>
    """,
    unsafe_allow_html=True,
)


# LOAD TRAINED MODEL AND PREPROCESSOR
@st.cache_resource
def load_artifacts():
    loaded_model = joblib.load("customer_churn_model.pkl")
    loaded_preprocessor = joblib.load("customer_churn_preprocessor.pkl")

    if isinstance(loaded_model, dict):
        model = (
            loaded_model.get("model")
            or loaded_model.get("best_model")
            or loaded_model.get("classifier")
            or next(v for v in loaded_model.values() if hasattr(v, "predict"))
        )
    else:
        model = loaded_model

    if isinstance(loaded_preprocessor, dict):
        preprocessor = (
            loaded_preprocessor.get("preprocessor")
            or loaded_preprocessor.get("transformer")
            or next(v for v in loaded_preprocessor.values() if hasattr(v, "transform"))
        )
    else:
        preprocessor = loaded_preprocessor

    return model, preprocessor


# PREDICTION FUNCTION
def run_prediction(model, preprocessor, input_df):

    transformed = preprocessor.transform(input_df)

    if hasattr(transformed, "toarray"):
        transformed = transformed.toarray()

    transformed_array = np.asarray(transformed, dtype=float)

    model_feature_names = getattr(model, "feature_names_in_", None)

    if model_feature_names is not None and len(model_feature_names) == transformed_array.shape[1]:

        model_input = pd.DataFrame(
            transformed_array,
            columns=model_feature_names
        )

    else:
        model_input = transformed_array

    prediction = model.predict(model_input)[0]

    probabilities = model.predict_proba(model_input)[0]

    classes = [str(c) for c in model.classes_]

    yes_idx = classes.index("Yes") if "Yes" in classes else 1

    churn_prob = float(probabilities[yes_idx])

    return str(prediction), churn_prob


# LOAD ARTIFACTS
model, preprocessor = load_artifacts()


# SIDEBAR NAVIGATION
with st.sidebar:

    st.markdown("## Churn Studio")

    st.caption("Retention & Risk Detector")

    st.markdown("---")

    active_tab = st.radio(
        "Navigation",
        ["Predict Churn", "How It Works", "Model Overview"],
        label_visibility="collapsed",
    )

    st.markdown("---")

    st.caption(
        "Select every field in the form to generate a churn risk score."
    )


# HERO BANNER
st.markdown(
        """
<div class="hero-kicker">
  Customer Retention Intelligence
</div>
<div class="hero-title">
  Customer Churn Predictor
</div>
<p class="hero-sub">
  Choose an option for each blank field below to score whether a customer is likely to stay or leave.
</p>
""",
        unsafe_allow_html=True,
    )


# ==========================================
# TAB 1: PREDICT CHURN
# ==========================================

if active_tab == "Predict Churn":

    with st.form("churn_prediction_form", clear_on_submit=False):

        col1, col2, col3 = st.columns(3, gap="large")

        # CUSTOMER PROFILE
        with col1:

            st.markdown(
                '<div class="section-pill">Customer Profile</div>',
                unsafe_allow_html=True
            )

            gender = st.selectbox(
                "Gender",
                ["Female", "Male"],
                index=None,
                placeholder="Select Female or Male..."
            )

            senior_citizen = st.selectbox(
                "Senior Citizen",
                ["Yes", "No"],
                index=None,
                placeholder="Select Yes or No..."
            )

            partner = st.selectbox(
                "Partner",
                ["Yes", "No"],
                index=None,
                placeholder="Select Yes or No..."
            )

            dependents = st.selectbox(
                "Dependents",
                ["Yes", "No"],
                index=None,
                placeholder="Select Yes or No..."
            )

            tenure = st.number_input(
                "Tenure (months)",
                min_value=0,
                max_value=120,
                value=None,
                step=1,
                placeholder="Enter months (e.g. 12)"
            )


        # PHONE AND INTERNET
        with col2:

            st.markdown(
                '<div class="section-pill">Phone & Internet</div>',
                unsafe_allow_html=True
            )

            phone_service = st.selectbox(
                "Phone Service",
                ["Yes", "No"],
                index=None,
                placeholder="Select Yes or No..."
            )

            multiple_lines = st.selectbox(
                "Multiple Lines",
                ["Yes", "No", "No phone service"],
                index=None,
                placeholder="Select option..."
            )

            internet_service = st.selectbox(
                "Internet Service",
                ["DSL", "Fiber optic", "No"],
                index=None,
                placeholder="Select internet type..."
            )

            online_security = st.selectbox(
                "Online Security",
                ["Yes", "No", "No internet service"],
                index=None,
                placeholder="Select option..."
            )

            online_backup = st.selectbox(
                "Online Backup",
                ["Yes", "No", "No internet service"],
                index=None,
                placeholder="Select option..."
            )

            device_protection = st.selectbox(
                "Device Protection",
                ["Yes", "No", "No internet service"],
                index=None,
                placeholder="Select option..."
            )

            tech_support = st.selectbox(
                "Tech Support",
                ["Yes", "No", "No internet service"],
                index=None,
                placeholder="Select option..."
            )


        # STREAMING AND BILLING
        with col3:

            st.markdown(
                '<div class="section-pill">Streaming & Billing</div>',
                unsafe_allow_html=True
            )

            streaming_tv = st.selectbox(
                "Streaming TV",
                ["Yes", "No", "No internet service"],
                index=None,
                placeholder="Select option..."
            )

            streaming_movies = st.selectbox(
                "Streaming Movies",
                ["Yes", "No", "No internet service"],
                index=None,
                placeholder="Select option..."
            )

            contract = st.selectbox(
                "Contract",
                ["Month-to-month", "One year", "Two year"],
                index=None,
                placeholder="Select contract length..."
            )

            paperless_billing = st.selectbox(
                "Paperless Billing",
                ["Yes", "No"],
                index=None,
                placeholder="Select Yes or No..."
            )

            payment_method = st.selectbox(
                "Payment Method",
                [
                    "Bank transfer (automatic)",
                    "Credit card (automatic)",
                    "Electronic check",
                    "Mailed check"
                ],
                index=None,
                placeholder="Select payment method..."
            )

            monthly_charges = st.number_input(
                "Monthly Charges",
                min_value=0.0,
                max_value=1000.0,
                value=None,
                step=0.05,
                placeholder="Enter monthly charge"
            )

            total_charges = st.number_input(
                "Total Charges",
                min_value=0.0,
                max_value=50000.0,
                value=None,
                step=0.05,
                placeholder="Enter total charge"
            )


        st.markdown("<br>", unsafe_allow_html=True)

        submitted = st.form_submit_button(
            "Analyze Customer Churn Risk"
        )


    # PROCESS PREDICTION
    if submitted:

        raw_fields = {

            "gender": gender,

            "SeniorCitizen": (
                1 if senior_citizen == "Yes"
                else (0 if senior_citizen == "No" else None)
            ),

            "Partner": partner,
            "Dependents": dependents,

            "tenure": int(tenure) if tenure is not None else None,

            "PhoneService": phone_service,
            "MultipleLines": multiple_lines,
            "InternetService": internet_service,
            "OnlineSecurity": online_security,
            "OnlineBackup": online_backup,
            "DeviceProtection": device_protection,
            "TechSupport": tech_support,
            "StreamingTV": streaming_tv,
            "StreamingMovies": streaming_movies,
            "Contract": contract,
            "PaperlessBilling": paperless_billing,
            "PaymentMethod": payment_method,

            "MonthlyCharges": (
                float(monthly_charges)
                if monthly_charges is not None else None
            ),

            "TotalCharges": (
                float(total_charges)
                if total_charges is not None else None
            )
        }


        missing = [
            name for name, val in raw_fields.items()
            if val is None
        ]


        if missing:

            st.warning(
                "Please fill in all fields before running the prediction. "
                f"Missing: {', '.join(missing)}"
            )

        else:

            input_df = pd.DataFrame([raw_fields])

            try:

                prediction, churn_prob = run_prediction(
                    model,
                    preprocessor,
                    input_df
                )

                stay_prob = 1.0 - churn_prob

                st.markdown("---")

                st.markdown(
                    '<div class="section-pill">Prediction Result</div>',
                    unsafe_allow_html=True
                )

                if prediction == "Yes":

                    st.error(
                        "High Churn Risk — Customer is Likely to Leave"
                    )

                else:

                    st.success(
                        "Low Churn Risk — Customer is Likely to Stay"
                    )

                col_a, col_b = st.columns(2)

                with col_a:

                    st.metric(
                        "Churn Probability",
                        f"{churn_prob:.1%}"
                    )

                with col_b:

                    st.metric(
                        "Retention Probability",
                        f"{stay_prob:.1%}"
                    )

                st.markdown("### Customer Churn Risk Score")

                st.progress(churn_prob)

                st.caption(
                    "The progress bar represents the model's estimated "
                    "probability of customer churn."
                )

            except Exception as e:

                st.error(f"Prediction error: {e}")


# ==========================================
# TAB 2: HOW IT WORKS
# ==========================================

elif active_tab == "How It Works":

    st.markdown("## How the Churn Predictor Works")

    st.write(
        """
        This application uses a trained Machine Learning model to predict
        whether a customer is likely to discontinue a company's services.
        """
    )

    st.markdown(
        """
        <div class="editorial-card">

        <h3>Step 1: Customer Information</h3>

        The user enters customer details, including demographics,
        subscription information, services used, contract type,
        and billing information.

        </div>

        <div class="editorial-card">

        <h3>Step 2: Data Preprocessing</h3>

        The input data is passed through a trained preprocessing pipeline
        that transforms categorical and numerical features into the
        appropriate format required by the Machine Learning model.

        </div>

        <div class="editorial-card">

        <h3>Step 3: Machine Learning Prediction</h3>

        The processed customer information is passed into the trained
        classification model, which predicts whether the customer
        is likely to leave or stay.

        </div>

        <div class="editorial-card">

        <h3>Step 4: Prediction Results</h3>

        The application displays the predicted customer churn status,
        churn probability, and retention probability.

        </div>
        """,
        unsafe_allow_html=True
    )

    st.info(
        "The purpose of this application is to support customer "
        "retention strategies by identifying customers who may be "
        "at risk of leaving."
    )


# ==========================================
# TAB 3: MODEL OVERVIEW
# ==========================================

elif active_tab == "Model Overview":

    st.markdown("## Model Overview")

    st.write(
        """
        The Customer Churn Predictor is a Machine Learning application
        developed to identify customer behaviour patterns and estimate
        the likelihood of customer attrition.
        """
    )

    st.markdown(
        dedent("""\
        <div class="editorial-card">
            <h3>Project Objective</h3>
            <p>To develop a predictive system that helps businesses identify customers who are likely to discontinue their services and make informed customer retention decisions.</p>
        </div>
        """),
        unsafe_allow_html=True,
    )
    

    st.markdown("### Key Features")

    st.markdown(
        """
        - Customer demographic analysis.
        - Subscription and service information.
        - Billing and payment information.
        - Automated data preprocessing.
        - Machine Learning-based churn prediction.
        - Churn and retention probability scores.
        """
    )

    st.markdown("### Technologies Used")

    col1, col2 = st.columns(2)

    with col1:

        st.markdown(
            """
            **Programming & Data Processing**

            - Python
            - Pandas
            - NumPy
            - Joblib
            """
        )

    with col2:

        st.markdown(
            """
            **Machine Learning & Deployment**

            - Scikit-learn
            - Jupyter Notebook
            - Streamlit
            - Pickle / Joblib
            """
        )

    st.markdown("---")

    st.markdown(
        """
        <div class="editorial-card">

        <h3>Project Disclaimer</h3>

        This application provides predictions based on patterns
        learned from historical customer data. Results are estimates
        and should be used as decision-support information rather
        than guaranteed outcomes.

        </div>
        """,
        unsafe_allow_html=True
    )


# ==========================================
# FOOTER
# ==========================================

st.markdown("---")


st.markdown(
    """
    <div style="text-align: center;">
        <p><b>Churn Studio — Customer Retention Intelligence</b></p>
        <p>Powered by Machine Learning &amp; Streamlit</p>
    </div>
    """,
    unsafe_allow_html=True,
)
