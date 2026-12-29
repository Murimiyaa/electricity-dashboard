#!/usr/bin/env python
# coding: utf-8

# In[ ]:


import streamlit as st
import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns

st.set_page_config(
    page_title="Household Electricity Analytics & Predictor",
    page_icon="⚡",
    layout="wide"
)

TARGET_COL = '21. What is your household’s average monthly electricity bill? '
HOUSE_COL = '13. What type of house do you live in?'
PEOPLE_COL = '1. How many people live in your household?'
AC_COL = '4. How many air conditioners does your household have?'
AC_HRS_COL = '5. On average, how many hours per day are the air conditioners used?'

# Cache dataset and model artifacts
@st.cache_data
def load_data():
    return pd.read_csv('cleaned_Household_Electricity.csv')

@st.cache_resource
def load_artifacts():
    try:
        model = joblib.load('electricity_model.joblib')
        model_columns = joblib.load('model_columns.joblib')
        cat_cols = joblib.load('cat_columns.joblib')
        return model, model_columns, cat_cols
    except Exception:
        from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
        df_train = pd.read_csv('cleaned_Household_Electricity.csv')
        
        # Cari kolum target bil elektrik (nombor) secara automatik
        possible_targets = ['Monthly_Bill', 'Electricity_Bill', 'Bill_RM', 'Total_Bill', 'bill', 'Bill']
        target_col = next((c for c in df_train.columns if c in possible_targets or 'bill' in c.lower()), df_train.columns[-1])
        
        X = df_train.drop(columns=[target_col])
        y = df_train[target_col]
        cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
        X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=False)
        model_columns = X_encoded.columns.tolist()
        
        # Kalau target ialah nombor -> Regressor, kalau teks ('High'/'Low') -> Classifier
        if pd.api.types.is_numeric_dtype(y):
            model = RandomForestRegressor(n_estimators=100, random_state=42)
        else:
            model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_encoded, y)
        return model, model_columns, cat_cols

df = load_data()
model, model_columns, cat_cols = load_artifacts()

# Initialize session state for prediction history
if 'prediction_history' not in st.session_state:
    st.session_state['prediction_history'] = []

st.title("Household Electricity Analytics & Bill Predictor")
st.markdown("Explore household electricity consumption patterns and estimate monthly bills.")

# Sidebar filters
st.sidebar.header("Global Dashboard Filters")

all_houses = df[HOUSE_COL].unique().tolist()
selected_houses = st.sidebar.multiselect(
    "House Type:", options=all_houses, default=all_houses
)

min_p, max_p = int(df[PEOPLE_COL].min()), int(df[PEOPLE_COL].max())
people_range = st.sidebar.slider("Household Size:", min_p, max_p, (min_p, max_p))

bill_options = ["All"] + df[TARGET_COL].unique().tolist()
selected_bill = st.sidebar.selectbox("Monthly Bill Category:", bill_options)

filtered_df = df.copy()
filtered_df = filtered_df[filtered_df[HOUSE_COL].isin(selected_houses)]
filtered_df = filtered_df[
    (filtered_df[PEOPLE_COL] >= people_range[0]) &
    (filtered_df[PEOPLE_COL] <= people_range[1])
]
if selected_bill != "All":
    filtered_df = filtered_df[filtered_df[TARGET_COL] == selected_bill]

st.sidebar.info(f"Showing {len(filtered_df)} of {len(df)} records.")

# Main tabs
tab_predict, tab_overview, tab_deepdive, tab_raw = st.tabs([
    "Bill Predictor",
    "Overview Metrics",
    "Deep Dive Analysis",
    "Raw Data"
])

# Tab 1: Predictor
with tab_predict:
    col_left, col_right = st.columns([1.1, 1.1])

    with col_left:
        with st.form("electricity_form"):
            st.subheader("Enter Household Details")
            c1, c2 = st.columns(2)

            with c1:
                people = st.number_input("1. Household size", 1, 20, 4)
                bedrooms = st.number_input("2. Number of bedrooms", 1, 15, 3)
                daytime_people = st.number_input("3. People home during daytime", 0, 20, 2)
                ac_count = st.number_input("4. Air conditioners", 0, 15, 1)
                ac_hours = st.selectbox("5. Air conditioner hours / day", df[AC_HRS_COL].unique())
                fans = st.number_input("6. Fans", 0, 20, 4)
                fridge = st.number_input("7. Refrigerators", 0, 10, 1)
                wash_freq = st.selectbox("8. Washing machine use / week", df['8. On average, how many times per week is the washing machine used?'].unique())
                heater = st.number_input("9. Electric water heaters", 0, 10, 1)
                tv = st.number_input("10. Televisions", 0, 10, 1)

            with c2:
                iron_hrs = st.selectbox("11. Electric iron hours / week", df['11. On average, how many hours per week is an electric iron used?'].unique())
                bulbs = st.selectbox("12. Light bulbs installed", df['12. Approximately how many light bulbs are installed in your house?'].unique())
                house_type = st.selectbox("13. House type", df[HOUSE_COL].unique())
                cooking = st.selectbox("14. Main cooking method", df['14. What is the main method used for cooking?'].unique())
                switch_off = st.slider("15. Frequency of switching off appliances (1–5)", 1, 5, 4)
                ac_vs_fan = st.slider("16. Use AC instead of fan (1–5)", 1, 5, 3)
                dryer = st.radio("17. Electric clothes dryer?", ["No", "Yes"], horizontal=True)
                wifi = st.radio("18. Wi-Fi router?", ["Yes", "No"], horizontal=True)
                dispenser = st.radio("19. Water dispenser?", ["Yes", "No"], horizontal=True)
                cctv = st.radio("20. CCTV system?", ["No", "Yes"], horizontal=True)

            submitted = st.form_submit_button("Predict & Log Estimate", type="primary")

        if submitted:
            raw_input = {
                '1. How many people live in your household?': people,
                '2. How many bedroom(s) does your house have?': bedrooms,
                '3. How many people are usually at home during the daytime?': daytime_people,
                '4. How many air conditioners does your household have?': ac_count,
                '5. On average, how many hours per day are the air conditioners used?': ac_hours,
                '6. How many fans does your household have?': fans,
                '7. How many refrigerators does your household have?': fridge,
                '8. On average, how many times per week is the washing machine used?': wash_freq,
                '9. How many electric water heaters does your household have?': heater,
                '10. How many televisions does your household have?': tv,
                '11. On average, how many hours per week is an electric iron used?': iron_hrs,
                '12. Approximately how many light bulbs are installed in your house?': bulbs,
                '13. What type of house do you live in?': house_type,
                '14. What is the main method used for cooking?': cooking,
                '15. How often does your household switch off electrical appliances when they are not in use?': switch_off,
                '16. How often does your household use air conditioning instead of fans when both are available?': float(ac_vs_fan),
                '17. Does your household use an electric clothes dryer?': dryer,
                '18. Does your household use a Wi-Fi router?': wifi,
                '19. Does your house use a water dispenser?': dispenser,
                '20. Does your household have a CCTV security system installed?': cctv,
            }

            # Match input columns to training schema
            input_df = pd.DataFrame([raw_input])
            input_encoded = pd.get_dummies(input_df, columns=cat_cols)
            input_aligned = input_encoded.reindex(columns=model_columns, fill_value=0)

            pred = model.predict(input_aligned)[0]

            st.session_state['prediction_history'].append({
                'House Type': house_type,
                'Household Size': people,
                'Air Conds': ac_count,
                'AC Hours': ac_hours,
                'Predicted Bill': pred
            })
            st.success(f"Estimated Monthly Electricity Bill: **{pred}**")

    with col_right:
        st.subheader("Session Prediction Log")
        if st.session_state['prediction_history']:
            hist_df = pd.DataFrame(st.session_state['prediction_history'])
            st.dataframe(hist_df, use_container_width=True)

            csv_bytes = hist_df.to_csv(index=False).encode('utf-8')
            st.download_button(
                "Download Prediction Log (CSV)",
                csv_bytes,
                "electricity_predictions.csv",
                "text/csv"
            )
            if st.button("Clear History"):
                st.session_state['prediction_history'] = []
                st.rerun()
        else:
            st.info("No predictions yet. Submit the form on the left to log an estimate.")

# Tab 2: Overview metrics
with tab_overview:
    st.subheader("Key Performance Indicators")
    m1, m2, m3 = st.columns(3)
    m1.metric("Selected Records", len(filtered_df))
    m2.metric("Avg Household Size", f"{filtered_df[PEOPLE_COL].mean():.1f}" if len(filtered_df) else "0")
    m3.metric("Avg Air Conditioners", f"{filtered_df[AC_COL].mean():.1f}" if len(filtered_df) else "0")

    st.markdown("---")
    st.subheader("Distribution of Monthly Electricity Bills")
    if len(filtered_df):
        fig, ax = plt.subplots(figsize=(9, 4))
        bill_order = ['RM100 or below', 'RM101 - RM200', 'RM201 - RM300', 'Above RM300']
        sns.countplot(data=filtered_df, x=TARGET_COL, order=bill_order, palette='viridis', ax=ax)
        ax.set_xlabel("Average Monthly Electricity Bill")
        ax.set_ylabel("Number of Households")
        st.pyplot(fig)
    else:
        st.warning("No records match the current sidebar filters.")

# Tab 3: Deep dive analysis
with tab_deepdive:
    st.subheader("Monthly Bill Breakdown by House Type")
    if len(filtered_df):
        fig2, ax2 = plt.subplots(figsize=(10, 5))
        sns.countplot(data=filtered_df, x=HOUSE_COL, hue=TARGET_COL, palette='Set2', ax=ax2)
        ax2.set_xlabel("House Type")
        ax2.set_ylabel("Number of Respondents")
        plt.xticks(rotation=25)
        st.pyplot(fig2)

    with st.expander("View Top 10 Feature Importances"):
        imp_df = pd.DataFrame({
            'Feature': model_columns,
            'Importance': model.feature_importances_
        }).sort_values(by='Importance', ascending=False).head(10)
        st.dataframe(imp_df, use_container_width=True)

# Tab 4: Raw data
with tab_raw:
    st.subheader("Filtered Dataset Explorer")
    st.dataframe(filtered_df, use_container_width=True)

