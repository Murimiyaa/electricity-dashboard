import streamlit as st
import pandas as pd
import joblib
import re
import plotly.express as px
import plotly.graph_objects as go

st.set_page_config(
    page_title="Household Electricity Consumption Level Predictor",
    page_icon="⚡",
    layout="wide"
)

# Custom CSS - Pink, Blue & Purple Gradient Theme
st.markdown("""
<style>
    .main-header {
        background: linear-gradient(135deg, #ec4899 0%, #8b5cf6 50%, #3b82f6 100%);
        padding: 1.8rem 2rem;
        border-radius: 16px;
        color: white;
        margin-bottom: 1.5rem;
        box-shadow: 0 6px 24px rgba(139, 92, 246, 0.30);
    }
    .main-header h1 {
        margin: 0;
        font-size: 2rem;
        font-weight: 700;
        color: white;
    }
    .main-header p {
        margin: 0.4rem 0 0 0;
        opacity: 0.92;
        font-size: 1rem;
    }
    /* Buang garisan merah default Streamlit pada Tab & tukar ke gradient pink-ungu-biru */
    .stTabs [data-baseweb="tab-list"] {
        gap: 10px;
        border-bottom: 1px solid rgba(139, 92, 246, 0.25);
        padding-bottom: 4px;
    }
    .stTabs [data-baseweb="tab"] {
        padding: 10px 20px;
        border-radius: 10px 10px 0 0;
        font-weight: 600;
        color: #94a3b8;
    }
    .stTabs [aria-selected="true"] {
        background: linear-gradient(135deg, rgba(236,72,153,0.18), rgba(139,92,246,0.18), rgba(59,130,246,0.18));
        color: #ffffff !important;
        border-bottom: 3px solid #8b5cf6 !important;
    }
    .stTabs [data-baseweb="tab-highlight"] {
        display: none;
    }
    /* Kad seksyen borang */
    .form-section-title {
        font-size: 0.92rem;
        font-weight: 700;
        text-transform: uppercase;
        letter-spacing: 0.06em;
        color: #c084fc;
        margin: 0.8rem 0 0.4rem 0;
        padding-bottom: 4px;
        border-bottom: 1px solid rgba(192, 132, 252, 0.25);
    }
    /* Empty state kad sebelah kanan */
    .empty-card {
        background: linear-gradient(135deg, rgba(236,72,153,0.08), rgba(139,92,246,0.10), rgba(59,130,246,0.08));
        border: 1.5px dashed rgba(139, 92, 246, 0.45);
        border-radius: 16px;
        padding: 2.2rem 1.5rem;
        text-align: center;
        margin-top: 0.5rem;
    }
    .empty-card h3 {
        margin: 0.4rem 0;
        color: #e2e8f0;
        font-size: 1.25rem;
    }
    .empty-card p {
        color: #94a3b8;
        font-size: 0.95rem;
        margin: 0;
    }
    .kpi-card {
        background: linear-gradient(135deg, rgba(236, 72, 153, 0.08), rgba(139, 92, 246, 0.08), rgba(59, 130, 246, 0.08));
        border: 1px solid rgba(139, 92, 246, 0.35);
        border-radius: 14px;
        padding: 1.2rem;
        text-align: center;
    }
    .kpi-title {
        font-size: 0.85rem;
        text-transform: uppercase;
        letter-spacing: 0.05em;
        color: #8b5cf6;
        font-weight: 700;
    }
    .kpi-value {
        font-size: 2rem;
        font-weight: 800;
        margin-top: 0.2rem;
    }
    .result-badge {
        padding: 1.2rem;
        border-radius: 14px;
        text-align: center;
        margin: 1rem 0;
        font-weight: 700;
    }
    .badge-low {
        background: rgba(59, 130, 246, 0.14);
        border: 2px solid #3b82f6;
        color: #2563eb;
    }
    .badge-medium {
        background: rgba(139, 92, 246, 0.14);
        border: 2px solid #8b5cf6;
        color: #7c3aed;
    }
    .badge-high {
        background: rgba(236, 72, 153, 0.14);
        border: 2px solid #ec4899;
        color: #db2777;
    }
    div.stButton > button[kind="primary"] {
        background: linear-gradient(90deg, #ec4899, #8b5cf6, #3b82f6);
        border: none;
        color: white;
        font-weight: 600;
    }
    div.stButton > button[kind="primary"]:hover {
        opacity: 0.92;
        border: none;
        color: white;
    }
    div[data-baseweb="select"] {
        cursor: pointer !important;
    }
    div[data-baseweb="select"] input {
        cursor: pointer !important;
    }
</style>
""", unsafe_allow_html=True)

TARGET_COL = '21. What is your household’s average monthly electricity bill? '
HOUSE_COL = '13. What type of house do you live in?'
PEOPLE_COL = '1. How many people live in your household?'
AC_COL = '4. How many air conditioners does your household have?'
AC_HRS_COL = '5. On average, how many hours per day are the air conditioners used?'
WASH_COL = '8. On average, how many times per week is the washing machine used?'
IRON_COL = '11. On average, how many hours per week is an electric iron used?'
BULB_COL = '12. Approximately how many light bulbs are installed in your house?'
COOK_COL = '14. What is the main method used for cooking?'

# RM101 - RM300 digabungkan jadi Medium
LEVEL_MAP = {
    'RM100 or below': 'Low',
    'RM101 - RM200': 'Medium',
    'RM201 - RM300': 'Medium',
    'Above RM300': 'High'
}

LEVEL_ORDER = ['Low', 'Medium', 'High']
LEVEL_COLORS = {'Low': '#3b82f6', 'Medium': '#8b5cf6', 'High': '#ec4899'}

# Helper function untuk susun dropdown julat nombor ikut turutan
def smart_sort(values):
    def sort_key(val):
        s = str(val).strip()
        if s.lower() in ['0', 'none', 'no', 'never', 'not used']:
            return (-1, s)
        nums = re.findall(r'\d+', s)
        if nums:
            return (int(nums[0]), s)
        return (999999, s)
    return sorted(list(values), key=sort_key)

@st.cache_data
def load_data():
    df_loaded = pd.read_csv('cleaned_Household_Electricity.csv')
    # Sentiasa overwrite kolum Consumption_Level ikut LEVEL_MAP terkini
    df_loaded['Consumption_Level'] = df_loaded[TARGET_COL].map(LEVEL_MAP).fillna(df_loaded[TARGET_COL])
    return df_loaded

@st.cache_resource
def load_artifacts():
    try:
        model = joblib.load('electricity_model.joblib')
        model_columns = joblib.load('model_columns.joblib')
        cat_cols = joblib.load('cat_columns.joblib')
        return model, model_columns, cat_cols
    except Exception:
        from sklearn.ensemble import RandomForestClassifier
        df_train = pd.read_csv('cleaned_Household_Electricity.csv')
        drop_cols = [TARGET_COL, 'Data_Type', 'Consumption_Level']
        X = df_train.drop(columns=drop_cols, errors='ignore')
        y = df_train[TARGET_COL]
        cat_cols = X.select_dtypes(include=['object', 'category']).columns.tolist()
        X_encoded = pd.get_dummies(X, columns=cat_cols, drop_first=False)
        model_columns = X_encoded.columns.tolist()
        model = RandomForestClassifier(n_estimators=100, random_state=42)
        model.fit(X_encoded, y)
        return model, model_columns, cat_cols

df = load_data()
model, model_columns, cat_cols = load_artifacts()

if 'prediction_history' not in st.session_state:
    st.session_state['prediction_history'] = []

# Hero Header
st.markdown("""
<div class="main-header">
    <h1>⚡ Household Electricity Consumption Level Predictor</h1>
    <p>Interactive machine learning dashboard to explore consumption patterns and predict your household's electricity level.</p>
</div>
""", unsafe_allow_html=True)

# Sidebar filters
st.sidebar.header("🎛️ Global Dashboard Filters")

all_houses = sorted(df[HOUSE_COL].unique().tolist())
selected_houses = st.sidebar.multiselect(
    "House Type:", options=all_houses, default=all_houses
)

min_p, max_p = int(df[PEOPLE_COL].min()), int(df[PEOPLE_COL].max())
people_range = st.sidebar.slider("Household Size:", min_p, max_p, (min_p, max_p))

level_options = ["All"] + LEVEL_ORDER
selected_level = st.sidebar.selectbox("Consumption Level:", level_options)

filtered_df = df.copy()
filtered_df = filtered_df[filtered_df[HOUSE_COL].isin(selected_houses)]
filtered_df = filtered_df[
    (filtered_df[PEOPLE_COL] >= people_range[0]) &
    (filtered_df[PEOPLE_COL] <= people_range[1])
]
if selected_level != "All":
    filtered_df = filtered_df[filtered_df['Consumption_Level'] == selected_level]

st.sidebar.divider()
st.sidebar.info(f"📊 Showing **{len(filtered_df)}** of **{len(df)}** households.")

# Main tabs (Raw Data removed)
tab_predict, tab_overview, tab_deepdive = st.tabs([
    "🔮 Bill Predictor",
    "📊 Overview Metrics",
    "🔍 Deep Dive Analysis"
])

# Tab 1: Predictor
with tab_predict:
    col_left, col_right = st.columns([1.25, 1.0], gap="large")

    with col_left:
        with st.form("electricity_form", border=True):
            st.markdown("### 📝 Household Details")

            wash_custom = ['0 - 3', '4-6', '7 and above']
            wash_unique = df[WASH_COL].unique()
            wash_sorted = [x for x in wash_custom if x in wash_unique] + [x for x in smart_sort(wash_unique) if x not in wash_custom]

            # Seksyen 1: Profil Rumah
            st.markdown('<div class="form-section-title">🏠 House & Occupant Profile</div>', unsafe_allow_html=True)
            a1, a2, a3 = st.columns(3)
            with a1:
                house_type = st.selectbox("House Type", sorted(df[HOUSE_COL].unique()))
                people = st.number_input("Household Size", 1, 20, 4)
            with a2:
                bedrooms = st.number_input("Bedrooms", 1, 15, 3)
                daytime_people = st.number_input("Daytime Occupants", 0, 20, 2)
            with a3:
                cooking = st.selectbox("Cooking Method", sorted(df[COOK_COL].unique()))
                bulbs = st.selectbox("Light Bulbs", smart_sort(df[BULB_COL].unique()))

            # Seksyen 2: Perkakas Utama
            st.markdown('<div class="form-section-title">❄️ Cooling & Major Appliances</div>', unsafe_allow_html=True)
            b1, b2, b3 = st.columns(3)
            with b1:
                ac_count = st.number_input("Air Conditioners", 0, 15, 1)
                ac_hours = st.selectbox("AC Hours / Day", smart_sort(df[AC_HRS_COL].unique()))
            with b2:
                fans = st.number_input("Fans", 0, 20, 4)
                fridge = st.number_input("Refrigerators", 0, 10, 1)
            with b3:
                heater = st.number_input("Water Heaters", 0, 10, 1)
                tv = st.number_input("Televisions", 0, 10, 1)

            c1, c2 = st.columns(2)
            with c1:
                wash_freq = st.selectbox("Washing Machine / Week", wash_sorted)
            with c2:
                iron_hrs = st.selectbox("Electric Iron Hours / Week", smart_sort(df[IRON_COL].unique()))

            # Seksyen 3: Tabiat & Gajet Tambahan
            st.markdown('<div class="form-section-title">💡 Habits & Extra Appliances</div>', unsafe_allow_html=True)
            h1, h2 = st.columns(2)
            with h1:
                switch_off = st.slider("Switch off appliances (1–5)", 1, 5, 4)
            with h2:
                ac_vs_fan = st.slider("Use AC instead of fan (1–5)", 1, 5, 3)

            r1, r2, r3, r4 = st.columns(4)
            with r1:
                dryer = st.radio("Clothes Dryer", ["No", "Yes"], horizontal=True)
            with r2:
                wifi = st.radio("Wi-Fi Router", ["Yes", "No"], horizontal=True)
            with r3:
                dispenser = st.radio("Water Dispenser", ["Yes", "No"], horizontal=True)
            with r4:
                cctv = st.radio("CCTV System", ["No", "Yes"], horizontal=True)

            st.markdown("<br>", unsafe_allow_html=True)
            submitted = st.form_submit_button("⚡ Predict & Log Estimate", type="primary", use_container_width=True)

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

            input_df = pd.DataFrame([raw_input])
            input_encoded = pd.get_dummies(input_df, columns=cat_cols)
            input_aligned = input_encoded.reindex(columns=model_columns, fill_value=0)

            pred = model.predict(input_aligned)[0]
            pred_level = LEVEL_MAP.get(pred, str(pred))

            st.session_state['latest_pred'] = (pred_level, pred)
            st.session_state['prediction_history'].append({
                'House Type': house_type,
                'Size': people,
                'ACs': ac_count,
                'AC Hours': ac_hours,
                'Level': pred_level,
                'Bill Range': pred
            })

    with col_right:
        st.markdown("### 🎯 Prediction Result & Log")

        if 'latest_pred' in st.session_state:
            pred_level, pred_range = st.session_state['latest_pred']
            badge_class = "badge-low" if pred_level == "Low" else ("badge-medium" if pred_level == "Medium" else "badge-high")
            icon = "💙" if pred_level == "Low" else ("💜" if pred_level == "Medium" else "💗")
            st.markdown(f"""
            <div class="result-badge {badge_class}">
                <div style="font-size:0.85rem; text-transform:uppercase; letter-spacing:0.06em;">Predicted Consumption Level</div>
                <div style="font-size:2.3rem; margin:0.2rem 0;">{icon} {pred_level}</div>
                <div style="font-size:0.95rem; opacity:0.88;">Estimated Bill Range: {pred_range}</div>
            </div>
            """, unsafe_allow_html=True)

            gauge_val = 20 if pred_level == "Low" else (55 if pred_level == "Medium" else 88)
            fig_gauge = go.Figure(go.Indicator(
                mode="gauge+number",
                value=gauge_val,
                title={'text': "Usage Intensity Score"},
                gauge={
                    'axis': {'range': [0, 100]},
                    'bar': {'color': "#8b5cf6"},
                    'steps': [
                        {'range': [0, 35], 'color': "rgba(59, 130, 246, 0.25)"},
                        {'range': [35, 70], 'color': "rgba(139, 92, 246, 0.25)"},
                        {'range': [70, 100], 'color': "rgba(236, 72, 153, 0.25)"}
                    ]
                }
            ))
            fig_gauge.update_layout(height=230, margin=dict(l=20, r=20, t=40, b=10))
            st.plotly_chart(fig_gauge, use_container_width=True)
        else:
            st.markdown("""
            <div class="empty-card">
                <div style="font-size: 2.5rem;">🔮</div>
                <h3>Ready to Predict</h3>
                <p>Complete the household details on the left and click <b>Predict & Log Estimate</b> to view your consumption level, intensity gauge, and prediction history.</p>
            </div>
            """, unsafe_allow_html=True)

        if st.session_state['prediction_history']:
            st.markdown("<br>", unsafe_allow_html=True)
            hist_df = pd.DataFrame(st.session_state['prediction_history'])
            st.dataframe(hist_df, use_container_width=True, hide_index=True)

            b1, b2 = st.columns(2)
            with b1:
                csv_bytes = hist_df.to_csv(index=False).encode('utf-8')
                st.download_button(
                    "📥 Download CSV",
                    csv_bytes,
                    "electricity_predictions.csv",
                    "text/csv",
                    use_container_width=True
                )
            with b2:
                if st.button("🗑️ Clear Log", use_container_width=True):
                    st.session_state['prediction_history'] = []
                    st.session_state.pop('latest_pred', None)
                    st.rerun()

# Tab 2: Overview metrics
with tab_overview:
    k1, k2, k3 = st.columns(3)
    with k1:
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">Selected Records</div><div class="kpi-value">{len(filtered_df)}</div></div>', unsafe_allow_html=True)
    with k2:
        avg_p = f"{filtered_df[PEOPLE_COL].mean():.1f}" if len(filtered_df) else "0"
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">Avg Household Size</div><div class="kpi-value">{avg_p}</div></div>', unsafe_allow_html=True)
    with k3:
        avg_ac = f"{filtered_df[AC_COL].mean():.1f}" if len(filtered_df) else "0"
        st.markdown(f'<div class="kpi-card"><div class="kpi-title">Avg Air Conds</div><div class="kpi-value">{avg_ac}</div></div>', unsafe_allow_html=True)

    st.markdown("<br>", unsafe_allow_html=True)

    if len(filtered_df):
        c_chart1, c_chart2 = st.columns(2)
        with c_chart1:
            st.subheader("Consumption Level Share")
            lvl_counts = filtered_df['Consumption_Level'].value_counts().reindex(LEVEL_ORDER, fill_value=0).reset_index()
            lvl_counts.columns = ['Level', 'Count']
            fig_pie = px.pie(
                lvl_counts, names='Level', values='Count', hole=0.45,
                category_orders={'Level': LEVEL_ORDER},
                color='Level',
                color_discrete_map=LEVEL_COLORS
            )
            fig_pie.update_traces(textposition='inside', textinfo='percent+label', sort=False)
            st.plotly_chart(fig_pie, use_container_width=True)

        with c_chart2:
            st.subheader("Monthly Bill Distribution")
            bill_group_map = {
                'RM100 or below': 'RM100 or below',
                'RM101 - RM200': 'RM101 - RM300',
                'RM201 - RM300': 'RM101 - RM300',
                'Above RM300': 'Above RM300'
            }
            bill_order = ['RM100 or below', 'RM101 - RM300', 'Above RM300']
            bill_grouped = filtered_df[TARGET_COL].map(bill_group_map).fillna(filtered_df[TARGET_COL])
            bill_counts = bill_grouped.value_counts().reindex(bill_order, fill_value=0).reset_index()
            bill_counts.columns = ['Bill Range', 'Households']
            fig_bar = px.bar(
                bill_counts, x='Bill Range', y='Households', text='Households',
                color='Bill Range',
                category_orders={'Bill Range': bill_order},
                color_discrete_sequence=['#3b82f6', '#8b5cf6', '#ec4899']
            )
            fig_bar.update_traces(textposition='outside')
            fig_bar.update_layout(showlegend=False)
            st.plotly_chart(fig_bar, use_container_width=True)
    else:
        st.warning("No records match the current sidebar filters.")

# Tab 3: Deep dive analysis
with tab_deepdive:
    if len(filtered_df):
        st.subheader("Consumption Level by House Type")
        house_grp = filtered_df.groupby([HOUSE_COL, 'Consumption_Level']).size().reset_index(name='Count')
        fig_house = px.bar(
            house_grp, x=HOUSE_COL, y='Count', color='Consumption_Level',
            barmode='group',
            category_orders={'Consumption_Level': LEVEL_ORDER},
            color_discrete_map=LEVEL_COLORS,
            labels={HOUSE_COL: 'House Type'}
        )
        st.plotly_chart(fig_house, use_container_width=True)

        st.subheader("Top 10 Most Important Prediction Features")
        imp_df = pd.DataFrame({
            'Feature': model_columns,
            'Importance': model.feature_importances_
        }).sort_values(by='Importance', ascending=False).head(10)
        imp_df['Feature'] = imp_df['Feature'].str.slice(0, 48)
        fig_imp = px.bar(
            imp_df.sort_values(by='Importance', ascending=True),
            x='Importance', y='Feature', orientation='h',
            color='Importance',
            color_continuous_scale=['#3b82f6', '#8b5cf6', '#ec4899']
        )
        st.plotly_chart(fig_imp, use_container_width=True)
