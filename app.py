import streamlit as st
import pandas as pd
import joblib

st.set_page_config(page_title="Customer Churn Predictor", page_icon="📉", layout="wide")

# ---------- Load the saved pipeline once ----------
@st.cache_resource
def load_model():
    return joblib.load("churn_model.joblib")

model = load_model()
FEATURES = list(model.named_steps["prep"].feature_names_in_)  # exact columns/order used in training

def risk_band(p):
    # same cut-offs as your notebook: 0-0.4 Low, 0.4-0.7 Medium, 0.7-1 High
    if p < 0.4:
        return "Low"
    if p < 0.7:
        return "Medium"
    return "High"

# ---------- Input definitions: (label, min, max, default = training median) ----------
NUM_INPUTS = {
    "Age": (18, 90, 38),
    "Membership_Years": (0.0, 15.0, 2.5),
    "Login_Frequency": (0, 60, 11),
    "Session_Duration_Avg": (0.0, 120.0, 27.0),
    "Pages_Per_Session": (0.0, 40.0, 8.3),
    "Cart_Abandonment_Rate": (0.0, 100.0, 58.5),
    "Wishlist_Items": (0, 30, 4),
    "Total_Purchases": (0, 100, 12),
    "Average_Order_Value": (0.0, 2000.0, 111.73),
    "Days_Since_Last_Purchase": (0, 365, 21),
    "Discount_Usage_Rate": (0.0, 100.0, 40.32),
    "Returns_Rate": (0.0, 100.0, 5.5),
    "Email_Open_Rate": (0.0, 100.0, 19.3),
    "Customer_Service_Calls": (0, 30, 5),
    "Product_Reviews_Written": (0, 30, 3),
    "Social_Media_Engagement_Score": (0.0, 100.0, 26.1),
    "Mobile_App_Usage": (0.0, 100.0, 18.5),
    "Payment_Method_Diversity": (1, 8, 2),
    "Lifetime_Value": (0.0, 10000.0, 1250.79),
    "Credit_Balance": (0.0, 10000.0, 1961.0),
}
CAT_INPUTS = {
    "Gender": ["Female", "Male", "Other"],
    "Country": ["Australia", "Canada", "France", "Germany", "India", "Japan", "UK", "USA"],
    "Signup_Quarter": ["Q1", "Q2", "Q3", "Q4"],
}

st.title("📉 Customer Churn Predictor")
st.caption("Estimate how likely a customer is to churn, then see which factors matter most overall.")

tab_single, tab_batch, tab_drivers = st.tabs(["Single customer", "Batch (CSV)", "Top churn drivers"])

# ---------- Tab 1: one customer ----------
with tab_single:
    st.subheader("Enter customer details")
    row = {}

    c1, c2, c3 = st.columns(3)
    with c1:
        for col in ["Gender", "Country", "Signup_Quarter"]:
            row[col] = st.selectbox(col.replace("_", " "), CAT_INPUTS[col])

    num_cols = list(NUM_INPUTS)
    cols = st.columns(4)
    for i, name in enumerate(num_cols):
        lo, hi, default = NUM_INPUTS[name]
        with cols[i % 4]:
            is_int = isinstance(lo, int) and isinstance(hi, int) and isinstance(default, int)
            row[name] = st.number_input(
                name.replace("_", " "),
                min_value=lo, max_value=hi, value=default,
                step=1 if is_int else 0.1,
            )

    if st.button("Predict churn risk", type="primary"):
        X = pd.DataFrame([row])[FEATURES]   # same columns, same order as training
        p = float(model.predict_proba(X)[0, 1])
        band = risk_band(p)

        m1, m2 = st.columns(2)
        m1.metric("Churn probability", f"{p:.1%}")
        m2.metric("Risk level", band)
        st.progress(min(max(p, 0.0), 1.0))

        if band == "High":
            st.error("High risk: consider a retention offer or a personal follow-up.")
        elif band == "Medium":
            st.warning("Medium risk: worth monitoring and a light-touch engagement.")
        else:
            st.success("Low risk: this customer looks stable.")

# ---------- Tab 2: batch ----------
with tab_batch:
    st.subheader("Score many customers at once")
    st.write("Upload a CSV with the same columns as your training data (without `City` and `Churned`).")
    file = st.file_uploader("CSV file", type="csv")
    if file is not None:
        new = pd.read_csv(file)
        missing = [c for c in FEATURES if c not in new.columns]
        if missing:
            st.error(f"Missing columns: {missing}")
        else:
            res = new.copy()
            res["Churn probability"] = model.predict_proba(new[FEATURES])[:, 1]
            res["Risk"] = res["Churn probability"].apply(risk_band)
            res = res.sort_values("Churn probability", ascending=False)

            st.bar_chart(res["Risk"].value_counts().reindex(["Low", "Medium", "High"]).fillna(0))
            st.dataframe(res, use_container_width=True)
            st.download_button("Download results", res.to_csv(index=False).encode(),
                               "churn_predictions.csv", "text/csv")

# ---------- Tab 3: global drivers ----------
with tab_drivers:
    st.subheader("What drives churn in this model?")
    names = model.named_steps["prep"].get_feature_names_out()
    imp = pd.Series(model.named_steps["clf"].feature_importances_, index=names)
    imp.index = [n.split("__", 1)[-1] for n in imp.index]
    top = imp.sort_values(ascending=False).head(10)
    st.bar_chart(top)
    st.caption("Importance shows how much the model relies on each feature overall. "
               "It does not say whether a higher value raises or lowers churn.")