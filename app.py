import streamlit as st
import pandas as pd
import numpy as np
import joblib

kmeans = joblib.load("kmeans_model.pkl")
scaler = joblib.load("scaler.pkl")

st.set_page_config(page_title="Customer Segmentation Dashboard", layout="wide")
st.title("🛍️ Customer Segmentation Dashboard")
st.caption("Machine Learning Powered Customer Intelligence System")
st.info("Enter customer details from the sidebar to identify customer segment and business strategy.")

st.markdown("---")

st.sidebar.title("📋 Customer Details")

st.sidebar.subheader("👤 Demographics")
age = st.sidebar.number_input("Age",min_value= 18, max_value = 100, value= 35)
income = st.sidebar.number_input("Income",min_value= 0, max_value = 200000, value= 50000)

st.sidebar.subheader("🛒 Purchasing Behavior")
total_spending = st.sidebar.number_input("Total Spending (sum of purchases)",min_value= 0, max_value = 5000, value= 1000)
num_web_purchases = st.sidebar.number_input("Number of Web Purchases",min_value= 0, max_value = 100, value= 10)
num_store_purchases = st.sidebar.number_input("Number of Store Purchases",min_value= 0, max_value = 100, value= 10)
num_web_visits = st.sidebar.number_input("Number of Web Visits per Month",min_value= 0, max_value = 50, value= 3)
recency = st.sidebar.number_input("Recency (days since last purchase)",min_value= 0, max_value = 365, value= 30)


input_data = pd.DataFrame({
    "Age" : [age],
    "Income" : [income],
    "Total_Spending" : [total_spending],
    "NumWebPurchases" : [num_web_purchases],
    "NumStorePurchases" : [num_store_purchases],
    "NumWebVisitsMonth" : [num_web_visits],
    "Recency" : [recency],
})


#Scale the Inputs

input_scaled = scaler.transform(input_data)

segment_names = {
    0: "Premium Customers",
    1: "Window Shoppers",
    2: "Digital Browsers",
    3: "Underperforming Customers",
    4: "Loyal Customers",
    5: "Store-Oriented Premium Customers"
}

recommendations = {
    0: "Target with premium offers and loyalty rewards.",
    1: "Use discounts and retargeting ads.",
    2: "Improve online offers and engagement.",
    3: "Send personalized offers to increase spending.",
    4: "Reward with loyalty programs.",
    5: "Promote in-store exclusive products."
}
cluster_info = pd.DataFrame({
    "Cluster": [0, 1, 2, 3, 4, 5],
    "Segment Name": [
        "Premium Customers",
        "Window Shoppers",
        "Digital Browsers",
        "Underperforming Customers",
        "Loyal Customers",
        "Store-Oriented Premium Customers"
    ],
    "Business Meaning": [
        "High income customers with strong spending behavior",
        "Low spending customers with high browsing activity",
        "Customers with high online engagement but low spending",
        "Moderate income customers with low purchase activity",
        "Frequent buyers with consistent purchasing behavior",
        "High-value customers preferring in-store purchases"
    ]
})


if st.button("Predict Segmentation"):

    cluster = kmeans.predict(input_scaled)[0]
    segment = segment_names[cluster]
    advice = recommendations[cluster]

    tab1, tab2, tab3 = st.tabs([
        "📊 Prediction",
        "📋 Customer Summary",
        "📈 Cluster Insights"
    ])

    with tab1:
        col1, col2 = st.columns(2)

        with col1:

            st.success(f"🎯 Predicted Segment:\n\nCluster {cluster} - {segment}")

        with col2:

            st.metric(
            label="Cluster ID",
            value=f"{cluster}"
        )


        st.subheader("💡 Business Recommendation")
        st.warning(advice)
        st.caption("Business strategies are generated based on customer purchasing behavior and engagement patterns.")

        st.markdown("---")
        st.subheader("🧠 Customer Insights")

        if income > 100000:
            st.info("💰 High income customer with premium purchasing potential.")

        if num_web_visits > 15:
            st.warning("🌐 Customer shows high browsing activity with possible purchase intent.")

        if total_spending < 500:
            st.warning("🛒 Low spending activity detected.")

        if recency > 100:
            st.error("⚠️ Customer may be at risk of churn due to long inactivity.")

        if total_spending > 3000:
            st.success("⭐ High-value customer with strong spending behavior.")
        else:
            st.success("✅ Customer shows balanced purchasing behavior.")

    with tab2:
        summary_col1, summary_col2 = st.columns(2)

        with summary_col1:

            st.markdown(f"""
            ### 👤 Customer Profile

            - **Age:** {age}
            - **Income:** Rs.{income}
            - **Recency:** {recency} days
            """)

        with summary_col2:

            st.markdown(f"""
            ### 🛒 Purchase Behavior

            - **Total Spending:** Rs.{total_spending}
            - **Web Purchases:** {num_web_purchases}
            - **Store Purchases:** {num_store_purchases}
            """)

    with tab3:
        st.subheader("📈 Cluster Explanation")
        st.dataframe(cluster_info)

st.markdown("---")
st.caption("Developed by Pavithra • Machine Learning • Streamlit • Customer Analytics")