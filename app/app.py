import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
import pickle
from pathlib import Path

# ----------------------------
# Page config
# ----------------------------
st.set_page_config(
    page_title="Customer Segmentation App",
    page_icon="📊",
    layout="wide"
)

# ----------------------------
# Paths
# ----------------------------
BASE_DIR = Path(__file__).resolve().parent.parent
DATA_PATH = BASE_DIR / "data" / "Mall_Customers_Enhanced.xlsx"
MODEL_PATH = BASE_DIR / "models" / "kmeans_model.pkl"

# ----------------------------
# Load data
# ----------------------------
@st.cache_data
def load_data(path):
    return pd.read_excel(path)

@st.cache_resource
def load_model(path):
    with open(path, "rb") as f:
        return pickle.load(f)

df = load_data(DATA_PATH)
kmeans = load_model(MODEL_PATH)

# ----------------------------
# Recreate clusters
# ----------------------------
X = df[['Annual Income (k$)', 'Spending Score (1-100)']]
df['Cluster'] = kmeans.predict(X)

cluster_names = {
    0: 'Average Customers',
    1: 'VIP Customers',
    2: 'Impulsive Customers',
    3: 'Target Customers',
    4: 'Budget Customers'
}

df['Cluster Label'] = df['Cluster'].map(cluster_names)

# ----------------------------
# App header
# ----------------------------
st.title("📊 Mall Customer Segmentation Dashboard")
st.markdown(
    """
    Predict customer segments based on **Annual Income** and **Spending Score**,
    and explore customer behavior using interactive filters.
    """
)

# ----------------------------
# Sidebar filters
# ----------------------------
st.sidebar.header("🔎 Filters")

location_options = ["All"] + sorted(df["Location"].dropna().unique().tolist())
visit_time_options = ["All"] + sorted(df["Visit Time"].dropna().unique().tolist())
customer_type_options = ["All"] + sorted(df["Customer Type"].dropna().unique().tolist())

selected_location = st.sidebar.selectbox("Location", location_options)
selected_visit_time = st.sidebar.selectbox("Visit Time", visit_time_options)
selected_customer_type = st.sidebar.selectbox("Customer Type", customer_type_options)

# ----------------------------
# Filter data
# ----------------------------
filtered_df = df.copy()

if selected_location != "All":
    filtered_df = filtered_df[filtered_df["Location"] == selected_location]

if selected_visit_time != "All":
    filtered_df = filtered_df[filtered_df["Visit Time"] == selected_visit_time]

if selected_customer_type != "All":
    filtered_df = filtered_df[filtered_df["Customer Type"] == selected_customer_type]

# ----------------------------
# Sidebar prediction inputs
# ----------------------------
st.sidebar.header("🧠 Predict Customer Segment")

age = st.sidebar.number_input("Age", min_value=1, max_value=100, value=25)
income = st.sidebar.number_input("Annual Income (k$)", min_value=1, max_value=200, value=50)
spending = st.sidebar.number_input("Spending Score (1-100)", min_value=1, max_value=100, value=50)

predict_btn = st.sidebar.button("Predict Cluster")

# ----------------------------
# KPI cards
# ----------------------------
col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Customers", len(filtered_df))
col2.metric("Average Income", f"{filtered_df['Annual Income (k$)'].mean():.1f} k$")
col3.metric("Average Spending", f"{filtered_df['Spending Score (1-100)'].mean():.1f}")
col4.metric("Avg Transaction", f"${filtered_df['Transaction Amount'].mean():,.0f}")

st.markdown("---")

# ----------------------------
# Main layout
# ----------------------------
left_col, right_col = st.columns([2, 1])

with left_col:
    st.subheader("Customer Segmentation Map")

    fig, ax = plt.subplots(figsize=(10, 6))

    for label in filtered_df['Cluster Label'].dropna().unique():
        cluster_data = filtered_df[filtered_df['Cluster Label'] == label]
        ax.scatter(
            cluster_data['Annual Income (k$)'],
            cluster_data['Spending Score (1-100)'],
            label=label,
            alpha=0.7
        )

    if predict_btn:
        ax.scatter(
            income,
            spending,
            s=250,
            marker='X',
            label='Your Input'
        )

    ax.set_title("Customer Segments by Income and Spending")
    ax.set_xlabel("Annual Income (k$)")
    ax.set_ylabel("Spending Score (1-100)")
    ax.legend()
    st.pyplot(fig)

with right_col:
    st.subheader("Filter Summary")
    st.write(f"**Location:** {selected_location}")
    st.write(f"**Visit Time:** {selected_visit_time}")
    st.write(f"**Customer Type:** {selected_customer_type}")

    st.subheader("Top Segment Counts")
    segment_counts = filtered_df["Cluster Label"].value_counts()
    st.dataframe(segment_counts.rename_axis("Segment").reset_index(name="Count"), use_container_width=True)

# ----------------------------
# Prediction result
# ----------------------------
if predict_btn:
    user_data = [[income, spending]]
    predicted_cluster = kmeans.predict(user_data)[0]
    predicted_label = cluster_names[predicted_cluster]

    st.markdown("---")
    st.subheader("🧠 Prediction Result")
    st.success(f"Predicted Segment: {predicted_label}")

    if predicted_label == "VIP Customers":
        st.write("These customers have high income and high spending. They are highly valuable and should be retained with loyalty strategies.")
    elif predicted_label == "Target Customers":
        st.write("These customers have high income but low spending. They are strong targets for promotional campaigns and engagement strategies.")
    elif predicted_label == "Impulsive Customers":
        st.write("These customers have low income but high spending. They spend actively despite lower income and may respond well to product recommendations.")
    elif predicted_label == "Budget Customers":
        st.write("These customers have low income and low spending. They are careful spenders and may prefer discounts or affordable options.")
    else:
        st.write("These customers show average income and average spending behavior. They represent a stable middle customer group.")

    pred_col1, pred_col2, pred_col3 = st.columns(3)
    pred_col1.info(f"**Age:** {age}")
    pred_col2.info(f"**Annual Income:** {income} k$")
    pred_col3.info(f"**Spending Score:** {spending}")

# ----------------------------
# Extra insights
# ----------------------------
st.markdown("---")
st.subheader("📋 Filtered Customer Data")
st.dataframe(filtered_df, use_container_width=True)

st.subheader("📈 Average Spending by Visit Time")
visit_spending = filtered_df.groupby("Visit Time")["Spending Score (1-100)"].mean().sort_values()

fig2, ax2 = plt.subplots(figsize=(8, 4))
ax2.bar(visit_spending.index, visit_spending.values)
ax2.set_xlabel("Visit Time")
ax2.set_ylabel("Average Spending Score")
ax2.set_title("Average Spending Score by Visit Time")
st.pyplot(fig2)

st.subheader("📍 Average Transaction Amount by Location")
location_transaction = filtered_df.groupby("Location")["Transaction Amount"].mean().sort_values()

fig3, ax3 = plt.subplots(figsize=(8, 4))
ax3.bar(location_transaction.index, location_transaction.values)
ax3.set_xlabel("Location")
ax3.set_ylabel("Average Transaction Amount")
ax3.set_title("Average Transaction Amount by Location")
plt.xticks(rotation=20)
st.pyplot(fig3)