import streamlit as st
import pandas as pd
import plotly.express as px
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# Page Configuration
st.set_page_config(
    page_title="Customer Segmentation Dashboard",
    page_icon="📊",
    layout="wide"
)

# Title
st.title("📊 Customer Segmentation Dashboard")



# Load Dataset
df = pd.read_csv("Mall_Customers.csv")

# Sidebar Filters
st.sidebar.title("🔍 Filters")

gender = st.sidebar.multiselect(
    "Select Gender",
    options=df["Genre"].unique(),
    default=df["Genre"].unique()
)

age_range = st.sidebar.slider(
    "Select Age Range",
    int(df["Age"].min()),
    int(df["Age"].max()),
    (int(df["Age"].min()), int(df["Age"].max()))
)

filtered_df = df[
    (df["Genre"].isin(gender)) &
    (df["Age"] >= age_range[0]) &
    (df["Age"] <= age_range[1])
]

# Dataset Preview
st.subheader("📋 Dataset Preview")

st.dataframe(filtered_df)
st.info("""
### 📌 Dataset Insight
- This table displays the customer records after applying the selected filters.
- Users can interactively explore customer information such as Age, Gender, Annual Income, and Spending Score.
- The displayed data changes dynamically based on the selected filters.
""")

# Dashboard Summary
st.divider()

st.subheader("📈 Dashboard Summary")

col1, col2, col3, col4 = st.columns(4)

col1.metric("👥 Total Customers", len(filtered_df))
col2.metric("🎂 Average Age", round(filtered_df["Age"].mean(), 2))
col3.metric("💰 Average Income", round(filtered_df["Annual Income (k$)"].mean(), 2))
col4.metric("🛒 Average Spending", round(filtered_df["Spending Score (1-100)"].mean(), 2))
st.success(f"""
### 📈 Summary Insight
- Total Customers: **{len(filtered_df)}**
- Average Age: **{round(filtered_df['Age'].mean(),2)} years**
- Average Income: **{round(filtered_df['Annual Income (k$)'].mean(),2)} k$**
- Average Spending Score: **{round(filtered_df['Spending Score (1-100)'].mean(),2)}**
""")

# Customer Analysis
st.divider()

st.subheader("📊 Customer Analysis")

left, right = st.columns(2)

with left:

    gender_fig = px.pie(
        filtered_df,
        names="Genre",
        title="Customer Gender Distribution",
        hole=0.4,
        color_discrete_sequence=px.colors.qualitative.Set2
    )

    st.plotly_chart(gender_fig, use_container_width=True)

with right:

    gender_count = filtered_df["Genre"].value_counts().reset_index()
    gender_count.columns = ["Gender", "Count"]

    bar_fig = px.bar(
        gender_count,
        x="Gender",
        y="Count",
        title="Number of Customers by Gender",
        color="Gender"
    )

    st.plotly_chart(bar_fig, use_container_width=True)
    st.success("""
### 📌 Outcome
- The bar chart clearly compares the number of male and female customers.
- A taller bar indicates a larger customer base for that gender.
- This helps businesses understand customer demographics.
""")

# Age Distribution
st.divider()

st.subheader("📊 Age Distribution")

age_fig = px.histogram(
    filtered_df,
    x="Age",
    nbins=15,
    title="Customer Age Distribution",
    color_discrete_sequence=["royalblue"]
)

st.plotly_chart(age_fig, use_container_width=True)
st.info(f"""
### 📌 Outcome
- Average Customer Age: **{round(filtered_df['Age'].mean(),2)} years**
- The histogram shows which age groups visit the mall most frequently.
- Businesses can target advertisements based on the dominant age group.
""")

# Income Distribution
st.divider()

st.subheader("💰 Annual Income Distribution")

income_fig = px.histogram(
    filtered_df,
    x="Annual Income (k$)",
    nbins=15,
    title="Annual Income Distribution",
    color_discrete_sequence=["green"]
)

st.plotly_chart(income_fig, use_container_width=True)
st.success(f"""
### 💰 Outcome
- Average Annual Income: **{round(filtered_df['Annual Income (k$)'].mean(),2)} k$**
- This graph shows how customer income is distributed.
- High-income customers can be targeted with premium products.
""")

# Spending Score Distribution
st.divider()

st.subheader("🛒 Spending Score Distribution")

spending_fig = px.histogram(
    filtered_df,
    x="Spending Score (1-100)",
    nbins=15,
    title="Customer Spending Score Distribution",
    color_discrete_sequence=["orange"]
)

st.plotly_chart(spending_fig, use_container_width=True)
st.info(f"""
### 🛒 Outcome
- Average Spending Score: **{round(filtered_df['Spending Score (1-100)'].mean(),2)}**
- Customers with higher spending scores are more valuable.
- These customers can be rewarded with loyalty programs.
""")

# Income vs Spending
st.divider()

st.subheader("📍 Income vs Spending Score")

scatter_fig = px.scatter(
    filtered_df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    color="Genre",
    title="Income vs Spending Score",
    hover_data=["Age"]
)

st.plotly_chart(scatter_fig, use_container_width=True)
st.success("""
### 📍 Outcome
- Each dot represents one customer.
- Customers with high income and high spending are potential VIP customers.
- Customers with high income but low spending may need promotional offers.
- This visualization helps identify different customer behaviors.
""")

# K-Means Clustering
st.divider()

st.subheader("🤖 Customer Segmentation (K-Means)")

X = df[["Annual Income (k$)", "Spending Score (1-100)"]]

scaler = StandardScaler()

X_scaled = scaler.fit_transform(X)

kmeans = KMeans(
    n_clusters=5,
    random_state=42
)

df["Cluster"] = kmeans.fit_predict(X_scaled)

cluster_df = df[
    (df["Genre"].isin(gender)) &
    (df["Age"] >= age_range[0]) &
    (df["Age"] <= age_range[1])
]

cluster_fig = px.scatter(
    cluster_df,
    x="Annual Income (k$)",
    y="Spending Score (1-100)",
    color=cluster_df["Cluster"].astype(str),
    hover_data=["Age", "Genre"],
    title="Customer Segments"
)

st.plotly_chart(cluster_fig, use_container_width=True)
st.info("""
### 🤖 Machine Learning Outcome
- The K-Means algorithm divided customers into **5 distinct clusters**.
- Customers in the same cluster have similar purchasing behavior.
- Businesses can create personalized marketing strategies for each cluster.
- Customer segmentation improves customer satisfaction and business profits.
""")
st.divider()

st.subheader("📋 Cluster Summary")

summary = (
    cluster_df.groupby("Cluster")
    .agg({
        "Age": "mean",
        "Annual Income (k$)": "mean",
        "Spending Score (1-100)": "mean"
    })
    .round(2)
)

st.dataframe(summary)
st.success("""
### 📋 Cluster Analysis
- This table shows the average Age, Income, and Spending Score of each cluster.
- Businesses can easily compare customer groups.
- Each cluster represents a unique customer segment with different characteristics.
""")


csv = cluster_df.to_csv(index=False).encode("utf-8")

st.download_button(
    label="📥 Download Filtered Data",
    data=csv,
    file_name="customer_segments.csv",
    mime="text/csv"
)
st.divider()
st.divider()

st.header("💡 Business Recommendations")

st.success("""
### Key Findings

✅ Customers are successfully segmented using Machine Learning.

✅ High-income and high-spending customers should receive VIP memberships.

✅ High-income but low-spending customers should receive personalized discounts.

✅ Regular customers can be encouraged through loyalty and reward programs.

✅ Customer segmentation enables businesses to:
- Improve customer satisfaction
- Increase sales
- Enhance targeted marketing
- Optimize promotional campaigns
- Make better business decisions

### Conclusion

This dashboard demonstrates how Machine Learning and Data Visualization can help businesses understand customer behavior and make data-driven decisions.
""")

