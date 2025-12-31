import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.preprocessing import StandardScaler

# ---------- Load Dataset ----------
df = pd.read_excel(r"D:\Certify technologies\Provided datasets\Copy of Online Retail.xlsx")

st.title("Retail Customer Segmentation using K-Means")

st.subheader("Dataset Preview")
st.dataframe(df.head().astype(str))   # FIX for ArrowTypeError

# ---------- Data Preprocessing ----------
df = df.dropna(subset=['CustomerID'])
df['TotalPrice'] = df['Quantity'] * df['UnitPrice']

rfm = df.groupby('CustomerID').agg({
    'InvoiceNo': 'count',
    'Quantity': 'sum',
    'TotalPrice': 'sum'
})

rfm.columns = ['Frequency', 'Quantity', 'Monetary']

st.subheader("RFM Table")
st.dataframe(rfm.head().astype(str))  # FIX for ArrowTypeError

# ---------- Scaling ----------
scaler = StandardScaler()
rfm_scaled = scaler.fit_transform(rfm)

# ---------- Elbow Method ----------
wcss = []
for i in range(1,11):
    kmeans = KMeans(n_clusters=i, random_state=42)
    kmeans.fit(rfm_scaled)
    wcss.append(kmeans.inertia_)

st.subheader("Elbow Method")
fig1, ax1 = plt.subplots()
ax1.plot(range(1,11), wcss)
ax1.set_xlabel("Number of Clusters")
ax1.set_ylabel("WCSS")
ax1.set_title("Elbow Method")
st.pyplot(fig1)

# ---------- Apply K-Means ----------
kmeans = KMeans(n_clusters=4, random_state=42)
rfm['Cluster'] = kmeans.fit_predict(rfm_scaled)

# ---------- Visualization ----------
st.subheader("Customer Segmentation")
fig2, ax2 = plt.subplots()
ax2.scatter(rfm['Frequency'], rfm['Monetary'], c=rfm['Cluster'])
ax2.set_xlabel("Frequency")
ax2.set_ylabel("Monetary Value")
ax2.set_title("Customer Clusters")
st.pyplot(fig2)

# ---------- Customer Search ----------
st.subheader("Search Customer Segment")
cust_id = st.number_input("Enter Customer ID", min_value=int(rfm.index.min()), max_value=int(rfm.index.max()))

if cust_id in rfm.index:
    st.success("Customer Found")
    st.write(rfm.loc[cust_id])
else:
    st.warning("Customer ID not found")
