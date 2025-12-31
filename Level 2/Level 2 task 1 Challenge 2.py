import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.svm import SVC
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score, mean_squared_error

# Load dataset
df = pd.read_excel(r"D:\Certify technologies\Provided datasets\crime_dataset_india.csv.xlsx")

print("\nDataset Preview:\n")
print(df.head())

# Fill missing values
df = df.ffill()

# Convert date columns
df['Date Reported'] = pd.to_datetime(df['Date Reported'])
df['Date Case Closed'] = pd.to_datetime(df['Date Case Closed'], errors='coerce')

# Create new feature: Days to close case
df['Days_To_Close'] = (df['Date Case Closed'] - df['Date Reported']).dt.days
df['Days_To_Close'] = df['Days_To_Close'].fillna(0)

# Encode target column
encoder = LabelEncoder()
df['Case_Closed_Encoded'] = encoder.fit_transform(df['Case Closed'])

# Features & Targets
X = df[['Report Number']]
y_class = df['Case_Closed_Encoded']
y_reg = df['Days_To_Close']

# Train-Test Split
X_train, X_test, y_train_cls, y_test_cls = train_test_split(
    X, y_class, test_size=0.2, random_state=42)

_, _, y_train_reg, y_test_reg = train_test_split(
    X, y_reg, test_size=0.2, random_state=42)

# Scale features
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

# ---------- SVM CLASSIFICATION ----------
svm = SVC()
svm.fit(X_train, y_train_cls)
svm_pred = svm.predict(X_test)

print("\nSVM Accuracy (Case Closed Prediction):", accuracy_score(y_test_cls, svm_pred))

# ---------- REGRESSION ----------
lr = LinearRegression()
lr.fit(X_train, y_train_reg)
lr_pred = lr.predict(X_test)

print("Regression MSE (Days To Close):", mean_squared_error(y_test_reg, lr_pred))

# ---------- VISUALIZATIONS ----------

# 1️⃣ Actual vs Predicted Days To Close
plt.figure()
plt.scatter(y_test_reg, lr_pred)
plt.xlabel("Actual Days To Close")
plt.ylabel("Predicted Days To Close")
plt.title("Actual vs Predicted Case Closure Time")
plt.show()

# 2️⃣ Bar Chart - Case Closed Distribution
df['Case Closed'].value_counts().plot(kind='bar')
plt.title("Case Closed Distribution")
plt.xlabel("Case Closed Status")
plt.ylabel("Number of Cases")
plt.show()

# 3️⃣ Line Graph - Monthly Crime Report Trend
df['Date Reported'].dt.month.value_counts().sort_index().plot()
plt.title("Monthly Crime Report Trend")
plt.xlabel("Month")
plt.ylabel("Number of Reports")
plt.show()
