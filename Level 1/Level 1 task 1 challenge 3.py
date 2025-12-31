import pandas as pd
import matplotlib.pyplot as plt
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report

# Load dataset (Excel file)
df = pd.read_excel(r"D:\Certify technologies\Provided datasets\drug200.csv.xlsx")

print("\nDataset Preview:\n")
print(df.head())

# Encode categorical columns
df['Sex'] = df['Sex'].map({'F': 0, 'M': 1})
df['BP'] = df['BP'].map({'LOW': 0, 'NORMAL': 1, 'HIGH': 2})
df['Cholesterol'] = df['Cholesterol'].map({'NORMAL': 0, 'HIGH': 1})

# Features & Target
X = df.drop('Drug', axis=1)
y = df['Drug']

# Train-Test Split
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

# Train Decision Tree Model
model = DecisionTreeClassifier(criterion="entropy")
model.fit(X_train, y_train)

# Predictions
y_pred = model.predict(X_test)

# Output Results
print("\nAccuracy Score:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# ---------------- CLEAN VISUALIZATION ----------------
plt.figure(figsize=(16, 8), dpi=200)

plot_tree(
    model,
    feature_names=X.columns,
    class_names=model.classes_,
    filled=True,
    rounded=True,
    max_depth=3,
    fontsize=9
)

plt.title("Simplified Decision Tree – Drug Classification", fontsize=14)
plt.show()
