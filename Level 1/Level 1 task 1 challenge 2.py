import pandas as pd

df = pd.read_excel(r"D:\Titanic-Dataset.csv.xlsx")

print("Initial Dataset Info:")
print(df.info())

print("\nMissing Values:")
print(df.isnull().sum())

df['Age'] = df['Age'].fillna(df['Age'].mean())

df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

if 'Cabin' in df.columns:
    df.drop(columns=['Cabin'], inplace=True)
duplicates = df.duplicated().sum()
df.drop_duplicates(inplace=True)

print("\nDuplicates Removed:", duplicates)

print("\nCleaned Dataset Info:")
print(df.info())

df.to_csv("cleaned_titanic.csv", index=False)

print("\nCleaned Dataset Saved as cleaned_titanic.csv")
