import pandas as pd
from sklearn.preprocessing import MinMaxScaler, StandardScaler

df = pd.read_csv("Titanic-Dataset.csv")

print(df.head())

print("Количество пропусков в каждом столбце:")
print(df.isnull().sum())

df['Age'] = df['Age'].fillna(df['Age'].median())
df['Cabin'] = df['Cabin'].fillna('Unknown')
df['Embarked'] = df['Embarked'].fillna(df['Embarked'].mode()[0])

print("После заполнения пропусков:")
print(df.isnull().sum())
print(df.head())

scaler = MinMaxScaler()
numeric_cols = ['Age', 'Fare']
df[numeric_cols] = scaler.fit_transform(df[numeric_cols])

categorical_cols = ['Sex', 'Embarked', 'Cabin', 'Pclass']
df = pd.get_dummies(df, columns=categorical_cols, drop_first=True)

print("\nПервые строки после нормализации и кодирования категориальных признаков:")
print(df.head())