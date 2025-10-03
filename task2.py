import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

# Dataset load karna
df = pd.read_excel("Titanic_Sample.xlsx")

# --- Data Cleaning ---
# Missing values check
print(df.isnull().sum())

# Age ke missing values median se fill karna
df['Age'].fillna(df['Age'].median(), inplace=True)

# Cabin column drop karna
df.drop(columns=['Cabin'], inplace=True)

# Embarked ke missing values mode se fill karna
df['Embarked'].fillna(df['Embarked'].mode()[0], inplace=True)

# Data types correct karna
df['Pclass'] = df['Pclass'].astype('category')
df['Sex'] = df['Sex'].astype('category')
df['Embarked'] = df['Embarked'].astype('category')
df['Survived'] = df['Survived'].astype('category')

# --- EDA ---
# Descriptive statistics
print(df.describe())
print(df.info())

# Univariate Analysis
plt.figure(figsize=(6,4))
sns.countplot(x='Survived', data=df)
plt.title('Survival Count')
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(x='Sex', data=df)
plt.title('Gender Distribution')
plt.show()

plt.figure(figsize=(6,4))
sns.histplot(df['Age'], bins=10, kde=True)
plt.title('Age Distribution')
plt.show()

# Bivariate Analysis
plt.figure(figsize=(6,4))
sns.countplot(x='Survived', hue='Sex', data=df)
plt.title('Survival by Gender')
plt.show()

plt.figure(figsize=(6,4))
sns.countplot(x='Survived', hue='Pclass', data=df)
plt.title('Survival by Class')
plt.show()

plt.figure(figsize=(6,4))
sns.boxplot(x='Survived', y='Age', data=df)
plt.title('Age vs Survival')
plt.show()

# Multivariate Analysis
plt.figure(figsize=(8,5))
sns.heatmap(pd.crosstab(df['Sex'], df['Pclass'], df['Survived'], aggfunc='count').fillna(0), annot=True)
plt.title('Gender + Class + Survival')
plt.show()
