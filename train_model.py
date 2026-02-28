import pandas as pd
import numpy as np
import pickle
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score

# Load Dataset
data = pd.read_csv("titanic.csv")

# Feature Selection
data = data[['Pclass','Sex','Age','SibSp','Parch','Embarked','Survived']]

# Data Cleaning
data['Age'].fillna(data['Age'].median(), inplace=True)

# Encoding
data['Sex'] = data['Sex'].map({'male':0,'female':1})
data['Embarked'] = data['Embarked'].map({'S':0,'C':1,'Q':2})
data['Embarked'].fillna(0,inplace=True)

# Split Data
X = data.drop('Survived',axis=1)
y = data['Survived']

X_train,X_test,y_train,y_test = train_test_split(
X,y,test_size=0.2,random_state=42)

# Train Model
model = RandomForestClassifier(n_estimators=200)

model.fit(X_train,y_train)

# Accuracy
pred = model.predict(X_test)
acc = accuracy_score(y_test,pred)

print("Accuracy:",acc)

# Save Model
pickle.dump(model,open("titanic_model.pkl","wb"))

print("Model Saved Successfully")