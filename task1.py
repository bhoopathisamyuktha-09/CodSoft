import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score,classification_report,confusion_matrix
#Load the dataset
titanic=pd.read_csv("Titanic-Dataset.csv")
print('==================================EDA===================================================================')
print("First 5 rows: \n",titanic.head())
print('--------------------------------------------------------------------------------------------------------')
print("Dataset Information:")
titanic.info()
print('--------------------------------------------------------------------------------------------------------')
print("Description of the data:\n",titanic.describe())
print('--------------------------------------------------------------------------------------------------------')
print("Value counts=\n",titanic['Sex'].value_counts())
#Drop unnecessary colunms
titanic.drop(['PassengerId','Name','Ticket'], axis=1, inplace=True)
#Count Plot
sns.countplot(x='Sex',data=titanic)
plt.title('Sex Distribution')
plt.show()
#PiePlot
titanic['Survived'].value_counts().plot.pie(autopct="%1.1f%%",startangle=90)
plt.title("Survival Distribution")
plt.show()
#histograms
fig,axis=plt.subplots(nrows=2,ncols=2,figsize=(10,8))
sns.histplot(titanic['Age'],kde=True,ax=axis[0][0])
axis[0][0].set_title('Age Distribution')
sns.histplot(titanic['Fare'],kde=True,ax=axis[0][1])
axis[0][1].set_title('Fare Distribution')
sns.histplot(titanic['SibSp'],kde=True,ax=axis[1][0])
axis[1][0].set_title('SibSp Distribution')
sns.histplot(titanic['Parch'],kde=True,ax=axis[1][1])
axis[1][1].set_title('Parch Distribution')
plt.tight_layout()
plt.show()
#Scatterplots
sns.set_style('darkgrid')
plt.title('Age vs Fare')
sns.scatterplot(data=titanic,x='Age',y='Fare',hue='Survived')
plt.show()
#Box Plot
sns.boxplot(x='Pclass',y='Age',data=titanic)
plt.title('Distribution of Age by Passenger Class')
plt.show()
#Violin Plot
sns.violinplot(x='Survived',y='Fare',data=titanic)
plt.title('Distribution of Fare by Survival Status')
plt.show()
#Handling Missing Values
titanic['Age']=titanic['Age'].fillna(titanic['Age'].median())
titanic['Cabin']=titanic['Cabin'].fillna(titanic['Cabin'].mode()[0])
titanic['Embarked']=titanic['Embarked'].fillna(titanic['Embarked'].mode()[0])
#Data Preparation
X=titanic[['Pclass', 'Sex', 'Age', 'Fare', 'SibSp', 'Parch', 'Embarked']]
y=titanic['Survived']
#Convert categorical data into numerical data
X = pd.get_dummies(X, drop_first=True)
print('=======================================Training and Testing==============================================')
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
print("X_train=\n",X_train.shape)
print("X_test=\n",X_test.shape)
print("y_train=\n",y_train.shape)
print("y_test=\n",y_test.shape)
print('==================================Checking Missing Values=================================================')
print("Missing values in training set;\n",X_train.isnull().sum())
print('===============================Class Distribution Check===================================================')
print("Survival class distribution:")
print(y.value_counts(normalize=True))
print('=========================================Model Training===================================================')
model=RandomForestClassifier(n_estimators=100,random_state=42,class_weight='balanced')
model.fit(X_train,y_train)
print('Random Forest Model trained successfully')
print('========================================Prediction========================================================')
y_pred=model.predict(X_test)
print("Predicted Values-\n",y_pred[:10])
print('=====================================Model Evaluation=====================================================')
accuracy=accuracy_score(y_test,y_pred)
print("Random Forest Accuracy=",accuracy)
print("Classification Report=\n",classification_report(y_test,y_pred))
cm=confusion_matrix(y_test,y_pred)
print("Confusion matrix=\n",cm)
#Visualization of output
sns.heatmap(cm,annot=True,cmap='Blues',fmt='d')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()
print('=======================================Feature Importance=================================================')
importances=model.feature_importances_
feature_names=X.columns
feature_importance_df=pd.DataFrame({'Feature':feature_names,'Importance':importances})
feature_importance_df=feature_importance_df.sort_values(by='Importance',ascending=False)
print('Feature Importances:\n',feature_importance_df.head(10))
#Plot Feature Importance
plt.figure(figsize=(10,10))
sns.barplot(x='Importance',y='Feature',data=feature_importance_df.head(10))
plt.title('Feature Importance')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.tight_layout()
plt.show()
print('=============================================END=========================================================')