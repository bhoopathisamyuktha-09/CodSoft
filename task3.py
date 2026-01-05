import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report, confusion_matrix
#Load the dataset
iris=pd.read_csv('IRIS.csv')
print('==================================EDA===================================================================')
print("First 5 rows are:\n",iris.head())
print('---------------------------------------------------------------------------------------------------------')
print("Dataset Information:")
iris.info()
print('--------------------------------------------------------------------------------------------------------')
print("Description of the data:\n",iris.describe())
print('--------------------------------------------------------------------------------------------------------')
print("Value counts=\n",iris['species'].value_counts())
#Count Plot
sns.countplot(x='species',data=iris)
plt.title('Count Of Each Species')
plt.show()
#Pieplot
plt.figure(figsize=(8, 8))
values = iris['species'].value_counts()
labels = values.index
plt.pie(
    values,
    autopct='%1.1f%%',
    startangle=90
)
plt.legend(
    labels,
    title="Species",
    loc="center left",
    bbox_to_anchor=(1.05, 0.5)  
)
plt.title("Species Distribution")
plt.show()
#Histograms
fig, axes = plt.subplots(nrows=2, ncols=2, figsize=(10, 10))
sns.histplot(iris['sepal_length'],kde=True,ax=axes[0][0])
axes[0][0].set_title('Sepal Length Distribution')
sns.histplot(iris['sepal_width'],kde=True,ax=axes[0][1])
axes[0][1].set_title('Sepal Width Distribution')
sns.histplot(iris['petal_length'],kde=True,ax=axes[1][0])
axes[1][0].set_title('Petal Length Distribution')
sns.histplot(iris['petal_width'],kde=True,ax=axes[1][1])
axes[1][1].set_title('Petal Width Distribution')
plt.tight_layout()
plt.show()
#Scatterplots
sns.set_style('darkgrid')
plt.title('Sepal length vs Sepal width')
sns.scatterplot(data=iris,x='sepal_length',y='sepal_width',hue='species')
plt.show()
sns.set_style('darkgrid')
plt.title('Petal length vs Petal width')
sns.scatterplot(data=iris,x='petal_length',y='petal_width',hue='species')
plt.show()
#Box Plot
sns.boxplot(x='species',y='sepal_length',data=iris)
plt.title('Distribution of Sepal Length by Species')
plt.show()
#Violin Plot
sns.violinplot(x='species',y='sepal_width',data=iris)
plt.title('Distribution of Sepal Width by Species')
plt.show()
#Data Preparation
X=iris.drop('species',axis=1)
y=iris['species']
print('=======================================Training and Testing===============================================')
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42,stratify=y)
print("X_train=\n",X_train.shape)
print("X_test=\n",X_test.shape)
print("y_train=\n",y_train.shape)
print("y_test=\n",y_test.shape)
print('=========================================Model Training===================================================')
print("Training the Random Forest Model...")
model = RandomForestClassifier(n_estimators=100, random_state=42,n_jobs=-1,max_depth=5,min_samples_split=2)
model.fit(X_train, y_train)
print("Random Forest Model trained successfully")
print('========================================Prediction========================================================')
y_pred=model.predict(X_test)
print("Predicted Values=\n",y_pred)
print('=====================================Model Evaluation====================================================')
accuracy=accuracy_score(y_test,y_pred)
print(f"Accuracy: {accuracy :.4f}%")
cm=confusion_matrix(y_test,y_pred)
print("Confusion Matrix:\n",cm)
print("Classification Report:\n",classification_report(y_test,y_pred))
#Visualization of output
sns.heatmap(cm,annot=True,cmap='Blues',fmt='d')
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.title("Confusion Matrix")
plt.show()
print('=======================================Feature Importance===============================================')
importances=model.feature_importances_
feature_names=X.columns
feature_importance_df=pd.DataFrame({'Feature':feature_names,'Importance':importances})
feature_importance_df=feature_importance_df.sort_values(by='Importance',ascending=False)
print('Feature Importances:\n',feature_importance_df)
#Plot Feature Importance
sns.barplot(x='Importance',y='Feature',data=feature_importance_df)
plt.title('Feature Importance')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.tight_layout()
plt.show()
print('=============================================END=======================================================')
