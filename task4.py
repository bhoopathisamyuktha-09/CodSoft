import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error,r2_score,mean_absolute_error
from sklearn.model_selection import cross_val_score
#Load the dataset
ad=pd.read_csv("advertising.csv")
print('==================================EDA====================================================================')
print("First 5 rows of the dataset:\n",ad.head())
print('---------------------------------------------------------------------------------------------------------')
print("Dataset information:")
ad.info()
print('---------------------------------------------------------------------------------------------------------')
print("Description of the data:\n",ad.describe())
print('---------------------------------------------------------------------------------------------------------')
print("Sum of null values in each column:\n",ad.isnull().sum())
#Histograms plot
fig,axis=plt.subplots(nrows=2,ncols=2,figsize=(10,10))
sns.histplot(ad['Sales'],kde=True,ax=axis[0][0])
axis[0][0].set_title('Sales Distribution')
sns.histplot(ad['TV'],kde=True,ax=axis[0][1])
axis[0][1].set_title('TV Distribution')
sns.histplot(ad['Radio'],kde=True,ax=axis[1][0])
axis[1][0].set_title('Radio Distribution')
sns.histplot(ad['Newspaper'],kde=True,ax=axis[1][1])
axis[1][1].set_title('Newspaper Distribution')
plt.tight_layout()
plt.show()
#Scatterplot
sns.set_style('darkgrid')
sns.scatterplot(x='TV',y='Sales',data=ad)
plt.title('TV vs Sales')
plt.show()
#Box Plot
sns.boxplot(x='Sales',data=ad)
plt.title('Distribution of Sales')
plt.show()
#Violin Plot
sns.violinplot(x='Sales',data=ad)
plt.title('Violin plot of Sales')
plt.show()
#Data Preparation
X=ad[['TV','Radio','Newspaper']]
y=ad['Sales']
print('=======================================Training and Testing==============================================')
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
print('X_train=\n',X_train.shape)
print('X_test=\n',X_test.shape)
print('y_train=\n',y_train.shape)
print('y_test=\n',y_test.shape)
print('=========================================Model Training==================================================')
rf=RandomForestRegressor(n_estimators=100,random_state=42,max_depth=15,min_samples_leaf=5,min_samples_split=10,max_features='sqrt')
rf.fit(X_train,y_train)
print("Random Forest Model trained successfully!")
print('=======================================Cross Validation=================================================')
cv_scores=cross_val_score(rf,X,y,cv=5,scoring='r2')
print("Cross_Validation accuracy: ",cv_scores)
print("Mean of cv accuracy: ",cv_scores.mean())
print('========================================Prediction======================================================')
train_pred=rf.predict(X_train)
y_pred=rf.predict(X_test)
print('Predicted values are:\n',y_pred)
print('====================================Training Vs Testing=================================================')
print(f"Train_R2: {r2_score(y_train,train_pred):.3f}")
print(f"Test_R2: {r2_score(y_test,y_pred):.3f}")
if r2_score(y_train,train_pred) - r2_score(y_test,y_pred) > 0.1:
    print('Possible overfitting detected')
else:
    print("Model generalises well")
print('=====================================Model Evaluation===================================================')
print("Mean Absolute Error (MAE): ",mean_absolute_error(y_test,y_pred))
print("Mean Squared Error (MSE): ",mean_squared_error(y_test,y_pred))
print("R^2 Score: ",r2_score(y_test,y_pred))
print('=======================================Feature Importance===============================================')
importances=rf.feature_importances_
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