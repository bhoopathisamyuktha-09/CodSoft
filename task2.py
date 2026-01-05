import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestRegressor
from sklearn.metrics import mean_squared_error,r2_score,mean_absolute_error
#Load the dataset
movie_ratings=pd.read_csv("IMDb Movies India.csv",encoding='latin-1')
print('==================================EDA===================================================================')
print("Few rows of movie ratings:\n",movie_ratings.head())
print('--------------------------------------------------------------------------------------------------------')
print("Movie Ratings Data Info:")
movie_ratings.info()
print('--------------------------------------------------------------------------------------------------------')
print("Description of the data:\n",movie_ratings.describe())
print('--------------------------------------------------------------------------------------------------------')
print("Value count of Genres:\n",movie_ratings['Genre'].value_counts())
print('--------------------------------------------------------------------------------------------------------')
print("Sum of null values in each column\n",movie_ratings.isnull().sum())
print('==================================Handling Missing Values=================================================')
#Drop Missing Values
movie_ratings=movie_ratings.drop(['Name','Actor 1','Actor 2','Actor 3'],axis=1)
movie_ratings=movie_ratings.dropna(subset=['Rating'])
#Numerical Data
movie_ratings['Year'] = movie_ratings['Year'].str.replace('[()]', '', regex=True)
movie_ratings['Year'] = pd.to_numeric(movie_ratings['Year'], errors='coerce')
movie_ratings['Year']=movie_ratings['Year'].fillna(movie_ratings['Year'].median())
movie_ratings['Votes'] = pd.to_numeric(movie_ratings['Votes'], errors='coerce')
movie_ratings['Votes']=movie_ratings['Votes'].fillna(movie_ratings['Votes'].median())
movie_ratings['Duration'] = movie_ratings['Duration'].str.replace('min', '', regex=True)
movie_ratings['Duration'] = pd.to_numeric(movie_ratings['Duration'], errors='coerce')
movie_ratings['Duration']=movie_ratings['Duration'].fillna(movie_ratings['Duration'].median())
#Categorical Data
movie_ratings['Genre']=movie_ratings['Genre'].fillna('Unknown')
movie_ratings['Director']=movie_ratings['Director'].fillna('Unknown')
#Final Check for Missing values
print("Sum of null values in each column after handling missing value:\n ",movie_ratings.isnull().sum())
#Data Visualization
#Histogram Plot
fig,axes=plt.subplots(nrows=2,ncols=2,figsize=(10,10))
sns.histplot(movie_ratings['Year'],kde=True,ax=axes[0][0])
axes[0][0].set_title('Year Distribution')
sns.histplot(movie_ratings['Votes'],kde=True,ax=axes[0][1])
axes[0][1].set_title('Votes Distribution')
sns.histplot(movie_ratings['Duration'],kde=True,ax=axes[1][0])
axes[1][0].set_title('Duration Distribution')
sns.histplot(movie_ratings['Rating'],kde=True,ax=axes[1][1])
axes[1][1].set_title('Rating Distribution')
plt.tight_layout()
plt.show()
#Scatter Plot
sns.set_style('darkgrid')
sns.scatterplot(x='Year',y='Rating',data=movie_ratings,alpha=0.5)
plt.title('Year vs Rating')
plt.show()
#Box Plot
sns.boxplot(y='Rating',data=movie_ratings)
plt.title('Box Plot of Ratings')
plt.show()
#Violin Plot
sns.violinplot(y='Rating',data=movie_ratings)
plt.title('Distribution of Movie Ratings')
plt.show()
#Data Preparation
num_cols = ['Year', 'Votes', 'Duration']
cat_cols = ['Genre', 'Director']
movie_encoded = pd.get_dummies(
    movie_ratings,
    columns=cat_cols,
    drop_first=True
)
y=movie_ratings['Rating']
X=movie_encoded.drop('Rating',axis=1)
print('=======================================Training and Testing===============================================')
X_train,X_test,y_train,y_test=train_test_split(X,y,test_size=0.2,random_state=42)
print("X_train=\n",X_train.shape)
print("y_train=\n",y_train.shape)
print("X_test=\n",X_test.shape)
print("y_test=\n",y_test.shape)
print('=========================================Model Training===================================================')
rf=RandomForestRegressor(n_estimators=100,random_state=42,max_depth=15,min_samples_split=10,min_samples_leaf=5,max_features='sqrt')
rf.fit(X_train,y_train)
print("Random Forest Model Trained Successfully ")
print('========================================Prediction========================================================')
train_pred=rf.predict(X_train)
y_pred=rf.predict(X_test)
print("Sample Predictions=\n ",y_pred[:10])
print('====================================Training Vs Testing===================================================')
print(f"Train_R2: {r2_score(y_train,train_pred):.3f}")
print(f"Test_R2: {r2_score(y_test,y_pred):.3f}")
if r2_score(y_train,train_pred) - r2_score(y_test,y_pred) > 0.1:
    print('Possible overfitting detected')
else:
    print("Model generalises well")
print('=====================================Model Evaluation=====================================================')
MAE=mean_absolute_error(y_test,y_pred)
MSE=mean_squared_error(y_test,y_pred)
r2_val=r2_score(y_test,y_pred)
print("MAE:\n",MAE)
print("MSE:\n",MSE)
print("r2:\n",r2_val)
print('=======================================Feature Importance================================================')
importances=rf.feature_importances_
feature_names=X.columns
feature_importance_df=pd.DataFrame({'Feature':feature_names,'Importance':importances})
feature_importance_df=feature_importance_df.sort_values(by='Importance',ascending=False)
print('Top 10 Feature Importances:\n',feature_importance_df.head(10))
#Plot Feature Importance
sns.barplot(x='Importance',y='Feature',data=feature_importance_df.head(10))
plt.title('Feature Importance')
plt.xlabel('Importance')
plt.ylabel('Feature')
plt.tight_layout()
plt.show()
print('=============================================END=======================================================')