import numpy as np
import pandas as pd

from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from sklearn.linear_model import LinearRegression
from sklearn.ensemble import RandomForestRegressor
from sklearn.tree import DecisionTreeRegressor
from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

housing = pd.read_csv("housing.csv")

housing['income_cat'] = pd.cut(housing['median_income'],bins=[0.0,1.5,3.0,4.5,6.0,np.inf],labels=[1,2,3,4,5])

parts = StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)
df = housing.copy()

for train_i,test_i in parts.split(df,df['income_cat']):
    train_data = df.loc[train_i].drop("income_cat",axis=1)
    test_data = df.loc[test_i].drop("income_cat",axis=1)

train_labels = train_data[['median_house_value']]
train_data = train_data.drop("median_house_value",axis=1)
df = train_data

test_labels = test_data[['median_house_value']]
test_data = test_data.drop('median_house_value',axis = 1)

num_attr = df.drop("ocean_proximity",axis=1).columns.tolist()
cat_attr = ["ocean_proximity"]

num_pipeline = Pipeline([
    ("imputer",SimpleImputer(strategy="median")),
    ("scaler",StandardScaler())
])

cat_pipeline = Pipeline([
    ("onehot",OneHotEncoder(handle_unknown="ignore"))
])

full_pipeline = ColumnTransformer([
    ("num",num_pipeline,num_attr),
    ("cat",cat_pipeline,cat_attr)
])

final = full_pipeline.fit_transform(df)

lin_reg = LinearRegression()
lin_reg.fit(final,train_labels)
lin_pred = lin_reg.predict(final)
rmse_lin = -cross_val_score(lin_reg,final,train_labels,scoring="neg_root_mean_squared_error",cv=10)
print("Linear reg:")
print(pd.Series(rmse_lin).describe()) 

dec_reg = DecisionTreeRegressor()
dec_reg.fit(final,train_labels)
dec_pred = dec_reg.predict(final)
rmse_dec = -cross_val_score(dec_reg,final,train_labels,scoring="neg_root_mean_squared_error",cv=10)
print("Decision tree:")
print(pd.Series(rmse_dec).describe()) # value coming out to be 0, it doesnt mean that perfect training algo,it means we have done overfitting so we need cross - validation

rfr_reg = RandomForestRegressor()
rfr_reg.fit(final,train_labels)
rfr_pred = rfr_reg.predict(final)
rmse_rfr = -cross_val_score(rfr_reg,final,train_labels,scoring="neg_root_mean_squared_error",cv=10) # Used for model short listing
print("Random forest:")
print(pd.Series(rmse_rfr).describe()) 






