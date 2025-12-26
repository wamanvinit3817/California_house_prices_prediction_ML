import os 
import numpy as np
import pandas as pd
import joblib 

from sklearn.impute import SimpleImputer
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer

from sklearn.ensemble import RandomForestRegressor

MODEL_FILE = "model.pkl"
PIPELINE_FILE = "pipeline.pkl"

def build_pipeline(num_attr,cat_attr):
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
    
    return full_pipeline

if not os.path.exists(MODEL_FILE):
    housing = pd.read_csv("housing.csv")

    housing['income_cat'] = pd.cut(housing['median_income'],bins=[0.0,1.5,3.0,4.5,6.0,np.inf],labels=[1,2,3,4,5])

    parts = StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)
    df = housing.copy()

    for train_i,test_i in parts.split(df,df['income_cat']):
        df.loc[test_i].drop("income_cat",axis=1).to_csv("test.csv")
        train_data = df.loc[train_i].drop("income_cat",axis=1)
        

    train_labels = train_data[['median_house_value']]
    train_data = train_data.drop("median_house_value",axis=1)
    df = train_data

    num_attr = df.drop("ocean_proximity",axis=1).columns.tolist()
    cat_attr = ["ocean_proximity"]
    
    pipeline = build_pipeline(num_attr,cat_attr)
    final = pipeline.fit_transform(df)
    model = RandomForestRegressor(random_state=42)
    model.fit(final,train_labels)
    
    joblib.dump(model,MODEL_FILE)
    joblib.dump(pipeline,PIPELINE_FILE)
    
    print("Model trained and saved!")
else:
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)
    
    input_data = pd.read_csv("test.csv")
    transf_input = pipeline.transform(input_data)
    preds = model.predict(transf_input)
    input_data['median_house_value'] = preds
    
    input_data.to_csv("output.csv",index=False)
    print("Predictions complete,data saved to output.csv!")