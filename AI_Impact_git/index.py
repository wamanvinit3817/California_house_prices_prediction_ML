# Linear regression shortlisted as per cross_val_scores
import pandas as pd
import numpy as np
import os
import joblib
import pickle

from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression

from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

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
    data = pd.read_csv("ai_impact.csv")

    split = StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)

    data["ai_pct_cat"] = pd.cut(
        data["ai_generated_content_percentage"],
        bins=[-0.01, 20, 40, 60, 80, 100.01],
        labels=[1,2,3,4,5],
        include_lowest=True
    )
    for (train_i,test_i) in split.split(data,data["ai_pct_cat"]):
        test_data = data.loc[test_i].drop("ai_pct_cat",axis=1).to_csv("test_data.csv")
        train_data = data.loc[train_i].drop("ai_pct_cat",axis=1)
        
    
    train_labels = train_data["final_score"]
    train_data = train_data.drop("final_score",axis=1)

    num_attributes = ["student_id","age","study_hours_per_day","uses_ai","ai_usage_time_minutes","ai_dependency_score","ai_generated_content_percentage","ai_prompts_per_week","ai_ethics_score","last_exam_score","assignment_scores_avg","attendance_percentage","concept_understanding_score","study_consistency_index","improvement_rate","sleep_hours","social_media_hours","tutoring_hours","class_participation_score","passed"]
    cat_attributes = ["gender","grade_level","ai_tools_used","ai_usage_purpose","performance_category"]
    
    full_pipeline = build_pipeline(num_attributes,cat_attributes)
    final = full_pipeline.fit_transform(train_data)
    lin_reg = LinearRegression()
    lin_reg.fit(final,train_labels)
    
    joblib.dump(lin_reg,MODEL_FILE)
    joblib.dump(full_pipeline,PIPELINE_FILE)
    
    print("Model trained and results saved to MODEL_FILE & PIPELINE_FILE")
else:
    model = joblib.load(MODEL_FILE)
    pipeline = joblib.load(PIPELINE_FILE)
    
    input_data = pd.read_csv("test_data.csv")
    transf_input = pipeline.transform(input_data)
    preds = model.predict(transf_input)
    input_data["final_score"] = preds
    
    input_data.to_csv("output.csv",index=False)
    print("Predictions complete,data saved to output.csv!")
    
