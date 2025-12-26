import pandas as pd
import numpy as np

from sklearn.preprocessing import OneHotEncoder,StandardScaler
from sklearn.model_selection import StratifiedShuffleSplit
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LinearRegression
from sklearn.tree import DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor
from sklearn.compose import ColumnTransformer
from sklearn.pipeline import Pipeline

from sklearn.metrics import root_mean_squared_error
from sklearn.model_selection import cross_val_score

data = pd.read_csv("ai_impact.csv")

split = StratifiedShuffleSplit(n_splits=1,test_size=0.2,random_state=42)

data["ai_pct_cat"] = pd.cut(
    data["ai_generated_content_percentage"],
    bins=[-0.01, 20, 40, 60, 80, 100.01],
    labels=[1,2,3,4,5],
    include_lowest=True
)

for (train_i,test_i) in split.split(data,data["ai_pct_cat"]):
    train_data = data.loc[train_i].drop("ai_pct_cat",axis=1)
    test_data = data.loc[test_i].drop("ai_pct_cat",axis=1)
    
train_labels = train_data["final_score"]
train_data = train_data.drop("final_score",axis=1)

num_attributes = ["student_id","age","study_hours_per_day","uses_ai","ai_usage_time_minutes","ai_dependency_score","ai_generated_content_percentage","ai_prompts_per_week","ai_ethics_score","last_exam_score","assignment_scores_avg","attendance_percentage","concept_understanding_score","study_consistency_index","improvement_rate","sleep_hours","social_media_hours","tutoring_hours","class_participation_score","passed"]
cat_attributes = ["gender","grade_level","ai_tools_used","ai_usage_purpose","performance_category"]

num_pipeline = Pipeline([
    ("imputer",SimpleImputer(strategy="median")),
    ("scaler",StandardScaler())
])

cat_pipeline = Pipeline([
    ("onehot",OneHotEncoder(handle_unknown="ignore"))
])

full_pipeline = ColumnTransformer([
    ("num",num_pipeline,num_attributes),
    ("cat",cat_pipeline,cat_attributes)
])

final = full_pipeline.fit_transform(train_data)

print(train_data)
print(test_data)
print(train_labels)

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