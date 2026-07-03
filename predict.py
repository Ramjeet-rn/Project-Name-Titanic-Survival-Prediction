import joblib, pandas as pd
model=joblib.load("model.pkl")
sample=pd.DataFrame([[3,0,22,1,0,7.25,1,0]],columns=["Pclass","Sex","Age","SibSp","Parch","Fare","Embarked_Q","Embarked_S"])
print(model.predict(sample))
