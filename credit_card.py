import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import confusion_matrix, classification_report, roc_auc_score

#load dataset
df=pd.read_csv("creditcard.csv")

x=df.drop("Class",axis=1)
y=df["Class"]

x_train,x_test,y_train,y_test=train_test_split(
    x,y,
    random_state=42,
    test_size=0.2,
    stratify=y
)


#scaling the data amount and time 
scaler=StandardScaler()
x_train_scaled=x_train.copy()
x_test_scaled=x_test.copy()

x_train_scaled[["Amount","Time"]]=scaler.fit_transform(x_train[["Amount","Time"]])
x_test_scaled[["Amount","Time"]]=scaler.transform(x_test[["Amount","Time"]])

# Credit Card Fraud Detection using Random Forest
rt=RandomForestClassifier(
    random_state=42,
    n_estimators=100,
    max_depth=10,
    n_jobs=-1
)
rt.fit(x_train_scaled,y_train)
pred=rt.predict(x_test_scaled)
prob=rt.predict_proba(x_test_scaled)[:,1]

#result
print(confusion_matrix(y_test,pred))
print(classification_report(y_test,pred))
print("ROC-AUC score: ",roc_auc_score(y_test,prob))