import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.preprocessing import OneHotEncoder, StandardScaler
from sklearn.pipeline import Pipeline
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score

TARGET = 'Exited'

def prepare_and_train(df):
    X = df.drop(columns=[TARGET, 'CustomerId'], errors='ignore')
    y = df[TARGET]
    cat = X.select_dtypes(include=['object']).columns.tolist()
    num = X.select_dtypes(exclude=['object']).columns.tolist()
    prep = ColumnTransformer([
        ('num', Pipeline([('imputer', SimpleImputer(strategy='median')), ('scale', StandardScaler())]), num),
        ('cat', Pipeline([('imputer', SimpleImputer(strategy='most_frequent')), ('onehot', OneHotEncoder(handle_unknown='ignore'))]), cat)
    ])
    model = Pipeline([('prep', prep), ('classifier', LogisticRegression(max_iter=1000, class_weight='balanced'))])
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.25, random_state=42, stratify=y)
    model.fit(X_train, y_train)
    pred = model.predict(X_test)
    scores = model.predict_proba(X_test)[:,1]
    metrics = {'Accuracy': accuracy_score(y_test,pred), 'Precision': precision_score(y_test,pred,zero_division=0), 'Recall': recall_score(y_test,pred,zero_division=0), 'F1 Score': f1_score(y_test,pred,zero_division=0), 'ROC-AUC': roc_auc_score(y_test,scores)}
    return model, metrics
