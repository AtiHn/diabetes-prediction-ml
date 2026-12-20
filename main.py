import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.impute import SimpleImputer

from sklearn.dummy import DummyClassifier
from sklearn.naive_bayes import GaussianNB
from sklearn.neighbors import KNeighborsClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn import svm
from sklearn.linear_model import LogisticRegression
from sklearn.neural_network import MLPClassifier

from sklearn.metrics import (accuracy_score,recall_score,precision_score)

# Load dataset
df = pd.read_csv("./diabetes.csv")

# Handle invalid zero values
zero_columns = [
    "Glucose",
    "BloodPressure",
    "SkinThickness",
    "Insulin",
    "BMI"
]

df[zero_columns] = df[zero_columns].replace(0, np.nan)

# Separate features and target
x = df.drop("Outcome", axis=1)
y = df["Outcome"]

# Train / Test split
x_train, x_test, y_train, y_test = train_test_split(
    x,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y
)

# Missing value imputation
imputer = SimpleImputer(strategy="median")

x_train = imputer.fit_transform(x_train)
x_test = imputer.transform(x_test)

# Feature scaling
scaler = StandardScaler()

x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)


#############################

# Baseline Model
dummy = DummyClassifier(strategy="most_frequent")
dummy.fit(x_train, y_train)
y_pred_dummy = dummy.predict(x_test)
acc_dummy = accuracy_score(y_test, y_pred_dummy)
rec_dummy = recall_score(y_test, y_pred_dummy)
pre_dummy = precision_score(y_test, y_pred_dummy, zero_division=0)
print("Baseline Model Performance:")
print(" - Testing Accuracy:  {:.4f}".format(acc_dummy))
print(" - Testing Recall:  {:.4f}".format(rec_dummy))
print(" - Testing Precision:  {:.4f}".format(pre_dummy))

#Naive bayes
model = GaussianNB()
model.fit(x_train, y_train)
predict_y_test_Naive_bayes = model.predict(x_test)

acc_naive_bayes = accuracy_score(y_test, predict_y_test_Naive_bayes)
rec_naive_bayes= recall_score(y_test, predict_y_test_Naive_bayes)
pre_naive_bayes = precision_score(y_test, predict_y_test_Naive_bayes)
print("Naive bayes Performance:")
print(" - Testing Accuracy:  {:.4f}".format(acc_naive_bayes))
print(" - Testing Recall:  {:.4f}".format(rec_naive_bayes))
print(" - Testing Precision:  {:.4f}".format(pre_naive_bayes))

#KNN Algorithm
knn = KNeighborsClassifier(n_neighbors=10)
knn.fit(x_train, y_train)
y_predict_test_knn = knn.predict(x_test)

acc_knn_algorithm = accuracy_score(y_test, y_predict_test_knn)
rec_knn_algorithm = recall_score(y_test, y_predict_test_knn)
pre_knn_algorithm = precision_score(y_test, y_predict_test_knn)
print("KNN Algorithm Performance:")
print(" - Testing Accuracy:  {:.4f}".format(acc_knn_algorithm))
print(" - Testing Recall:  {:.4f}".format(rec_knn_algorithm))
print(" - Testing Precision:  {:.4f}".format(pre_knn_algorithm))

# Decision Tree
dt = DecisionTreeClassifier(max_depth=8, min_samples_split=4, min_samples_leaf=2, random_state=42)
dt.fit(x_train, y_train)
y_pred_dt = dt.predict(x_test)

acc_test_dt = accuracy_score(y_test, y_pred_dt)
rec_test_dt = recall_score(y_test, y_pred_dt)
pre_test_dt = precision_score(y_test, y_pred_dt)
print("Decision Tree Model Performance:")
print(" - Testing Accuracy:  {:.4f}".format(acc_test_dt))
print(" - Testing Recall:  {:.4f}".format(rec_test_dt))
print(" - Testing Precision:  {:.4f}".format(pre_test_dt))


# Random Forest
rf = RandomForestClassifier(n_estimators=100)
rf.fit(x_train, y_train)
y_pred_rf = rf.predict(x_test)

acc_rf = accuracy_score(y_test, y_pred_rf)
rec_rf = recall_score(y_test, y_pred_rf)
pre_rf = precision_score(y_test, y_pred_rf)
print("Random Forest Model Performance:")
print(" - Testing Accuracy:  {:.4f}".format(acc_rf))
print(" - Testing Recall:  {:.4f}".format(rec_rf))
print(" - Testing Precision:  {:.4f}".format(pre_rf))

#SVM
model = svm.SVC(kernel='linear')
model.fit(x_train, y_train)
y_pred_test_svm = model.predict(x_test)

accuracy_svm = accuracy_score(y_test, y_pred_test_svm)
recall_svm = recall_score(y_test, y_pred_test_svm)
precision_svm = precision_score(y_test, y_pred_test_svm)
print("SVM Model Performance:")
print(" - Testing Accuracy:  {:.4f}".format(accuracy_svm))
print(" - Testing Recall:  {:.4f}".format(recall_svm))
print(" - Testing Precision:  {:.4f}".format(precision_svm))

#Logistic_Regression
model = LogisticRegression()
model.fit(x_train, y_train)
y_pred_logistic= model.predict(x_test)

acc_logistic_regression = accuracy_score(y_test,y_pred_logistic)
rec_logistic_regression = recall_score(y_test,y_pred_logistic)
pre_logistic_regression = precision_score(y_test,y_pred_logistic)
print("Logistic Regression Performance:")
print(" - Testing Accuracy:  {:.4f}".format(acc_logistic_regression))
print(" - Testing Recall:  {:.4f}".format(rec_logistic_regression))
print(" - Testing Precision:  {:.4f}".format(pre_logistic_regression))

#ANN
model = MLPClassifier(hidden_layer_sizes=70,max_iter=600, random_state=42)
model.fit(x_train, y_train)
y_pred_ann = model.predict(x_test)

acc_ANN = accuracy_score(y_test, y_pred_ann)
rec_ANN = recall_score(y_test, y_pred_ann)
pre_ANN = precision_score(y_test, y_pred_ann)
print("ANN Model Performance:")
print(" - Testing Accuracy:  {:.4f}".format(acc_ANN))
print(" - Testing Recall:  {:.4f}".format(rec_ANN))
print(" - Testing Precision:  {:.4f}".format(pre_ANN))

