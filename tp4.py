import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from imblearn.over_sampling import SMOTE
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import ( accuracy_score, recall_score ,f1_score ,balanced_accuracy_score,
                             matthews_corrcoef, roc_auc_score, log_loss, confusion_matrix , ConfusionMatrixDisplay)

from sklearn.neighbors import KNeighborsClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.svm import SVC
from xgboost import XGBClassifier
import shap
from sklearn.ensemble import VotingClassifier

df=pd.read_csv("Churn_Modelling.csv")
# print(df.info())
print(df.head(30))
# print(df.isnull().sum())
# print(df.describe())
# print(df.isnull().sum())



# Histogrammes
# df.hist(figsize=(12,10))
# plt.show()

# # Boxplot (outliers)
# df.boxplot(column=['Age'])
# plt.show()

# df.boxplot(column=['Balance'])
# plt.show()

# df.boxplot(column=['CreditScore'])
# plt.show()

# Corrélation
plt.figure(figsize=(10,8))
sns.heatmap(df.corr(numeric_only=True), cmap="coolwarm")
plt.title("Corrélation")
plt.show()

df = df.drop(["CustomerId", "Surname"], axis=1)
from sklearn.preprocessing import LabelEncoder
l=LabelEncoder()
df["Gender"]=l.fit_transform(df["Gender"])
df["Geography"]=l.fit_transform(df["Geography"])
print(df["Geography"].head())
print(df["Gender"].head())

# SPLIT:
x = df.drop('Exited', axis=1)
y = df['Exited']
X_train ,X_test ,y_train ,y_test =train_test_split(x,y,test_size=0.2)

# standardisation

scaler=StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test= scaler.transform(X_test)

# equilibre dataset
print(y.value_counts())
smote = SMOTE(random_state=42)

X_train_balanced, y_train_balanced = smote.fit_resample(
    X_train,
    y_train
)
print(y_train_balanced.value_counts())

# traitement des valeurs aberrantes

# IQR
Q1 = df['Age'].quantile(0.25)
Q3 = df['Age'].quantile(0.75)
IQR = Q3 - Q1
df = df[(df['Age'] >= Q1 - 1.5*IQR) & (df['Age'] <= Q3 + 1.5*IQR)]


# Regression logistique 
l_reg= LogisticRegression(random_state=42)
l_reg.fit(X_train,y_train)
y_pred = l_reg.predict(X_test)
y_proba= l_reg.predict_proba(X_test)[ : , 1]

print("pour model Regression logistique ")
print("accuracy" , accuracy_score(y_test,y_pred))
print("recall_score", recall_score(y_test,y_pred))
print("f1_score", f1_score(y_test,y_pred))
print("balanced_accuracy_score", balanced_accuracy_score(y_test,y_pred))
print("matthews_corrcoef",matthews_corrcoef (y_test,y_pred))
print("roc_auc_score", roc_auc_score(y_test,y_proba))
print("log_loss", log_loss(y_test,y_proba))
print("matric de confusion", confusion_matrix(y_test,y_pred))

# ConfusionMatrixDisplay.from_estimator(l_reg , X_test ,y_test)
# plt.title("matric de confusion de logistique regression")
# plt.show()


# KNN
knn= KNeighborsClassifier(n_neighbors=5)
knn.fit(X_train,y_train)
y_pred_knn = knn.predict(X_test)
y_proba_knn= knn.predict_proba(X_test)[ : , 1]

print("pour model KNN")
print("accuracy" , accuracy_score(y_test,y_pred_knn))
print("recall_score", recall_score(y_test,y_pred_knn))
print("f1_score", f1_score(y_test,y_pred_knn))
print("balanced_accuracy_score", balanced_accuracy_score(y_test,y_pred_knn))
print("matthews_corrcoef",matthews_corrcoef (y_test,y_pred_knn))
print("roc_auc_score", roc_auc_score(y_test,y_proba_knn))
print("log_loss", log_loss(y_test,y_proba_knn))
print("matric de confusion", confusion_matrix(y_test,y_pred_knn))



# RANDOM FOREST
random_f=RandomForestClassifier(random_state=42)
random_f.fit(X_train,y_train)
y_pred_random_f =random_f.predict(X_test)
y_proba_random_f= random_f.predict_proba(X_test)[ : , 1]

print("pour model RANDOM FOREST")
print("accuracy" , accuracy_score(y_test,y_pred_random_f))
print("recall_score", recall_score(y_test,y_pred_random_f))
print("f1_score", f1_score(y_test,y_pred_random_f))
print("balanced_accuracy_score", balanced_accuracy_score(y_test,y_pred_random_f))
print("matthews_corrcoef",matthews_corrcoef (y_test,y_pred_random_f))
print("roc_auc_score", roc_auc_score(y_test,y_proba_random_f))
print("log_loss", log_loss(y_test,y_proba_random_f))
print("matric de confusion", confusion_matrix(y_test,y_pred_random_f))

# SVM
svm =SVC(kernel="rbf",probability=True, random_state=42)
svm.fit(X_train,y_train)
y_pred_svm = svm.predict(X_test)
y_proba_svm= svm.predict_proba(X_test)[ : , 1]

print("pour model SVM")
print("accuracy" , accuracy_score(y_test,y_pred_svm))
print("recall_score", recall_score(y_test,y_pred_svm))
print("f1_score", f1_score(y_test,y_pred_svm))
print("balanced_accuracy_score", balanced_accuracy_score(y_test,y_pred_svm))
print("matthews_corrcoef",matthews_corrcoef (y_test,y_pred_svm))
print("roc_auc_score", roc_auc_score(y_test,y_proba_svm))
print("log_loss", log_loss(y_test,y_proba_svm))
print("matric de confusion", confusion_matrix(y_test,y_pred_svm))



# XGBOOST
xgb =XGBClassifier(random_state=42)
xgb.fit(X_train,y_train)
y_pred_xgb = xgb.predict(X_test)
y_proba_xgb= xgb.predict_proba(X_test)[ : , 1]

print("pour model XGBOOST")
print("accuracy" , accuracy_score(y_test,y_pred_xgb))
print("recall_score", recall_score(y_test,y_pred_xgb))
print("f1_score", f1_score(y_test,y_pred_xgb))
print("balanced_accuracy_score", balanced_accuracy_score(y_test,y_pred_xgb))
print("matthews_corrcoef",matthews_corrcoef (y_test,y_pred_xgb))
print("roc_auc_score", roc_auc_score(y_test,y_proba_xgb))
print("log_loss", log_loss(y_test,y_proba_xgb))
print("matric de confusion", confusion_matrix(y_test,y_pred_xgb))



feature_names = df.drop("Exited", axis=1).columns
X_train = pd.DataFrame(X_train, columns=feature_names)
X_test = pd.DataFrame(X_test, columns=feature_names)
# explainer = shap.Explainer(xgb, X_train)
# shap_values = explainer(X_test)

# shap.plots.bar(shap_values)
# # shap summary plot
# shap.plots.beeswarm(shap_values)
# # explication
# shap.plots.waterfall(shap_values[0])
# ///////////
explainer = shap.Explainer(xgb, X_train)
shap_values = explainer(X_test)

# importance globale
shap.plots.bar(shap_values)

# summary plot (CORRECT)
shap.summary_plot(shap_values, X_test)

# beeswarm moderne (optionnel)
shap.plots.beeswarm(shap_values)

# explication individuelle
shap.plots.waterfall(shap_values[0])






# XGBOOST
# xgb =XGBClassifier(random_state=42)
# xgb.fit(X_train,y_train)
# y_pred_xgb = xgb.predict(X_test)
# y_proba_xgb= xgb.predict_proba(X_test)[ : , 1]
# # changer le seuil
# threshold = 0.3
# y_pred_xgb = (y_proba_xgb > threshold).astype(int)

# print(" 2eme methode pour model XGBOOST")
# print("accuracy" , accuracy_score(y_test,y_pred_xgb))
# print("recall_score", recall_score(y_test,y_pred_xgb))
# print("f1_score", f1_score(y_test,y_pred_xgb))
# print("balanced_accuracy_score", balanced_accuracy_score(y_test,y_pred_xgb))

# # comparer plusieurs seuils
# thresholds = [0.2, 0.3, 0.4, 0.5]

# for t in thresholds:
#     y_pred_t = (y_proba_xgb > t).astype(int)
#     cm = confusion_matrix(y_test, y_pred_t)
#     print(f"Threshold {t}:\n{cm}\n")



# Ensemble Learning
model1 = RandomForestClassifier()
model2 = XGBClassifier()

voting_model = VotingClassifier(
    estimators=[('rfr', model1), ('xgb', model2)],
    voting='soft'
)
voting_model.fit(X_train, y_train)
y_pred = voting_model.predict(X_test)
y_prob= voting_model.predict_proba(X_test)[ : , 1]

print("methode de ensemble learning")
print("accuracy" , accuracy_score(y_test,y_pred))
print("recall_score", recall_score(y_test,y_pred))
print("f1_score", f1_score(y_test,y_pred))
print("balanced_accuracy_score", balanced_accuracy_score(y_test,y_pred))
print("matthews_corrcoef",matthews_corrcoef (y_test,y_pred))
print("roc_auc_score", roc_auc_score(y_test,y_prob))
print("log_loss", log_loss(y_test,y_prob))
print("matric de confusion", confusion_matrix(y_test,y_pred))
