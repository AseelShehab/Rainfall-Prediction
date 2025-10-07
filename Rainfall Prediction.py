import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.utils import resample
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pickle

data=pd.read_csv('Rainfall.csv')
print(type(data))
print(data.shape)
print(data.head())
print(data.tail())
print(data['day'].unique())
print('data information')
print(data.info())
print(data.columns)
data.columns=data.columns.str.strip()
print(data.columns)
print('data information')
print(data.info())
data=data.drop(columns=['day'])
print(data.head())
print(data.isnull().sum())


print(data["winddirection"].unique())

# handle missing values
data["winddirection"] = data["winddirection"].fillna(data["winddirection"].mode()[0])
data["windspeed"] = data["windspeed"].fillna(data["windspeed"].median())

# checking the number of missing values
print(data.isnull().sum())

print(data["rainfall"].unique())

# converting the yes & no to 1 and 0 respectively
data["rainfall"] = data["rainfall"].map({"yes": 1, "no": 0})
print(data.head())

#** *italicized text*Exploratory Data Analysis (EDA)**
print(data.shape)

# setting plot style for all the plots
sns.set(style="whitegrid")
print(data.describe())
print(data.columns)


#drawing
#رح يظهر شكل واحد يحتوي على 9 رسوم فرعية
#سيظهر لديك شكل واحد يحتوي على 9 رسوم فرعية (subplots)
plt.figure(figsize=(15, 10))
for i, column in enumerate(['pressure', 'maxtemp', 'temparature', 'mintemp', 'dewpoint', 'humidity','cloud', 'sunshine', 'windspeed'], 1):
  plt.subplot(3, 3, i)
  sns.histplot(data[column], kde=True)
  plt.title(f"Distribution of {column}")
plt.tight_layout()
plt.show()

#-------------

#سيظهر رسم بياني عمودي (Bar chart) يوضح كم مرة ظهرت كل قيمة في عمود rainfall.
plt.figure(figsize=(6, 4))
#يرسم أعمدة (bars) تمثل عدد مرات تكرار كل قيمة في العمود rainfall.
sns.countplot(x="rainfall", data=data)
plt.title("Distribution of Rainfall")
plt.show()

#-----------
#الرسم يوضح قوة واتجاه العلاقة بين الأعمدة (المتغيرات الرقمية) داخل البيانات.
#"من مرتبط بمين؟ وقديش العلاقة قوية؟ وطردية ولا عكسية؟"

plt.figure(figsize=(10, 8))
#annot=True:يعني اكتب القيم داخل المربعات (التعليقات التوضيحية).
#cmap="coolwarm":يحدد ألوان الخريطة
#fmt=يحدد عدد الأرقام بعد الفاصلة العشرية.
sns.heatmap(data.corr(), annot=True, cmap="coolwarm", fmt=".2f")
plt.title("Correlation heatmap")
plt.show()

#-------------
#سيظهر شكل واحد فيه 9 رسوم Boxplots
#شكل توزيع القيم في عمود مثل pressure, humidity, maxtemp, إلخ.
#وجود القيم الشاذة (Outliers) كنقاط منفصلة فوق أو تحت الصندوق.
#مدى انتشار القيم (كل ما كان الصندوق أطول، كانت القيم متباعدة أكثر).
plt.figure(figsize=(15, 10))
for i, column in enumerate(['pressure', 'maxtemp', 'temparature', 'mintemp', 'dewpoint', 'humidity','cloud', 'sunshine', 'windspeed'], 1):
  plt.subplot(3, 3, i)
  #يرسم Boxplot (مخطط الصندوق) للعمود المحدد.
  sns.boxplot(data[column])
  plt.title(f"Boxplot of {column}")
plt.tight_layout()
plt.show()

#-------------------------Data Preprocessing----------------------------------

#هون رح نعمل اسقاط لاكثر من عمود اللي الارتباط بينهم قوي كثيرر
#ليش اللي اقوى اشي لانو بيقدمو نفس المعلومة تقريبا  ف رح يصير عنا تكرار
data = data.drop(columns=['maxtemp', 'temparature', 'mintemp'])
print(data.head())
#يعرض عدد القيم لكل فئة داخل العمود "rainfall".
print(data["rainfall"].value_counts())

# separate majority and minority class
#هنا بنفصل البيانات إلى مجموعتين ايام فيها مطر 1---ايام ما فيها مطر 0
df_majority = data[data["rainfall"] == 1]
df_minority = data[data["rainfall"] == 0]
print(df_majority.shape)
print(df_minority.shape)

#--------------------------------------

#downsample majority class to match minority count
#هون استخدمنا resample() لتقليل عدد العينات من الفئة الأكبر (majority) بحيث يصير نفس عدد العينات بالفئة الأصغر (minority).
#يعني الكود يعمل Downsampling للفئة الكبرى.
df_majority_downsampled = resample(df_majority, replace=False, n_samples=len(df_minority), random_state=42)
print(df_majority_downsampled.shape)

#بدمج الفئة الكبيرة بعد تقليلها (df_majority_downsampled) مع الفئة الصغيرة (df_minority) ليصير عندك بيانات متوازنة تمامًا من الفئتين.
df_downsampled = pd.concat([df_majority_downsampled, df_minority])
print(df_downsampled.shape)
print(df_downsampled.head())

#------------------ Import Libraries ------------------
import numpy as np
import pandas as pd
from sklearn.utils import resample
from sklearn.model_selection import train_test_split, GridSearchCV, cross_val_score
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score
import pickle

#------------------ Load and Prepare Data ------------------
# مثال: لو عندك ملف اسمه Rainfall.csv
# data = pd.read_csv('Rainfall.csv')

# (ملاحظة: هون بنفترض إنو البيانات جاهزة وموجودة في المتغير data)
# تأكد إنو عندك عمود اسمه rainfall

#------------------ Downsampling ------------------
df_majority = data[data["rainfall"] == 1]
df_minority = data[data["rainfall"] == 0]

df_majority_downsampled = resample(
    df_majority,
    replace=False,
    n_samples=len(df_minority),
    random_state=42
)

df_downsampled = pd.concat([df_majority_downsampled, df_minority])
df_downsampled = df_downsampled.sample(frac=1, random_state=42).reset_index(drop=True)

print(df_downsampled.head())
print(df_downsampled["rainfall"].value_counts())

#------------------ Split Features and Target ------------------
X = df_downsampled.drop(columns=["rainfall"])
y = df_downsampled["rainfall"]

print(X.head())
print(y.head())

#------------------ Split Data into Train and Test ------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, random_state=42
)

#------------------ Model Training ------------------
rf_model = RandomForestClassifier(random_state=42)
param_grid_rf = {
    "n_estimators": [50, 100, 200],
    "max_features": ["sqrt", "log2"],
    "max_depth": [None, 10, 20, 30],
    "min_samples_split": [2, 5, 10],
    "min_samples_leaf": [1, 2, 4]
}

# Hypertuning using GridSearchCV
grid_search_rf = GridSearchCV(
    estimator=rf_model,
    param_grid=param_grid_rf,
    cv=5,
    n_jobs=-1,
    verbose=2
)
grid_search_rf.fit(X_train, y_train)

best_rf_model = grid_search_rf.best_estimator_
print("Best parameters for Random Forest:", grid_search_rf.best_params_)

#------------------ Model Evaluation ------------------
cv_scores = cross_val_score(best_rf_model, X_train, y_train, cv=5)
print("Cross-validation scores:", cv_scores)
print("Mean cross-validation score:", np.mean(cv_scores))

# Test set performance
y_pred = best_rf_model.predict(X_test)

print("Test set Accuracy:", accuracy_score(y_test, y_pred))
print("Test set Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Classification Report:\n", classification_report(y_test, y_pred))

#------------------ Make Prediction ------------------
input_data = (1015.9, 19.9, 95, 81, 0.0, 40.0, 13.7)
input_df = pd.DataFrame(
    [input_data],
    columns=['pressure', 'dewpoint', 'humidity', 'cloud', 'sunshine', 'winddirection', 'windspeed']
)

prediction = best_rf_model.predict(input_df)
print("Prediction result:", "Rainfall" if prediction[0] == 1 else "No Rainfall")

#------------------ Save Model ------------------
model_data = {"model": best_rf_model, "feature_names": X.columns.tolist()}

with open("rainfall_prediction_model.pkl", "wb") as file:
    pickle.dump(model_data, file)

#------------------ Load Model and Predict ------------------
with open("rainfall_prediction_model.pkl", "rb") as file:
    model_data = pickle.load(file)
    model = model_data["model"]
    feature_names = model_data["feature_names"]

input_data = (1015.9, 19.9, 95, 81, 0.0, 40.0, 13.7)
input_df = pd.DataFrame([input_data], columns=feature_names)
prediction = model.predict(input_df)
print("Prediction result (loaded model):", "Rainfall" if prediction[0] == 1 else "No Rainfall")
