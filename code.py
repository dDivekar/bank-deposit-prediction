import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.preprocessing import LabelEncoder

from google.colab import files
uploaded=files.upload()

df=pd.read_csv('bank_decision_tree_classifier.csv')
df=df[['age','job','marital','education','balance','housing','loan','duration','deposit']]

print(df.head())
print(df.index)

df.dropna(inplace=True)
df.drop_duplicates(inplace=True)

#print all unique elements from selective collumns
print(df['job'].unique())
print(df['marital'].unique())
print(df['education'].unique())
print(df['housing'].unique())
print(df['loan'].unique())
print(df['deposit'].unique())

#drop records where job and education is unknown
df.drop(df[df['job']=='unknown'].index,inplace=True)
df.drop(df[df['education']=='unknown'].index,inplace=True)


print(df.head())
print(df.index)


#catagorizing age

#finding range of age
print(df['age'].max())
print(df['age'].min())

#plot histogram of age
np.random.seed(42)
data=df['age']
plt.hist(data,bins=150,color='red',edgecolor='black')
plt.title("age group vs frequency of taking loan")
plt.xlabel("age")
plt.ylabel("Frequency")
plt.show()

#finding distribution of age
print(df['age'].value_counts())
df2=(df['age'].value_counts()).head(36)
df2=df2.sort_index()
print(df2)


#final catagorization
df1=df['age'].apply(lambda x:"most likely" if (x>24 and x<=46) else "least likely")
df["age"]=df1
print(df['age'])

#count of both age
print(df['age'].value_counts())

# catagorizing balance

# range of balance
print(df['balance'].max())
print(df['balance'].min())

#final catagorization
df1=df['balance'].apply(lambda x:"poorest" if (x<1000) else ("poor" if x<10000 else("middle" if x<30000 else "rich")))
df["balance"]=df1
print(df['balance'])



#print all unique elements from selective collumns
print(df['job'].unique())
print(df['marital'].unique())
print(df['education'].unique())
print(df['housing'].unique())
print(df['loan'].unique())
print(df['deposit'].unique())
print(df['age'].unique())
print(df['balance'].unique())

# selecting feature and target
x=df.drop('deposit', axis=1)
y=df['deposit']

le = LabelEncoder()

for column in x.select_dtypes(include='object').columns:
    x[column] = le.fit_transform(x[column])

y = le.fit_transform(y)

x_train,x_test,y_train,y_test=train_test_split(
    x,y,test_size=0.2,random_state=42
)

#forest classifier
classifier= RandomForestClassifier(n_estimators= 10, criterion="entropy")
classifier.fit(x_train,y_train)
y_pred=classifier.predict(x_test)
print(y_pred)

from sklearn.metrics import accuracy_score
from sklearn.metrics import confusion_matrix
from sklearn.metrics import classification_report

print("Accuracy:",accuracy_score(y_test,y_pred))
print(confusion_matrix(y_test,y_pred))
print(classification_report(y_test,y_pred))
