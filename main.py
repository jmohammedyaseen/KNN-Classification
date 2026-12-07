import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.neighbors import KNeighborsClassifier

from sklearn.metrics import accuracy_score
from sklearn.metrics import precision_score
from sklearn.metrics import recall_score
from sklearn.metrics import f1_score
from sklearn.metrics import confusion_matrix

import matplotlib.pyplot as plt

data = pd.read_csv("data/knn_data.csv")
print(data)

x = data[["study_hours","sleep_hours"]]
y = data["result"]

x_train,x_test,y_train,y_test = train_test_split(x,y,test_size = 0.2,random_state=42)

scaler = StandardScaler()

x_train_scaled = scaler.fit_transform(x_train)
x_test_scaled = scaler.transform(x_test)

model = KNeighborsClassifier(n_neighbors=3)
model.fit(x_train_scaled,y_train)

print("\nMODEL TRAINING COMPLETED")

predictions = model.predict(x_test_scaled)

print("\nPREDICTED RESULT :",predictions)
print("\nACTUAL RESULT :",y_test.values)

accuracy = accuracy_score(y_test,predictions)
precision = precision_score(y_test,predictions,pos_label = "Pass")
recall = recall_score(y_test,predictions,pos_label = "Pass")
f1 = f1_score(y_test,predictions,pos_label = "Pass")
cm = confusion_matrix(y_test,predictions,labels=["Pass",'Fail'])

print("\nmodel accuracy :",accuracy)
print("\naccuracy percentage:",accuracy*100,"%")
print("\nprecision:",precision)
print("\nrecall score :",recall)
print("\nf1 score :",f1)
print("\nconfusion matrix :\n",cm)

pass_students = data[data["result"]=="Pass"]
fail_students = data[data["result"]=="Fail"]

plt.scatter(pass_students["study_hours"],pass_students["sleep_hours"],color = "green",label = "Pass")
plt.scatter(fail_students["study_hours"],fail_students["sleep_hours"],color = "red",label = "Fail")

plt.xlabel("hours studied")
plt.ylabel("hours slept")
plt.title("hours studied vs slept")

plt.legend()
plt.show()










