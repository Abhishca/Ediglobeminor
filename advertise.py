import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report

data = pd.read_csv('advertising.csv')

data = data.drop(['Ad Topic Line', 'City', 'Country', 'Timestamp'], axis=1)

X = data.drop('Clicked on Ad', axis=1)         
y = data['Clicked on Ad']                      

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=0)

model = LogisticRegression()
model.fit(X_train, y_train)

y_pred = model.predict(X_test)

accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)

print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Detailed Report:\n", classification_report(y_test, y_pred))
