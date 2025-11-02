# 1. Import Required Libraries
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_score, recall_score, confusion_matrix, classification_report

# 2. Load the Data
data = pd.read_csv('advertising.csv')

# 3. Data Preparation: Drop columns that are not numeric or are IDs/text unique to users/ad (not useful for basic model)
data = data.drop(['Ad Topic Line', 'City', 'Country', 'Timestamp'], axis=1)

# 4. Separate Features and Target
X = data.drop('Clicked on Ad', axis=1)         # Features: Age, Area Income, Daily Time Spent on Site, Daily Internet Usage, Male
y = data['Clicked on Ad']                      # Target: Clicked on Ad (1 for click, 0 for no click)

# 5. Split Into Training and Test Sets
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.30, random_state=0)

# 6. Train Logistic Regression Model
model = LogisticRegression()
model.fit(X_train, y_train)

# 7. Make Predictions
y_pred = model.predict(X_test)

# 8. Evaluate the Model
accuracy = accuracy_score(y_test, y_pred)
precision = precision_score(y_test, y_pred)
recall = recall_score(y_test, y_pred)
print("Accuracy:", accuracy)
print("Precision:", precision)
print("Recall:", recall)
print("Confusion Matrix:\n", confusion_matrix(y_test, y_pred))
print("Detailed Report:\n", classification_report(y_test, y_pred))