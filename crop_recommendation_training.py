import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder
import joblib

#Load dataset
df = pd.read_csv("C:/Users/embar/OneDrive/Desktop/CropView/Crop_recommendation.csv")

#Split features and target
X = df.drop("label", axis=1)     # Features
y = df["label"]                  # Target (crop name)

# Encode target
le = LabelEncoder()
y_encoded = le.fit_transform(y)

#Train,test split
X_train, X_test, y_train, y_test = train_test_split(X, y_encoded, test_size=0.2, random_state=42)

# Use RandomForestClassifier for classification:

model = RandomForestClassifier()
model.fit(X_train, y_train)

from sklearn.metrics import accuracy_score
# Predict on test data
y_pred = model.predict(X_test)
# Evaluate accuracy
accuracy = accuracy_score(y_test, y_pred)
print("Accuracy",round(accuracy*100,2))


# Save the trained model and label encoder
joblib.dump(model, "models/crop_model.pkl")
joblib.dump(le, "models/label_encoder.pkl")

print("Model and encoder saved successfully!")


# #Checking if the model is running properly.

model = joblib.load("models/crop_model.pkl")
# N=int(input())
# P=int(input())
# K=int(input())
# temp=int(input())
# humidity=int(input())
# pH=int(input())
# rainfall=int(input())
# prediction = model.predict([[N, P, K, temp, humidity, pH, rainfall]]) #The predicted crop will be given as a number, we need to convert it into string name

# #By this we change prediction into crop name.
# lep = joblib.load("models/label_encoder.pkl")
# crop_name = lep.inverse_transform(prediction) 
# # c=crop_name[0]
# print(crop_name)
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

cm = confusion_matrix(y_test, y_pred)
disp = ConfusionMatrixDisplay(confusion_matrix=cm, display_labels=le.classes_)
disp.plot(cmap="Greens", xticks_rotation=90)
plt.title("Confusion Matrix")
plt.tight_layout()
plt.show()