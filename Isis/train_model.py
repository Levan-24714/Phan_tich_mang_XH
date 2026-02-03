from sklearn.datasets import load_iris
from sklearn.linear_model import LogisticRegression
import joblib

X,y = load_iris(return_X_y=True)

#train
model = LogisticRegression(max_iter=200)
model.fit(X,y)


#save
joblib.dump(model, 'iris_model.pkl')
print("Model trained and saved as iris_model.pkl")