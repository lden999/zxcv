
from sklearn.datasets import load_diabetes
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler

X, y = load_diabetes(return_X_y=True)
print(X.shape)

X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.1,random_state=32)

scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)

from sklearn.tree import DecisionTreeRegressor
from sklearn.svm import SVR
model = DecisionTreeRegressor(criterion='poisson',splitter='best')
model2 = SVR(kernel = 'rbf', verbose = 1)
model.fit(X_train,y_train)
model2.fit(X_train,y_train)

from sklearn.metrics import root_mean_squared_error
y_pred = model.predict(X_test)
acc = root_mean_squared_error(y_test, y_pred)
print(acc)

from sklearn.metrics import root_mean_squared_error
y_pred = model2.predict(X_test)
acc = root_mean_squared_error(y_test, y_pred)
print(acc)

import pickle
with open('./webapp/model.pkl', 'wb') as f:
    pickle.dump(model, f)
