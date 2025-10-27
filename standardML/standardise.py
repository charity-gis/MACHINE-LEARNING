import numpy as np
import pandas as pd 
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split


dataset = load_breast_cancer()

print(dataset)

df= pd.DataFrame(dataset.data, columns= dataset.feature_names )

print(df.head())

print(df.shape)

x= df

y = dataset.target

print(y)

#splitting the data into training and testing

x_train, x_test ,y_train, y_test = train_test_split (x, y, test_size= 0.2,random_state=3)

print( x.shape , x_test.shape, x_train.shape)

print(dataset.data.std())

scaler = StandardScaler()

scaler.fit(x_train)
x_standardized = scaler.transform(x_train)

print(x_standardized)

x_standardized1 = scaler.transform(x_test)

print(x_standardized.std())