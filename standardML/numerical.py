
# import required libraries
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split

# data collection and preprocessing
diabetes= pd.read_csv('C:/Users/Admin/Documents/MACHINE LEARNING/diabetes.csv')

#print 1st 5 rows
print(diabetes.head())

#how many rows and columns does this dataset have

print(diabetes.shape)

print(diabetes.describe())

#seperate the data 
x =diabetes.drop(columns='Outcome', axis=1 )
print(x)
y = diabetes['Outcome']
print(y)


Scaler = StandardScaler()

Scaler.fit(x)

standarized_x = Scaler.transform(x)

print(standarized_x.std())

x= standarized_x
#split data into training and testing data
x_train, x_test ,y_train, y_test = train_test_split(x,y, test_size=0.2, random_state=2)

print(x_test.shape)
