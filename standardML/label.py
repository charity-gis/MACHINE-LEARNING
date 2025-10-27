import pandas as pd
from sklearn.preprocessing import LabelEncoder

data = pd.read_csv('C:/Users/Admin/Documents/MACHINE LEARNING/data.csv')

print(data.head())

print(data['diagnosis'].value_counts())

encoder = LabelEncoder()

encoded= encoder.fit_transform(data.diagnosis)

data['target'] = encoded


data1= pd.read_csv ('C:/Users/Admin/Documents/MACHINE LEARNING/iris_data.csv')


encoded2 = encoder.fit_transform(data1.Species)

data1['target'] = encoded2

print(data1['target'].value_counts()) 