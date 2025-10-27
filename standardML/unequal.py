#import basic libraries

import pandas as pd
import numpy as np 
# load data in a pandas dataframe

credit1 = pd.read_csv('C:/Users/Admin/Documents/MACHINE LEARNING/credit_data.csv')
#print the first 5 rows in the data.

print(credit1.head())

#check if the data has any null values
print(credit1.isnull().sum())
#check the categories in column class

print(credit1['Class'].value_counts())

#separate the classes 
legit= credit1[credit1.Class==0]
fraud = credit1[credit1.Class==1]

#see the amount of data in the different classes

print(legit.shape)
print(fraud.shape)

#undersampling -take random samples from the data with high values to match the data with low values(492).
legit_sample = legit.sample(n=492)
#see the shape of the legit dataset
print(legit_sample.shape)

#concatenate the two dataframes

new_data = pd.concat([legit_sample,fraud], axis=0)