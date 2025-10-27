import pandas as pd

dataset1 = pd.read_csv('C:/Users/Admin/Documents/MACHINE LEARNING/archive/HousingData.csv')

print(dataset1.head())

#using API to get kaggle dataset 

#installing kaggle library - pip install kaggle

# configuring the kaggle json path file# 
# //mkdir -p ~/.kaggle
#//cp kaggle.json ~/.kaggle/
#//chmod 600 ~/.kaggle/kaggle.json

#import the dataset
# API to fetch the dataset
#kaggle competitions download -c LANL-Earthquake-Prediction

from zipfile import ZipFile
dataset = '/content/train.csv.zip'

with ZipFile(dataset,'r') as zip:
  zip.extractall()
  print('The dataset is extracted')