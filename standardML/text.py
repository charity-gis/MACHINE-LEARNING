import numpy as np
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.model_selection import train_test_split

#download stopwords
nltk.download('stopwords')

print(stopwords.words('english'))

#data preprocessing
dataset= pd.read_csv ('C:/Users/Admin/Documents/MACHINE LEARNING/train.csv')

# print 1st 5 rows
print(dataset.head())

#see if the dataset contains any missing values

print(dataset.isnull().sum())
#fill author vallues with NAn
#dataset['author'].fillna('NaN', inplace= True)

#print(dataset.isnull().sum())

dataset = dataset.fillna('')

#merge other and news

dataset['Content'] = dataset['author'] + ''+ dataset['title']

#separate the important columns

x= dataset.drop(columns= 'label' ,axis= 1)


#stemming

portstem = PorterStemmer()

#create a function of stemming

def stemming(content):
    stemmed_content =re.sub('^a-zA-Z^','', content)
    stemmed_content=stemmed_content.lower()
    stemmed_content=stemmed_content.split()
    stemmed_content= [portstem.stem(word) for word in stemmed_content if not word in stopwords.words('english')]
    stemmed_content=''.join(stemmed_content)
    return stemmed_content

dataset['content']= dataset['Content'].apply(stemming)

#feature extraction
#label encoding

x= dataset['content'].values

y=dataset['label'].values

vectorizer = TfidfVectorizer()

vectorizer.fit(x)

vectorized = vectorizer.transform(x)

print(x)
