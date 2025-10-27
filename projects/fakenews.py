#import required libraries

import numpy as np
import pandas as pd
import re
import nltk
from nltk.corpus import stopwords
from nltk.stem.porter import PorterStemmer
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.preprocessing import StandardScaler
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LinearRegression
from sklearn.metrics import accuracy_score

#Download the stopwords from natural language toolkit.
nltk.download('stopwords')
Stopwords = stopwords.words('english')
print(Stopwords)

 #Load the data into pndas DataFrame then print first 5 rows
news_data = pd.read_csv('C:/Users/Admin/Documents/MACHINE LEARNING/projects/train.csv')
print (news_data.head())

#Check for missing values
print(news_data.isnull().sum())

#The data has missing values so we are supposed to fill the missing values
news_data =news_data.fillna('')
print(news_data.isnull().sum())


#we split the data into two but first 
# we create a new column to combine the author and the title they are the important columns
news_data['content']= news_data['title']+ ''+['author']
print(news_data['content'])
#we want the words to  be reduce to keywords-stemming
pstem = PorterStemmer()
# create a function for stemming the words
def stemmer (content):
    stemmed = re.sub('^a-zA-z^', '', content)
    stemmed = stemmed.lower()
    stemmed = stemmed.split()
    stemmed= [pstem.stem(word) for word in stemmed if not word in Stopwords]
    stemmed =''.join(stemmed)
    return stemmed

#use the function
news_data['content'] = news_data['content'].apply(stemmer)
print(news_data['content'])

#seperate the columns
x= news_data['content'].values
y= news_data['label'].values
#label encoding to convert words to features-feature extraction

transF= TfidfVectorizer()
transF.fit(x)
news_data_encoded= transF.transform(x)

print(news_data_encoded)

#split into training and testing data
x_train,x_test,y_train,y_test = train_test_split(x,y, test_size= 0.2, stratify=y,random_state=2 )