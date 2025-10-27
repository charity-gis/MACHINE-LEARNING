import numpy as np
import matplotlib.pyplot as plt 
import seaborn as sns

sns.set()

#plotting a vector

plt.quiver(0, 0, 2, 3, scale_units ='xy' ,angles='xy', scale=1, color = 'b')
plt.quiver(0, 0, 3, -2, scale_units ='xy' ,angles='xy', scale=1, color = 'y')
plt.quiver(0, 0, 5, 1, scale_units ='xy' ,angles='xy', scale=1, color = 'r')
plt.quiver(0, 0, -1, 5, scale_units ='xy' ,angles='xy', scale=1, color = 'r')
plt.xlim(-8,8)
plt.ylim(-8,8)
plt.show()

#Addition of two vectors

vector_1= np.asarray([0,0,2,3])

Vector_2=np.asarray([0,0,3,-2])

sum= vector_1 + Vector_2
Sub = vector_1 - Vector_2

print(sum)
print(Sub)

#multiplying scalar and vector
vector_4= np.asarray([0,0,2,3])
vector_3= 2*vector_4

a= np.array([2,3,1])

b=np.array([4,5,3])


z= np.dot(a,b)

print(z)

m= np.cross(a,b)
print(m)

#projection of 1 vector to another

d= np.array([3,4])

e=np.array([7,9])

#magnitude of v 
mag_x = np.sqrt(np.sum(e**2))

projection = (np.dot(d,e)/mag_x**2)* e
print(projection)

#Creating a matrix using numpy

matrix_1 = np.array([[2,3],[3,2]])

print(matrix_1)


matrix_2 = np.array([[2,3,5],[3,2,4],[2,3,4]])

randommatrix=np.random.rand(3,3)

print(randommatrix)

randommatrix1=np.random.randint(100, size=(4,5))
print(randommatrix1)

# ones 
ones= np.ones((2,3),dtype=int)

#identity matrix

identity = np.eye(2,4)

#transpose
z= np.transpose(matrix_2)
print(z)