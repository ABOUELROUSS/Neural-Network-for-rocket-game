import pandas as pd
from sklearn.preprocessing import MinMaxScaler
column_names=[xdistance,ydistance,velocityX,velocityY]
data=pd.read_csv('ce889_dataCollection.csv',header=None, names=column_names)