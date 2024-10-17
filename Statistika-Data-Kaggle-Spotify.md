# Melakukan Statistika menggunakan DataSet dari Kaggle dengan bahasa pemrograman Python.
Nama  : Delyana Ika Wardani

Kelas : DS-03-01

NIM   : 1206230015
***
**[DataSet Kaggle](-d abdulszz/spotify-most-streamed-songs)**

[CSV_Spotify](https://shorturl.at/aYqNI)

[Google Collab Pengerjaan](https://tel-u.ac.id/collabstatistikakagglespotify)
***
## 1. Melakukan _Load Data_ : 
```python
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
import seaborn as sns
from scipy import stats
```
## 2. Mengetahui tipe data setiap kolom :
```python
data_spotify.info()
```
## 3. Mengetahui Statistika Deskriptif secara langsung menggunakan .describe() : 
```python
data_spotify.describe()
```
## 4. Mencari nilai mean pada data spotify : 
```python
mean_values = data_spotify.mean(numeric_only=True)
mean_values
```
## 5. Mencari nilai median pada data spotify :
```python
median_values = data_spotify.median(numeric_only=True)
median_values
```
## 6. Menghitung variance : 
```python
var_num = {} # Menampung Kolom Numerik

for kolom in data_spotify.columns : # Looping untuk melakukan Count Var pada Setiap Kolom Numerik pada DataSet
    if pd.api.types.is_numeric_dtype(data_spotify[kolom]) :
        var_num[kolom] = data_spotify[kolom].var(ddof = 1) # Menghitung Variance dan menyimpannya dalam dictionary

var_num_df = pd.DataFrame(list(var_num.items()), columns = ["Kolom", "Variance"])
var_num_df
```
## 7. Menghitung range : 
```python
# Count Range (Kolom Numerik) // y.maxx() - y.min()

range_num = {} # Menampung Kolom Numerik

for kolom in data_spotify.columns : # Looping untuk melakukan Count Range pada Setiap Kolom Numerik pada DataSet
    if pd.api.types.is_numeric_dtype(data_spotify[kolom]) :
        range_num[kolom] = data_spotify[kolom].max() - data_spotify[kolom].min() # Menghitung Range dan menyimpannya dalam dictionary

range_num_df = pd.DataFrame(list(range_num.items()), columns = ["Kolom", "Count Range"])
range_num_df
```
## 8. Melakukan korelasi antar variabel : 
```python
# Korelasi antar variabel numerik
correlation_matrix = data_spotify.corr(numeric_only=True)
print("\nKorelasi antar variabel numerik:")
print(correlation_matrix)

# Visualisasi korelasi dengan heatmap
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm')
plt.title("Heatmap Korelasi Antar Variabel")
plt.show()
```
![image](https://github.com/user-attachments/assets/4c3f9018-31d5-4157-a5bf-6f7d584ecfb5)
## 9. Visualisasi distribusi pada kolom 'streams' dan kolom 'danceability_%' : 
```python
# Distribusi variabel streams
sns.histplot(data_spotify['streams'], kde=True)
plt.title("Distribusi Streams")
plt.show()

# Distribusi danceability
sns.boxplot(x=data_spotify['danceability_%'])
plt.title("Boxplot Danceability")
plt.show()
```
![image](https://github.com/user-attachments/assets/fc8fd084-8e74-46a1-b039-d8cab60f1c26)
![image](https://github.com/user-attachments/assets/dcc28379-26e4-4c8d-9f26-ffa0b157a1b6)
## 10. Visualisasi Scatter Plot : 
* Kolom 'energy_%' dan 'streams'
* Kolom 'danceability_%' dan 'valence_%'
```python
# Scatter plot antara energy dan streams
sns.scatterplot(x='energy_%', y='streams', data=data_spotify)
plt.title("Scatter plot antara Energy dan Streams")
plt.show()

# Scatter plot antara danceability dan valence
sns.scatterplot(x='danceability_%', y='valence_%', data=data_spotify)
plt.title("Scatter plot antara Danceability dan Valence")
plt.show()
```
![image](https://github.com/user-attachments/assets/fe924baf-164d-4c07-890c-fba6a2cd0387)
![image](https://github.com/user-attachments/assets/ad576652-c8db-4448-836c-e58cf697716c)
## 11. Visualisasi BoxPlot setiap kolom : 
```python
# Box Plot Setiap Kolom Numerik

kolom_numerik = data_spotify.select_dtypes(include="number").columns # Mengambil nama kolom yang memiliki tipe data numerik

plt.figure(figsize=(20, 15)) # Menentukan ukuran untuk plot

for i, kolom in enumerate(kolom_numerik) : # Looping untuk membuat subplot box plot untuk setiap kolom numerik
    plt.subplot(len(kolom_numerik), 1, i + 1)  # Menentukan posisi subplot
    sns.boxplot(y = data_spotify[kolom]) # Membuat boxplot untuk kolom yang sedang diiterasi
    plt.title(f"Boxplot Kolom {kolom}")  

plt.tight_layout()  
plt.show()  
```
![image](https://github.com/user-attachments/assets/d4cf3e21-5643-4ea3-a35f-02a22292ec83)
## 12. Displot/Hisplot Setiap Kolom Numerik :
```python
kolom_numerik = data_spotify.select_dtypes(include="number").columns # Mengambil nama kolom yang memiliki tipe data numerik

plt.figure(figsize=(20, 15)) 

for i, kolom in enumerate(kolom_numerik) : # Looping untuk membuat subplot histogram untuk setiap kolom numerik
    plt.subplot(len(kolom_numerik), 1, i + 1)  
    sns.histplot(data_spotify[kolom], kde=False, bins=30)  
    plt.title(f"Displot Kolom {kolom}")  

plt.tight_layout()  
plt.show()  
```
![image](https://github.com/user-attachments/assets/51e13772-73ef-49ea-b899-a9ad6d571b3a)
## 13. Menghitung Ringkasan Statistika Deskriptif untuk Kolom Numerik pada Dataset Spotify : 
```python
data_numerik = {} # Menampung Kolom Numerik

for kolom in data_spotify.select_dtypes(include=[np.number]).columns : # Looping untuk melakukan Summary pada Setiap Kolom Numerik pada DataSet
    summary = np.percentile(data_spotify[kolom].dropna(), [0, 25, 50, 75, 100])
    data_numerik[kolom] = summary # Menghitung Summary dan menyimpannya dalam dictionary

data_numerik_df = pd.DataFrame(data_numerik, index = ["Min", "Q1", "Median", "Q3", "Max"]).T
data_numerik_df
```