# Melakukan EDA (Exploratory Data Analysis) menggunakan DataSet dari Kaggle dengan bahasa pemrograman Python.
Nama  : Delyana Ika Wardani

Kelas : DS-03-01

NIM   : 1206230015
***

**[DataSet Kaggle](-d abdulszz/spotify-most-streamed-songs)**

[CSV_Spotify](https://shorturl.at/aYqNI)
***
## 1. Melakukan _Load Data_ : 
```python
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
```

```python
data_spotify = pd.read_csv("C:/Users/delya/Downloads/archive (1)/Spotify Most Streamed Songs.csv")
data_spotify
```
## 2. Mencari _Basic Information_ dari _DataSet_ :
```python
data_spotify.columns
```
```python
data_spotify.dtypes
```
## 3. Melakukan _checking_ nilai duplikat dan nilai unik :
```python
data_spotify.duplicated().sum()
```
## 4. Melakukan visualisasi jumlah nilai unik : 
```python
data_spotify.info
```
```python
data_spotify.describe()
```
## 5. Menemukan _Null Values_ : 
```python
data_spotify.isnull().sum()
```
## 6. _Replace_ semua _Null Values_ atau Melakukan _Cleansing Null Values_ : 
```python
df = data_spotify.dropna()
df
```
```python
df.isnull().sum()
```
## 7. Mengetahui tipe data dari dataset yang sedang dieksplorasi untuk mempermudah proses : 
```python
df.info()
```
## 8&9. Melakukan filter data dan membuat _Box Plot_ : 
```python
import seaborn as sns

columns_to_use = ['streams', 'danceability_%', 'valence_%', 'energy_%', 
                  'acousticness_%', 'instrumentalness_%', 'liveness_%', 'speechiness_%']
df_filtered = df[columns_to_use]

# Membuat boxplot dengan kolom yang terfilter
plt.figure(figsize=(12, 6))
sns.boxplot(data=df_filtered)
plt.title('Boxplot of Selected Song Characteristics')
plt.xticks(rotation=45)
plt.show()
```
![image](https://github.com/user-attachments/assets/e6c14d6b-f266-4bb3-aa14-8b1721639ead)

* Beberapa karakteristik seperti _danceability, valence,_ dan _energy_ memiliki distribusi yang cukup merata, dengan median yang berada di sekitar tengah kotak. 

* Karakteristik _acousticness_ dan _instrumentalness_ memiliki distribusi yang lebih condong ke nilai yang lebih rendah. 

* Karakteristik _liveness_ dan _speechiness_ memiliki banyak _outlier_, yang berarti ada beberapa lagu dengan nilai yang sangat tinggi untuk karakteristik ini dibandingkan dengan lagu lainnya.

```python
# Mendeteksi outlier dengan shortcut menggunakan IQR tanpa align
def detect_outliers(df):
    Q1 = df.quantile(0.25)
    Q3 = df.quantile(0.75)
    IQR = Q3 - Q1
    
    # Mendeteksi data di luar batas bawah dan atas
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    # Mengembalikan data yang merupakan outlier dengan broadcast perbandingan
    outliers = df[(df < lower_bound) | (df > upper_bound)]
    return outliers

# Mendeteksi outlier menggunakan shortcut
outliers = detect_outliers(df_filtered)

# Menampilkan outlier
print("Outliers ditemukan", outliers)
```
```python
# Fungsi untuk menghapus outlier menggunakan IQR
def remove_outliers(df):
    Q1 = df.quantile(0.25)
    Q3 = df.quantile(0.75)
    IQR = Q3 - Q1
    
    # Menentukan batas bawah dan batas atas
    lower_bound = Q1 - 1.5 * IQR
    upper_bound = Q3 + 1.5 * IQR
    
    # Menyimpan data yang tidak outlier (berada dalam batas)
    df_cleaned = df[~((df < lower_bound) | (df > upper_bound)).any(axis=1)]
    return df_cleaned

# Memfilter kolom yang digunakan
df_filtered = df[columns_to_use]

# Menghapus outlier dari df_filtered
df_filtered_cleaned = remove_outliers(df_filtered)

# Menampilkan DataFrame tanpa outlier
print("Data tanpa outlier:")
print(df_filtered_cleaned)
```
```python
df_filtered_cleaned
```
```python
plt.figure(figsize=(12, 6))
sns.boxplot(data=df_filtered_cleaned)
plt.title('Boxplot of Selected Song Characteristics')
plt.xticks(rotation=45)
plt.show()
```
![image](https://github.com/user-attachments/assets/d8be3ce1-83f1-41a5-91a6-113e591cff1f)

* _Whiskers_ : Garis-garis yang memanjang dari kotak (_whiskers_) kemungkinan akan lebih pendek. Ini menunjukkan bahwa rentang data yang masih dianggap normal menjadi lebih sempit setelah _outlier_ dihilangkan. 

* _Outlier_ : Titik-titik yang sebelumnya berada di luar _whiskers_ (_outlier_) seharusnya sudah tidak ada lagi atau jumlahnya berkurang drastis. 

* Kotak : Kotak yang merepresentasikan 50% data mungkin akan sedikit bergeser posisinya, terutama jika _outlier_ yang dihilangkan memiliki pengaruh yang cukup besar terhadap nilai tengah (median).

## 10. Melakukan korelasi pada data : 
```python
df_filtered_cleaned
```
```python
correlation_matrix = df_filtered_cleaned.corr()
correlation_matrix
```
### Untuk danceability_% : 
* Korelasi positif dengan valence_% (0.39): Semakin tinggi nilai danceability, semakin tinggi juga valence. Ini menunjukkan bahwa lagu-lagu yang lebih mudah untuk dinari cenderung lebih ceria atau positif.
* Korelasi negatif dengan acousticness_% (-0.25): Ini menunjukkan bahwa lagu-lagu dengan danceability tinggi cenderung memiliki akustik yang lebih rendah, mungkin karena lagu-lagu yang lebih elektronik atau dengan ritme yang lebih kuat.
* Korelasi sangat lemah dengan liveness_% (-0.07): Tidak ada hubungan yang signifikan antara danceability dan liveness.

### Untuk valence_% : 
* Korelasi positif dengan danceability_% (0.39): Sama seperti di atas, ini menunjukkan bahwa lagu-lagu yang lebih ceria juga lebih mudah untuk dinari.
* Korelasi positif dengan energy_% (0.35): Lagu yang lebih ceria juga cenderung memiliki energi yang lebih tinggi, menunjukkan bahwa lagu-lagu dengan nuansa positif mungkin juga lebih energik.
* Korelasi sangat lemah dengan acousticness_% (-0.07): Tidak ada hubungan yang signifikan antara valence dan acousticness.

### Untuk energy_% : 
* Korelasi positif dengan valence_% (0.35) dan danceability_% (0.19): Ini menunjukkan bahwa lagu-lagu yang lebih energik juga cenderung ceria dan dapat dinari.
* Korelasi negatif dengan acousticness_% (-0.58): Lagu yang lebih energik biasanya memiliki nilai akustik yang lebih rendah, mungkin karena lebih banyak menggunakan instrumen elektronik atau ritme yang lebih kuat.
* Korelasi positif yang lemah dengan liveness_% (0.08): Tidak ada hubungan yang signifikan antara energi dan liveness.

### Untuk acousticness_% : 
* Korelasi negatif dengan energy_% (-0.58): Seperti yang disebutkan, lagu-lagu yang lebih akustik cenderung kurang energik.
* Korelasi negatif dengan danceability_% (-0.25): Lagu-lagu yang lebih akustik juga cenderung kurang mudah untuk dinari.
* Korelasi negatif dengan liveness_% (-0.05): Tidak ada hubungan yang signifikan antara acousticness dan liveness.

### Untuk instrumentalness_% : 
* Semua nilai NaN: Ini menunjukkan bahwa tidak ada data yang tersedia untuk kolom ini. Artinya, tidak ada informasi yang dapat digunakan untuk menganalisis hubungan antara instrumentalness dan fitur lainnya.

### Untuk liveness_% : 
* Korelasi positif yang sangat lemah dengan speechiness_% (0.09): Ini menunjukkan bahwa lagu-lagu dengan lebih banyak elemen liveness (kemiripan dengan penampilan langsung) cenderung memiliki lebih banyak elemen berbicara, meskipun hubungan ini tidak signifikan.
* Korelasi negatif dengan danceability_% (-0.07): Tidak ada hubungan yang signifikan antara liveness dan danceability.

### Untuk speechiness_% : 
* Korelasi positif yang lemah dengan danceability_% (0.23): Lagu-lagu yang lebih memiliki elemen berbicara cenderung lebih dapat dinari, meskipun tidak signifikan.
* Korelasi positif yang sangat lemah dengan liveness_% (0.09): Ini menunjukkan bahwa lagu-lagu dengan lebih banyak elemen berbicara memiliki sedikit kecenderungan untuk memiliki elemen liveness.

```python
print("Matriks Korelasi:")
print(correlation_matrix)

# Membuat heatmap untuk memvisualisasikan korelasi
plt.figure(figsize=(15, 15))
sns.heatmap(correlation_matrix, annot=True, cmap='coolwarm', linewidths=0.5)
plt.title('Matriks Korelasi')
plt.show()
```
![image](https://github.com/user-attachments/assets/e7e36951-3dc4-4241-8162-e3fb6f4ae2af)
