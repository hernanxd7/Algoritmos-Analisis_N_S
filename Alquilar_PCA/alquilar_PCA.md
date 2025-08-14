```python
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
from sklearn.decomposition import PCA
import warnings
warnings.filterwarnings('ignore')

plt.style.use('ggplot')
sns.set(style="whitegrid")

```


```python
# Cargar el dataset
vivienda_df = pd.read_csv(r"C:\Users\Hernan SC\Downloads\comprar_alquilar.csv")

# Información general
print(vivienda_df.info())
print(vivienda_df.head())

```

    <class 'pandas.core.frame.DataFrame'>
    RangeIndex: 202 entries, 0 to 201
    Data columns (total 10 columns):
     #   Column          Non-Null Count  Dtype
    ---  ------          --------------  -----
     0   ingresos        202 non-null    int64
     1   gastos_comunes  202 non-null    int64
     2   pago_coche      202 non-null    int64
     3   gastos_otros    202 non-null    int64
     4   ahorros         202 non-null    int64
     5   vivienda        202 non-null    int64
     6   estado_civil    202 non-null    int64
     7   hijos           202 non-null    int64
     8   trabajo         202 non-null    int64
     9   comprar         202 non-null    int64
    dtypes: int64(10)
    memory usage: 15.9 KB
    None
       ingresos  gastos_comunes  pago_coche  gastos_otros  ahorros  vivienda  \
    0      6000            1000           0           600    50000    400000   
    1      6745             944         123           429    43240    636897   
    2      6455            1033          98           795    57463    321779   
    3      7098            1278          15           254    54506    660933   
    4      6167             863         223           520    41512    348932   
    
       estado_civil  hijos  trabajo  comprar  
    0             0      2        2        1  
    1             1      3        6        0  
    2             2      1        8        1  
    3             0      0        3        0  
    4             0      0        3        1  
    


```python
# Estadísticas descriptivas
print("Estadísticas descriptivas:")
print(vivienda_df.describe())

# Visualización de correlaciones
plt.figure(figsize=(12, 10))
sns.heatmap(vivienda_df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Matriz de Correlación - Datos de Comprar/Alquilar')
plt.tight_layout()
plt.show()

```

    Estadísticas descriptivas:
              ingresos  gastos_comunes  pago_coche  gastos_otros       ahorros  \
    count   202.000000      202.000000  202.000000    202.000000    202.000000   
    mean   4958.995050      971.584158  211.742574    515.425743  38749.668317   
    std    1682.862556      272.106351  124.940754    168.103075  17365.231870   
    min    2008.000000      384.000000    0.000000    201.000000  10319.000000   
    25%    3513.750000      766.750000   99.000000    383.250000  24964.250000   
    50%    4947.500000      968.000000  208.500000    522.500000  38523.000000   
    75%    6374.500000     1165.250000  318.750000    656.750000  52150.750000   
    max    7984.000000     1585.000000  448.000000    828.000000  69934.000000   
    
                vivienda  estado_civil       hijos     trabajo     comprar  
    count     202.000000    202.000000  202.000000  202.000000  202.000000  
    mean   373349.638614      1.024752    1.232673    4.490099    0.331683  
    std    136371.525622      0.837184    1.367833    2.535794    0.471988  
    min    176553.000000      0.000000    0.000000    0.000000    0.000000  
    25%    274810.000000      0.000000    0.000000    2.000000    0.000000  
    50%    340783.500000      1.000000    1.000000    5.000000    0.000000  
    75%    444482.000000      2.000000    2.000000    7.000000    1.000000  
    max    669540.000000      2.000000    4.000000    8.000000    1.000000  
    


    
![png](output_2_1.png)
    



```python
# Variables predictoras y objetivo
X_pca = vivienda_df.drop('comprar', axis=1)
y_pca = vivienda_df['comprar']

# Escalar los datos
scaler_pca = StandardScaler()
X_scaled_pca = scaler_pca.fit_transform(X_pca)

```


```python
# Reducir a 2 componentes principales
pca = PCA(n_components=2)
X_pca_reduced = pca.fit_transform(X_scaled_pca)

# Varianza explicada
print("Varianza explicada por cada componente:")
print(pca.explained_variance_ratio_)
print(f"Varianza acumulada explicada: {sum(pca.explained_variance_ratio_):.4f}")

# Crear DataFrame con componentes principales
pca_df = pd.DataFrame(data=X_pca_reduced, columns=['PC1', 'PC2'])
pca_df['comprar'] = y_pca

```

    Varianza explicada por cada componente:
    [0.29913557 0.23294923]
    Varianza acumulada explicada: 0.5321
    


```python
plt.figure(figsize=(12, 10))

# Gráfico de dispersión con colores según decisión
plt.subplot(2, 1, 1)
sns.scatterplot(x='PC1', y='PC2', hue='comprar', data=pca_df, palette='viridis', s=100, alpha=0.7)
plt.title('Visualización de Datos en Espacio Reducido (PCA)')
plt.xlabel('Componente Principal 1')
plt.ylabel('Componente Principal 2')
plt.legend(title='Decisión', labels=['Alquilar', 'Comprar'])

```




    <matplotlib.legend.Legend at 0x20759019590>




    
![png](output_5_1.png)
    



```python
# Visualizar contribución de cada variable a los componentes principales
plt.subplot(2, 1, 2)
components = pd.DataFrame(pca.components_.T, columns=['PC1', 'PC2'], index=X_pca.columns)
sns.heatmap(components, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Contribución de Variables a Componentes Principales')

plt.tight_layout()
plt.show()

```


    
![png](output_6_0.png)
    



```python
# Mostrar contribución de cada variable a los componentes
print("Contribución de cada variable a los componentes principales:")
components_df = pd.DataFrame(pca.components_.T, columns=['PC1', 'PC2'], index=X_pca.columns)
print(components_df)

```

    Contribución de cada variable a los componentes principales:
                         PC1       PC2
    ingresos        0.493720  0.306959
    gastos_comunes  0.318229  0.147373
    pago_coche     -0.123771 -0.091641
    gastos_otros   -0.111876  0.000112
    ahorros         0.444650  0.288435
    vivienda        0.462609  0.148985
    estado_civil   -0.252279  0.469044
    hijos          -0.259859  0.521894
    trabajo        -0.290248  0.527156
    


```python

```
