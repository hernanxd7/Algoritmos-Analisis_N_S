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
display(vivienda_df.head())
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
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>ingresos</th>
      <th>gastos_comunes</th>
      <th>pago_coche</th>
      <th>gastos_otros</th>
      <th>ahorros</th>
      <th>vivienda</th>
      <th>estado_civil</th>
      <th>hijos</th>
      <th>trabajo</th>
      <th>comprar</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>6000</td>
      <td>1000</td>
      <td>0</td>
      <td>600</td>
      <td>50000</td>
      <td>400000</td>
      <td>0</td>
      <td>2</td>
      <td>2</td>
      <td>1</td>
    </tr>
    <tr>
      <th>1</th>
      <td>6745</td>
      <td>944</td>
      <td>123</td>
      <td>429</td>
      <td>43240</td>
      <td>636897</td>
      <td>1</td>
      <td>3</td>
      <td>6</td>
      <td>0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>6455</td>
      <td>1033</td>
      <td>98</td>
      <td>795</td>
      <td>57463</td>
      <td>321779</td>
      <td>2</td>
      <td>1</td>
      <td>8</td>
      <td>1</td>
    </tr>
    <tr>
      <th>3</th>
      <td>7098</td>
      <td>1278</td>
      <td>15</td>
      <td>254</td>
      <td>54506</td>
      <td>660933</td>
      <td>0</td>
      <td>0</td>
      <td>3</td>
      <td>0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>6167</td>
      <td>863</td>
      <td>223</td>
      <td>520</td>
      <td>41512</td>
      <td>348932</td>
      <td>0</td>
      <td>0</td>
      <td>3</td>
      <td>1</td>
    </tr>
  </tbody>
</table>
</div>



```python
# Estadísticas descriptivas
print("Estadísticas descriptivas:")
display(vivienda_df.describe())

# Visualización de correlaciones
plt.figure(figsize=(12, 10))
sns.heatmap(vivienda_df.corr(), annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Matriz de Correlación - Datos de Comprar/Alquilar')
plt.tight_layout()
plt.show()
```

    Estadísticas descriptivas:
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>ingresos</th>
      <th>gastos_comunes</th>
      <th>pago_coche</th>
      <th>gastos_otros</th>
      <th>ahorros</th>
      <th>vivienda</th>
      <th>estado_civil</th>
      <th>hijos</th>
      <th>trabajo</th>
      <th>comprar</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>count</th>
      <td>202.000000</td>
      <td>202.000000</td>
      <td>202.000000</td>
      <td>202.000000</td>
      <td>202.000000</td>
      <td>202.000000</td>
      <td>202.000000</td>
      <td>202.000000</td>
      <td>202.000000</td>
      <td>202.000000</td>
    </tr>
    <tr>
      <th>mean</th>
      <td>4958.995050</td>
      <td>971.584158</td>
      <td>211.742574</td>
      <td>515.425743</td>
      <td>38749.668317</td>
      <td>373349.638614</td>
      <td>1.024752</td>
      <td>1.232673</td>
      <td>4.490099</td>
      <td>0.331683</td>
    </tr>
    <tr>
      <th>std</th>
      <td>1682.862556</td>
      <td>272.106351</td>
      <td>124.940754</td>
      <td>168.103075</td>
      <td>17365.231870</td>
      <td>136371.525622</td>
      <td>0.837184</td>
      <td>1.367833</td>
      <td>2.535794</td>
      <td>0.471988</td>
    </tr>
    <tr>
      <th>min</th>
      <td>2008.000000</td>
      <td>384.000000</td>
      <td>0.000000</td>
      <td>201.000000</td>
      <td>10319.000000</td>
      <td>176553.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>25%</th>
      <td>3513.750000</td>
      <td>766.750000</td>
      <td>99.000000</td>
      <td>383.250000</td>
      <td>24964.250000</td>
      <td>274810.000000</td>
      <td>0.000000</td>
      <td>0.000000</td>
      <td>2.000000</td>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>50%</th>
      <td>4947.500000</td>
      <td>968.000000</td>
      <td>208.500000</td>
      <td>522.500000</td>
      <td>38523.000000</td>
      <td>340783.500000</td>
      <td>1.000000</td>
      <td>1.000000</td>
      <td>5.000000</td>
      <td>0.000000</td>
    </tr>
    <tr>
      <th>75%</th>
      <td>6374.500000</td>
      <td>1165.250000</td>
      <td>318.750000</td>
      <td>656.750000</td>
      <td>52150.750000</td>
      <td>444482.000000</td>
      <td>2.000000</td>
      <td>2.000000</td>
      <td>7.000000</td>
      <td>1.000000</td>
    </tr>
    <tr>
      <th>max</th>
      <td>7984.000000</td>
      <td>1585.000000</td>
      <td>448.000000</td>
      <td>828.000000</td>
      <td>69934.000000</td>
      <td>669540.000000</td>
      <td>2.000000</td>
      <td>4.000000</td>
      <td>8.000000</td>
      <td>1.000000</td>
    </tr>
  </tbody>
</table>
</div>



    
![png](output_2_2.png)
    



```python
# Variables predictoras y objetivo
X_pca = vivienda_df.drop('comprar', axis=1)
y_pca = vivienda_df['comprar']

# Escalar los datos
scaler_pca = StandardScaler()
X_scaled_pca = scaler_pca.fit_transform(X_pca)

X_pca.shape, X_scaled_pca.shape
```




    ((202, 9), (202, 9))




```python
# PCA con el máximo posible de componentes
pca_full = PCA(n_components=X_scaled_pca.shape[1]).fit(X_scaled_pca)
var_ratio = pca_full.explained_variance_ratio_
cumvar = np.cumsum(var_ratio)

# Componentes mínimos para 80% y 90%
n80 = int(np.argmax(cumvar >= 0.80) + 1)
n90 = int(np.argmax(cumvar >= 0.90) + 1)

print("Varianza explicada por componente:", np.round(var_ratio, 4))
print("Varianza explicada acumulada:", np.round(cumvar, 4))
print(f"Componentes mínimos para >=80%: {n80}")
print(f"Componentes mínimos para >=90%: {n90}")

# Gráficos (Scree plot y varianza acumulada)
plt.figure(figsize=(10,4))

plt.subplot(1,2,1)
plt.plot(range(1, len(var_ratio)+1), var_ratio, 'o-', label='Var. explicada')
plt.xlabel('Componente')
plt.ylabel('Varianza explicada')
plt.title('Scree plot')
plt.grid(True)

plt.subplot(1,2,2)
plt.plot(range(1, len(cumvar)+1), cumvar, 'o-', label='Var. acumulada')
plt.axhline(0.8, color='r', linestyle='--', label='80%')
plt.axhline(0.9, color='g', linestyle='--', label='90%')
plt.axvline(n80, color='r', linestyle=':', label=f'n80={n80}')
plt.axvline(n90, color='g', linestyle=':', label=f'n90={n90}')
plt.xlabel('Componente')
plt.ylabel('Varianza acumulada')
plt.title('Varianza explicada acumulada')
plt.legend()
plt.grid(True)

plt.tight_layout()
plt.show()
```

    Varianza explicada por componente: [0.2991 0.2329 0.1171 0.1069 0.0964 0.0563 0.0415 0.0302 0.0197]
    Varianza explicada acumulada: [0.2991 0.5321 0.6492 0.7561 0.8524 0.9087 0.9502 0.9803 1.    ]
    Componentes mínimos para >=80%: 5
    Componentes mínimos para >=90%: 6
    


    
![png](output_4_1.png)
    



```python
# Reducir a 2 componentes principales (para visualización e interpretación)
pca = PCA(n_components=2)
X_pca_reduced = pca.fit_transform(X_scaled_pca)

print("Varianza explicada por cada componente (2 PCs):")
print(np.round(pca.explained_variance_ratio_, 4))
print(f"Varianza acumulada explicada (2 PCs): {np.sum(pca.explained_variance_ratio_):.4f}")

# DataFrame con PCs
pca_df = pd.DataFrame(data=X_pca_reduced, columns=['PC1', 'PC2'])
pca_df['comprar'] = y_pca.values

# Versión legible de la clase para la leyenda
pca_df['decision'] = pca_df['comprar'].map({0: 'Alquilar', 1: 'Comprar'})
pca_df.head()
```

    Varianza explicada por cada componente (2 PCs):
    [0.2991 0.2329]
    Varianza acumulada explicada (2 PCs): 0.5321
    




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>PC1</th>
      <th>PC2</th>
      <th>comprar</th>
      <th>decision</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1.321915</td>
      <td>-0.222950</td>
      <td>1</td>
      <td>Comprar</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1.147878</td>
      <td>1.716967</td>
      <td>0</td>
      <td>Alquilar</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.090369</td>
      <td>1.836066</td>
      <td>1</td>
      <td>Comprar</td>
    </tr>
    <tr>
      <th>3</th>
      <td>3.455898</td>
      <td>-0.078279</td>
      <td>0</td>
      <td>Alquilar</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.916933</td>
      <td>-1.184676</td>
      <td>1</td>
      <td>Comprar</td>
    </tr>
  </tbody>
</table>
</div>




```python
plt.figure(figsize=(8, 6))
sns.scatterplot(x='PC1', y='PC2', hue='decision', data=pca_df, palette='viridis', s=100, alpha=0.7)
plt.title('Visualización de Datos en Espacio Reducido (PCA - 2 Componentes)')
plt.xlabel('Componente Principal 1')
plt.ylabel('Componente Principal 2')
plt.legend(title='Decisión')
plt.tight_layout()
plt.show()
```


    
![png](output_6_0.png)
    



```python
# Contribución (cargas) de cada variable a PC1 y PC2
components = pd.DataFrame(pca.components_.T, columns=['PC1', 'PC2'], index=X_pca.columns)

plt.figure(figsize=(8, 6))
sns.heatmap(components, annot=True, cmap='coolwarm', fmt='.2f')
plt.title('Contribución de Variables a PC1 y PC2')
plt.tight_layout()
plt.show()
```


    
![png](output_7_0.png)
    



```python
print("Contribución de cada variable a los componentes principales (cargas):")
components_df = pd.DataFrame(pca.components_.T, columns=['PC1', 'PC2'], index=X_pca.columns)
display(components_df.sort_values('PC1', key=lambda s: np.abs(s), ascending=False))
```

    Contribución de cada variable a los componentes principales (cargas):
    


<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>PC1</th>
      <th>PC2</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>ingresos</th>
      <td>0.493720</td>
      <td>0.306959</td>
    </tr>
    <tr>
      <th>vivienda</th>
      <td>0.462609</td>
      <td>0.148985</td>
    </tr>
    <tr>
      <th>ahorros</th>
      <td>0.444650</td>
      <td>0.288435</td>
    </tr>
    <tr>
      <th>gastos_comunes</th>
      <td>0.318229</td>
      <td>0.147373</td>
    </tr>
    <tr>
      <th>trabajo</th>
      <td>-0.290248</td>
      <td>0.527156</td>
    </tr>
    <tr>
      <th>hijos</th>
      <td>-0.259859</td>
      <td>0.521894</td>
    </tr>
    <tr>
      <th>estado_civil</th>
      <td>-0.252279</td>
      <td>0.469044</td>
    </tr>
    <tr>
      <th>pago_coche</th>
      <td>-0.123771</td>
      <td>-0.091641</td>
    </tr>
    <tr>
      <th>gastos_otros</th>
      <td>-0.111876</td>
      <td>0.000112</td>
    </tr>
  </tbody>
</table>
</div>



```python
# Elige un umbral objetivo (0.8 para 80% o 0.9 para 90%)
explained_var_target = 0.80

n_opt = int(np.argmax(cumvar >= explained_var_target) + 1)
print(f"Con un umbral de {explained_var_target*100:.0f}%, n_components óptimo: {n_opt}")

pca_opt = PCA(n_components=n_opt)
X_pca_reduced_opt = pca_opt.fit_transform(X_scaled_pca)

print("Varianza explicada por componente (modelo óptimo):", np.round(pca_opt.explained_variance_ratio_, 4))
print("Varianza acumulada (modelo óptimo):", np.round(np.cumsum(pca_opt.explained_variance_ratio_), 4))

pca_df_opt = pd.DataFrame(X_pca_reduced_opt, columns=[f'PC{i+1}' for i in range(n_opt)])
pca_df_opt['comprar'] = y_pca.values
pca_df_opt.head()
```

    Con un umbral de 80%, n_components óptimo: 5
    Varianza explicada por componente (modelo óptimo): [0.2991 0.2329 0.1171 0.1069 0.0964]
    Varianza acumulada (modelo óptimo): [0.2991 0.5321 0.6492 0.7561 0.8524]
    




<div>
<style scoped>
    .dataframe tbody tr th:only-of-type {
        vertical-align: middle;
    }

    .dataframe tbody tr th {
        vertical-align: top;
    }

    .dataframe thead th {
        text-align: right;
    }
</style>
<table border="1" class="dataframe">
  <thead>
    <tr style="text-align: right;">
      <th></th>
      <th>PC1</th>
      <th>PC2</th>
      <th>PC3</th>
      <th>PC4</th>
      <th>PC5</th>
      <th>comprar</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>1.321915</td>
      <td>-0.222950</td>
      <td>1.599863</td>
      <td>-0.885014</td>
      <td>0.646617</td>
      <td>1</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1.147878</td>
      <td>1.716967</td>
      <td>0.395722</td>
      <td>-0.447960</td>
      <td>-0.687805</td>
      <td>0</td>
    </tr>
    <tr>
      <th>2</th>
      <td>0.090369</td>
      <td>1.836066</td>
      <td>1.359382</td>
      <td>0.337505</td>
      <td>0.742387</td>
      <td>1</td>
    </tr>
    <tr>
      <th>3</th>
      <td>3.455898</td>
      <td>-0.078279</td>
      <td>-0.202382</td>
      <td>-1.573584</td>
      <td>-0.068551</td>
      <td>0</td>
    </tr>
    <tr>
      <th>4</th>
      <td>0.916933</td>
      <td>-1.184676</td>
      <td>0.190036</td>
      <td>0.117804</td>
      <td>-0.147753</td>
      <td>1</td>
    </tr>
  </tbody>
</table>
</div>




```python

```
