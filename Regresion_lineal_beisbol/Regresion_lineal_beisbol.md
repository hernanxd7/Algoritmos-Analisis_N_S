```python
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score, mean_squared_error

```


```python
# Si el CSV tiene encabezados diferentes, ajusta names o usa header=0
df = pd.read_csv(r"C:\Users\Hernan SC\Downloads\beisbol.csv")

df.head()

```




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
      <th>Unnamed: 0</th>
      <th>equipos</th>
      <th>bateos</th>
      <th>runs</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0</td>
      <td>Texas</td>
      <td>5659</td>
      <td>855</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>Boston</td>
      <td>5710</td>
      <td>875</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2</td>
      <td>Detroit</td>
      <td>5563</td>
      <td>787</td>
    </tr>
    <tr>
      <th>3</th>
      <td>3</td>
      <td>Kansas</td>
      <td>5672</td>
      <td>730</td>
    </tr>
    <tr>
      <th>4</th>
      <td>4</td>
      <td>St.</td>
      <td>5532</td>
      <td>762</td>
    </tr>
  </tbody>
</table>
</div>




```python
# Variables
X = df[["bateos"]]
y = df["runs"]
```


```python
modelo = LinearRegression()
modelo.fit(X, y)

print("Coeficientes:", modelo.coef_)
print("Intercepto:", modelo.intercept_)

```

    Coeficientes: [0.63054999]
    Intercepto: -2789.242885442254
    


```python
df["prediccion_runs"] = modelo.predict(X)
df.head()

```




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
      <th>Unnamed: 0</th>
      <th>equipos</th>
      <th>bateos</th>
      <th>runs</th>
      <th>prediccion_runs</th>
    </tr>
  </thead>
  <tbody>
    <tr>
      <th>0</th>
      <td>0</td>
      <td>Texas</td>
      <td>5659</td>
      <td>855</td>
      <td>779.039524</td>
    </tr>
    <tr>
      <th>1</th>
      <td>1</td>
      <td>Boston</td>
      <td>5710</td>
      <td>875</td>
      <td>811.197574</td>
    </tr>
    <tr>
      <th>2</th>
      <td>2</td>
      <td>Detroit</td>
      <td>5563</td>
      <td>787</td>
      <td>718.506725</td>
    </tr>
    <tr>
      <th>3</th>
      <td>3</td>
      <td>Kansas</td>
      <td>5672</td>
      <td>730</td>
      <td>787.236674</td>
    </tr>
    <tr>
      <th>4</th>
      <td>4</td>
      <td>St.</td>
      <td>5532</td>
      <td>762</td>
      <td>698.959675</td>
    </tr>
  </tbody>
</table>
</div>




```python
from math import sqrt

r2 = r2_score(y, df["prediccion_runs"])
rmse = sqrt(mean_squared_error(y, df["prediccion_runs"]))
print(f"R²: {r2:.4f}")
print(f"RMSE: {rmse:.4f}")



```

    R²: 0.3729
    RMSE: 64.2189
    


```python
plt.figure(figsize=(8,6))
sns.scatterplot(x=df["runs"], y=df["prediccion_runs"])
plt.plot([df["runs"].min(), df["runs"].max()],
         [df["runs"].min(), df["runs"].max()],
         'r--', label="Ideal")
plt.xlabel("Runs reales")
plt.ylabel("Runs predichos")
plt.title("Regresión lineal múltiple - Runs reales vs predichos")
plt.legend()
plt.show()

```


    
![png](output_6_0.png)
    



```python

```
