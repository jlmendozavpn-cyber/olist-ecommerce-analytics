import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from pathlib import Path

# Charts visualizations settings
sns.set_theme(
    style='whitegrid',
    palette='deep',
    context= 'notebook'
)

plt.rcParams.update({
    'figure.figsize': (13, 6),
    'axes.titlesize': 16,
    'axes.titleweight': 'bold',
    'axes.labelsize': 12,
    'xtick.labelsize': 10,
    'ytick.labelsize' : 10,
    'legend.fontsize': 10,
    'figure.dpi': 10
})

# 1. identificar la carpeta principal del proyecto
project_root = Path(__file__).resolve().parent.parent

# 2. Construir la ruta de nuestro archivo csv
orders_path = project_root / "data" / "raw" / "olist_orders_dataset.csv"
customers_path = project_root / "data" / "raw" / "olist_customers_dataset.csv"

# 3. Leer el archivo csv
orders = pd.read_csv(orders_path)
customers = pd.read_csv(customers_path)

# Define output directories
charts_path = project_root / "outputs" / "charts"
tables_path = project_root / "outputs" / "tables"

# Create output directories
charts_path.mkdir(parents=True, exist_ok=True)
tables_path.mkdir(parents=True, exist_ok=True)

# Define table output directory
tables_path = project_root / "outputs" /"tables"

# Create table output directory
tables_path.mkdir(parents=True, exist_ok=True)

#funtion to export DataFrames
def save_table(df, filename):
    df.to_csv(
        tables_path / filename,
        index=False,
        encoding = 'utf-8-sig'
    )
    print("Table saved: {filename}")

# Function to export charts
def save_chart(filename, show=False):

    fig = plt.gcf()

    fig.tight_layout()

    fig.savefig(
        charts_path / filename,
        dpi=300,
        bbox_inches='tight',
        facecolor='white'
    )

    if show:
        plt.show()

    plt.close(fig)

    print(f"Chart saved: {filename}")


# 4. Mostrar los primeros cinco registros 
print(orders.head())

# 5. Mostrar información general del DataFrame
print(orders.info())

# 6. Mostrar estadísticas descriptivas de las columnas numéricas
print(orders.describe())

# 7. Mostrar la cantidad de registros y columnas
print(orders.shape)

# 8. Identificar los tipos de datos de cada columna
print(orders.dtypes)

# 9. Identificar los valores únicos de las columnas más importantes
print(orders.nunique())

# 10. Identificar los valores faltantes de las columnas
print(orders.isna().sum())

# 11. Identificar los registros completamente duplicados
print(f"Estos son los duplicados:{orders.duplicated()}")

print(orders["order_delivered_customer_date"].describe())

# 12. Cambiar el tipo de dato de 'order_delivered_customer_date'
orders['order_delivered_customer_date'] = pd.to_datetime(orders['order_delivered_customer_date'], format = "%Y-%m-%d %H:%M:%S")

print(orders.dtypes)
print(f"Descripción del dataset:{orders.describe()}")
print(f"Verificar que los duplicados continúan:{orders.duplicated().sum()}")

# 13. Hacer una consulta de los rangos de fecha: a) Encontrar la fecha de entrega más antigua;
#  b) Encontrar la fecha de entrga más reciente;
print(f"Fecha mínima:{orders['order_delivered_customer_date'].min()}")
print(f"Fecha máxima:{orders['order_delivered_customer_date'].max()}")
print(f"Media de las fechas:{orders['order_delivered_customer_date'].mean()}")

#14. Convertir order_purchase_timestamp en fecha; Calcular la diferencia entre order_delivered_customer_date - order_purchase_timestamp;
# después vamos a crear una columna delivery_time_days; después vamos a combinar las dos columnas, la resta y .dt.days
orders['order_purchase_timestamp'] = pd.to_datetime(orders['order_purchase_timestamp'], format = "%Y-%m-%d %H:%M:%S")
orders['delivery_time_days'] = (orders['order_delivered_customer_date'] - orders['order_purchase_timestamp']).dt.total_seconds()/86400
print(f"Los primeros 5 registros de delivery_time_days:{orders['delivery_time_days'].head(5)}")
print(f"Fecha máxima de entrega:{orders['delivery_time_days'].max()}")
print(f"Fecha mínima de entrega:{orders['delivery_time_days'].min()}")
print(f"Fecha media de entrega:{orders['delivery_time_days'].mean()}")

# Vamos a importar Seaborn para poder generar unos gráficos de lo que llevamos.

plt.figure(figsize=(13,6))

plt.hist(
    orders['delivery_time_days'].dropna(),
    bins=30,
    edgecolor='black'
)

plt.title('Delivery lead time distribution - Olist')
plt.xlabel('Delivery lead time (Days)')
plt.ylabel('Numbero of orders')
save_chart('01_delivery_time_distribution.png')


#15. Crear una columna en la que agrupemos los meses de compra, para analizar cuanto
#tardaron en entregarse los pedidos realizados durante cada mes

orders['purchase_month'] = (
    orders['order_purchase_timestamp']
    .dt.to_period('M')
)

# con el siguiente script vamos a calcular el promedio de horas por mes
monthly_delivery = (
    orders.groupby('purchase_month')['delivery_time_days']
    .mean()
    .reset_index()
)

# Debemos de convertir el mes a texto para graficarlo
monthly_delivery['purchase_month'] =(
    monthly_delivery['purchase_month'].astype(str)
)

# Finalmente haremos la gráfica
plt.figure(figsize=(13,6))

sns.lineplot(
    data= monthly_delivery,
    x = 'purchase_month',
    y = 'delivery_time_days',
    marker = 'o'
)

plt.title('Monthly average delivery lead time - Olist')
plt.xlabel('Purchase Month')
plt.ylabel('Average delivery lead time (Days)')

plt.xticks(rotation=45)
plt.grid(True, alpha=0)
save_chart("02_monthly_avg_delivery_time.png")


worst_month= monthly_delivery.loc[
    monthly_delivery['delivery_time_days'].idxmax()
]

print(f"Mes con mayor promedio:{worst_month['purchase_month']}")
print(f"Promedio de días: {worst_month['delivery_time_days']:.2f}")

# 16. el mes de septiembre del 2016 es bastante atípico por lo que vamos a realizar unos indicadores
# para tratar de entender que es lo que paso en ese mes y en diciembre 2016 y enero 2017

monthly_analysis = (
    orders.groupby('purchase_month')
    .agg(
        total_orders=('order_id', 'count'),
        delivered_orders=('delivery_time_days', 'count'),
        avg_delivery_days=('delivery_time_days', 'mean'),
        median_delivery_days=('delivery_time_days', 'median'),
        max_delivery_days= ('delivery_time_days', 'max')
    )
    .reset_index()
)
print(monthly_analysis.head(10))

# 17. Para poder saber cuál es el número de pedidos fuera de tiempo debemos de tener una instrucción
# de negocio, por el momento no la tenemos así que tomaré el de 30 días, quiere decir que usaré el 
# numero de 30 días para saber cuales son los pedidos fuera de tiempo, sabemos que los pedidos
# tienen un promedio de 12 días de entrega, quizá 15% arriba de eso debe de ser considerado fuera
# tiempo, algo así como 13.8. 
orders_over_30_days= orders[
    orders['delivery_time_days']>30
]
print(orders_over_30_days.head())
print(orders_over_30_days.shape[0])

delivery_month_delay = (
    orders_over_30_days.groupby('purchase_month')
    .size()
    .reset_index(name='delayed_orders')
)

print(f"Entregas mensuales fuera de tiempo:\n")
print(delivery_month_delay.head(15))

# 18. Ahora hay que revisar el número por mes de entregas fuera de tiempo

delayed_delivered = monthly_analysis.merge(
    delivery_month_delay,
    on="purchase_month",
    how="left"
)
print(f"Resultado del merge: \n {delayed_delivered.head(4)}")

print("Pedidos totales:", len(orders))
print("Pedidos mayores a 30 días:", len(orders_over_30_days))

print(orders_over_30_days['delivery_time_days'].head())

# 19. Con el siguiente código haremos un cálculo de los porcentajes de entregas fuera de tiempo
# por cada mes, de la misma manera que hicimos un recuento de cuantos pedidos estaban 
# fuera de tiempo ahora podemos calcular el porcentaje de cada mes
delayed_delivered['delayed_orders'] = (
    delayed_delivered['delayed_orders'].fillna(0).astype(int)
)

delayed_delivered['delay_percentage'] = (
    delayed_delivered['delayed_orders'] /
    delayed_delivered['delivered_orders'] * 100
)

print(f"Estos son los porcentajes de retrasos:\n {delayed_delivered.head(10)}")
print(
    orders_over_30_days
    .groupby('purchase_month')
    .size()
    .sum()
)
delivery_month_delay = (
    orders_over_30_days
    .groupby('purchase_month')
    .size()
    .reset_index(name='delayed_orders')
)

delayed_delivered['delayed_orders'] = (
    delayed_delivered['delayed_orders'].fillna(0).astype(int)
)

delayed_delivered['delay_percentage'] = (
    delayed_delivered['delayed_orders'] /
    delayed_delivered['delivered_orders'] * 100
).round(2)

assert delayed_delivered['delayed_orders'].sum() == len(orders_over_30_days)
assert (delayed_delivered['delay_percentage']
        .dropna()
        .between(0, 100)

).all()

print("\n---Porcentaje mensual de entregas superiores a 30 días ---\n")

print(orders['order_estimated_delivery_date'].dtype)
print(orders['order_delivered_customer_date'].dtype)

# 20. Vamos a calcular cuantos pedidos fueron entregados después de la fecha estimada de entrega
print(
    pd.crosstab(
        orders['order_status'],
        orders['order_delivered_customer_date'].notna()
    )
)

orders['order_delivered_carrier_date'] = pd.to_datetime(orders['order_delivered_carrier_date'], format = "%Y-%m-%d %H:%M:%S")
orders['order_estimated_delivery_date'] = pd.to_datetime(orders['order_estimated_delivery_date'], format = "%Y-%m-%d %H:%M:%S")
print(orders.info())

delivered_without_date = orders[
    (orders['order_status'] == 'delivered') &
    (orders['order_delivered_customer_date'].isna())
]
delivered_withdate_canceled= orders[
    (orders['order_status'] == 'canceled') &
    (orders['order_delivered_customer_date'].notna())
]

print("Entregados sin fechas", len(delivered_without_date))
print("Cancelados con fecha", len(delivered_withdate_canceled))

print(
    delivered_withdate_canceled[
        [
            'order_id',
            'order_status',
            'order_purchase_timestamp',
            'order_delivered_customer_date',
            'order_estimated_delivery_date'
        ]
    ].to_string(index=False)
)

print(
    delivered_without_date[
        [
            'order_id',
            'order_status',
            'order_purchase_timestamp',
            'order_delivered_customer_date',
            'order_estimated_delivery_date'
        ]
    ].to_string(index=False)
)

# 21. Generamos la columna late_delivery_pct, para saber cuál es el porcentaje de las entregas fuera de tiempo por mes. 

valid_deliveries = orders[
    (orders['order_status'] == 'delivered') &
    (orders['order_delivered_customer_date'].notna())
]

delivery_analysis = valid_deliveries[[
    'order_id',
    'order_status',
    'order_purchase_timestamp',
    'order_delivered_customer_date',
    'order_estimated_delivery_date'
]].copy()

delivery_analysis['delivery_difference'] = (
    delivery_analysis['order_delivered_customer_date'].dt.normalize() -
    delivery_analysis['order_estimated_delivery_date'].dt.normalize()
).dt.days

print("Tabla de resultados de entregas retrasadas:")
print(delivery_analysis.head(10).head(10))

# Crear columna de mes de compra

delivery_analysis ['purchase_month'] = (
    delivery_analysis['order_purchase_timestamp'].dt.to_period('M')
)

# Agrupar entregas por mes

monthly_delivery_kpi = (
    delivery_analysis.groupby('purchase_month')
    .agg(
        total_deliveries = ('order_id', 'count'),
        min_delivery_days = ('delivery_difference', 'min'),
        max_delivery_days = ('delivery_difference', 'max'),
        median_delvery_days = ('delivery_difference', 'median'),
        mean_delivery_days = ('delivery_difference', 'mean'),
        late_deliveries = ('delivery_difference', lambda x: (x > 0).sum())
    )
    .reset_index()
)

# Calcular el porcentaje de entregas tardías
monthly_delivery_kpi['late_delivery_pct']=(
    monthly_delivery_kpi['late_deliveries'] /
    monthly_delivery_kpi['total_deliveries'] *100
)

print("KPIS mensuales de entrega")
print(monthly_delivery_kpi.to_string(index=False))


print("Entregas analizadas:", len(delivery_analysis))
print(
    "Entregas agrupadas:",
    monthly_delivery_kpi['total_deliveries'].sum()
)
assert (
    monthly_delivery_kpi['total_deliveries'].sum()
    == len(delivery_analysis)
)
print("Promedio mensuak de entregas tardías")
print(f"{monthly_delivery_kpi['late_delivery_pct'].mean():.2f}%")

# 22. empezaremos a trabajar con olist_customers_dataset para conocer algunas cosas sonbre los clientes y poder entender si existe una
# relación entre las entregas tardías y la localización del cliente.

print("Esta son las primera 15 filas de customers")
print(customers.head(15))
print("Esta es la información de la columnas del df customers")
print(customers.info())
print("Estas son las estadísticas")
print(customers.describe())

# Vamos a agregar a delivery_analysis la columna de customer_id

delivery_analysis = delivery_analysis.merge(
    orders[['order_id', 'customer_id']],
    on = 'order_id',
    how ='left',
    validate = 'one_to_one'
)

delivery_geo = delivery_analysis.merge(
    customers[[
        'customer_id',
        'customer_unique_id',
        'customer_city',
        'customer_state',
        'customer_zip_code_prefix'
    ]],
    on = 'customer_id',
    how='left',
    validate = 'many_to_one'
)

print("Registros originales:", len(delivery_analysis))
print("Registros con geografía:", len(delivery_geo))

print("Estados sin identificar:")
print(delivery_geo['customer_state'].isna().sum())

print("Clientes únicos:")
print(delivery_geo['customer_unique_id'].nunique())

# KPI's de entregas por estado
state_delivery_kpi = (
    delivery_geo.groupby('customer_state')
    .agg(
    total_deliveries=('order_id', 'count'),
    late_deliveries = ( 'delivery_difference', lambda x: (x>0).sum()),
    avg_delivery_days=('delivery_difference', 'mean'),
    median_delivery=('delivery_difference', 'median')
    )
    .reset_index()
)

# Porcentaje de entregas tadías
state_delivery_kpi['late_delivery_pct']=(
    state_delivery_kpi['late_deliveries']/
    state_delivery_kpi['total_deliveries'] *100
)

# Ordenar por mayor porcentaje de retrasos
state_delivery_kpi = state_delivery_kpi.sort_values(
    by = 'late_delivery_pct',
    ascending=False
)

print(state_delivery_kpi.to_string(index=False))
print("Promedio mensuaL de entregas tardías por estado")
print(f"{state_delivery_kpi['late_delivery_pct'].mean():.2f}%")

plt.figure(figsize=(13,6))

sns.barplot(
    data = state_delivery_kpi,
    x = 'customer_state',
    y='late_delivery_pct',
    color = 'steelblue',
    errorbar = None
)

plt.title("Late delivery rate by Brazilian State - Olist")
plt.xlabel("Customer State")
plt.ylabel("Late delivery rate (%)")

plt.xticks(rotation=45)
plt.grid(True, alpha=0.3)
save_chart("03_late_delivery_pct_by_state.png")



# 23. Crear una columna dentro de customers que generé un identificador para el customer_unique_id que permita poder tener análisis 
# de los clientes de una manera más amable.

# Crear identificadores consecutivos por complador único

customers['customer_code'] = (
    'C' +
    pd.Series(pd.factorize(customers['customer_unique_id'])[0] + 1,
    index=customers.index
    )
    .astype(str)
    .str.zfill(5)
)

print (
    customers[[
        'customer_id',
        'customer_unique_id',
        'customer_code'
    
    ]].head(15)
)

# Comprobar que cada comprador tenga su identificador único
print("Compradores únicos:")
print(customers['customer_unique_id'].nunique())

print("Códigos generados:")
print(customers['customer_code'].nunique())

assert (
    customers['customer_unique_id'].nunique()
    == customers['customer_code'].nunique()
)

# Analizar la frecuencia de compra por comprador.

customer_frequency = (
    delivery_geo.groupby('customer_unique_id')
    .agg(
        total_orders=('order_id', 'nunique'),
        late_orders=('delivery_difference', lambda x: (x > 0).sum())
    )
    .reset_index()
)

customer_frequency['late_pct'] = (
    customer_frequency['late_orders'] /
    customer_frequency['total_orders'] * 100
)

print(
    customer_frequency['total_orders']
    .value_counts()
    .sort_index()
)

# hasta ahora se ha logrado
# - Validar 96,470 entregas
# - Calcular días de adelanto y retraso
# - Identificar marzo 2048 como uno de los meses con mayor porcentaje de retrasos entre los meses con volumen significativo: 18.96%
# - Relacionar pedidos con clientes y estados de Brasil
# - Analizar la frecuencia de compra por comprador

# 24. Investigar marzo 2018

march_2018 = delivery_geo[
    delivery_geo['order_purchase_timestamp'].dt.to_period('M') == '2018-03'
].copy()

print("Entregas de marzo:", len(march_2018))

# Cuando tenemos identificadas las entregas de marzo 2018, avanzamos a calcular los KPI´s por estado

march_state_kpi= (
    march_2018.groupby('customer_state')
    .agg(
        total_deliveries=('order_id', 'count'),
        late_deliveries = ('delivery_difference', lambda x: (x>0).sum()),
        avg_delivery = ('delivery_difference', 'mean')

    )
    .reset_index()
)

march_state_kpi['late_delivery_pct'] = (
    march_state_kpi['late_deliveries']/
    march_state_kpi['total_deliveries']*100
)

march_state_kpi = march_state_kpi.sort_values(
    by='late_delivery_pct',
    ascending=False
)

print(march_state_kpi.to_string(index=False))

# validamos los resultados
assert march_state_kpi['total_deliveries'].sum() == 7003
assert march_state_kpi['late_deliveries'].sum() == 1328

print("Validaciones correctas")

# 25. Se tiene la hipótesis de que puede haber correlación entre el total de compras y un mayor indice de entregas tardías.
# Correlación entre volumen y cantidad de retrasos
corr_volume_late = monthly_delivery_kpi[
    'total_deliveries'
].corr(
    monthly_delivery_kpi['late_deliveries']
)

# Correlación entre volumen y porcentaje de retrasos
corr_volume_pct = monthly_delivery_kpi[
    'total_deliveries'
].corr(
    monthly_delivery_kpi['late_delivery_pct']
)

print(f"Volumen vs entregas tardías:{corr_volume_late:.3f}")
print(f"Volumen vs porcentaje tardío: {corr_volume_pct:.3f}")

# Crearé unos gráficos de disperción para poder visualizar un hipotetica correlación

# Gráfico 1: Volumen vs número de retrasos
plt.figure(figsize=(11, 6))

sns.regplot(
    data=monthly_delivery_kpi,
    x='total_deliveries',
    y='late_deliveries',
    scatter_kws={'alpha': 0.7},
    line_kws={'color': 'red'}
)

plt.title('Monthly delivery volumen Vs late deliveries - Olist')
plt.xlabel('Total deliveries')
plt.ylabel('Number of date deliveries')
plt.grid(alpha=0.3)
save_chart("04_volume_vs_late_deliveries.png")




# Gráfico 2: Volumen vs porcentaje de retrasos
plt.figure(figsize=(13, 6))

sns.regplot(
    data=monthly_delivery_kpi,
    x='total_deliveries',
    y='late_delivery_pct',
    scatter_kws={'alpha': 0.7},
    line_kws={'color': 'red'}
)

plt.title('monthly delivery volumen Vs late delivery rate - Olist')
plt.xlabel('Total deliveries')
plt.ylabel('Late delivery rate (%)')
plt.grid(alpha=0.3)
save_chart("05_volume_vs_late_delivery_pct.png")


monthly_filtered = monthly_delivery_kpi[
    monthly_delivery_kpi['total_deliveries'] >= 100
].copy()

corr_filtered_orders = monthly_filtered[
    'total_deliveries'
].corr(
    monthly_filtered['late_deliveries']
)

corr_filtered_pct = monthly_filtered[
    'total_deliveries'
].corr(
    monthly_filtered['late_delivery_pct']
)

print(f"Volumen vs retrasos (filtrado): {corr_filtered_orders:.3f}")
print(f"Volumen vs porcentaje (filtrado): {corr_filtered_pct:.3f}")

# Comparar el porcentaje de retrasos de los meses con mayor volumen

high_volume = monthly_delivery_kpi[
    monthly_delivery_kpi['total_deliveries'] >= 6000
].copy()
high_volume= high_volume.sort_values(
    'late_delivery_pct',
    ascending=False
)

print(
    high_volume[
        [
            'purchase_month',
            'total_deliveries',
            'late_deliveries',
            'late_delivery_pct'
        ]
    ].to_string(index=False)
)

# 26. Investigar si el problema fue geográfico
# Seleccionamos tres meses para comparar

period_analysis= delivery_geo[
    delivery_geo['order_purchase_timestamp']
    .dt.to_period('M')
    .isin(['2018-02', '2018-03', '2018-04'])
].copy()

#Crear columna de mes
period_analysis=delivery_geo.copy()
period_analysis['purchase_month'] =(
    period_analysis['order_purchase_timestamp']
    .dt.to_period('M')
    .astype(str)
)

#Calcular indicadores por mes y estado
geo_comparison= (
    period_analysis.groupby(
        ['purchase_month', 'customer_state']
    )
    .agg(
        total_deliveries=('order_id', 'count'),
        late_deliveries=(
            'delivery_difference',
            lambda x: (x>0).sum()
        )
    )
    .reset_index()
)
geo_comparison['late_delivery_pct'] =(
    geo_comparison['late_deliveries']/
    geo_comparison['total_deliveries']*100
)

# Mostrar estados con más retrasos en marzo
march_geo= geo_comparison[
    geo_comparison['purchase_month'] == '2018-03'
].sort_values(
    'late_deliveries',
    ascending=False
)

print(march_geo.head(10).to_string(index=False))

# debemos revisar todos los meses de los estados con un mayor porcentaje de entregas tardías

state_trend = geo_comparison[
    geo_comparison['customer_state'].isin(
        ['RJ', 'SP', 'MG', 'BA', 'ES', 'CE', 'PA']
    )
].pivot(
    index='customer_state',
    columns='purchase_month',
    values='late_delivery_pct'
)

state_trend = state_trend[
    ['2018-02', '2018-03', '2018-04']
]

print(state_trend.round(2).to_string())

# dentro de las hipótesis que se manejan, existe la posibilidad de que los tiempos estimados de entrega se hayan vuelto más cortos y eso
# generó que las entregas sufieran alzas y después algunas visibles bajadas del indice de porcentaje de entregas tardías.

delivery_geo['actual_delivery_days'] = (
    delivery_geo['order_delivered_customer_date']-
    delivery_geo['order_purchase_timestamp']
).dt.total_seconds()/86400

delivery_geo['promised_delivery_days']=(
    delivery_geo['order_estimated_delivery_date']-
    delivery_geo['order_purchase_timestamp']
).dt.total_seconds()/86400

delivery_geo['purchase_month'] = (
    delivery_geo['order_purchase_timestamp']
    .dt.to_period('M')
    .astype(str)
)

delivery_performance = (
    delivery_geo.groupby('purchase_month')
    .agg(
        total_deliveries=('order_id', 'count'),
        avg_actual_days= ('actual_delivery_days', 'mean'),
        avg_promised_days=('promised_delivery_days', 'mean'),
        late_delivery_pct=(
            'delivery_difference',
            lambda x: (x>0).mean()*100
        )
    )
    .reset_index()
)

print(
    delivery_performance[
        delivery_performance['purchase_month'].isin(
            ['2018-01', '2018-02', '2018-03', '2018-04', '2018-05']
        )
    ].round(2).to_string(index=False)
)

# Investiguemos cuántos pedidos tenían un margen de entrega reducido

# Clasificar pedidos según el plazo prometido
delivery_geo['promise_category'] = pd.cut(
    delivery_geo['promised_delivery_days'],
    bins=[-float('inf'), 15, 20, 25, 30, float('inf')],
    labels=[
        '15 días o menos',
        '16-20 días',
        '21-25 días',
        '26-30 días',
        'Más de 30 días'
    ]
)

# Comparar tasas de retraso según el plazo prometido
promise_analysis = (
    delivery_geo.groupby(
        'promise_category',
        observed=True
    )
    .agg(
        total_deliveries=('order_id', 'count'),
        late_deliveries=(
            'delivery_difference',
            lambda x: (x > 0).sum()
        ),
        avg_actual_days=('actual_delivery_days', 'mean')
    )
    .reset_index()
)

promise_analysis['late_delivery_pct'] = (
    promise_analysis['late_deliveries'] /
    promise_analysis['total_deliveries'] * 100
)

print(promise_analysis.round(2).to_string(index=False))

# El siguiente código nos dará si los pedidos de 21 a 25 días tuvieron una tasa especialmente elevada en marzo

promise_monthly = (
    delivery_geo[
        delivery_geo['purchase_month'].isin(
            ['2018-01', '2018-02', '2018-03', '2018-04', '2018-05']
        )
    ]
    .groupby(
        ['purchase_month', 'promise_category'],
        observed=True
    )
    .agg(
        total_deliveries=('order_id', 'count'),
        late_deliveries=(
            'delivery_difference',
            lambda x: (x > 0).sum()
        )
    )
    .reset_index()
)

promise_monthly['late_delivery_pct'] = (
    promise_monthly['late_deliveries'] /
    promise_monthly['total_deliveries'] * 100
)

promise_pivot = promise_monthly.pivot(
    index='promise_category',
    columns='purchase_month',
    values='late_delivery_pct'
)

print(promise_pivot.round(2).to_string())

# Último análisis de marzo 2018, se hará un cruce específico y veremos el comportamiento de las categorías de promesa en cada estado

march_promise_geo = (
    delivery_geo[
        delivery_geo['purchase_month'] == '2018-03'
    ]
    .groupby(
        ['customer_state', 'promise_category'],
        observed=True
    )
    .agg(
        total_deliveries=('order_id', 'count'),
        late_deliveries=(
            'delivery_difference',
            lambda x: (x > 0).sum()
        )
    )
    .reset_index()
)

march_promise_geo['late_delivery_pct'] = (
    march_promise_geo['late_deliveries'] /
    march_promise_geo['total_deliveries'] * 100
)

# Seleccionar estados con mayor interés
states = ['RJ', 'SP', 'MG', 'BA', 'ES', 'CE', 'PA']

march_promise_geo = march_promise_geo[
    march_promise_geo['customer_state'].isin(states)
]

print(
    march_promise_geo.sort_values(
        ['customer_state', 'total_deliveries'],
        ascending=[True, False]
    ).round(2).to_string(index=False)
)




# Export business analysis tables

save_table(monthly_delivery, "01_monthly_delivery_time.csv")

save_table(monthly_analysis, "02_monthly_order_analysis.csv")

save_table(delayed_delivered, "03_deliveries_over_30_days.csv")

save_table(monthly_delivery_kpi, "04_monthly_delivery_kpi.csv")

save_table(state_delivery_kpi, "05_state_delivery_kpi.csv")

save_table(customer_frequency, "06_customer_frequency.csv")

save_table(march_state_kpi, "07_march_2018_state_kpi.csv")

save_table(high_volume, "08_high_volume_months.csv")

save_table(geo_comparison, "09_monthly_geographic_analysis.csv")

save_table(march_geo, "10_march_2018_geographic_analysis.csv")

save_table(state_trend.reset_index(), "11_state_delivery_trend.csv")

save_table(delivery_performance, "12_delivery_performance.csv")

save_table(promise_analysis, "13_promise_category_analysis.csv")

save_table(promise_monthly, "14_monthly_promise_analysis.csv")

save_table(promise_pivot.reset_index(), "15_monthly_promise_pivot.csv")

save_table(march_promise_geo, "16_march_2018_promise_by_state.csv")

# Validate exported CSV files

exported_tables = list(tables_path.glob("*.csv"))

print("\n--- Export Summary ---")
print(f"Total CSV files found: {len(exported_tables)}")

for file in sorted(exported_tables):
    print(file.name)
