from flask import Flask, render_template
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans
from sklearn.linear_model import LinearRegression
import os

app = Flask(__name__)

@app.route('/')
def home():
    return render_template("index.html")

@app.route('/dashboard')
def dashboard():

    # Load dataset
    df = pd.read_csv("dataset.csv")

    # Basic analytics
    total_sales = df["Price"].sum()
    total_customers = df["CustomerID"].nunique()
    top_product = df["Product"].mode()[0]

    # AI Clustering
    X = df[['Quantity','Price']]
    kmeans = KMeans(n_clusters=3, n_init=10)
    df['Cluster'] = kmeans.fit_predict(X)

    # Cluster graph
    if not os.path.exists("static"):
        os.makedirs("static")

    plt.figure()

    for cluster in df['Cluster'].unique():
        cluster_data = df[df['Cluster']==cluster]

        plt.scatter(
            cluster_data['Quantity'],
            cluster_data['Price'],
            label=f"Cluster {cluster}"
        )

    plt.xlabel("Quantity")
    plt.ylabel("Price")
    plt.title("Customer Segmentation (AI Clusters)")
    plt.legend()

    plt.savefig("static/cluster_graph.png")
    plt.close()

    # AI Prediction (simple sales prediction)

    df["Index"] = range(len(df))
    X_pred = df[["Index"]]
    y_pred = df["Price"]

    model = LinearRegression()
    model.fit(X_pred, y_pred)

    next_index = [[len(df)]]
    predicted_sales = int(model.predict(next_index)[0])

    # Sales graph

    sales_data = df.groupby("Product")["Price"].sum()
    labels = list(sales_data.index)
    values = list(sales_data.values)


    plt.figure()
    sales_data.plot(kind="bar")

    plt.title("Sales per Product")
    plt.ylabel("Total Sales")

    plt.savefig("static/graph.png")
    plt.close()

    # Table for dashboard
    cluster_table = df[['CustomerID','Product','Cluster']].to_html(
    classes="table table-striped",
    index=False,
    header=True
)



    return render_template(
    "dashboard.html",
    sales=total_sales,
    customers=total_customers,
    product=top_product,
    prediction=predicted_sales,
    table=cluster_table,
    labels=labels,
    values=values
)


if __name__ == "__main__":
    app.run(debug=True)
