#------------------------ Import modules/classes -------------------------------
from Class_DataLoadAndPrepare import DataLoadAndPrepare
from Class_DescriptiveStatistics import DescriptiveStatistics, SAVE_WAY
from Class_CorrelationAnalyzer import CorrelationAnalyzer, CLEAN_DF_WAY
from Class_PlotMedvScatter import PlotMedvScatter
from Class_FeatureScaler import FeatureScaler
from Class_ClusteringKMeans import ClusteringKMeans
from Class_SilhouetteAnalyzer import SilhouetteAnalyzer
from Class_SilhouettePlotter import SilhouettePlotter, SCORES_WAY
from Class_ClusterVisualizer import ClusterVisualizer, CLUSTER_WAY
from Class_DataSetTrainAndTest import DataSetTrainAndTest
from Class_LinearRegressionModel import LinearRegressionModel
from Class_KNNModel import KNNModel
from Class_DecisionTreeModel import DecisionTreeModel
from Class_FeedForwardNN import (
        FeedForwardNN, X_FFNN_TRAIN, X_FFNN_TEST, Y_FFNN_TRAIN, Y_FFNN_TEST,
)
from Class_ModelComparison import ModelComparison
#------------------------- Import of libraries ---------------------------------
import logging
import pandas as pd
import os
import torch
import numpy as np
from typing import Any, Iterable, Literal
from scipy import stats
#--------------------------- Logging setup -------------------------------------
logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)
#--------------------------- Path constants ------------------------------------
dfc = pd.read_csv(CLEAN_DF_WAY)
dfs = pd.read_csv(SCORES_WAY)
dfcluster = pd.read_csv(os.path.join(CLUSTER_WAY))
#--------------------------- Main program --------------------------------------
# Load & clean data
dlap = DataLoadAndPrepare()
df = dlap.load_data()
df_clean = dlap.clean_data()
dlap.summary(pretty=True)
dlap.to_csv()
# Descriptive statistics
ds = DescriptiveStatistics(df=dfc, numeric_only=True, exclude=["MEDV"], 
        save_way=SAVE_WAY
)
res_df = ds.compute()
ds.summary(floatfmt=".3f")
ds.to_csv()
# Correlation analysis
corr = CorrelationAnalyzer(
df=dfc, target_col="MEDV", 
alpha=0.05, features=None, use_shapiro_small_n=True, 
method_override="auto", p_adjust="holm"
)
res_df = corr.compute()
corr.summary(top_k=10, floatfmt=".3f")
corr.to_csv()
# MEDV scatter plot
plotter = PlotMedvScatter(
df=dfc, features=("RM", "LSTAT", "CRIM"), target="MEDV",
        add_regression=True, annotate_r2=True, 
        fig_title="Features vs. MEDV", style="seaborn-v0_8-whitegrid", 
        sharey=True, despine=True,
        palette=["tab:purple", "tab:orange", "tab:green"], 
)
plotter.plot(transparent=True)
# Scaling
scaler_types = ["standard", "minmax", "robust"]
for stype in scaler_types:
# Initialize scaler
        fs = FeatureScaler(scaler_type=stype, target_col="MEDV", scale_target=True)
# Train/Test split + scaling
train_scaled, test_scaled = fs.train_test_split(dfc, test_size=0.2,
                                random_state=42, shuffle=True,
)
train_path = os.path.join(SAVE_WAY, f"train_scaled_{stype}.csv")  
test_path = os.path.join(SAVE_WAY, f"test_scaled_{stype}.csv")
train_scaled.to_csv(train_path, index=False)  
test_scaled.to_csv(test_path, index=False)  
# Clustering KMEANS
clu = ClusteringKMeans()
df_result = clu.kmeans_clustering(n_clusters=3)
df_result.head()
out_way = os.path.join(SAVE_WAY, "kmeans_clusters.csv")
df_result.to_csv(out_way, index=False)
# Determine best number of clusters
X = dfc[["CRIM", "LSTAT", "DIS"]].to_numpy() 
analyzer = SilhouetteAnalyzer(X, cluster_min=2, cluster_max=10, random_state=42)
scores = analyzer.evaluate_range()
best_k, best_score = analyzer.best_k()
print("Silhouette scores (2–10 clusters):")
print(scores)
print(f"\nBest number of clusters: {best_k} with score {best_score:.3f}")
out_best = os.path.join(SAVE_WAY, "beste_clusteranzahl.csv")       
out_all  = os.path.join(SAVE_WAY, "silhouette_scores.csv") 
analyzer.save_best_k(out_best)                                     
analyzer.save_all_scores(out_all)    
# Visualization: silhouette coefficients for clusters
plotter = SilhouettePlotter(dfs)
png_path = os.path.join(SAVE_WAY, "silhouette_scores.png")
plotter.plot_scores(save_way=png_path, show=True)
# Visualize clusters
viz = ClusterVisualizer(df=dfcluster, cluster_col="Cluster")
viz.plot_clusters()
viz.count_cluster()
viz.interpret_clusters()
out_way = os.path.join(SAVE_WAY, "cluster_plots.png")
# Data train/test
dstt = DataSetTrainAndTest(df=dfc)
dstt.train_test_MLR()
dstt.train_test_KNN()
dstt.train_test_DTM()
dstt.train_test_FFNN()
# Train/evaluate models
mlr = LinearRegressionModel(df=dfc)
mlr.train()
mlr.evaluate_mse()
mlr.plot_MLR_3d()
knn = KNNModel(df=dfc)
knn.train()
knn.evaluate_mse()
dtm = DecisionTreeModel(df=dfc)
dtm.train()
dtm.evaluate_mse()
dtm.visualize_dtm()
X_train = torch.load(X_FFNN_TRAIN).float()
X_test = torch.load(X_FFNN_TEST).float()
y_train = torch.load(Y_FFNN_TRAIN).float().view(-1, 1)
y_test = torch.load(Y_FFNN_TEST).float().view(-1, 1)    
ffnn = FeedForwardNN(input_dim=X_train.shape[1])
ffnn.train_ffnn(X_train, y_train, epochs=100)
test_loss = ffnn.evaluate(X_test, y_test)
ffnn.evaluate_mse()
print(f"Final test loss: {test_loss:.4f}") 
model_way = os.path.join(SAVE_WAY, "feedforward_nn_model.pth")
torch.save(ffnn.state_dict(), model_way)
logger.info("Model saved to: %s", model_way)
# Model comparison
mc = ModelComparison()
mc.compare(how="last", save_plot=True, show_plot=True)
print("\nProject conclusion:")
print("All models were trained and compared using the mean "
        "squared error (MSE).")
print("The model with the lowest MSE is the best choice for "
        "predicting MEDV.")
logger.info("Pipeline completed.")        
