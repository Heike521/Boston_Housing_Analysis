#------------------------- Import of libraries --------------------------------- 
import logging 
import os 
import numpy as np 
import pandas as pd 
from sklearn.cluster import KMeans 
#--------------------------- Logging setup ------------------------------------- 
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s"
)
logger = logging.getLogger(__name__) 
#--------------------------- Path constants ------------------------------------ 
SAVE_WAY = "Store_Data"
CLEAN_DF_WAY = "Store_Data/cleaned_dataset.csv"
#--------------- Class: Clustering with Unsupervised Learning ------------------ 
class ClusteringKMeans: 
    ''' 
    Perform K-Means clustering on the columns "CRIM", "LSTAT", and "DIS".

    Expects a cleaned CSV file at CLEAN_DF_WAY
    ("cleaned_dataset.csv").

    Notes
    -----
    - The method `kmeans_clustering(...)` adds the column "cluster".
    - The method `save_clustered_data(...)` saves the current DataFrame
        to CSV on request.
    ''' 
    def __init__(self) -> None: 
        ''' 
        Load the DataFrame from CLEAN_DF_WAY and check required columns.

        Parameters
        ----------
        (none)

        Raises
        ------
        FileNotFoundError
            If the file at CLEAN_DF_WAY does not exist.
        ValueError
            If any required column is missing.
        ''' 
        if not os.path.isfile(CLEAN_DF_WAY): 
            raise FileNotFoundError(f"File not found: {CLEAN_DF_WAY}") 
        self.df = pd.read_csv(CLEAN_DF_WAY) 
        logger.info("Data for clustering loaded: %s", CLEAN_DF_WAY) 
        # Check required columns 
        required_columns = ["CRIM", "LSTAT", "DIS"] 
        missing = [c for c in required_columns if c not in self.df.columns] 
        if missing:
            raise ValueError(f"Missing required columns: {missing}") 
    #------------------------ K-Means clustering -------------------------------- 
    def kmeans_clustering(self, n_clusters: int = 3, 
                            random_state: int = 42) -> pd.DataFrame: 
        ''' 
        Run K-Means on ["CRIM", "LSTAT", "DIS"] and create "cluster".

        Parameters
        ----------
        n_clusters : int, optional
            Number of clusters k. Default: 3.
        random_state : int, optional
            Random seed for reproducibility. Default: 42.

        Returns
        -------
        pd.DataFrame
            DataFrame with an additional "cluster" column.

        Notes
        -----
        - No scaling is performed because the task explicitly mentions
            only the three columns. Scaling could be useful optionally,
            but is not required here.
        ''' 
        #----------------------- Column selection -------------------------------- 
        # The three required features form the basis for K-Means.
        X1 = self.df["CRIM"] 
        X2 = self.df["LSTAT"] 
        X3 = self.df["DIS"] 
        #------------------------- Feature matrix -------------------------------- 
        # Assemble into an (n_samples, 3) matrix.
        X = np.column_stack([X1.values, X2.values, X3.values]) 
        #------------------------- K-Means -------------------------------------- 
        km = KMeans(
            n_clusters=n_clusters, 
            init="k-means++", 
            n_init=10, 
            max_iter=300, 
            random_state=random_state 
        ) 
        labels = km.fit_predict(X) 
        # Append cluster assignment as a new column to the DataFrame.
        self.df["cluster"] = labels 
        logger.info( 
            "K-Means completed: k=%d, inertia=%.4f, iterations=%d", 
            n_clusters, float(km.inertia_), int(km.n_iter_) 
        ) 
        return self.df 
    #-------------------------------- Save ------------------------------------- 
    def save_clustered_data(self, out_way: str = SAVE_WAY) -> None: 
        ''' 
        Save the current DataFrame (including "cluster") as CSV.

        Parameters
        ----------
        out_way : str
            Output path (file or directory). Default: SAVE_WAY
            (directory path).

        Behavior
        --------
        - If `out_way` is a directory, "clustered_dataset.csv" is created there.
        - If `out_way` is a file, the DataFrame is written exactly there.
        ''' 
        target_path = out_way
        if os.path.isdir(out_way):
            target_path = os.path.join(out_way, "clustered_dataset.csv")  
        self.df.to_csv(target_path, index=False)
        logger.info("Clustered DataFrame saved: %s", target_path)
