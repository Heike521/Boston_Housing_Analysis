#------------------------- Import of libraries ---------------------------------
import logging
import pandas as pd
from sklearn.metrics import silhouette_score
from sklearn.cluster import KMeans
#--------------------------- Logging setup -------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)
#--------------------------- Path constants ------------------------------------
SAVE_WAY = "Store_Data"
CLEAN_DF_WAY = "Store_Data/cleaned_dataset.csv"
#-------------------------- Class: SilhouetteAnalyzer --------------------------
class SilhouetteAnalyzer:
    '''
    Class for determining the optimal number of clusters using the
    silhouette coefficient for KMeans.

    The class computes the silhouette score for k in [cluster_min, cluster_max]
    and returns the best k along with its score.

    Parameters
    ----------
    X : pandas.DataFrame or array-like
        Data matrix of shape (n_samples, n_features).
    cluster_min : int
        Minimum number of clusters (default=2).
    cluster_max : int
        Maximum number of clusters (default=10).
    random_state : int
        Random seed for KMeans (default=42).
    '''
    def __init__(self, X, cluster_min=2, cluster_max=10, random_state=42):
        '''
        Initialize the analyzer with data and k-bounds.

        Notes
        -----
        - No data copies are created; X is referenced.
        - Bounds (2..10) cover typical k ranges.
        '''
        self.X = X
        self.cluster_min = cluster_min
        self.cluster_max = cluster_max
        self.random_state = random_state
        self.scores = {}
    #---------------------- Compute number of clusters -------------------------
    def evaluate_range(self) -> dict[int, float]:
        '''
        Compute silhouette coefficients for all k in
        [cluster_min, cluster_max] and store them in `self.scores`.

        Returns
        -------
        dict[int, float]
            Mapping k -> silhouette score.

        Notes
        -----
        - KMeans is re-initialized and fitted for each k.
        - Silhouette score lies in [-1, 1]; higher is better.
        '''
        # Loop over all k values in the required range.
        for k in range(self.cluster_min, self.cluster_max + 1):
            # KMeans with reproducibility (random_state).
            model = KMeans(n_clusters=k, random_state=self.random_state)
            # Fit + label assignment
            labels = model.fit_predict(self.X)
            # Silhouette score for the current partition
            score = silhouette_score(self.X, labels)
            self.scores[k] = score
        return self.scores
    #------------------------ Determine best k ---------------------------------
    def best_k(self) -> tuple[int, float]:
        '''
        Determine the number of clusters with the highest silhouette score.

        Returns
        -------
        tuple[int, float]
            (best number of clusters, best silhouette score)

        Notes
        -----
        - Automatically calls `evaluate_range()` if scores are missing.
        '''
        # If evaluate_range has not been called yet.
        if not self.scores:
            self.evaluate_range()
        # Determine best k based on the score.
        best = max(self.scores, key=self.scores.get)
        return best, self.scores[best]
    #-------------------------------- Save best k -------------------------------
    def save_best_k(self, out_way: str) -> None:
        '''
        Save the best k and the corresponding silhouette score as CSV.

        Parameters
        ----------
        out_way : str
            Full path to the target file (".csv").

        Returns
        -------
        None

        Notes
        -----
        - If the score table is not present yet, it will be created
            in memory first.
        '''
        # Ensure scores are available.
        if not self.scores:
            self.evaluate_range()
        best_k, best_score = self.best_k()
        # Collect result in a compact DataFrame and save.
        df_out = pd.DataFrame([{
            "Best_K": best_k,
            "Silhouette_Score": best_score
        }])
        df_out.to_csv(out_way, index=False)
        logger.info(f"Best number of clusters saved: {out_way}")
    #----------------------- Save complete table --------------------------------
    def save_all_scores(self, out_way: str) -> None:
        '''
        Save the full k->score table as CSV with columns
        "k" and "score" (suitable for plotting).

        Parameters
        ----------
        out_way : str
            Full path to the target file (".csv").

        Returns
        -------
        None

        Notes
        -----
        - If no scores have been computed yet, `evaluate_range()` is
            executed automatically.
        '''
        # Ensure scores are available.
        if not self.scores:
            self.evaluate_range()
        # Convert to DataFrame, sort by k, and save.
        df_scores = pd.DataFrame(
            {"k": list(self.scores.keys()), "score": list(self.scores.values())}
        ).sort_values("k")
        df_scores.to_csv(out_way, index=False)

        logger.info(f"Silhouette table saved: {out_way}")
