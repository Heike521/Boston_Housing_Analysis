#------------------------- Import of libraries ---------------------------------
import logging
import os
import pandas as pd
import matplotlib.pyplot as plt
#--------------------------- Logging setup -------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)
#--------------------------- Path constants ------------------------------------
SAVE_WAY = "Store_Data"
CLUSTER_WAY = "Store_Data/kmeans_clusters.csv"
#------------------------- Class: Visualization --------------------------------
class ClusterVisualizer:
    '''
    Displays cluster assignments in three 2D scatter plots, counts the
    number of data points per cluster, and returns a textual interpretation
    of the clusters (shares, means, rankings).

    Expected columns
    ----------------
    - "CRIM", "LSTAT", "DIS" : numeric features for the axes.
    - Cluster column         : e.g., "Cluster", "labels", "kmeans_labels".

    Notes
    -----
    - The cluster column is detected automatically if `cluster_col`
        does not exist (heuristic over common names).
    - Plots are saved as PNG and can be shown optionally.
    '''
    def __init__(self, df: pd.DataFrame, cluster_col: str) -> None:
        '''
        Initialize the object with data and the desired cluster column name.

        Parameters
        ----------
        df : pd.DataFrame
            Dataset with "CRIM", "LSTAT", "DIS" and a cluster column.
        cluster_col : str
            Preferred name of the cluster column. If it is not present,
            a suitable column is detected automatically.

        Raises
        ------
        KeyError
            If neither `cluster_col` exists nor a suitable column can
            be detected automatically.
        '''
        self.df = df.copy()
        os.makedirs(SAVE_WAY, exist_ok=True)
        self.out_way = os.path.join(SAVE_WAY, "cluster_plots.png")
        self.cluster_col = cluster_col
        # Auto-detect the cluster column if not present
        if self.cluster_col not in self.df.columns:
            detected = self._auto_detect_cluster_col()
            if detected is None:
                cols = ", ".join(map(str, self.df.columns))
                raise KeyError(
                    f'The cluster column "{self.cluster_col}" does not exist.\n'
                    "Available columns are:\n"
                    f"{cols}\n\n"
                    "Note: If you used KMeans, create e.g.:\n"
                    f'df["{self.cluster_col}"] = kmeans.labels_'
                )
            logger.info(
                'Auto-detection: using cluster column "%s"', detected
            )
            self.cluster_col = detected
    #-------------------------- Column detection --------------------------------
    def _auto_detect_cluster_col(self) -> str | None:
        '''
        Try to automatically detect a sensible cluster column.

        Strategy
        --------
        1) Exact candidates:
            ["Cluster","cluster","labels","label","kmeans_labels",
            "kmeans","cluster_label"]
        2) Case-insensitive mapping of candidates.
        3) Generic heuristic: first column containing "cluster"/"label".
        '''
        candidates = [
            "Cluster", "cluster", "labels", "label",
            "kmeans_labels", "kmeans", "cluster_label",
        ]
        cols = list(self.df.columns)
        # exact matches
        for name in candidates:
            if name in cols:
                return name
        # case-insensitive matches
        lower_map = {c.lower(): c for c in cols}
        for name in candidates:
            if name.lower() in lower_map:
                return lower_map[name.lower()]
        # generic heuristic
        for c in cols:
            cl = str(c).lower()
            if "cluster" in cl or "label" in cl:
                return c
        return None
    #------------------------ Feature column validation -------------------------
    def _validate_feature_columns(self) -> None:
        '''
        Check whether the required columns are present.
        
        Raises
        ------
        ValueError
            If one or more required columns are missing.
        '''
        required = {"CRIM", "LSTAT", "DIS", self.cluster_col}
        missing = required - set(self.df.columns)
        if missing:
            msg = (
                "Missing columns for interpretation: "
                f"{', '.join(sorted(missing))}"
            )
            logger.error(msg)
            raise ValueError(msg)
    #--------------------------- Create plots -----------------------------------
    def plot_clusters(self) -> None:
        '''
        Create three 2D scatter plots:
        - CRIM vs. LSTAT
        - LSTAT vs. DIS
        - DIS vs. CRIM
        
        Points are colored by cluster (colorbar "Cluster ID").
        Additionally, a suptitle is set as a clear headline.
        '''
        self._validate_feature_columns()
        # Figure + background
        plt.figure(figsize=(18, 5))
        plt.gcf().set_facecolor("#f7f7f7")
        # Style parameters
        cmap = "magma"
        s = 28
        alpha = 0.8
        ec = "white"
        lw = 0.3
        grid_kw = dict(linestyle="--", alpha=0.35)
        # Compute cluster centers
        centers = (
            self.df.groupby(self.cluster_col)[["CRIM", "LSTAT", "DIS"]]
            .mean()
            .reset_index()
        )
        # Plot 1: CRIM vs. LSTAT
        ax1 = plt.subplot(1, 3, 1)
        sc1 = ax1.scatter(
            self.df["CRIM"], self.df["LSTAT"],
            c=self.df[self.cluster_col], cmap=cmap,
            s=s, alpha=alpha, edgecolors=ec, linewidths=lw
        )
        ax1.scatter(
            centers["CRIM"], centers["LSTAT"],
            c="white", edgecolors="black", s=180, marker="o", linewidths=1.5,
            label="Center"
        )
        ax1.set_xlabel("CRIM")
        ax1.set_ylabel("LSTAT")
        ax1.set_title("CRIM vs. LSTAT", fontweight="bold")
        ax1.grid(True, **grid_kw)
        plt.colorbar(sc1, ax=ax1, label="Cluster ID")
        # Plot 2: LSTAT vs. DIS
        ax2 = plt.subplot(1, 3, 2)
        sc2 = ax2.scatter(
            self.df["LSTAT"], self.df["DIS"],
            c=self.df[self.cluster_col], cmap=cmap,
            s=s, alpha=alpha, edgecolors=ec, linewidths=lw
        )
        ax2.scatter(
            centers["LSTAT"], centers["DIS"],
            c="white", edgecolors="black", s=180, marker="o", linewidths=1.5,
            label="Center"
        )
        ax2.set_xlabel("LSTAT")
        ax2.set_ylabel("DIS")
        ax2.set_title("LSTAT vs. DIS", fontweight="bold")
        ax2.grid(True, **grid_kw)
        plt.colorbar(sc2, ax=ax2, label="Cluster ID")
        # Plot 3: DIS vs. CRIM
        ax3 = plt.subplot(1, 3, 3)
        sc3 = ax3.scatter(
            self.df["DIS"], self.df["CRIM"],
            c=self.df[self.cluster_col], cmap=cmap,
            s=s, alpha=alpha, edgecolors=ec, linewidths=lw
        )
        ax3.scatter(
            centers["DIS"], centers["CRIM"],
            c="white", edgecolors="black", s=180, marker="o", linewidths=1.5,
            label="Center"
        )
        ax3.set_xlabel("DIS")
        ax3.set_ylabel("CRIM")
        ax3.set_title("DIS vs. CRIM", fontweight="bold")
        ax3.grid(True, **grid_kw)
        plt.colorbar(sc3, ax=ax3, label="Cluster ID")
        # Suptitle
        plt.suptitle(
            f"Cluster visualization (cluster column: {self.cluster_col})",
            y=1.05, fontsize=13, fontweight="bold"
        )
        # Layout + save
        plt.tight_layout(rect=[0, 0, 1, 0.96])
        plt.savefig(self.out_way, dpi=150)
        logger.info("Plot saved: %s", self.out_way)
        plt.show()
        plt.close()
    #------------------------- Count cluster contents ---------------------------
    def count_cluster(self) -> pd.Series:
        '''
        Count the number of data points per cluster.

        Returns
        -------
        pd.Series
            Index = cluster label, value = number of points.
        
        Raises
        ------
        KeyError
            If the cluster column is not present.
        '''
        if self.cluster_col not in self.df.columns:
            raise KeyError(
                f'Missing column: "{self.cluster_col}". '
                "Please create the cluster column first."
            )
        counts = self.df[self.cluster_col].value_counts()
        logger.info("Number of data points per cluster:\n%s", counts)
        return counts
    #------------------- Interpret clusters ------------------------------------
    def interpret_clusters(self) -> str:
        '''
        Create a compact text report with:
        - Distribution (count/share) per cluster
        - Largest/smallest cluster
        - Means of CRIM, LSTAT, DIS per cluster
        - Rankings (descending) per feature

        Returns
        -------
        str
            Formatted report as text.

        Raises
        ------
        ValueError, KeyError
            If required or cluster columns are missing.
        '''
        # Validations
        self._validate_feature_columns()
        if self.cluster_col not in self.df.columns:
            raise KeyError(
                f'Missing column: "{self.cluster_col}". '
                "Please create the cluster column first."
            )
        #----------------- Distribution per cluster -----------------------------
        counts = self.df[self.cluster_col].value_counts().sort_index()
        total = int(counts.sum())
        percentile = (counts / total * 100).round(2)
        #------------------ Means per cluster -----------------------------------
        means = (
            self.df.groupby(self.cluster_col)[["CRIM", "LSTAT", "DIS"]]
            .mean()
            .round(3)
            .sort_index()
        )
        #------------------ Rankings per feature --------------------------------
        rank_crim = means["CRIM"].sort_values(ascending=False)
        rank_lstat = means["LSTAT"].sort_values(ascending=False)
        rank_dis = means["DIS"].sort_values(ascending=False)
        #------------------ Largest and smallest cluster ------------------------
        largest = counts.idxmax()
        smallest = counts.idxmin()
        #----------------- Build report -----------------------------------------
        lines = []
        lines.append("#---------------- Interpretation ----------------#")
        lines.append(f"Total count: {total} data points\n")
        lines.append("Distribution per cluster (count | share):")
        for cl in counts.index:
            lines.append(
                f"- Cluster {cl}: {counts.loc[cl]} | {percentile.loc[cl]} %"
            )
        lines.append(
            f"\nLargest cluster: {largest} "
            f"({counts.loc[largest]} | {percentile.loc[largest]} %)"
        )
        lines.append(
            f"Smallest cluster: {smallest} "
            f"({counts.loc[smallest]} | {percentile.loc[smallest]} %)\n"
        )
        lines.append("Means per cluster (CRIM, LSTAT, DIS):")
        # nice table as text
        header = "Cluster |   CRIM   |  LSTAT  |   DIS"
        sep = "-" * len(header)
        lines.append(header)
        lines.append(sep)
        for cl, row in means.iterrows():
            lines.append(
                f"{str(cl):>7} | {row['CRIM']:>7.3f} | {row['LSTAT']:>7.3f} "
                f"| {row['DIS']:>6.3f}"
            )
        lines.append("\nTendencies (descending by mean):")
        lines.append(
            "• CRIM high → " + ", ".join(map(str, list(rank_crim.index)))
        )
        lines.append(
            "• LSTAT high → " + ", ".join(map(str, list(rank_lstat.index)))
        )
        lines.append(
            "• DIS high → " + ", ".join(map(str, list(rank_dis.index)))
        )
        lines.append(
            "\nNote: The rankings show clusters with relatively higher "
            "average values per feature. A domain-specific interpretation "
            "depends on the context of the data."
        )
        report = "\n".join(lines)
        logger.info("Interpretation report: %s", report)
        return report
