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
CLEAN_DF_WAY = "Store_Data/cleaned_dataset.csv"
SCORES_WAY = "Store_Data/silhouette_scores.csv"
#----------------------------- Class: Plotter ----------------------------------
class SilhouettePlotter:
    '''
    Reads previously computed silhouette scores (k→score) from a source
    (CSV, DataFrame, or dict) and creates a line plot with markers.
    The best k (max. score) is highlighted visually.

    Expected columns in CSV/DataFrame:
    - "k" or "n_clusters"
    - "score" or "silhouette_score" or "silhouette" or "value"
    '''
    def __init__(self, source: str | pd.DataFrame | dict = SCORES_WAY) -> None:
        '''
        Initialize the plotter and normalize the input data into
        `self.df_scores`.

        Steps
        -----
        1) Interpret source (path/DF/dict) and load it.
        2) Detect column names robustly and normalize to "k"/"score".
        3) Set dtypes (k=int, score=float), sort by k.
        4) Plausibility check: at least two points for a line plot.

        Parameters
        ----------
        source : str | pd.DataFrame | dict[int, float]
            Data source of the silhouette scores.

        Raises
        ------
        FileNotFoundError
            CSV path does not exist.
        TypeError
            Invalid type for 'source'.
        ValueError
            Required columns are missing or only a single best value is present.
        '''
        #---------------------- Interpret source --------------------------------
        if isinstance(source, str):
            if not os.path.isfile(source):
                raise FileNotFoundError(f"File not found: {source}")
            df = pd.read_csv(source)
            logger.info("Silhouette scores loaded: %s", source)
        elif isinstance(source, pd.DataFrame):
            df = source.copy()
            logger.info("Silhouette scores taken from DataFrame.")
        elif isinstance(source, dict):
            # dict[int,float] -> DataFrame with k/score
            df = pd.DataFrame(
                {"k": list(source.keys()), "score": list(source.values())}
            )
            logger.info("Silhouette scores taken from dict.")
        else:
            raise TypeError("source must be a path, DataFrame, or dict.")
        #-------------------- Column normalization ------------------------------
        # Allow flexible column names and normalize to "k", "score".
        col_map = {c.lower(): c for c in df.columns}
        k_col = None
        s_col = None
        # possible k columns
        for cand in ("k", "n_clusters", "cluster", "clusters"):
            if cand in col_map:
                k_col = col_map[cand]
                break
        # possible score columns
        for cand in ("score", "silhouette_score", "silhouette", "value"):
            if cand in col_map:
                s_col = col_map[cand]
                break
        if k_col is None or s_col is None:
            # Special case: file contains only Best_K, Silhouette_Score
            # (a single value) -> not suitable for a line plot.
            if {"Best_K", "Silhouette_Score"}.issubset(set(df.columns)):
                raise ValueError(
                    "The file contains only the best value (Best_K). "
                    "For the plot, all k values are required. "
                    "Please save the complete k->score table."
                )
            raise ValueError(
                "Required columns not found. Expected e.g. "
                "'k' and 'score' or 'n_clusters' and 'silhouette_score'."
            )
        self.df_scores = (
            df[[k_col, s_col]]
            .rename(columns={k_col: "k", s_col: "score"})
            .dropna()
            .copy()
        )
        # Type conversion and sorting
        self.df_scores["k"] = self.df_scores["k"].astype(int)
        self.df_scores["score"] = self.df_scores["score"].astype(float)
        self.df_scores = self.df_scores.sort_values("k").reset_index(drop=True)
        if self.df_scores.shape[0] < 2:
            raise ValueError(
                "Too few points for a plot. "
                "At least two k values are required."
            )
    #------------------------------ Plotting ------------------------------------
    def plot_scores(
        self,
        title: str = "Silhouette coefficient per k",
        save_way: str | None = None,
        show: bool = True,
    ) -> None:
        '''
        Create a line chart (k vs. silhouette score) with markers and
        visually highlight the best k (max. score).

        Enhancements:
        - Line in purple
        - Points with color gradient (light → dark purple) by score
        - Best k marked as a yellow star
        - Bar background
        - Reference lines at 0 and 0.5
        - Colorbar to visualize the score scale
        - Grid, background, legend & annotation
        '''
        ks = self.df_scores["k"].values
        vals = self.df_scores["score"].values
        # Determine best k (maximum score)
        best_idx = int(vals.argmax())
        best_k = int(ks[best_idx])
        best_v = float(vals[best_idx])
        plt.figure(figsize=(9, 5))
        # Bars in the background
        plt.bar(ks, vals, color="violet", alpha=0.25, zorder=0)
        # Line in purple
        plt.plot(ks, vals, color="purple", linewidth=2, label="Score")
        # Color gradient for points
        cmap = plt.get_cmap("Purples")
        norm_vals = (vals - vals.min()) / (vals.max() - vals.min())
        sc = plt.scatter(
            ks, vals, c=norm_vals, cmap=cmap, s=80,
            edgecolor="black", zorder=3
        )
        # Highlight best k (yellow star)
        plt.scatter([best_k], [best_v], color="yellow", s=160, marker="*",
                    edgecolor="black", zorder=4, label="best k")
        # Title & axes
        plt.title(title, fontsize=14, fontweight="bold")
        plt.xlabel("Number of clusters k", fontsize=12)
        plt.ylabel("Silhouette score [-1, 1]", fontsize=12)
        # Grid & background
        plt.grid(True, linestyle="--", alpha=0.6)
        plt.gca().set_facecolor("#f9f9f9")
        # Legend & annotation
        plt.legend()
        plt.annotate(
            f"best k = {best_k}\nscore = {best_v:.3f}",
            xy=(best_k, best_v),
            xytext=(best_k + 0.5, best_v - 0.05),
            arrowprops=dict(arrowstyle="->", color="black"),
            fontsize=10,
            bbox=dict(boxstyle="round", fc="w", alpha=0.8),
        )
        # Reference lines
        plt.axhline(y=0, color="grey", linestyle=":", linewidth=1)
        plt.axhline(y=0.5, color="green", linestyle="--", linewidth=1,
                    alpha=0.6, label="good cluster separability")
        # Add colorbar
        cbar = plt.colorbar(sc)
        cbar.set_label("Silhouette score (normalized)", fontsize=10)
        # Save
        if save_way:
            out_path = save_way
            if os.path.isdir(save_way):
                out_path = os.path.join(save_way, "silhouette_scores.png")
            plt.tight_layout()
            plt.savefig(out_path, dpi=150)
            logger.info("Plot saved: %s", out_path)
        if show:
            plt.tight_layout()
            plt.show()
        else:
            plt.close()
