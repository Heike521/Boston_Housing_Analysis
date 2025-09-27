#------------------------- Import of libraries ---------------------------------
import logging
import os
from typing import Literal
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
#--------------------------- Logging setup -------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)
#--------------------------- Path constants ------------------------------------
SAVE_WAY = "Store_Data"
METRICS_FILE = "Store_Data/model_mse_results.csv"
os.makedirs(SAVE_WAY, exist_ok=True)
REPORT_FILE = os.path.join(SAVE_WAY, "model_mse_report.txt")
PLOT_FILE = os.path.join(SAVE_WAY, "model_mse_comparison.png")
#-------------------------- Class: ModelComparison -----------------------------
class ModelComparison:
    '''
    Compares MSE results of multiple models from a CSV file.
    Loads raw data, aggregates per model (last/mean/min), creates a
    console-friendly report, and a bar plot.
    '''
    def __init__(self, metrics_file: str = METRICS_FILE) -> None:
        '''
        Initialize the comparison with the path to the MSE CSV.

        Parameters
        ----------
        metrics_file : str
            Path to the MSE file (default: METRICS_FILE).
        '''
        self.metrics_file = metrics_file
        self._last_agg: pd.DataFrame | None = None
    #-------------------------- Load results -----------------------------------
    def load_results(self) -> pd.DataFrame:    
        '''
        Load the CSV, check required columns, and convert types.

        Returns
        -------
        pd.DataFrame
            DataFrame with columns ["model", "mse", ("timestamp" optional)].

        Raises
        ------
        FileNotFoundError
            If the CSV does not exist.
        ValueError
            If required columns are missing or data are empty.
        '''
        if not os.path.exists(self.metrics_file):
            logger.error(f"File not found: {self.metrics_file}")
            raise FileNotFoundError(
                f"File not found: {self.metrics_file}"
            )
        df = pd.read_csv(self.metrics_file)
        cols = {c.lower(): c for c in df.columns}
        if "model" not in df.columns or "mse" not in df.columns:
            raise ValueError("CSV must contain 'model' and 'mse' columns.")
        # Harmonize column names
        if "model" in cols and cols["model"] != "model":
            df = df.rename(columns={cols["model"]: "model"})
        if "mse" in cols and cols["mse"] != "mse":
            df = df.rename(columns={cols["mse"]: "mse"})
        # Convert types and clean
        df["model"] = df["model"].astype(str)    
        df["mse"] = pd.to_numeric(df["mse"], errors="coerce")
        df = df.dropna(subset=["model", "mse"])
        if df.empty:
            raise ValueError("No valid data found in the CSV.")
        # Optional timestamp (not mandatory)
        if "timestamp" in df.columns:
            df["timestamp"] = df["timestamp"].astype(str)
        logger.info(
            "MSE results loaded: %d rows, %d models",
            len(df),
            df["model"].nunique(),
        )
        return df
    #------------------------- Aggregation -------------------------------------
    def aggregate(
        self,
        df: pd.DataFrame,    
        how: Literal["last", "mean", "min"] = "last"
        ) -> pd.DataFrame:
        '''
        Aggregate to a single MSE value per model.

        Parameters
        ----------
        df : pd.DataFrame
            Potentially multi-row MSE history.
        how : {'last', 'mean', 'min'}
            - 'last': last entry per model (by timestamp if present, else row id)
            - 'mean': mean MSE per model
            - 'min':  minimal MSE per model

        Returns
        -------
        pd.DataFrame
            Columns: ['model', 'mse'] (one entry per model).
        '''
        if how == "mean":
            out = (
                df.groupby("model", as_index=False)["mse"]
                .mean()
                .sort_values("mse", ascending=True)
            )
            return out
        if how == "min":
            out = (
                df.groupby("model", as_index=False)["mse"]
                .min()
                .sort_values("mse", ascending=True)
            )
            return out
        if how == "last":
            # Determine the last entry per model.
            if "timestamp" in df.columns:
                base = df.sort_values(["model", "timestamp"])
            else:
                # Fallback: natural order by index
                base = df.reset_index().sort_values(["model", "index"])
            out = (
                base.groupby("model", as_index=False)
                .tail(1)[["model", "mse"]]
                .sort_values("mse", ascending=True)
            )
            return out
        # Should not be reached; defensive fallback.
        base = df.reset_index().sort_values(["model", "index"])
        out = df_sorted.groupby("model", as_index=False).tail(1)
        out = out[["model", "mse"]].sort_values("mse", ascending=True)
        return out
    #----------------------- Text report ---------------------------------------
    def print_report(self, df_agg: pd.DataFrame) -> None:
        '''
        Print a formatted table with ranking, Δ, and relative values.

        Parameters
        ----------
        df_agg : pd.DataFrame
            Aggregated results table ('model', 'mse').
        '''
        if df_agg.empty:
            print("No data for the report.")
            return
        df = df_agg.copy().reset_index(drop=True)
        best = float(df["mse"].iloc[0])
        # Derive metrics: delta and relative distance in %
        df["delta"] = df["mse"] - best
        df["rel_%"] = np.where(
            best > 0.0, (df["mse"] / best - 1.0) * 100.0, np.nan
        )
        df["rank"] = np.arange(1, len(df) + 1)
        title = "Model comparison (MSE, smaller is better)"
        line = "-" * len(title)
        print("\n" + title)
        print(line)
        header = f"{'Rank':>4}  {'Model':<28}  {'MSE':>12}  {'Δ':>12}  {'Δ%':>8}"
        print(header)
        print("-" * len(header))
        for _, row in df.iterrows():
            print(
                f"{int(row['rank']):>4}  "
                f"{str(row['model']):<28.28}  "
                f"{float(row['mse']):>12.4f}  "
                f"{float(row['delta']):>12.4f}  "
                f"{float(row['rel_%']):>7.2f}%"
            )
        best_model = str(df.loc[0, "model"])
        best_mse = float(df.loc[0, "mse"])
        print("\nRecommendation:")
        print(
            f"→ Best model: '{best_model}' with MSE={best_mse:.4f} "
            f"(reference)."
        )
        # Optionally also save as a text file
        try:
            with open(REPORT_FILE, "w", encoding="utf-8") as f:
                f.write(title + "\n")
                f.write(line + "\n")
                f.write(header + "\n")
                f.write("-" * len(header) + "\n")
                for _, row in df.iterrows():
                    f.write(
                        f"{int(row['rank']):>4}  "
                        f"{str(row['model']):<28.28}  "
                        f"{float(row['mse']):>12.4f}  "
                        f"{float(row['delta']):>12.4f}  "
                        f"{float(row['rel_%']):>7.2f}%\n"
                    )
                f.write("\nRecommendation:\n")
                f.write(
                    f"→ Best model: '{best_model}' "
                    f"with MSE={best_mse:.4f} (reference).\n"
                )
            logger.info("Text report saved: %s", REPORT_FILE)
        except OSError as exc:
            logger.warning("Report could not be saved: %s", exc)
    #----------------------- Ensure aggregate -----------------------------------
    def ensure_agg(                                                           
        self,                                                                 
        how: Literal["last", "mean", "min"] = "last",                         
        ) -> pd.DataFrame:                                                        
        '''                                                                   
        Ensure that an aggregated result is available.          
        
        - Uses self._last_agg if populated.                                
        - Otherwise loads the CSV and aggregates according to `how`.                       
        '''                                                                   
        if self._last_agg is not None and not self._last_agg.empty:          
            return self._last_agg                                             
        df = self.load_results()                                              
        agg = self.aggregate(df, how=how)                                     
        self._last_agg = agg                                                  
        return agg
    #----------------------- Visualization -------------------------------------
    def plot_results(
        self,
        df_agg: pd.DataFrame | None = None, 
        how: Literal["last", "mean", "min"] = "last",
        save: bool = True,
        show: bool = True,
        ) -> None:
        '''
        Create a sorted bar chart of the MSE values.

        Parameters
        ----------
        df_agg : pd.DataFrame
            Aggregated results table ('model', 'mse').
        how : {'last', 'mean', 'min'}
            Aggregation strategy if df_agg=None.
        save : bool
            If True, save the figure as PNG.
        show : bool
            If True, display the figure (plt.show()).
        '''
        #----------------------- Fallback to CSV/cache -------------------------
        if df_agg is None: 
            df_agg = self.ensure_agg(how=how)                                             
        if df_agg.empty:
            logger.warning("No data for plotting.")
            return

        df = df_agg.copy().sort_values("mse", ascending=True)
        models = df["model"].tolist()
        mses = df["mse"].astype(float).tolist()
        #----------------------- Build plot ------------------------------------
        # Style & colors
        plt.style.use("seaborn-v0_8")
        colors = plt.cm.cool(np.linspace(0.2, 0.8, len(models)))
        # Vertical bars
        plt.figure(figsize=(10, 6))
        bars = plt.bar(models, mses, color=colors)
        # Axis labels & title
        plt.ylabel("Mean Squared Error (MSE)", fontsize=12)
        plt.xlabel("Models", fontsize=12)
        plt.title(
            "Comparison of models by MSE (smaller is better)",
            fontsize=14,
            fontweight="bold"
        )
        plt.xticks(rotation=15, ha="right")
        # Grid lines
        plt.grid(axis="x", linestyle="--", alpha=0.7)
        # Place values ABOVE the bars
        for rect, val in zip(bars, mses):
            height = rect.get_height()
            plt.text(
                rect.get_x() + rect.get_width() / 2.0,
                height + 0.5,         # upward offset
                f"{val:.3f}",
                ha="center",
                va="bottom",
                fontsize=9,
                color="black",
            )
        plt.tight_layout()
        if save:
            try:
                plt.savefig(PLOT_FILE, dpi=150)
                logger.info("Plot saved: %s", PLOT_FILE)
            except OSError as exc:
                logger.warning("Plot could not be saved: %s", exc)
        if show:
            plt.show()
        plt.close()
    #-------------------------- Orchestration ----------------------------------
    def compare(
        self,
        how: Literal["last", "mean", "min"] = "last",
        save_plot: bool = True,
        show_plot: bool = True,
    ) -> pd.DataFrame:
        '''
        Overall flow: load CSV → aggregate → generate report + plot.

        Parameters
        ----------
        how : {'last', 'mean', 'min'}
            Aggregation strategy per model.
        save_plot : bool
            If True, save the plot as PNG.
        show_plot : bool
            If True, display the plot.

        Returns
        -------
        pd.DataFrame
            Aggregated table (for further analysis).
        '''
        df = self.load_results()
        df_agg = self.aggregate(df, how=how)
        self._last_agg = df_agg
        self.print_report(df_agg)
        self.plot_results(df_agg=df_agg, how=how,
                            save=save_plot, show=show_plot)
        return df_agg
