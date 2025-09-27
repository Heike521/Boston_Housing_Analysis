#------------------------- Import of libraries ---------------------------------
import logging
import os
import pandas as pd
import numpy as np
from typing import Iterable
#--------------------------- Logging setup -------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)
#--------------------------- Path constants ------------------------------------
SAVE_WAY = "Store_Data"
CLEAN_DF_WAY = "Store_Data/cleaned_dataset.csv"
#---------------- Descriptive statistics class ---------------------------------
class DescriptiveStatistics:
    '''
    By default, only numerical columns are evaluated (numeric_only=True).
    You can use "exclude" to explicitly exclude specific columns (e.g.,
    target variables) from the analysis.
    '''
    def __init__(
        self,
        df: pd.DataFrame,
        numeric_only: bool = True,
        exclude: Iterable[str] | None = None,
        save_way: str = SAVE_WAY,
    ) -> None:
        '''
        Initialize the class with a DataFrame.

        Parameters:
        - df: Data basis; copied internally (avoid side effects).
        - numeric_only: Consider numerical columns only.
        - exclude: Column names to be ignored.
        - save_way: Default save directory (stored for output placement).
        '''
        # Make a copy to avoid unintended side effects
        self.df = df.copy()
        self.numeric_only = numeric_only
        # Fill exclude set only with existing columns
        self.exclude = set(exclude) if exclude is not None else set()
        self.exclude = {c for c in self.exclude if c in self.df.columns}
        self.save_way = save_way
        logger.info(
            "DescriptiveStatistics init: rows=%d, numeric_only=%s, exclude=%d",
            len(self.df), self.numeric_only, len(self.exclude),
        )
    #------------------------------ Computation --------------------------------
    def compute(self) -> pd.DataFrame:
        '''
        Compute per-column mean, median, mode (first mode),
        variance (ddof=1), standard deviation (ddof=1), and count (n).

        Returns:
            pd.DataFrame: Index = columns, columns = metrics.

        Raises:
            ValueError: If the DataFrame is empty or no suitable columns
            remain after filtering.
        '''
        if self.df.empty:
            logger.error("Compute aborted: DataFrame is empty.")
            raise ValueError("DataFrame is empty — no statistics possible.")
        # Determine relevant columns
        if self.numeric_only:
            cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        else:
            cols = self.df.columns.tolist()
        # Remove excluded columns
        cols = [c for c in cols if c not in self.exclude]
        if not cols:
            logger.error(
                "Compute aborted: no suitable columns (after filtering)."
            )
            raise ValueError("No suitable columns for computation.")
        logger.info(
            "Compute started: evaluating %d columns.", len(cols)
        )
        # Compute metrics per column
        rows = []
        for c in cols:
            s = self.df[c].dropna()
            if s.empty:
                # Empty after NaN drop -> fill with NaNs
                rows.append(
                    {
                        "Column": c,
                        "Mean": np.nan,
                        "Median": np.nan,
                        "Mode": np.nan,
                        "Variance": np.nan,
                        "StdDev": np.nan,
                        "Count": 0,
                    }
                )
                continue
            # Determine mode robustly (if multiple modes: take the first)
            mode_val = s.mode()
            mode_val = mode_val.iloc[0] if not mode_val.empty else np.nan
            rows.append(
                {
                    "Column": c,
                    "Mean": s.mean(),
                    "Median": s.median(),
                    "Mode": mode_val,
                    "Variance": s.var(ddof=1),
                    "StdDev": s.std(ddof=1),
                    "Count": s.size,
                }
            )
        stats_df = pd.DataFrame(rows).set_index("Column")
        logger.info(
            "Compute finished: result shape=%s", tuple(stats_df.shape)
        )
        return stats_df
    #------------------------------ Summary ------------------------------------
    def summary(self, floatfmt: str = ".3f") -> None:
        '''
        Print a formatted overview of the metrics to the console.

        Parameters:
        - floatfmt: Format for floating-point numbers, e.g., ".2f"
        '''
        logger.info("Summary requested: floatfmt=%s", floatfmt)
        stats_df = self.compute()
        print("\n=== Descriptive statistics ===")
        with pd.option_context(
            "display.max_rows", None,
            "display.max_columns", None,
            "display.width", 80,
            "display.float_format", lambda v: f"{v:{floatfmt}}",
        ):
            print(stats_df)
        print("================================\n")
        logger.info("Summary printed.")
    #-------------------------------- CSV export --------------------------------
    def to_csv(self, save_way: str | None = None, index: bool = False) -> None:
        '''
        Save the cleaned DataFrame as CSV.

        Parameters:
        - save_way: Target file including name (default: descriptive_stats.csv).
        - index: Save index as well.
        '''
        if save_way is None:
            save_way = os.path.join(self.save_way, "descriptive_stats.csv")
        logger.info("to_csv started: path=%s, index=%s", save_way, index)
        stats_df = self.compute()
        stats_df.to_csv(save_way, index=index)
        logger.info("CSV saved to: %s", save_way)
