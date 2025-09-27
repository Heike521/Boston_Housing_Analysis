#------------------------- Import of libraries ---------------------------------
import logging
import os
import pandas as pd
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
SAVE_WAY = "Store_Data"
CLEAN_DF_WAY = "Store_Data/cleaned_dataset.csv"
#---------------------- Correlation analysis class -----------------------------
class CorrelationAnalyzer:
    '''
    Correlation between features and the target variable (target_col).

    Procedure:
    - Test normality per variable (Shapiro for small n, otherwise
        D'Agostino).
    - If (approximately) normal: Pearson, otherwise Spearman (or enforced
        via parameter).
    - Verbal strength, significance, and optional p-value correction.
    '''
    def __init__(
        self,
        df: pd.DataFrame,
        target_col: str,
        alpha: float = 0.05,
        use_shapiro_small_n: bool = True,
        save_way: str | None = None,
        features: Iterable[str] | None = None,
        method_override: Literal["auto", "pearson", "spearman"] = "auto",
        p_adjust: Literal["none", "bonferroni", "holm"] = "none",
    ) -> None:
        '''
        Initialize the analysis.

        Parameters:
        - df: Input data (cleaned; numeric columns present).
        - target_col: Name of the target column (must be numeric).
        - alpha: Significance level.
        - use_shapiro_small_n: Use Shapiro for n < 20, else D'Agostino.
        - save_way: Default path for exports (CSV).
        - features: Explicit feature list.
        - method_override: "auto", "pearson", or "spearman".
        - p_adjust: Multiple-testing correction: "none", "bonferroni", "holm".
        
        Raises:
            ValueError: target_col missing.
            TypeError: target_col is not numeric.
        '''
        self.df = df.copy()
        self.target_col = target_col
        self.alpha = float(alpha)
        self.use_shapiro_small_n = bool(use_shapiro_small_n)
        self.save_way = save_way
        self.features = list(features) if features is not None else None
        self.method_override = method_override
        self.p_adjust = p_adjust
        if self.target_col not in self.df.columns:
            raise ValueError("target_col not found in the DataFrame.")
        if not np.issubdtype(self.df[self.target_col].dtype, np.number):
            raise TypeError("target_col must be numeric.")
        self._results_df: pd.DataFrame | None = None
        logger.info(
            "CorrelationAnalyzer init: target=%s, alpha=%.3f, override=%s, "
            "p_adjust=%s",
            self.target_col, self.alpha, self.method_override, self.p_adjust,
        )
    #---------------------- Normality check ------------------------------------
    def _is_normal(self, s: pd.Series) -> tuple[bool, float, str]:
        '''
        Test normality of "s" (NaNs removed).

        Returns:
        - tuple[bool, float, str]: (is_normal, p_value, test_name).
        '''
        x = s.dropna().to_numpy()
        n = x.size
        if n < 8:
            logger.info("Normality test: n<8, heuristically non-normal.")
            return (False, np.nan, "n<8 (heuristic)")
        if self.use_shapiro_small_n and n < 20:
            stat, p = stats.shapiro(x)
            logger.info("Normality test: Shapiro–Wilk (n=%d).", n)
            return (p >= self.alpha, float(p), "shapiro")
        stat, p = stats.normaltest(x)
        logger.info("Normality test: D'Agostino (n=%d).", n)
        return (p >= self.alpha, float(p), "dagostino")
    #---------------------- Correlation for one pair ---------------------------
    def _corr_one(self, x: pd.Series, y: pd.Series) -> dict[str, Any]:
        '''
        Correlation between ``x`` and ``y`` with normality test and
        automatic method selection (Pearson/Spearman).

        Returns:
            dict[str, Any]: Metrics incl. r, p, method, strength,
            significance, and normality test results.
        '''
        # Remove pairwise NaNs (keep rows where both values are present)
        mask = x.notna() & y.notna()
        x = x[mask]
        y = y[mask]
        # Guard constant columns (variance = 0 → no correlation possible)
        if x.nunique(dropna=True) < 2 or y.nunique(dropna=True) < 2:
            return {
                "n": int(len(x)),
                "method": "n/a",
                "corr": np.nan,
                "p_value": np.nan,
                "x_normal": False,
                "y_normal": False,
                "x_norm_p": np.nan,
                "y_norm_p": np.nan,
                "x_norm_test": "n/a",
                "y_norm_test": "n/a",
                "signifikant": False,
                "stärke": "not determinable",
                "interpretation": "Constant variable — no correlation.",
            }
        # Normality per variable (drives method choice)
        x_norm, x_p, x_test = self._is_normal(x)
        y_norm, y_p, y_test = self._is_normal(y)
        # Choose method:
        if self.method_override == "pearson":
            corr, p = stats.pearsonr(x, y)
            method = "pearson (override)"
        elif self.method_override == "spearman":
            corr, p = stats.spearmanr(x, y)
            method = "spearman (override)"
        else:
            if x_norm and y_norm:
                corr, p = stats.pearsonr(x, y)
                method = "pearson"
            else:
                corr, p = stats.spearmanr(x, y)
                method = "spearman"
        corr = float(corr)
        p = float(p)
        signif = p < self.alpha
        strength = self._interpret_strength(abs(corr))
        direction = "positive" if corr >= 0 else "negative"
        logger.info(
            "Correlation (%s): n=%d, r=%.4f, p=%.4g, signif=%s, "
            "x_norm=%s (%s, p=%.4g), y_norm=%s (%s, p=%.4g)",
            method, len(x), corr, p, signif,
            x_norm, x_test, (np.nan if np.isnan(x_p) else x_p),
            y_norm, y_test, (np.nan if np.isnan(y_p) else y_p),
        )
        interp = (
            f"{strength}, {direction}. "
            f"{'Significant' if signif else 'Not significant'} "
            f"(p={p:.3g}). Method: {method}."
        )
        return {
            "n": int(len(x)),
            "method": method,
            "corr": corr,
            "p_value": p,
            "x_normal": bool(x_norm),
            "y_normal": bool(y_norm),
            "x_norm_p": x_p,
            "y_norm_p": y_p,
            "x_norm_test": x_test,
            "y_norm_test": y_test,
            "signifikant": signif,
            "stärke": strength,
            "interpretation": interp,
        }
    #---------------------- Verbal strength ------------------------------------
    @staticmethod
    def _interpret_strength(a: float) -> str:
        '''
        Map |r| to a verbal strength category (textbook scheme).
        '''
        if a < 0.10:
            return "very weak"
        if a < 0.30:
            return "weak"
        if a < 0.50:
            return "moderate"
        if a < 0.70:
            return "strong"
        return "very strong"
    #---------------------- p-value corrections --------------------------------
    def _adjust_pvalues(self, pvals: np.ndarray) -> tuple[np.ndarray, str]:
        '''
        Apply multiple-testing correction to p-values.

        Supported:
            - "none": No correction.
            - "bonferroni": Multiply by m, cap at 1.0.
            - "holm": Holm step-down (monotonized).

        Returns:
            tuple[np.ndarray, str]: (adjusted_p, method_label).
        '''
        if self.p_adjust == "none":
            return pvals, "none"
        m = pvals.size
        if m == 0:
            return pvals, self.p_adjust
        if self.p_adjust == "bonferroni":
            adj = np.minimum(pvals * m, 1.0)
            return adj, "bonferroni"
        if self.p_adjust == "holm":
            # Holm step-down
            order = np.argsort(pvals)
            ranked = pvals[order]
            adj = np.empty_like(ranked)
            for i, pv in enumerate(ranked, start=1):
                adj[i - 1] = (m - i + 1) * pv
            # step-down monotonicity
            for i in range(1, m):
                adj[i] = max(adj[i], adj[i - 1])
            adj = np.minimum(adj, 1.0)
            out = np.empty_like(adj)
            out[order] = adj
            return out, "holm"
        # Fallback
        return pvals, "none"
    #---------------------- Overall evaluation ---------------------------------
    def compute(self) -> pd.DataFrame:
        '''
        Compute correlations of the target column with numeric features
        (excluding target_col) and sort by |r| descending.

        Returns:
            pd.DataFrame: All correlations incl. p-value correction.
        '''
        if self.df.empty:
            raise ValueError("DataFrame is empty.")
        # Determine numeric columns
        num_cols = self.df.select_dtypes(include=[np.number]).columns.tolist()
        if self.target_col not in num_cols:
            raise TypeError("target_col is not numeric.")
        if self.features is None:
            features = [c for c in num_cols if c != self.target_col]
        else:
            features = [c for c in self.features
                        if c != self.target_col and c in self.df.columns]
        if not features:
            raise ValueError("No numeric features found.")
        logger.info(
            "Compute started: target=%s, #features=%d",
            self.target_col, len(features),
        )
        # Collect results
        rows = []
        y = self.df[self.target_col]
        for c in features:
            res = self._corr_one(self.df[c], y)
            rows.append({"feature": c, "target": self.target_col, **res})
        res_df = pd.DataFrame(rows)
        # Robustness for potentially missing columns (should exist)
        if "corr" not in res_df.columns:
            res_df["corr"] = np.nan
        res_df["abs_corr"] = pd.to_numeric(
            res_df["corr"], errors="coerce"
        ).abs()
        if "p_value" not in res_df.columns:
            res_df["p_value"] = np.nan
        pvals = pd.to_numeric(res_df["p_value"], errors="coerce"
                                ).to_numpy(dtype=float)
        adj_p, adj_label = self._adjust_pvalues(pvals)
        res_df["p_value_adj"] = adj_p
        res_df["signifikant_adj"] = res_df["p_value_adj"] < self.alpha
        res_df["p_adjust_method"] = adj_label
        sort_key = res_df["abs_corr"].fillna(-np.inf)
        res_df = (
            res_df.assign(_sort=sort_key)
                    .sort_values("_sort", ascending=False)
                    .drop(columns="_sort")
                    .reset_index(drop=True)
        )
        self._results_df = res_df
        logger.info("Compute finished. Results stored in self._results_df.")
        return res_df
    #------------------------------ Summary ------------------------------------
    def summary(self, top_k: int = 10, floatfmt: str = ".3f") -> None:
        '''
        Print a compact overview of the top correlations.
        
        Parameters:
            - top_k: Number of top rows to display.
            - floatfmt: Format for floating-point numbers (e.g., ".2f").
        '''
        logger.info("Summary requested: top_k=%d, floatfmt=%s",
                    top_k, floatfmt)
        res = self.compute()
        show = res.head(top_k).copy()
        cols = [
            "feature", "method", "corr", "p_value", "p_value_adj",
            "stärke", "signifikant", "signifikant_adj",
            "x_normal", "y_normal",
        ]
        print("\n=== Correlation analysis ===")
        with pd.option_context(
            "display.max_rows", None,
            "display.max_columns", None,
            "display.width", 80,
            "display.float_format", lambda v: f"{v:{floatfmt}}",
        ):
            safe_cols = [c for c in cols if c in show.columns]
            print(show[safe_cols])
        padj = (
            res["p_adjust_method"].iloc[0]
            if "p_adjust_method" in res.columns and not res.empty
            else "none"
        )
        print(
            f"Note: Pearson for ~normal distribution, otherwise Spearman. "
            f"p-correction: {padj}"
        )
        print("================================\n")
        logger.info("Summary printed.")
    #---------------------- CSV export -----------------------------------------
    def to_csv(self, save_way: str | None = None, index: bool = False) -> None:
        '''
        Save the results DataFrame as CSV.

        Parameters:
        - save_way: Target file including name (default: correlation_results.csv).
        - index: Save index as well.
        '''
        if self._results_df is None:
            self.compute()
        if save_way is None:
            save_way = os.path.join(SAVE_WAY, "correlation_results.csv")
        out_path = save_way or self.save_way
        self._results_df.to_csv(out_path, index=index)
        logger.info("CSV saved to: %s (index=%s)", out_path, index)
