#----------------------- Import of libraries -----------------------------------
import logging
import json
import os
import pandas as pd
import numpy as np
from sklearn.preprocessing import StandardScaler
from typing import Any
#------------------------- Logging setup ---------------------------------------
# Simple, modular logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)
#------------------------- Constant paths --------------------------------------
WAY = "Data_boston_housing/housing.csv"
SAVE_WAY = "Store_Data"
#------------------- Class: load and prepare data ------------------------------
class DataLoadAndPrepare:
    '''
    Load a CSV, clean it, and transform it reproducibly.

    Steps:
    1) Handle missing values (dropna / imputation)
    2) Remove duplicates
    3) Boston defaults: RAD→category, CHAS→int, CRIM_log
    4) Determine column types (num/cat + low-cardinality int→cat)
    5) Outlier handling (IQR/Winsor/none)
    6) One-hot encoding
    7) Scale numerical features (optionally exclude target)

    Additions:
    - Path and parameter validation
    - External scaler can be injected (train/test consistency)
    - Export process information as JSON
    - Transform new data via stored schema
    '''
    def __init__(
        self,
        file_way: str = WAY,
        save_way: str = SAVE_WAY,
        target_col: str | None = "MEDV",
        dropna_mode: str = "none",
        dropna_subset: list[str] | None = None,
        remove_duplicates: bool = True,
        outlier_method: str = "iqr",
        iqr_k: float = 1.5,
        winsor_limits: tuple[float, float] = (0.01, 0.01),
        encode_categoricals: bool = True,
        low_cardinality_threshold: int = 12,
        scale_numeric: bool = True,
        scale_target: bool = False,
        force_boston_defaults: bool = True,
        log_crim: bool = True,
        scaler: Any | None = None,
        categoricals_manual: list[str] | None = None
    ):
        '''
        Initialize the class with parameters for cleaning/transforming.

        Parameters:
        - file_way: Path to the input CSV.
        - save_way: Directory for outputs/artifacts.
        - target_col: Name of the target column or None.
        - dropna_mode: "none" | "all" | "subset" | "impute_median".
        - dropna_subset: Column list for dropna(subset=...).
        - remove_duplicates: Enable duplicate removal.
        - outlier_method: "none" | "iqr" | "winsor".
        - iqr_k: Factor for IQR bounds (typically 1.5).
        - winsor_limits: (lower quantile, upper quantile).
        - encode_categoricals: Enable one-hot encoding.
        - low_cardinality_threshold: Threshold for few unique values.
        - scale_numeric: Scale numerical features.
        - scale_target: Also scale the target column.
        - force_boston_defaults: Boston-specific type adjustments.
        - log_crim: Create additional feature "CRIM_log".
        - scaler: Predefined scaler (for train/test consistency).
        - categoricals_manual: Columns to treat as categorical
            manually.

        Raises:
            ValueError: On invalid parameterization.
        '''
        #--------------------- Attributes --------------------------------------
        self.file_way = file_way
        self.save_way = save_way
        self.df: pd.DataFrame | None = None
        self.target_col = target_col
        self.dropna_mode = dropna_mode
        self.dropna_subset = dropna_subset
        self.remove_duplicates = remove_duplicates
        self.outlier_method = outlier_method
        self.iqr_k = iqr_k
        self.winsor_limits = winsor_limits
        self.encode_categoricals = encode_categoricals
        self.low_cardinality_threshold = low_cardinality_threshold
        self.scale_numeric = scale_numeric
        self.scale_target = scale_target
        self.force_boston_defaults = force_boston_defaults
        self.log_crim = log_crim
        self.scaler = scaler or StandardScaler()
        self._info_: dict[str, Any] = {}
        self.feature_spec: dict[str, Any] = {
            "columns_after_transform": [],
            "scaled_columns": [],
            "target_col": target_col,
            "one_hot_encoded_cols": [],
            "dropna_mode": dropna_mode,
            "outlier_method": outlier_method,
            "low_cardinality_threshold": self.low_cardinality_threshold,
        }
        self.categoricals_manual = (categoricals_manual or []).copy()
        self._validate_params()
    #------------------------- Validations -------------------------------------
    def _validate_params(self) -> None:
        '''
        Check value ranges and logical consistency of parameters.

        Raises:
            ValueError: For unsupported modes or bounds.
        '''
        if self.dropna_mode not in {"none", "all", "subset", "impute_median"}:
            raise ValueError(
                "dropna_mode must be one of {'none','all','subset','impute_median'}"
            )
        if self.outlier_method not in {"none", "iqr", "winsor"}:
            raise ValueError("outlier_method must be one of {'none','iqr','winsor'}")
        lo, hi = self.winsor_limits
        if not (0.0 <= lo <= 0.5 and 0.0 <= hi <= 0.5):
            raise ValueError("winsor_limits must be within [0.0, 0.5].")
        if self.dropna_mode == "subset" and not self.dropna_subset:
            raise ValueError("dropna_mode='subset' requires dropna_subset.")
    #--------------------- Load data -------------------------------------------
    def load_data(self):
        '''
        Read the CSV at ``self.file_way`` and store it in ``self.df``.

        Returns:
            pd.DataFrame: Loaded DataFrame.

        Raises:
            FileNotFoundError: If the path does not exist.
        '''
        if not os.path.exists(self.file_way):
            raise FileNotFoundError(
                f"File not found: {self.file_way}. "
                "Please check the path."
            )
        logger.info("Loading data from: %s", self.file_way)
        self.df = pd.read_csv(self.file_way)
        logger.info("Data loaded: shape=%s", self.df.shape)
        return self.df
    #--------------------- Clean data ------------------------------------------
    def clean_data(self):
        '''
        Execute the configured cleaning and transform steps.

        Returns:
            pd.DataFrame: Cleaned and transformed DataFrame.

        Raises:
            ValueError: If no data has been loaded.
        '''
        if self.df is None:
            raise ValueError(
                "DataFrame is empty. Please call load_data() first."
            )
        df = self.df.copy()
        self._info_.clear()
        #------------------------ 1) Missing values ----------------------------
        df = self._handle_missing(df)
        #------------------------- 2) Duplicates -------------------------------
        if self.remove_duplicates:
            before = len(df)
            df = df.drop_duplicates()
            self._info_["duplicates_removed"] = before - len(df)
        #------------------------- 3) Boston defaults --------------------------
        if self.force_boston_defaults:
            df = self._apply_boston_defaults(df)
        #-------------------------- 4) Column types ----------------------------
        num_cols, cat_cols = self._split_columns(df)
        #-------------------------- 5) Outlier handling ------------------------
        df = self._handle_outliers(df, num_cols)
        #-------------------------- 6) One-hot encoding ------------------------
        if self.encode_categoricals and cat_cols:
            df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
            self._info_["encoded_columns"] = cat_cols
            self.feature_spec["one_hot_encoded_cols"] = cat_cols
        #-------------------------- 7) Scaling ---------------------------------
        if self.scale_numeric:
            df = self._scale(df)
        #--------------------- Finalization ------------------------------------
        self._info_["rows_after"] = len(df)
        self.feature_spec["columns_after_transform"] = df.columns.tolist()
        logger.info("clean_data() finished. Final shape: %s", df.shape)
        self.df = df
        return self.df
    #---------------------------- Helper functions -----------------------------
    def _handle_missing(self, df: pd.DataFrame) -> pd.DataFrame:
        '''
        Handle missing values according to ``self.dropna_mode``.

        Supported:
        - "all": Drop all rows with any NaN.
        - "subset": Drop rows with NaN in ``dropna_subset``.
        - "impute_median": Median imputation for numeric columns.
        - "none": No handling.

        Returns:
            pd.DataFrame: DataFrame after NaN handling.
        '''
        if self.dropna_mode == "all":
            before = len(df)
            df = df.dropna()
            self._info_["rows_dropped_na_all"] = before - len(df)
        elif self.dropna_mode == "subset":
            before = len(df)
            df = df.dropna(subset=self.dropna_subset)
            self._info_["rows_dropped_na_subset"] = before - len(df)
        elif self.dropna_mode == "impute_median":
            num_cols = df.select_dtypes(include=[np.number]).columns
            na_before = int(df[num_cols].isna().sum().sum())
            med = df[num_cols].median()
            df[num_cols] = df[num_cols].fillna(med)
            self._info_["num_na_imputed_median"] = na_before
        return df
    def _apply_boston_defaults(self, df: pd.DataFrame) -> pd.DataFrame:
        '''
        Apply Boston-specific type and feature adjustments.

        - "CHAS" → int
        - "RAD" → category (for low cardinality)
        - optional "CRIM_log" = log1p("CRIM")

        Returns:
            pd.DataFrame: Adjusted DataFrame.
        '''
        if "CHAS" in df.columns:
            df["CHAS"] = df["CHAS"].astype("int64")
        if "RAD" in df.columns:
            is_num = pd.api.types.is_numeric_dtype(df["RAD"])
            few = df["RAD"].nunique(dropna=True) <= self.low_cardinality_threshold
            if is_num and few:
                df["RAD"] = df["RAD"].astype("category")
        if self.log_crim and "CRIM" in df.columns:
            df["CRIM_log"] = np.log1p(df["CRIM"])
        return df
    def _split_columns(
        self, df: pd.DataFrame
    ) -> tuple[list[str], list[str]]:
        '''
        Split numerical and categorical columns.

        Integer columns with low cardinality are treated as categorical.
        Manual specifications in ``self.categoricals_manual`` are
        respected.

        Returns:
            tuple[list[str], list[str]]: (num_cols, cat_cols)
        '''
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cat_cols = df.select_dtypes(
            include=["object", "category"]
        ).columns.tolist()
        # Move low-cardinality ints
        for c in num_cols.copy():
            if c == self.target_col:
                continue
            if (
                pd.api.types.is_integer_dtype(df[c])
                and df[c].nunique(dropna=True)
                <= self.low_cardinality_threshold
            ):
                cat_cols.append(c)
                num_cols.remove(c)
        for c in self.categoricals_manual:
            if c in df.columns and c not in cat_cols:
                if c in num_cols:
                    num_cols.remove(c)
                cat_cols.append(c)
        return num_cols, cat_cols
    def _handle_outliers(
        self, df: pd.DataFrame, num_cols: list[str]
    ) -> pd.DataFrame:
        '''
        Handle outliers according to ``self.outlier_method``.

        Methods:
            - "none": No handling.
            - "iqr": Remove rows outside [Q1-k*IQR, Q3+k*IQR].
            - "winsor": Clip values to quantile bounds.

        Parameters:
            df: Input DataFrame.
            num_cols: List of numerical columns.

        Returns:
            pd.DataFrame: DataFrame after outlier handling.
        '''
        if self.outlier_method == "none":
            return df
        cols = [c for c in num_cols if c != self.target_col]
        if not cols:
            return df
        if self.outlier_method == "iqr":
            before = len(df)
            mask = pd.Series(True, index=df.index)
            q = df[cols].quantile([0.25, 0.75])
            q1, q3 = q.loc[0.25], q.loc[0.75]
            iqr = q3 - q1
            lower = q1 - self.iqr_k * iqr
            upper = q3 + self.iqr_k * iqr
            mask = pd.Series(True, index=df.index)
            for c in cols:
                mask &= df[c].between(lower[c], upper[c])
            df = df[mask].copy()
            self._info_["rows_dropped_outliers_iqr"] = before - len(df)
            return df
        # winsor
        bounds: dict[str, tuple[float, float]] = {}
        lo_q, hi_q = self.winsor_limits
        lo = df[cols].quantile(lo_q)
        hi = df[cols].quantile(1 - hi_q)
        for c in cols:
            bounds[c] = (float(lo[c]), float(hi[c]))
            df[c] = df[c].clip(lower=lo[c], upper=hi[c])
        self._info_["winsor_bounds"] = bounds
        return df
    def _scale(self, df: pd.DataFrame) -> pd.DataFrame:
        '''
        Scale numerical columns with ``self.scaler``.

        The actually scaled columns are stored in
        ``self.feature_spec["scaled_columns"]``.
        '''
        num_cols = df.select_dtypes(include=[np.number]).columns.tolist()
        cols_to_scale = num_cols.copy()
        if (
            self.target_col
            and not self.scale_target
            and self.target_col in cols_to_scale
        ):
            cols_to_scale.remove(self.target_col)
        if not cols_to_scale:
            return df
        df[cols_to_scale] = self.scaler.fit_transform(df[cols_to_scale])
        self._info_["scaled_columns"] = cols_to_scale
        self.feature_spec["scaled_columns"] = cols_to_scale
        logger.info("Scaling: %d columns", len(cols_to_scale))
        return df
    #------------------------------ Summary ------------------------------------
    def summary(self, pretty: bool = True) -> dict[str, Any]:
        '''
        Return key figures/info from the most recent processing steps.

        Parameters:
            pretty: If True, also print a formatted summary to stdout.

        Returns:
            dict[str, Any]: Summary of the processing.
        '''
        if pretty:
            print("\n=== Data cleaning summary ===")
            for k, v in self._info_.items():
                print(f"{k:<25}: {v}")
            print("=================================\n")
        logger.info("Summary: %s", self._info_)
        return self._info_
    #--------------------- Save CSV --------------------------------------------
    def to_csv(self, save_way: str | None = None, index: bool = False) -> None:
        '''
        Save the cleaned DataFrame as CSV.

        Parameters:
        - save_way: Target file including name (default: cleaned_dataset.csv).
        - index: Save index as well.

        Raises:
            ValueError: If no DataFrame is present yet.
        '''
        if self.df is None:
            raise ValueError(
                "DataFrame is empty. Please call load_data() and "
                "clean_data() first."
            )
        if save_way is None:
            os.makedirs(self.save_way, exist_ok=True)
            save_way = os.path.join(self.save_way, "cleaned_dataset.csv")
        self.df.to_csv(save_way, index=index)
        logger.info("CSV saved to: %s (index=%s)", save_way, index)
    #----------------------- Export info (JSON) ---------------------------------
    def to_info_json(self, path: str | None = None) -> str:
        '''
        Save the process information (``self._info_``) as JSON.

        Parameters:
            path: Target path of the JSON file.

        Returns:
            str: Actual save path.
        '''
        os.makedirs(self.save_way, exist_ok=True)
        if path is None:
            path = os.path.join(self.save_way, "cleaning_info.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self._info_, f, ensure_ascii=False, indent=2)
        print(f"Info JSON saved to: {path}")
        return path
    #----------------------- Persist feature schema ----------------------------
    def to_feature_spec_json(self, path: str | None = None) -> str:
        '''
        Save the feature schema of the last transformation.

        Includes, among other things, the column list after transform,
        scaled columns, target column name, and encoded categories.

        Parameters:
            path: Target path of the JSON file.

        Returns:
            str: Actual save path.
        '''
        os.makedirs(self.save_way, exist_ok=True)
        if path is None:
            path = os.path.join(self.save_way, "feature_spec.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.feature_spec, f, ensure_ascii=False, indent=2)
        print(f"Feature spec saved to: {path}")
        return path
    #-------------------------- Transform new data ------------------------------
    def transform_new(self, df_new: pd.DataFrame) -> pd.DataFrame:
        '''
        Steps:
        1) Optionally apply Boston defaults.
        2) Dummy-encode categories identically.
        3) Map columns to target schema (fill missing, drop surplus).
        4) Scale using the already fitted ``self.scaler``.

        Parameters:
            df_new: New DataFrame to transform.

        Returns:
            pd.DataFrame: Schema-compatible, scaled DataFrame.

        Raises:
            RuntimeError: If no feature schema exists yet.
        '''
        if not self.feature_spec["columns_after_transform"]:
            raise RuntimeError(
                "feature_spec is empty. Please run clean_data() first."
            )
        df = df_new.copy()
        # Optionally apply the same type tweaks
        if self.force_boston_defaults:
            df = self._apply_boston_defaults(df)
        # Split column sets again to produce identical dummies
        _, cat_cols = self._split_columns(df)
        if self.encode_categoricals and cat_cols:
            df = pd.get_dummies(df, columns=cat_cols, drop_first=True)
        # Map to target column space
        wanted = self.feature_spec["columns_after_transform"]
        for c in wanted:
            if c not in df.columns:
                df[c] = 0
        # Drop surplus columns
        df = df[wanted].copy()
        # Scale using persisted parameters
        scaled_cols = self.feature_spec.get("scaled_columns", [])
        if scaled_cols:
            df[scaled_cols] = self.scaler.transform(df[scaled_cols])
        return df
