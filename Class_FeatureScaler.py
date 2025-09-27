#------------------------- Import of libraries ---------------------------------
import logging
import os
import pandas as pd
import numpy as np
from typing import Iterable, Literal
from sklearn.preprocessing import StandardScaler, MinMaxScaler, RobustScaler
from sklearn.model_selection import train_test_split as sk_split
#--------------------------- Logging setup -------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)
#--------------------------- Path constants ------------------------------------
SAVE_WAY = "Store_Data"
CLEAN_DF_WAY = "Store_Data/cleaned_dataset.csv"
#------------------------- Class: FeatureScaler --------------------------------
class FeatureScaler:
    '''
    Encapsulates leak-safe scaling of numerical variables for
    modeling pipelines.

    Key points:
    - Fit is performed exclusively on training data (no data leakage).
    - Test/validation data are transformed with the same parameters.
    - Only numerical columns are scaled (automatically or manually).
    - Optional: also scale the target column (target_col), e.g., for regression.
    '''
    def __init__(
        self,
        scaler_type: Literal["standard", "minmax", "robust"] = "standard",
        feature_cols: Iterable[str] | None = None,
        target_col: str | None = None,
        scale_target: bool = False,
    ) -> None:
        '''
        Initialize the scaler.

        Parameters:
        - scaler_type: "standard" | "minmax" | "robust"
        - feature_cols: explicit feature columns (optional)
        - target_col: name of the target column (optional)
        - scale_target: also scale the target column
        '''
        self.scaler_type = scaler_type
        self.feature_cols = list(feature_cols) if feature_cols else None
        self.target_col = target_col
        self.scale_target = bool(scale_target)
        self._scaler_X = self._make_scaler(kind=self.scaler_type)
        self._scaler_y = (
            self._make_scaler(kind=self.scaler_type)
            if scale_target else None
        ) 
        self._fitted = False
        self._cols_: list[str] | None = None
        logger.info(
            "FeatureScaler init: scaler_type=%s, scale_target=%s, "
            "target_col=%s, feature_cols=%s",
            self.scaler_type, self.scale_target,
            self.target_col, (
                None if self.feature_cols is None
                else list(self.feature_cols)
            ),
        )
    #----------------------- Scaler construction --------------------------------
    @staticmethod
    def _make_scaler(
        kind: str = "standard",
    ) -> StandardScaler | MinMaxScaler | RobustScaler:
        '''
        Construct the requested scaler type.

        Parameters:
        - kind: "standard" | "minmax" | "robust"

        Returns:
        - Instance of the appropriate scaler.
        '''
        if kind == "standard":
            return StandardScaler()
        if kind == "minmax":
            return MinMaxScaler()
        if kind == "robust":
            return RobustScaler()
        # Fallback
        logger.warning(
            "Unknown scaler '%s' → using StandardScaler.", kind
        )
        return StandardScaler()
    #----------------------- Determine feature columns --------------------------
    def _resolve_feature_cols(self, df: pd.DataFrame) -> list[str]:
        '''
        Determine the feature columns to be scaled.

        Rules:
        - If feature_cols is set: use intersection with df.columns.
        - Else: all numeric columns; remove target_col.

        Raises
        ------
        ValueError
            If no suitable columns were found.

        Returns
        -------
        list[str]
            List of feature columns to scale.
        '''
        if self.feature_cols:
            cols = [c for c in self.feature_cols if c in df.columns]
        else:
            cols = df.select_dtypes(include=[np.number]).columns.tolist()
            if self.target_col and self.target_col in cols:
                cols.remove(self.target_col)
        if not cols:
            raise ValueError("No suitable feature columns found.")
        logger.info("Feature columns to scale: %s", cols)
        return cols
    #----------------------- Fit on training data --------------------------------
    def fit(self, df_train: pd.DataFrame) -> None:
        '''
        Fit the internal scalers exclusively on training data.

        Parameters
        ----------
        df_train : pd.DataFrame
            Training data (non-empty) from which scaling parameters
            are derived.

        Raises
        ------
        ValueError
            If df_train is empty.
        '''
        if df_train.empty:
            raise ValueError("df_train is empty.")
        self._cols_ = self._resolve_feature_cols(df_train)
        self._scaler_X.fit(df_train[self._cols_])
        logger.info("Scaler(X) fitted on columns: %s", self._cols_)
        if self.scale_target and self.target_col:
            y = df_train[[self.target_col]].to_numpy()
            self._scaler_y.fit(y)
            logger.info("Scaler(y) fitted on: %s", self.target_col)
        self._fitted = True
        logger.info("Fit completed. Fitted=%s", self._fitted)

    #----------------------- Transform a DataFrame ------------------------------
    def transform(self, df: pd.DataFrame) -> pd.DataFrame:
        '''
        Transform a DataFrame using previously learned parameters.

        Parameters
        ----------
        df : pd.DataFrame
            Any DataFrame (train/test/val) to be scaled.

        Returns
        -------
        pd.DataFrame
            Copy of df with scaled feature columns and, optionally,
            scaled target column.

        Raises
        ------
        RuntimeError
            If fit has not been called before the transformation.
        ValueError
            If df is empty.
        '''
        if not self._fitted or self._cols_ is None:
            raise RuntimeError("Please call fit(train_df) first.")
        if df.empty:
            raise ValueError("Input DataFrame is empty.")
        logger.info("Transform starting: shape=%s", df.shape)
        out = df.copy()
        out[self._cols_] = self._scaler_X.transform(out[self._cols_])
        # Transform exactly the columns determined during fit
        if self.scale_target and self.target_col and self.target_col in out:
            y = out[[self.target_col]].to_numpy()
            out[self.target_col] = self._scaler_y.transform(y).ravel()
        logger.info("Transform finished: shape=%s", out.shape)
        return out
    #----------------------- Fit + transform (train) ----------------------------
    def fit_transform(self, df_train: pd.DataFrame) -> pd.DataFrame:
        '''
        Combine fit(df_train) and transform(df_train).

        Parameters
        ----------
        df_train : pd.DataFrame
            Training data.

        Returns
        -------
        pd.DataFrame
            Scaled training DataFrame.
        '''
        logger.info("fit_transform starting.")
        self.fit(df_train)
        out = self.transform(df_train)
        logger.info("fit_transform finished.")
        return out
    #----------------------- Transform train & test -----------------------------
    def transform_train_test(
        self,
        df_train: pd.DataFrame,
        df_test: pd.DataFrame,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        '''
        Fit on df_train and transform df_train as well as df_test.

        Parameters
        ----------
        df_train : pd.DataFrame
            Training data.
        df_test : pd.DataFrame
            Test data.

        Returns
        -------
        (pd.DataFrame, pd.DataFrame)
            Tuple of (train_scaled, test_scaled).
        '''
        logger.info(
            "transform_train_test starting. train=%s, test=%s",
            df_train.shape, df_test.shape,
        )
        train_scaled = self.fit_transform(df_train)
        test_scaled = self.transform(df_test)
        logger.info(
            "transform_train_test finished. "
            "train_scaled=%s, test_scaled=%s",
            train_scaled.shape, test_scaled.shape,
        )
        return train_scaled, test_scaled
    #----------------------- Train/test split + scaling -------------------------
    def train_test_split(
        self,
        df: pd.DataFrame,
        test_size: float = 0.2,
        random_state: int = 42,
        shuffle: bool = True,
    ) -> tuple[pd.DataFrame, pd.DataFrame]:
        '''
        Perform a train/test split and scale both parts
        in a leak-safe way (fit only on train).

        Parameters
        ----------
        df : pd.DataFrame
            Full dataset (non-empty).
        test_size : float, optional
            Share of the test set (0 < test_size < 1). Default: 0.2.
        random_state : int, optional
            Random seed for reproducibility. Default: 42.
        shuffle : bool, optional
            Shuffle before splitting? Default: True.

        Returns
        -------
        (pd.DataFrame, pd.DataFrame)
            Tuple of (train_scaled, test_scaled).

        Raises
        ------
        ValueError
            If df is empty or test_size is outside (0, 1).
        '''
        if df.empty:
            raise ValueError("Input DataFrame is empty.")
        if not (0 < test_size < 1):
            raise ValueError("test_size must be between 0 and 1.")
        logger.info(
            "train_test_split starting. df=%s, test_size=%.2f, shuffle=%s, "
            "random_state=%d",
            df.shape, test_size, shuffle, random_state,
        )
        df_train, df_test = sk_split(
            df,
            test_size=test_size,
            random_state=random_state,
            shuffle=shuffle,
        )
        logger.info(
            "Data split. train=%s, test=%s",
            df_train.shape, df_test.shape,
        )
        return self.transform_train_test(df_train, df_test)
