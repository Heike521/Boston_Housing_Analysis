#----------------------- Import of libraries -----------------------------------
import logging
import pandas as pd
import os
from sklearn.model_selection import train_test_split
import torch
#------------------------- Logging setup ---------------------------------------
# Simple, modular logging setup
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)
#------------------------- Path constants --------------------------------------
SAVE_WAY = "Store_Data"
CLEAN_DF_WAY = "Store_Data/cleaned_dataset.csv"
#------------------- Class: Load data and prepare ------------------------------
class DataSetTrainAndTest:
    '''
    Split the provided DataFrame into train/test subsets and persist the
    partitions for different models (MLR, KNN, DTM, NNM) to disk.

    Expected data
    -------------
    - DataFrame with target column "MEDV".
    - Additionally for MLR the columns "LSTAT", "RM", "DIS".
    - For KNN/DTM/NNM all feature columns except "MEDV" are used.
    '''
    def __init__(self, df: pd.DataFrame) -> None:
        '''
        Initialize the class with the provided DataFrame.

        Parameters
        ----------
        df : pd.DataFrame
            Full dataset including the target column "MEDV".

        Notes
        -----
        - Sets internal parameters for reproducibility (rm=42) and
            test size (ts=0.2).
        '''
        #--------------------- Attributes --------------------------------------
        # The original DataFrame is referenced; no copy to avoid
        # unnecessary memory load.
        self.df = df
        self.rm = 42
        self.ts = 0.2
    #-------------- Train/test data for Multiple Linear Regression -------------
    def train_test_MLR(self) -> None:
        '''
        Create train/test splits for Multiple Linear Regression (MLR)
        using features "LSTAT", "RM", and "DIS", and save the four
        subsets as CSV files in `SAVE_WAY`.

        Files
        -----
        - X_MLR_train.csv
        - X_MLR_test.csv
        - y_MLR_train.csv
        - y_MLR_test.csv
        
        Raises
        ------
        KeyError
            If any of the columns "LSTAT", "RM", "DIS", "MEDV" is missing.

        Notes
        -----
        - No type casting is performed; inputs must be numeric.
        '''
        # Feature and target selection
        X_MLR = self.df[["LSTAT", "RM", "DIS"]]
        y_MLR = self.df["MEDV"]
        # Reproducible split
        X_MLR_train, X_MLR_test, y_MLR_train, y_MLR_test = train_test_split(
            X_MLR, y_MLR, test_size=self.ts, random_state=self.rm
        )
        # Persist (CSV): explicit filenames for traceability
        X_MLR_train.to_csv(os.path.join(SAVE_WAY, "X_MLR_train.csv"),
                            index=False)
        X_MLR_test.to_csv(os.path.join(SAVE_WAY, "X_MLR_test.csv"),
                            index=False)
        y_MLR_train.to_csv(os.path.join(SAVE_WAY, "y_MLR_train.csv"),
                            index=False)
        y_MLR_test.to_csv(os.path.join(SAVE_WAY, "y_MLR_test.csv"),
                            index=False)
        logger.info("Train/test data for MLR saved.")
    #------------------ Train/test data for K-Nearest Neighbors -----------------
    def train_test_KNN(self) -> None:
        '''
        Create train/test splits for KNN (regression setup) and save
        features and target as CSV files in `SAVE_WAY`.

        Files
        -----
        - X_KNN_train.csv
        - X_KNN_test.csv
        - y_KNN_train.csv
        - y_KNN_test.csv
        
        Raises
        ------
        KeyError
            If the target column "MEDV" is missing.

        Notes
        -----
        - All feature columns except "MEDV" are used (no filtering).
        '''
        # Feature and target selection
        X_KNN = self.df.drop(columns="MEDV")
        y_KNN = self.df["MEDV"]
        # Reproducible split
        X_KNN_train, X_KNN_test, y_KNN_train, y_KNN_test = train_test_split(
            X_KNN, y_KNN, test_size=self.ts, random_state=self.rm
        )
        # Persist (CSV) the partitions
        X_KNN_train.to_csv(os.path.join(SAVE_WAY, "X_KNN_train.csv"),
                            index=False)
        X_KNN_test.to_csv(os.path.join(SAVE_WAY, "X_KNN_test.csv"),
                            index=False)
        y_KNN_train.to_csv(os.path.join(SAVE_WAY, "y_KNN_train.csv"),
                            index=False)
        y_KNN_test.to_csv(os.path.join(SAVE_WAY, "y_KNN_test.csv"),
                            index=False)
        logger.info("Train/test data for KNN saved.")
    #------------------- Train/test data for Decision Tree Model ----------------
    def train_test_DTM(self) -> None:
        '''
        Create train/test splits for a decision tree regressor and
        save features and target as CSV files in `SAVE_WAY`.

        Files
        -----
        - X_DTM_train.csv
        - X_DTM_test.csv
        - y_DTM_train.csv
        - y_DTM_test.csv
        
        Raises
        ------
        KeyError
            If the target column "MEDV" is missing.
        '''
        # Feature and target selection
        X_DTM = self.df.drop(columns="MEDV")
        y_DTM = self.df["MEDV"]
        # Reproducible split
        X_DTM_train, X_DTM_test, y_DTM_train, y_DTM_test = train_test_split(
            X_DTM, y_DTM, test_size=self.ts, random_state=self.rm
        )
        # Persist (CSV) the partitions
        X_DTM_train.to_csv(os.path.join(SAVE_WAY, "X_DTM_train.csv"),
                            index=False)
        X_DTM_test.to_csv(os.path.join(SAVE_WAY, "X_DTM_test.csv"),
                            index=False)
        y_DTM_train.to_csv(os.path.join(SAVE_WAY, "y_DTM_train.csv"),
                            index=False)
        y_DTM_test.to_csv(os.path.join(SAVE_WAY, "y_DTM_test.csv"),
                            index=False)
        logger.info("Train/test data for DTM saved.")
    #------------------ Train/test data Neural Network Model --------------------
    def train_test_FFNN(self) -> None:
        '''
        Create train/test splits for a feedforward neural network
        (PyTorch) and save the tensors as `.pt` files in `SAVE_WAY`.

        Procedure
        ---------
        - Select numeric feature columns only (excluding "MEDV").
        - Convert to `float32` and transform into tensors.
        - Target variable "MEDV" via `pd.to_numeric(..., errors="coerce")`.

        Files
        -----
        - X_FFNN_train.pt
        - X_FFNN_test.pt
        - y_FFNN_train.pt
        - y_FFNN_test.pt
        
        Raises
        ------
        KeyError
            If the target column "MEDV" is missing.
        '''
        # Numeric features only (excluding target)
        X_num = self.df.drop(columns="MEDV").select_dtypes(include="number")
        # Cast to float32 and save as tensor
        X_FFNN = torch.tensor(
            X_num.astype("float32").values,
            dtype=torch.float32
        )
        # Target as float32 column vector (N, 1)
        y_num = pd.to_numeric(self.df["MEDV"], errors="coerce")
        y_FFNN = torch.tensor(
            y_num.astype("float32").values,
            dtype=torch.float32
        ).view(-1, 1)
        # Reproducible split
        X_FFNN_train, X_FFNN_test, y_FFNN_train, y_FFNN_test = train_test_split(
            X_FFNN, y_FFNN, test_size=self.ts, random_state=self.rm
        )
        # Persist (PyTorch) as .pt files
        torch.save(X_FFNN_train, os.path.join(SAVE_WAY, "X_FFNN_train.pt"))
        torch.save(X_FFNN_test, os.path.join(SAVE_WAY, "X_FFNN_test.pt"))
        torch.save(y_FFNN_train, os.path.join(SAVE_WAY, "y_FFNN_train.pt"))
        torch.save(y_FFNN_test, os.path.join(SAVE_WAY, "y_FFNN_test.pt"))
        logger.info("Train/test data for FFNN saved.")
