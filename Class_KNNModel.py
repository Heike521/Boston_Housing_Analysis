#------------------------- Import of libraries ---------------------------------
import logging
import os
import pandas as pd
from sklearn.neighbors import KNeighborsRegressor
from sklearn.metrics import mean_squared_error 
#--------------------------- Logging setup -------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)
#--------------------------- Path constants ------------------------------------
SAVE_WAY = "Store_Data"
CLEAN_DF_WAY = "Store_Data/cleaned_dataset.csv"
X_KNN_TRAIN = "Store_Data/X_KNN_train.csv"
Y_KNN_TRAIN = "Store_Data/y_KNN_train.csv" 
X_KNN_TEST = "Store_Data/X_KNN_test.csv"
Y_KNN_TEST = "Store_Data/y_KNN_test.csv" 
os.makedirs(SAVE_WAY, exist_ok=True)
out_way = os.path.join(SAVE_WAY, "knn_model.pkl")
METRICS_FILE = os.path.join(SAVE_WAY, "model_mse_results.csv")
#----------------------- Class: K-Nearest Neighbors ----------------------------
class KNNModel:
    '''
    Implements a K-Nearest Neighbors regressor with fixed parameters:
    - Euclidean distance
    - 5 neighbors
    - BallTree algorithm

    Notes
    -----
    - KNN is a non-parametric method (no coefficients).
    - This object encapsulates training, prediction, and MSE computation.
    - Data are loaded from prepared CSV files.
    '''
    def __init__(self, df: pd.DataFrame) -> None:
        '''
        Initialize the KNN model and store paths to training data.

        Parameters
        ----------
        df : pd.DataFrame
            Placeholder for consistency with the project structure. The
            DataFrame is not used currently but is kept as an attribute.

        Effects
        -------
        - Creates `self.model` with fixed hyperparameters.
        - Sets `self.X_train` and `self.y_train` to CSV paths.
        '''
        self.df = df
        self.model = KNeighborsRegressor(
            n_neighbors=5,
            algorithm="ball_tree",
            metric="euclidean"
        )  
        # Paths to training files (CSV)
        self.X_train = X_KNN_TRAIN
        self.y_train = Y_KNN_TRAIN           
    #---------------------------- Training -------------------------------------
    def train(self) -> None:
        '''
        Read training data (CSV) from disk and train the KNN model.

        Effects
        -------
        - Executes `self.model.fit(X, y)`.
        - Logs paths and shapes of the loaded matrices.
        
        Returns
        -------
        None
        '''
        # Load CSV (X: features, y: target variable)
        X_knn = pd.read_csv(self.X_train)
        y_knn = pd.read_csv(self.y_train).squeeze("columns")
        self.model.fit(X_knn, y_knn)
        logger.info(
            "K-Nearest Neighbors trained. X.shape=%s, y.shape=%s",
            X_knn.shape, y_knn.shape
        )        
    #-------------------- Compute & store MSE -----------------------------------
    def evaluate_mse(self) -> float:
        '''
        Compute the Mean Squared Error (MSE) of the KNN model on the
        test data and store the result in `model_mse_results.csv`.

        Returns
        -------
        float
            MSE value on the test data.
        '''
        X_test = pd.read_csv(X_KNN_TEST)
        y_test = pd.read_csv(Y_KNN_TEST).squeeze("columns")
        y_pred = self.model.predict(X_test)
        mse_knn = float(mean_squared_error(y_test, y_pred))
        self._append_mse("KNNModel", mse_knn)
        logger.info("MSE on test data computed: %.4f", mse_knn)        
        return mse_knn    
    #------------------------- Save MSE ----------------------------------------- 
    def _append_mse(self, model_name: str, mse: float) -> None:              
        '''
        Append a new MSE entry to `model_mse_results.csv` or create the
        file with a header if it does not yet exist.

        Parameters
        ----------
        model_name : str
            Name/identifier of the model.
        mse : float
            Mean squared error to store.
        '''               
        row = pd.DataFrame({"model": [model_name], "mse": [mse]})             
        header_needed = not os.path.isfile(METRICS_FILE)                      
        row.to_csv(                                                           
            METRICS_FILE, mode="a", header=header_needed, index=False         
        )
