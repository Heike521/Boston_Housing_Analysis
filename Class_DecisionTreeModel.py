#------------------------- Import of libraries ---------------------------------
import logging
import os
import pandas as pd
from sklearn.tree import DecisionTreeRegressor, plot_tree
import matplotlib.pyplot as plt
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
X_DTM_TRAIN = "Store_Data/X_DTM_train.csv"
Y_DTM_TRAIN = "Store_Data/y_DTM_train.csv" 
X_DTM_TEST = "Store_Data/X_DTM_test.csv"
Y_DTM_TEST = "Store_Data/y_DTM_test.csv" 
os.makedirs(SAVE_WAY, exist_ok=True)
out_way = os.path.join(SAVE_WAY, "dtm_model.png")
METRICS_FILE = os.path.join(SAVE_WAY, "model_mse_results.csv")
#----------------------- Class: DecisionTreeModel ------------------------------
class DecisionTreeModel:
    '''
    Regression decision tree (max_depth=3) for predicting "MEDV"
    based on previously saved training data (CSV). For visualization,
    the column names from the DataFrame passed to the constructor are
    used (feature names = df.drop(columns="MEDV").columns).
    '''
    def __init__(self, df: pd.DataFrame) -> None:
        '''
        Initialize the model and set paths/parameters.

        Parameters
        ----------
        df : pd.DataFrame
            DataFrame with the columns of the training data.
            Used solely to provide clean feature names in the
            visualization (plot_tree).
        '''
        self.df = df
        self.rs = 42
        self.model = DecisionTreeRegressor(
            max_depth=3,
            random_state=self.rs
        )  
        # Paths to training files (CSV)
        self.X_train = X_DTM_TRAIN
        self.y_train = Y_DTM_TRAIN           
    #---------------------------- Training -------------------------------------
    def train(self) -> None:
        '''
        Train the decision tree based on the CSV files.

        Expected format
        ---------------
        - X_DTM_train.csv: feature matrix (all predictors except "MEDV")
        - y_DTM_train.csv: target variable as a single column ("MEDV")

        Side effects
        ------------
        - Sets the learned parameters on the self.model attribute.
        - Emits status messages via logger and print.
        '''
        # Load CSV (X: features, y: target variable)
        X_dtm = pd.read_csv(self.X_train)
        y_dtm = pd.read_csv(self.y_train).squeeze("columns")
        self.model.fit(X_dtm, y_dtm)
        logger.info("Decision tree trained.")        
    #-------------------------- Visualization ----------------------------------
    def visualize_dtm(self) -> None:
        '''
        Visualize the trained decision tree with sklearn.plot_tree
        and save the figure as a PNG file.
        '''
        plt.figure(figsize=(18, 8))
        plot_tree(
            self.model,
            feature_names=self.df.drop(columns="MEDV").columns,
            filled=True,
            rounded=True,
            fontsize=10
        )
        plt.title("Decision Tree (max_depth=3)")
        plt.savefig(out_way, dpi=150)
        plt.tight_layout()
        plt.show()
        plt.close()
        logger.info("Decision tree visualized and saved: %s", out_way)        
    #-------------------------- Compute MSE -------------------------------------
    def evaluate_mse(self) -> float:
        '''
        Compute the mean squared error (MSE) of the tree model on the
        test data and append the result to the metrics file.

        Returns
        -------
        float
            MSE value on the test data.
        '''
        X_test = pd.read_csv(X_DTM_TEST)
        y_test = pd.read_csv(Y_DTM_TEST).squeeze("columns")
        y_pred = self.model.predict(X_test)
        mse_dtm = float(mean_squared_error(y_test, y_pred))
        self._append_mse("DecisionTreeModel", mse_dtm)
        logger.info("MSE on test data computed: %.4f", mse_dtm)
        return mse_dtm    
    #--------------------------- Save MSE --------------------------------------- 
    def _append_mse(self, model_name: str, mse: float) -> None:              
        '''
        Append a new MSE entry to `model_mse_results.csv` or create the
        file with a header if it does not exist yet.

        Parameters
        ---------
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
