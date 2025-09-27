#------------------------- Import of libraries ---------------------------------
import logging
import os
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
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
X_MLR_TRAIN = "Store_Data/X_MLR_train.csv"
Y_MLR_TRAIN = "Store_Data/y_MLR_train.csv" 
X_MLR_TEST = "Store_Data/X_MLR_test.csv"
Y_MLR_TEST = "Store_Data/y_MLR_test.csv" 
os.makedirs(SAVE_WAY, exist_ok=True)
out_way = os.path.join(SAVE_WAY, "MLR_3D_Plot.png")
METRICS_FILE = os.path.join(SAVE_WAY, "model_mse_results.csv")
#-------------------- Class: Linear Regression Model ---------------------------
class LinearRegressionModel:
    '''
    Multiple linear regression with the variables "LSTAT", "RM", and "DIS".

    Functions:
    - Train/test split (created externally),
    - Train the model,
    - 3D visualization of the regression hyperplane (2 features + target),
    - Compute and store the MSE on test data.

    Expected data
    -------------
    - For training, the files `X_MLR_train.csv` and `y_MLR_train.csv`
        (see constants) are used.
    - For the plot, a DataFrame with columns "LSTAT", "RM", "DIS",
        "MEDV" is required (passed via `df` in the constructor).
    '''
    def __init__(self, df: pd.DataFrame) -> None:
        '''
        Initialize the regression model and keep references to data.

        Parameters
        ----------
        df : pd.DataFrame
            Full dataset (for visualization), contains columns
            "LSTAT", "RM", "DIS", and "MEDV".
        '''
        self.df = df
        self.model = LinearRegression()  
        # Paths to training files (CSV)
        self.X_train = X_MLR_TRAIN
        self.y_train = Y_MLR_TRAIN           
    #---------------------------- Training -------------------------------------
    def train(self) -> None:
        '''
        Read training data from disk (CSV) and train the model.

        Effects
        -------
        - Sets `self.model.coef_` and `self.model.intercept_`.
        - Logs paths and shapes.
        '''
        X_mlr = pd.read_csv(self.X_train)
        y_mlr = pd.read_csv(self.y_train).squeeze("columns")
        self.model.fit(X_mlr, y_mlr)
        logger.info(
            "Linear regression model trained. X.shape=%s, y.shape=%s",
            X_mlr.shape, y_mlr.shape
        )        
    #----------------------- 3D visualization ----------------------------------
    def plot_MLR_3d(self, cmap: str = "magma") -> None:
        '''
        Create a 3D scatter plot (LSTAT vs. RM vs. MEDV) and overlay the
        regression surface (hyperplane). For the surface, the third feature
        variable "DIS" is fixed to its median.

        Output
        ------
        - PNG file "MLR_3D_Plot.png" in the `SAVE_WAY` directory.
        '''
        #-------------------- Prepare data -------------------------------------
        X = self.df[["LSTAT", "RM", "DIS"]]
        X_lstat = X["LSTAT"].values
        X_rm = X["RM"].values
        y = self.df["MEDV"].values
        #-------------------- Prepare plot -------------------------------------
        fig = plt.figure(figsize=(12, 8))
        ax = fig.add_subplot(111, projection="3d")
        # Color scatter points by MEDV
        scatter = ax.scatter(
            X_lstat, X_rm, y,
            c=y, cmap=cmap, s=40, alpha=0.8, edgecolor="k"
        )
        # Axis labels & title
        ax.set_xlabel("LSTAT", fontsize=12, labelpad=10)
        ax.set_ylabel("RM", fontsize=12, labelpad=10)
        ax.set_zlabel("MEDV", fontsize=12, labelpad=10)
        ax.set_title("Multiple Linear Regression: MEDV ~ LSTAT + RM + DIS",
                        fontsize=14, pad=15)
        #-------------------- Compute regression surface -----------------------
        # Set DIS to median, surface over LSTAT × RM
        l_min, l_max = np.nanmin(X_lstat), np.nanmax(X_lstat)
        r_min, r_max = np.nanmin(X_rm), np.nanmax(X_rm)
        l_grid, r_grid = np.meshgrid(
            np.linspace(l_min, l_max, 25),
            np.linspace(r_min, r_max, 25)
        )
        dis_fix = float(np.nanmedian(X["DIS"].values))
        # Prediction for each (LSTAT, RM) pair with fixed DIS
        # Prediction: y = b0 + b1*LSTAT + b2*RM + b3*DIS_fix
        b0 = float(self.model.intercept_)
        b1, b2, b3 = map(float, self.model.coef_)
        y_grid = b0 + b1 * l_grid + b2 * r_grid + b3 * dis_fix
        # Color surface with colormap
        ax.plot_surface(
            l_grid, r_grid, y_grid,
            cmap=cmap, alpha=0.4, edgecolor="none"
        )
        #-------------------- Add colorbar -------------------------------------
        cbar = fig.colorbar(scatter, ax=ax, shrink=0.6, pad=0.1)
        cbar.set_label("MEDV", fontsize=12)
        #-------------------- Layout/export ------------------------------------
        ax.grid(True, linestyle="--", alpha=0.5)
        plt.tight_layout()
        plt.savefig(out_way, dpi=150)
        plt.show()
        plt.close()       
        logger.info("3D plot of MLR created and saved: %s", out_way)        
    #-------------------------- Compute MSE -------------------------------------
    def evaluate_mse(self) -> float:
        '''                                                                   
        Compute the MSE on the MLR test data and store the result in
        model_mse_results.csv.

        Return
        ------
        float
            MSE value on the test data.
        '''                                                                   
        X_test = pd.read_csv(X_MLR_TEST)
        y_test = pd.read_csv(Y_MLR_TEST).squeeze("columns")
        y_pred = self.model.predict(X_test)
        mse_mlr = float(mean_squared_error(y_test, y_pred))
        self._append_mse("LinearRegressionModel", mse_mlr)
        logger.info("MSE on test data computed: %.4f", mse_mlr)
        return mse_mlr
    #-------------------------- Save MSE ----------------------------------------
    def _append_mse(self, model_name: str, mse: float) -> None:              
        '''
        Append a new MSE entry to `model_mse_results.csv` or create the
        file with a header if it does not exist yet.

        Parameters
        ----------
        model_name : str
            Identifier of the model (e.g., for later comparison).
        mse : float
            Mean squared error to store.
        '''               
        row = pd.DataFrame({"model": [model_name], "mse": [mse]})             
        header_needed = not os.path.isfile(METRICS_FILE)                      
        row.to_csv(                                                           
            METRICS_FILE, mode="a", header=header_needed, index=False         
        ) 
