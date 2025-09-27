#------------------------- Import of libraries ---------------------------------
import logging
import os
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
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
X_FFNN_TRAIN = "Store_Data/X_FFNN_train.pt"
Y_FFNN_TRAIN = "Store_Data/y_FFNN_train.pt" 
X_FFNN_TEST = "Store_Data/X_FFNN_test.pt"
Y_FFNN_TEST = "Store_Data/y_FFNN_test.pt" 
os.makedirs(SAVE_WAY, exist_ok=True)
METRICS_FILE = os.path.join(SAVE_WAY, "model_mse_results.csv")
#------------------- Class: FeedForward Neural Network -------------------------
class FeedForwardNN(nn.Module):
    '''
    Feedforward neural network for **regression**.
    Regression network in PyTorch for continuous targets (e.g., MEDV).
    Input (input_dim) → Linear(16) → ReLU → Linear(8) → ReLU → Linear(1)
    - Activation: ReLU
    - Loss: Mean Squared Error (MSE)
    - Optimizer: Adam (lr=0.01)
    '''
    def __init__(self, input_dim: int) -> None:
        '''
        Initialize the model with layers, loss, and optimizer.

        Parameters
        ----------
        input_dim : int
            Number of input features (columns of X).
        '''
        super(FeedForwardNN, self).__init__()
        #---------------------- Layer definition --------------------------------
        # Three fully connected layers with ReLU in between.
        self.layer1 = nn.Linear(input_dim, 16)
        self.relu = nn.ReLU()
        self.layer2 = nn.Linear(16, 8)
        self.layer3 = nn.Linear(8, 1)
        #---------------------- Training components -----------------------------
        # MSE for regression; Adam is a robust default.
        self.criterion = nn.MSELoss()
        self.optimizer = optim.Adam(self.parameters(), lr=0.01)                    
    #------------------------ Forward pass -------------------------------------
    def forward(self, x: torch.Tensor) -> torch.Tensor:
        '''
        Run the forward pass.

        Parameters
        ----------
        x : torch.Tensor
            Input features (n_samples, n_features), float32.

        Returns
        -------
        torch.Tensor
            Predictions (n_samples, 1), float32.        
        '''
        # ReLU after the first two linear layers.
        x = self.relu(self.layer1(x))
        x = self.relu(self.layer2(x))
        x = self.layer3(x)
        return x
    #---------------------------- Training -------------------------------------
    def train_ffnn(
        self,
        X_train: torch.Tensor,
        y_train: torch.Tensor,
        epochs: int = 100
    ) -> None:
        '''
        Train the model on provided tensors.

        Parameters
        ----------
        X_train : torch.Tensor
            Training features (n_samples, n_features), float32.
        y_train : torch.Tensor
            Target values (n_samples, 1), float32.
        epochs : int
            Number of training epochs.
        
        Notes
        -----
        - Only `y` must have shape (n, 1); `X` must NOT be reshaped.
        - This method is a custom training routine and does not replace
            the mode switch `nn.Module.train()`.
        '''
        self.train()  
        for epoch in range(1, epochs + 1):
            # Reset gradients
            self.optimizer.zero_grad()
            # Forward + loss
            outputs = self(X_train)
            loss = self.criterion(outputs, y_train)
            # Backprop + update
            loss.backward()
            self.optimizer.step()
            # Log every 10 epochs
            if epoch % 10 == 0:
                logger.info(
                    f"Epoch [{epoch}/{epochs}], Loss: {loss.item():.4f}"
                )
    #--------------------------- Evaluation ------------------------------------
    def evaluate(self, X_test: torch.Tensor, y_test: torch.Tensor) -> float:
        '''
        Evaluate the model and return the MSE loss.

        Parameters
        ----------
        X_test : torch.Tensor
            Test features (n_samples, n_features), float32.
        y_test : torch.Tensor
            Test target values (n_samples, 1), float32.

        Returns
        -------
        float
            MSE loss on the test data.
        '''
        self.eval()
        # No gradient computation during evaluation.
        with torch.no_grad():
            predictions = self(X_test)
            loss = self.criterion(predictions, y_test)
        logger.info(f"Test Loss: {loss.item():.4f}")    
        return loss.item()
    #-------------------------- Compute MSE -------------------------------------
    def evaluate_mse(self) -> float:
        '''
        Load test tensors from the paths `X_FFNN_TEST` and `Y_FFNN_TEST`,
        compute the MSE via `evaluate(...)`, and append the result with
        model name "FeedForwardNN" to the CSV `model_mse_results.csv`.
        The return value is the MSE as a float (for further analysis).
        '''
        X_test = torch.load(X_FFNN_TEST)
        y_test = torch.load(Y_FFNN_TEST)
        mse = self.evaluate(X_test, y_test)
        self._append_mse("FeedForwardNN", float(mse))
        logger.info("MSE on test data computed: %.4f", mse)
        return float(mse)
    #--------------------------- Save MSE --------------------------------------- 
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
