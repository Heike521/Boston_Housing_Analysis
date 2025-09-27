#------------------------- Import of libraries ---------------------------------
import logging
import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
#--------------------------- Logging setup -------------------------------------
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
)
logger = logging.getLogger(__name__)
#--------------------------- Path constants ------------------------------------
SAVE_WAY = "Store_Data"
CLEAN_DF_WAY = "Store_Data/cleaned_dataset.csv"
os.makedirs(SAVE_WAY, exist_ok=True)
out_way = os.path.join(SAVE_WAY, "scatter_medv.png")
#------------------------- Class: PlotMedvScatter ------------------------------
class PlotMedvScatter:
    '''
    Creates scatter plots (feature→x, target column→y; default: "MEDV") as
    side-by-side subplots. Optionally, a simple regression line can be drawn
    per subplot. A "palette" allows color control per subplot. Saving supports
    an optional transparent background.

    Notes:
    - The x-axis shows a feature from "features".
    - The y-axis shows the target column "target" (default: "MEDV").
    - Multiple subplots are created side by side.
    '''
    def __init__(
        self,
        df: pd.DataFrame | None,
        features: list[str] | tuple[str, ...] = ("RM", "LSTAT", "CRIM"),
        target: str = "MEDV",
        dpi: int = 120,
        width_per_plot: float = 5.0,
        height: float = 4.0,
        add_regression: bool = False,
        palette: list[str] | tuple[str, ...] | str | None = None,
        marker_size: float = 18.0,
        marker: str = "o",
        style: str | None = "seaborn-v0_8-whitegrid",
        sharey: bool = True,
        fig_title: str | None = None,
        annotate_r2: bool = True,
        despine: bool = True,
    ) -> None:
        '''
        Initialize the plotter.

        Parameters:
        - df: DataFrame with all required columns (must not be None).
        - features: Columns to plot on the x-axis.
        - target: Target column on the y-axis.
        - dpi: Figure resolution.
        - width_per_plot: Width per subplot in inches.
        - height: Height of the entire figure in inches.
        - add_regression: Draw a regression line per subplot.
        - palette: Colors for subplots; str or list/tuple of str.
        - marker_size/marker: Point size/shape for scatter.
        - style: Matplotlib style (e.g., "seaborn-v0_8-whitegrid").
        - sharey: Shared y-scale for better comparability.
        - fig_title: Optional overall title.
        - despine: Hide top/right spines.
        - marker_size/marker: Point size/shape.
        '''
        self.df = df
        if self.df is None:
            raise ValueError(
                "df must not be None. Please provide a DataFrame."
            )
        self.features = list(features)
        self.target = target
        self.dpi = int(dpi)
        self.width_per_plot = float(width_per_plot)
        self.height = float(height)
        self.add_regression = bool(add_regression)
        self.palette = palette
        self.annotate_r2 = bool(annotate_r2)
        self.style = style
        self.sharey = bool(sharey)
        self.fig_title = fig_title
        self.despine = bool(despine)
        self.marker_size = float(marker_size)
        self.marker = str(marker)
        logger.info(
            "Init PlotMedvScatter: features=%s, target=%s, dpi=%d, "
            "width_per_plot=%.2f, height=%.2f, add_reg=%s, palette=%s",
            self.features, self.target, self.dpi,
            self.width_per_plot, self.height,
            self.add_regression, type(self.palette).__name__,
        )
        self._validate_columns()
    #----------------------- Column validation ---------------------------------
    def _validate_columns(self) -> None:
        '''
        Check whether all required columns exist in the DataFrame.
        '''
        needed = set(self.features) | {self.target}
        missing = [c for c in needed if c not in self.df.columns]
        if missing:
            logger.error("Missing columns: %s", missing)
            raise ValueError(f"Missing columns: {missing}")
        logger.info(
            "Column validation OK. Using columns: %s",
            sorted(needed),
        )
    #----------------------- Color selection per subplot ------------------------
    def _color_for_index(self, i: int) -> str | None:
        '''
        Return a color for a given subplot index according to the provided
        palette.

        Return:
        - str (color name/hex) or None (use Matplotlib default).
        '''
        if self.palette is None:
            return None
        if isinstance(self.palette, str):
            return self.palette
        if isinstance(self.palette, (list, tuple)) and len(self.palette) > 0:
            return self.palette[i % len(self.palette)]
        return None
    #----------------------- Draw regression line -------------------------------
    def _plot_regression(self, ax, x: pd.Series, y: pd.Series,
                        color: str | None) -> None:
        '''
        Draw a simple linear regression line (y = a*x + b).
        '''
        # Use only valid pairs (remove NaNs)
        mask = x.notna() & y.notna()
        xv = x[mask].to_numpy()
        yv = y[mask].to_numpy()
        if xv.size < 2:
            return
        # Constant x prevents fitting a regression line
        if np.allclose(np.std(xv), 0.0, atol=1e-12):
            return
        a, b = np.polyfit(xv, yv, deg=1)
        xs = np.array([xv.min(), xv.max()])
        ys = a * xs + b
        ax.plot(xs, ys, linestyle="-", linewidth=1.2,
                alpha=0.9, color=color if color else None)
    #----------------------- Create plot ---------------------------------------
    def plot(
        self,
        transparent: bool = True,
    ) -> str | None:
        '''
        Create the scatter plots and save the PNG to "out_way".

        Parameters:
        - transparent: Save PNG with transparent background.

        Return:
        - Path of the saved file or None.
        '''
        if self.style:
            try:
                plt.style.use(self.style)
            except Exception as exc:
                logger.warning("Style '%s' not found: %s",
                                self.style, exc)
        logger.info(
            "Creating scatter plot(s): n_plots=%d, target=%s, transparent=%s",
            len(self.features), self.target, transparent
        )
        n = len(self.features)
        fig, axes = plt.subplots(
            1, n,
            figsize=(self.width_per_plot * n, self.height),
            dpi=self.dpi, sharey=self.sharey
        )
        # If only one axis, treat axes as a list
        if n == 1:
            axes = [axes]
        for i, (ax, xcol) in enumerate(zip(axes, self.features)):
            color = self._color_for_index(i)
            # Scatter parameters
            scatter_kwargs = {
                "s": self.marker_size,
                "alpha": 0.75,
                "marker": self.marker,
                "edgecolors": "none",
            }
            if color is not None:
                scatter_kwargs["color"] = color
            ax.scatter(
                self.df[xcol],
                self.df[self.target],
                **scatter_kwargs
            )
            if self.add_regression:
                self._plot_regression(
                    ax, self.df[xcol], self.df[self.target], color
                )
                if self.annotate_r2:
                    mask = self.df[xcol].notna() & self.df[self.target].notna()
                    if mask.sum() >= 2:
                        r = np.corrcoef(
                            self.df[xcol][mask], self.df[self.target][mask]
                        )[0, 1]
                        if np.isfinite(r):
                            ax.text(
                                0.02, 0.95, f"R² = {r*r:.2f}",
                                transform=ax.transAxes,
                                ha="left", va="top", fontsize=9,
                                bbox=dict(boxstyle="round,pad=0.2",
                                            fc="white", ec="none", alpha=0.6),
                            )
                handles, labels = ax.get_legend_handles_labels()
                if labels:   # nur wenn Labels existieren
                    ax.legend(frameon=False, fontsize=9)
            # Axis labels/title
            ax.set_xlabel(xcol)
            ax.set_ylabel(self.target)
            ax.set_title(f"{xcol} vs. {self.target}")
            # Subtle grid lines
            ax.grid(True, linestyle="--", linewidth=0.6, alpha=0.6)
            # Tidy up spines
            if self.despine:
                for spine in ("top", "right"):
                    ax.spines[spine].set_visible(False)
            # Legend only if trend line is present
            if self.add_regression:
                handles, labels = ax.get_legend_handles_labels()
                if labels:   # nur wenn Labels existieren
                    ax.legend(frameon=False, fontsize=9)
        # Overall title
        if self.fig_title:
            fig.suptitle(self.fig_title, fontsize=12, y=0.98)
        fig.tight_layout()
        fig.savefig(
            out_way, bbox_inches="tight", transparent=transparent, dpi=150
        )
        plt.show()
        plt.close(fig)
        logger.info("Figure saved to: %s", out_way)