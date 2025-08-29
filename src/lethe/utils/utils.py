from typing import List, Dict, Any, Optional, Union, Tuple, Callable
import numpy as np
from pathlib import Path
import pickle
import json
import logging
import time
from functools import wraps
from pydantic import BaseModel, Field, ConfigDict
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.metrics import confusion_matrix, accuracy_score


# Configure logging for the package
def setup_logging(
    level: str = "INFO", log_file: Optional[str] = None
) -> logging.Logger:
    """
    Set up logging configuration for the machine unlearning package

    Args:
        level: Logging level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        log_file: Optional log file path

    Returns:
        Configured logger instance
    """
    logger = logging.getLogger("lethe")
    logger.setLevel(getattr(logging, level.upper()))

    # Clear existing handlers
    for handler in logger.handlers[:]:
        logger.removeHandler(handler)

    # Create formatter
    formatter = logging.Formatter(
        "%(asctime)s - %(name)s - %(levelname)s - %(message)s"
    )

    # Console handler
    console_handler = logging.StreamHandler()
    console_handler.setFormatter(formatter)
    logger.addHandler(console_handler)

    # File handler if specified
    if log_file:
        file_handler = logging.FileHandler(log_file)
        file_handler.setFormatter(formatter)
        logger.addHandler(file_handler)

    return logger


# Initialize default logger
logger = setup_logging()


class Timer:
    """Context manager for timing code execution"""

    def __init__(self, description: str = "Operation"):
        self.description = description
        self.start_time = None
        self.end_time = None
        self.duration = None

    def __enter__(self):
        self.start_time = time.time()
        logger.info(f"Starting {self.description}")
        return self

    def __exit__(self, exc_type, exc_val, exc_tb):
        self.end_time = time.time()
        self.duration = self.end_time - self.start_time
        logger.info(f"Completed {self.description} in {self.duration:.4f} seconds")


def timing_decorator(func: Callable) -> Callable:
    """Decorator to time function execution"""

    @wraps(func)
    def wrapper(*args, **kwargs):
        with Timer(f"{func.__name__}"):
            return func(*args, **kwargs)

    return wrapper


class ExperimentConfig(BaseModel):
    """Configuration class for machine unlearning experiments"""

    model_config = ConfigDict(arbitrary_types_allowed=True)

    experiment_name: str = Field(..., description="Name of the experiment")
    random_seed: int = Field(42, description="Random seed for reproducibility")
    forget_ratio: float = Field(0.1, description="Proportion of data to forget")
    test_ratio: float = Field(0.2, description="Proportion of data for testing")
    validation_ratio: float = Field(0.1, description="Proportion for validation")

    # Model parameters
    model_params: Dict[str, Any] = Field(
        default_factory=dict, description="Model hyperparameters"
    )

    # Unlearning parameters
    unlearning_method: str = Field(
        "gradient_ascent", description="Unlearning algorithm to use"
    )
    unlearning_params: Dict[str, Any] = Field(
        default_factory=dict, description="Unlearning hyperparameters"
    )

    # Evaluation parameters
    evaluation_metrics: List[str] = Field(
        default_factory=lambda: ["accuracy", "privacy_loss", "utility_retention"],
        description="Metrics to evaluate",
    )

    # Output parameters
    save_results: bool = Field(True, description="Whether to save experiment results")
    results_dir: str = Field("results", description="Directory to save results")

    def save_config(self, filepath: Union[str, Path]) -> None:
        """Save configuration to JSON file"""
        with open(filepath, "w") as f:
            json.dump(self.model_dump(), f, indent=2, default=str)

    @classmethod
    def load_config(cls, filepath: Union[str, Path]) -> "ExperimentConfig":
        """Load configuration from JSON file"""
        with open(filepath, "r") as f:
            config_dict = json.load(f)
        return cls(**config_dict)


class ModelUtils:
    """Utilities for model operations in machine unlearning"""

    @staticmethod
    def save_model(model: Any, filepath: Union[str, Path]) -> None:
        """Save model to file using pickle"""
        with open(filepath, "wb") as f:
            pickle.dump(model, f)
        logger.info(f"Model saved to {filepath}")

    @staticmethod
    def load_model(filepath: Union[str, Path]) -> Any:
        """Load model from pickle file"""
        with open(filepath, "rb") as f:
            model = pickle.load(f)
        logger.info(f"Model loaded from {filepath}")
        return model

    @staticmethod
    def get_model_size(model: Any) -> int:
        """Get model size in bytes"""
        return len(pickle.dumps(model))

    @staticmethod
    def clone_model(model: Any) -> Any:
        """Create a deep copy of a model"""
        return pickle.loads(pickle.dumps(model))


class DataUtils:
    """Utilities for data manipulation and analysis"""

    @staticmethod
    def set_random_seeds(seed: int = 42) -> None:
        """Set random seeds for reproducibility"""
        np.random.seed(seed)
        try:
            import torch

            torch.manual_seed(seed)
            if torch.cuda.is_available():
                torch.cuda.manual_seed_all(seed)
        except ImportError:
            pass

        try:
            import tensorflow as tf

            tf.random.set_seed(seed)
        except ImportError:
            pass

        logger.info(f"Random seeds set to {seed}")

    @staticmethod
    def get_data_info(X: np.ndarray, y: Optional[np.ndarray] = None) -> Dict[str, Any]:
        """Get comprehensive information about a dataset"""
        info = {
            "n_samples": X.shape[0],
            "n_features": X.shape[1],
            "feature_dtypes": str(X.dtype),
            "memory_usage_mb": X.nbytes / (1024 * 1024),
            "has_missing_values": np.isnan(X).any(),
            "feature_stats": {
                "mean": np.mean(X, axis=0).tolist(),
                "std": np.std(X, axis=0).tolist(),
                "min": np.min(X, axis=0).tolist(),
                "max": np.max(X, axis=0).tolist(),
            },
        }

        if y is not None:
            info.update(
                {
                    "n_classes": len(np.unique(y)) if y is not None else 0,
                    "class_distribution": np.bincount(y).tolist()
                    if y is not None
                    else [],
                    "target_dtype": str(y.dtype),
                }
            )

        return info

    @staticmethod
    def check_data_quality(
        X: np.ndarray, y: Optional[np.ndarray] = None
    ) -> Dict[str, Any]:
        """Perform data quality checks"""
        issues = []
        warnings_list = []

        # Check for missing values
        if np.isnan(X).any():
            missing_count = np.isnan(X).sum()
            issues.append(f"Found {missing_count} missing values in features")

        # Check for infinite values
        if np.isinf(X).any():
            inf_count = np.isinf(X).sum()
            issues.append(f"Found {inf_count} infinite values in features")

        # Check for duplicate samples
        unique_samples = len(np.unique(X, axis=0))
        if unique_samples < X.shape[0]:
            duplicate_count = X.shape[0] - unique_samples
            warnings_list.append(f"Found {duplicate_count} duplicate samples")

        # Check for constant features
        feature_vars = np.var(X, axis=0)
        constant_features = np.sum(feature_vars == 0)
        if constant_features > 0:
            warnings_list.append(f"Found {constant_features} constant features")

        # Check target distribution if available
        if y is not None:
            class_counts = np.bincount(y)
            min_class_size = np.min(class_counts)
            max_class_size = np.max(class_counts)
            imbalance_ratio = max_class_size / min_class_size

            if imbalance_ratio > 10:
                warnings_list.append(
                    f"Severe class imbalance detected (ratio: {imbalance_ratio:.2f})"
                )

        return {
            "issues": issues,
            "warnings": warnings_list,
            "has_issues": len(issues) > 0,
            "quality_score": 1.0 - len(issues) * 0.2 - len(warnings_list) * 0.1,
        }

    @staticmethod
    def normalize_features(
        X: np.ndarray, method: str = "standard"
    ) -> Tuple[np.ndarray, Dict[str, Any]]:
        """Normalize features using specified method"""
        if method == "standard":
            from sklearn.preprocessing import StandardScaler

            scaler = StandardScaler()
        elif method == "minmax":
            from sklearn.preprocessing import MinMaxScaler

            scaler = MinMaxScaler()
        elif method == "robust":
            from sklearn.preprocessing import RobustScaler

            scaler = RobustScaler()
        else:
            raise ValueError(f"Unknown normalization method: {method}")

        X_normalized = scaler.fit_transform(X)

        return X_normalized, {
            "method": method,
            "scaler_params": scaler.get_params(),
            "fitted_scaler": scaler,
        }


class EvaluationUtils:
    """Utilities for evaluating machine unlearning experiments"""

    @staticmethod
    def calculate_classification_metrics(
        y_true: np.ndarray, y_pred: np.ndarray
    ) -> Dict[str, float]:
        """Calculate comprehensive classification metrics"""
        from sklearn.metrics import precision_recall_fscore_support, matthews_corrcoef

        accuracy = accuracy_score(y_true, y_pred)
        precision, recall, f1, _ = precision_recall_fscore_support(
            y_true, y_pred, average="weighted"
        )
        mcc = matthews_corrcoef(y_true, y_pred)

        return {
            "accuracy": accuracy,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "mcc": mcc,
        }

    @staticmethod
    def compare_models(
        original_metrics: Dict[str, float],
        unlearned_metrics: Dict[str, float],
        baseline_metrics: Optional[Dict[str, float]] = None,
    ) -> Dict[str, Any]:
        """Compare performance between original and unlearned models"""
        comparison = {}

        for metric in original_metrics:
            if metric in unlearned_metrics:
                original_val = original_metrics[metric]
                unlearned_val = unlearned_metrics[metric]

                # Calculate degradation
                degradation = (original_val - unlearned_val) / original_val * 100

                comparison[metric] = {
                    "original": original_val,
                    "unlearned": unlearned_val,
                    "degradation_percent": degradation,
                    "degradation_absolute": original_val - unlearned_val,
                }

                if baseline_metrics and metric in baseline_metrics:
                    baseline_val = baseline_metrics[metric]
                    comparison[metric]["baseline"] = baseline_val
                    comparison[metric]["vs_baseline_percent"] = (
                        (unlearned_val - baseline_val) / baseline_val * 100
                    )

        return comparison

    @staticmethod
    def create_unlearning_report(
        experiment_config: ExperimentConfig,
        results: Dict[str, Any],
        save_path: Optional[Union[str, Path]] = None,
    ) -> str:
        """Generate a comprehensive unlearning experiment report"""
        report_lines = [
            "# Machine Unlearning Experiment Report",
            f"**Experiment**: {experiment_config.experiment_name}",
            f"**Date**: {time.strftime('%Y-%m-%d %H:%M:%S')}",
            "",
            "## Configuration",
            f"- Unlearning Method: {experiment_config.unlearning_method}",
            f"- Forget Ratio: {experiment_config.forget_ratio:.1%}",
            f"- Test Ratio: {experiment_config.test_ratio:.1%}",
            f"- Random Seed: {experiment_config.random_seed}",
            "",
        ]

        # Add results section
        if "performance_metrics" in results:
            report_lines.extend(["## Performance Metrics", ""])
            for metric, values in results["performance_metrics"].items():
                if isinstance(values, dict):
                    report_lines.append(f"### {metric.title()}")
                    for key, value in values.items():
                        if isinstance(value, float):
                            report_lines.append(f"- {key}: {value:.4f}")
                        else:
                            report_lines.append(f"- {key}: {value}")
                    report_lines.append("")

        # Add timing information
        if "timing" in results:
            report_lines.extend(["## Timing Information", ""])
            for operation, duration in results["timing"].items():
                report_lines.append(f"- {operation}: {duration:.4f} seconds")
            report_lines.append("")

        report_content = "\n".join(report_lines)

        if save_path:
            with open(save_path, "w") as f:
                f.write(report_content)
            logger.info(f"Report saved to {save_path}")

        return report_content


class VisualizationUtils:
    """Utilities for creating visualizations in machine unlearning experiments"""

    @staticmethod
    def plot_class_distribution(
        y: np.ndarray,
        title: str = "Class Distribution",
        figsize: Tuple[int, int] = (8, 6),
    ) -> plt.Figure:
        """Plot class distribution"""
        fig, ax = plt.subplots(figsize=figsize)
        unique_classes, counts = np.unique(y, return_counts=True)

        bars = ax.bar(unique_classes, counts)
        ax.set_xlabel("Class")
        ax.set_ylabel("Count")
        ax.set_title(title)

        # Add count labels on bars
        for bar, count in zip(bars, counts):
            ax.text(
                bar.get_x() + bar.get_width() / 2,
                bar.get_height() + 0.1,
                str(count),
                ha="center",
                va="bottom",
            )

        plt.tight_layout()
        return fig

    @staticmethod
    def plot_performance_comparison(
        comparison_data: Dict[str, Dict[str, float]],
        title: str = "Model Performance Comparison",
        figsize: Tuple[int, int] = (12, 8),
    ) -> plt.Figure:
        """Plot comparison between original and unlearned model performance"""
        metrics = list(comparison_data.keys())
        original_scores = [comparison_data[m]["original"] for m in metrics]
        unlearned_scores = [comparison_data[m]["unlearned"] for m in metrics]

        x = np.arange(len(metrics))
        width = 0.35

        fig, ax = plt.subplots(figsize=figsize)
        bars1 = ax.bar(
            x - width / 2, original_scores, width, label="Original", alpha=0.8
        )
        bars2 = ax.bar(
            x + width / 2, unlearned_scores, width, label="Unlearned", alpha=0.8
        )

        ax.set_xlabel("Metrics")
        ax.set_ylabel("Score")
        ax.set_title(title)
        ax.set_xticks(x)
        ax.set_xticklabels(metrics, rotation=45)
        ax.legend()

        # Add value labels on bars
        def add_value_labels(bars):
            for bar in bars:
                height = bar.get_height()
                ax.text(
                    bar.get_x() + bar.get_width() / 2.0,
                    height + 0.01,
                    f"{height:.3f}",
                    ha="center",
                    va="bottom",
                )

        add_value_labels(bars1)
        add_value_labels(bars2)

        plt.tight_layout()
        return fig

    @staticmethod
    def plot_confusion_matrices(
        y_true: np.ndarray,
        y_pred_original: np.ndarray,
        y_pred_unlearned: np.ndarray,
        class_names: Optional[List[str]] = None,
        figsize: Tuple[int, int] = (12, 5),
    ) -> plt.Figure:
        """Plot confusion matrices for original and unlearned models"""
        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=figsize)

        cm_original = confusion_matrix(y_true, y_pred_original)
        cm_unlearned = confusion_matrix(y_true, y_pred_unlearned)

        sns.heatmap(
            cm_original,
            annot=True,
            fmt="d",
            ax=ax1,
            xticklabels=class_names,
            yticklabels=class_names,
        )
        ax1.set_title("Original Model")
        ax1.set_ylabel("True Label")
        ax1.set_xlabel("Predicted Label")

        sns.heatmap(
            cm_unlearned,
            annot=True,
            fmt="d",
            ax=ax2,
            xticklabels=class_names,
            yticklabels=class_names,
        )
        ax2.set_title("Unlearned Model")
        ax2.set_ylabel("True Label")
        ax2.set_xlabel("Predicted Label")

        plt.tight_layout()
        return fig


class FileUtils:
    """Utilities for file operations"""

    @staticmethod
    def ensure_directory(path: Union[str, Path]) -> Path:
        """Ensure directory exists, create if it doesn't"""
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @staticmethod
    def save_results(results: Dict[str, Any], filepath: Union[str, Path]) -> None:
        """Save experiment results to JSON file"""

        # Convert numpy arrays to lists for JSON serialization
        def convert_numpy(obj):
            if isinstance(obj, np.ndarray):
                return obj.tolist()
            elif isinstance(obj, np.integer):
                return int(obj)
            elif isinstance(obj, np.floating):
                return float(obj)
            elif isinstance(obj, dict):
                return {k: convert_numpy(v) for k, v in obj.items()}
            elif isinstance(obj, list):
                return [convert_numpy(item) for item in obj]
            return obj

        results_converted = convert_numpy(results)

        with open(filepath, "w") as f:
            json.dump(results_converted, f, indent=2, default=str)

        logger.info(f"Results saved to {filepath}")

    @staticmethod
    def load_results(filepath: Union[str, Path]) -> Dict[str, Any]:
        """Load experiment results from JSON file"""
        with open(filepath, "r") as f:
            results = json.load(f)

        logger.info(f"Results loaded from {filepath}")
        return results


# Example usage and testing
'''
if __name__ == "__main__":
    # Test logging setup
    logger = setup_logging("DEBUG")
    logger.info("Testing utils module")

    # Test timer
    with Timer("Sample operation"):
        time.sleep(0.1)

    # Test experiment config
    config = ExperimentConfig(
        experiment_name="test_experiment",
        forget_ratio=0.15,
        unlearning_method="gradient_ascent",
    )

    print("Experiment config created:", config.experiment_name)

    # Test data utils
    X = np.random.randn(100, 5)
    y = np.random.randint(0, 3, 100)

    data_info = DataUtils.get_data_info(X, y)
    print(
        "Data info:",
        data_info["n_samples"],
        "samples,",
        data_info["n_features"],
        "features",
    )

    quality_check = DataUtils.check_data_quality(X, y)
    print("Data quality score:", quality_check["quality_score"])

    print("Utils module tests completed successfully!")
'''
