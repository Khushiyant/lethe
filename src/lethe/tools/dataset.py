from pydantic import BaseModel, Field, field_validator, ConfigDict
from typing import List, Optional, Dict, Any, Union
import numpy as np
from enum import Enum
from pathlib import Path
import pandas as pd


class DatasetType(str, Enum):
    """Supported dataset types for machine unlearning"""

    CLASSIFICATION = "classification"
    REGRESSION = "regression"
    TABULAR = "tabular"
    IMAGE = "image"
    TEXT = "text"


class Dataset(BaseModel):
    """
    Supports various data types for machine unlearning scenarios.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    X: np.ndarray = Field(..., description="Features matrix")
    y: Optional[np.ndarray] = Field(None, description="Labels/targets")
    feature_names: Optional[List[str]] = Field(None, description="Feature column names")
    target_names: Optional[List[str]] = Field(None, description="Target class names")
    dataset_type: DatasetType = Field(
        DatasetType.TABULAR, description="Type of dataset"
    )
    metadata: Dict[str, Any] = Field(
        default_factory=dict, description="Additional metadata"
    )

    @field_validator("X")
    @classmethod
    def validate_features(cls, v):
        if not isinstance(v, np.ndarray):
            raise ValueError("X must be a numpy array")
        if v.ndim != 2:
            raise ValueError("X must be a 2D array (samples x features)")
        return v

    @field_validator("y")
    @classmethod
    def validate_targets(cls, v, info):
        if v is not None:
            if not isinstance(v, np.ndarray):
                raise ValueError("y must be a numpy array")
            x_val = info.data.get("X")
            if x_val is not None and len(v) != x_val.shape[0]:
                raise ValueError("X and y must have same number of samples")
        return v

    @field_validator("feature_names")
    @classmethod
    def validate_feature_names(cls, v, info):
        x_val = info.data.get("X")
        if v is not None and x_val is not None:
            if len(v) != x_val.shape[1]:
                raise ValueError(
                    "Number of feature names must match number of features"
                )
        return v

    @property
    def n_samples(self) -> int:
        """Number of samples in the dataset"""
        return self.X.shape[0]

    @property
    def n_features(self) -> int:
        """Number of features in the dataset"""
        return self.X.shape[1]

    @property
    def has_labels(self) -> bool:
        """Check if dataset has labels"""
        return self.y is not None


class UnlearningDataSplit(BaseModel):
    """
    Specialized data split for machine unlearning experiments.
    Contains train, forget, retain, and test splits.
    """

    model_config = ConfigDict(arbitrary_types_allowed=True)

    train: Dataset = Field(..., description="Full training dataset")
    forget: Dataset = Field(..., description="Data to be forgotten")
    retain: Dataset = Field(..., description="Data to be retained")
    test: Dataset = Field(..., description="Test dataset")
    forget_indices: List[int] = Field(
        ..., description="Indices of forgotten samples in original training set"
    )

    @field_validator("forget", "retain")
    @classmethod
    def validate_splits(cls, v, info):
        train = info.data.get("train")
        if train is not None and v.n_samples > train.n_samples:
            raise ValueError("Split cannot be larger than training set")
        return v


class DatasetLoader:
    """
    for various data sources commonly used in machine unlearning research.
    """

    @staticmethod
    def load_iris() -> Dataset:
        """Load the classic Iris dataset"""
        from sklearn.datasets import load_iris

        iris = load_iris()
        return Dataset(
            X=iris.data,
            y=iris.target,
            feature_names=list(iris.feature_names),  # Convert to list if needed
            target_names=list(iris.target_names),  # Convert to list if needed
            dataset_type=DatasetType.CLASSIFICATION,
            metadata={"source": "sklearn.datasets.load_iris"},
        )

    @staticmethod
    def load_wine() -> Dataset:
        """Load the Wine dataset"""
        from sklearn.datasets import load_wine

        wine = load_wine()
        return Dataset(
            X=wine.data,
            y=wine.target,
            feature_names=list(wine.feature_names),
            target_names=list(wine.target_names),
            dataset_type=DatasetType.CLASSIFICATION,
            metadata={"source": "sklearn.datasets.load_wine"},
        )

    @staticmethod
    def load_breast_cancer() -> Dataset:
        """Load the Breast Cancer Wisconsin dataset"""
        from sklearn.datasets import load_breast_cancer

        cancer = load_breast_cancer()
        return Dataset(
            X=cancer.data,
            y=cancer.target,
            feature_names=list(cancer.feature_names),
            target_names=list(cancer.target_names),
            dataset_type=DatasetType.CLASSIFICATION,
            metadata={"source": "sklearn.datasets.load_breast_cancer"},
        )

    @staticmethod
    def load_from_csv(
        filepath: Union[str, Path],
        target_column: Optional[str] = None,
        feature_columns: Optional[List[str]] = None,
        **kwargs,
    ) -> Dataset:
        """
        Load dataset from CSV file with flexible configuration

        Args:
            filepath: Path to CSV file
            target_column: Name of target column (if None, creates unsupervised dataset)
            feature_columns: List of feature columns (if None, uses all except target)
            **kwargs: Additional arguments passed to pd.read_csv
        """
        df = pd.read_csv(filepath, **kwargs)

        if target_column and target_column not in df.columns:
            raise ValueError(f"Target column '{target_column}' not found in CSV")

        if feature_columns:
            missing_cols = set(feature_columns) - set(df.columns)
            if missing_cols:
                raise ValueError(f"Feature columns not found: {missing_cols}")
            X = df[feature_columns].values
        else:
            if target_column:
                X = df.drop(columns=[target_column]).values
                feature_columns = df.drop(columns=[target_column]).columns.tolist()
            else:
                X = df.values
                feature_columns = df.columns.tolist()

        y = df[target_column].values if target_column else None

        # Determine dataset type
        dataset_type = DatasetType.TABULAR
        if target_column:
            if pd.api.types.is_numeric_dtype(df[target_column]):
                if df[target_column].nunique() <= 20:  # Heuristic for classification
                    dataset_type = DatasetType.CLASSIFICATION
                else:
                    dataset_type = DatasetType.REGRESSION

        return Dataset(
            X=X.astype(np.float32),
            y=y,
            feature_names=feature_columns,
            dataset_type=dataset_type,
            metadata={
                "source": str(filepath),
                "original_shape": df.shape,
                "dtypes": df.dtypes.to_dict(),
            },
        )

    @staticmethod
    def load_from_arrays(
        X: np.ndarray,
        y: Optional[np.ndarray] = None,
        feature_names: Optional[List[str]] = None,
        target_names: Optional[List[str]] = None,
        dataset_type: DatasetType = DatasetType.TABULAR,
        metadata: Optional[Dict[str, Any]] = None,
    ) -> Dataset:
        """
        Create dataset from numpy arrays with validation
        """
        return Dataset(
            X=X,
            y=y,
            feature_names=feature_names,
            target_names=target_names,
            dataset_type=dataset_type,
            metadata=metadata or {},
        )

    @staticmethod
    def create_synthetic_classification(
        n_samples: int = 1000,
        n_features: int = 10,
        n_classes: int = 2,
        random_state: Optional[int] = None,
    ) -> Dataset:
        """Create synthetic classification dataset with automatic parameter validation"""
        from sklearn.datasets import make_classification
        import math

        # Auto-calculate n_informative to satisfy sklearn constraints
        # Constraint: n_classes * n_clusters_per_class <= 2^n_informative
        # Default n_clusters_per_class = 2
        min_informative = max(2, math.ceil(math.log2(n_classes * 2)))
        n_informative = min(n_features, min_informative)

        # Adjust n_clusters_per_class if needed for many classes
        n_clusters_per_class = 1 if n_classes > 4 else 2

        X, y = make_classification(
            n_samples=n_samples,
            n_features=n_features,
            n_classes=n_classes,
            n_informative=n_informative,
            n_clusters_per_class=n_clusters_per_class,
            random_state=random_state,
        )

        feature_names = [f"feature_{i}" for i in range(n_features)]
        target_names = [f"class_{i}" for i in range(n_classes)]

        return Dataset(
            X=X,
            y=y,
            feature_names=feature_names,
            target_names=target_names,
            dataset_type=DatasetType.CLASSIFICATION,
            metadata={
                "source": "sklearn.datasets.make_classification",
                "synthetic": True,
                "n_informative": n_informative,
                "n_clusters_per_class": n_clusters_per_class,
                "random_state": random_state,
            },
        )


class UnlearningDataSplitter:
    """
    Specialized data splitter for machine unlearning experiments.
    Creates train/forget/retain/test splits with proper validation.
    """

    @staticmethod
    def create_unlearning_split(
        dataset: Dataset,
        forget_ratio: float = 0.1,
        test_ratio: float = 0.2,
        random_state: Optional[int] = None,
        stratify: bool = True,
    ) -> UnlearningDataSplit:
        """
        Create specialized split for unlearning experiments

        Args:
            dataset: Input dataset
            forget_ratio: Proportion of training data to forget
            test_ratio: Proportion of data for testing
            random_state: Random seed for reproducibility
            stratify: Whether to stratify splits (for classification)
        """
        from sklearn.model_selection import train_test_split

        # First split: train/test
        X_train, X_test, y_train, y_test = train_test_split(
            dataset.X,
            dataset.y,
            test_size=test_ratio,
            random_state=random_state,
            stratify=dataset.y if stratify and dataset.y is not None else None,
        )

        # Second split: retain/forget from training data
        X_retain, X_forget, y_retain, y_forget = train_test_split(
            X_train,
            y_train,
            test_size=forget_ratio,
            random_state=random_state,
            stratify=y_train if stratify and y_train is not None else None,
        )

        # Create full training set (retain + forget)
        X_full_train = np.vstack([X_retain, X_forget])
        y_full_train = np.hstack([y_retain, y_forget]) if y_retain is not None else None

        # Track forget indices in the full training set
        forget_indices = list(range(len(X_retain), len(X_retain) + len(X_forget)))

        # Create dataset objects
        train_dataset = Dataset(
            X=X_full_train,
            y=y_full_train,
            feature_names=dataset.feature_names,
            target_names=dataset.target_names,
            dataset_type=dataset.dataset_type,
            metadata={**dataset.metadata, "split": "train"},
        )

        forget_dataset = Dataset(
            X=X_forget,
            y=y_forget,
            feature_names=dataset.feature_names,
            target_names=dataset.target_names,
            dataset_type=dataset.dataset_type,
            metadata={**dataset.metadata, "split": "forget"},
        )

        retain_dataset = Dataset(
            X=X_retain,
            y=y_retain,
            feature_names=dataset.feature_names,
            target_names=dataset.target_names,
            dataset_type=dataset.dataset_type,
            metadata={**dataset.metadata, "split": "retain"},
        )

        test_dataset = Dataset(
            X=X_test,
            y=y_test,
            feature_names=dataset.feature_names,
            target_names=dataset.target_names,
            dataset_type=dataset.dataset_type,
            metadata={**dataset.metadata, "split": "test"},
        )

        return UnlearningDataSplit(
            train=train_dataset,
            forget=forget_dataset,
            retain=retain_dataset,
            test=test_dataset,
            forget_indices=forget_indices,
        )


# Usage examples
'''
if __name__ == "__main__":
    # Test basic dataset loading
    loader = DatasetLoader()

    # Load standard datasets
    iris = loader.load_iris()
    print(f"Iris dataset: {iris.n_samples} samples, {iris.n_features} features")
    print(f"Dataset type: {iris.dataset_type}")
    print(f"Has labels: {iris.has_labels}")

    # Create synthetic dataset
    synthetic = loader.create_synthetic_classification(n_samples=500, n_features=8)
    print(
        f"Synthetic dataset: {synthetic.n_samples} samples, {synthetic.n_features} features"
    )

    # Create unlearning split
    splitter = UnlearningDataSplitter()
    split = splitter.create_unlearning_split(iris, forget_ratio=0.15, test_ratio=0.3)

    print(f"Train: {split.train.n_samples} samples")
    print(f"Forget: {split.forget.n_samples} samples")
    print(f"Retain: {split.retain.n_samples} samples")
    print(f"Test: {split.test.n_samples} samples")
    print(f"Forget indices: {split.forget_indices}")
'''