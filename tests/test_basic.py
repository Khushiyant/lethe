"""
Basic tests for Lethe ML library functionality
"""

import numpy as np
from sklearn.ensemble import RandomForestClassifier
from sklearn.datasets import make_classification
import pytest
# Import Lethe components
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent / "src"))

from lethe.tools.dataset import Dataset, DatasetType
from lethe.algo import NaiveRetraining, UnlearningAlgorithmFactory
from lethe.eval import UnlearningEvaluator
from lethe.verify import UnlearningVerifier
from lethe import quick_unlearn


class TestDataset:
    """Test Dataset functionality"""
    
    def test_dataset_creation(self):
        """Test basic dataset creation"""
        X = np.random.rand(100, 5)
        y = np.random.randint(0, 3, 100)
        
        dataset = Dataset(X=X, y=y, dataset_type=DatasetType.CLASSIFICATION)
        
        assert dataset.n_samples == 100
        assert dataset.n_features == 5
        assert dataset.has_labels
        assert dataset.dataset_type == DatasetType.CLASSIFICATION
    
    def test_dataset_without_labels(self):
        """Test dataset creation without labels"""
        X = np.random.rand(50, 3)
        
        dataset = Dataset(X=X, dataset_type=DatasetType.TABULAR)
        
        assert dataset.n_samples == 50
        assert dataset.n_features == 3
        assert not dataset.has_labels
    
    def test_dataset_validation(self):
        """Test dataset input validation"""
        with pytest.raises(ValueError):
            # Should fail with 1D array
            Dataset(X=np.array([1, 2, 3]))


class TestUnlearningAlgorithms:
    """Test unlearning algorithms"""
    
    @pytest.fixture
    def sample_data(self):
        """Create sample data for testing"""
        X, y = make_classification(
            n_samples=200, 
            n_features=10, 
            n_classes=3,
            n_informative=8,
            n_redundant=2,
            random_state=42
        )
        
        forget_data = Dataset(X=X[:20], y=y[:20])
        retain_data = Dataset(X=X[20:], y=y[20:])
        
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X, y)
        
        return model, forget_data, retain_data
    
    def test_naive_retraining(self, sample_data):
        """Test naive retraining algorithm"""
        model, forget_data, retain_data = sample_data
        
        algorithm = NaiveRetraining()
        result = algorithm.unlearn(model, forget_data, retain_data)
        
        assert result.method == "naive_retraining"
        assert result.unlearned_model is not None
        assert hasattr(result.unlearned_model, 'predict')
        assert result.execution_time > 0
    
    def test_algorithm_factory(self, sample_data):
        """Test algorithm factory"""
        model, forget_data, retain_data = sample_data
        
        factory = UnlearningAlgorithmFactory()
        
        # Test naive retraining
        algorithm = factory.create_algorithm("naive_retraining")
        result = algorithm.unlearn(model, forget_data, retain_data)
        
        assert result.method == "naive_retraining"
        assert result.unlearned_model is not None
    
    def test_invalid_algorithm(self):
        """Test factory with invalid algorithm name"""
        factory = UnlearningAlgorithmFactory()
        
        with pytest.raises(ValueError):
            factory.create_algorithm("invalid_method")


class TestEvaluation:
    """Test evaluation functionality"""
    
    @pytest.fixture
    def evaluation_setup(self):
        """Setup for evaluation tests"""
        X, y = make_classification(n_samples=150, n_features=8, n_classes=2, random_state=42)
        
        # Split data
        forget_data = Dataset(X=X[:15], y=y[:15])
        retain_data = Dataset(X=X[15:100], y=y[15:100])
        test_data = Dataset(X=X[100:], y=y[100:])
        
        # Train model and perform unlearning
        model = RandomForestClassifier(n_estimators=10, random_state=42)
        model.fit(X[:100], y[:100])  # Train on forget + retain
        
        algorithm = NaiveRetraining()
        unlearning_result = algorithm.unlearn(model, forget_data, retain_data)
        
        return unlearning_result, test_data, forget_data, retain_data
    
    def test_evaluation_basic(self, evaluation_setup):
        """Test basic evaluation functionality"""
        unlearning_result, test_data, forget_data, retain_data = evaluation_setup
        
        evaluator = UnlearningEvaluator()
        
        # Create data split for evaluation
        from lethe.tools.dataset import UnlearningDataSplit
        import numpy as np
        
        # Create combined dataset
        train_X = np.vstack([forget_data.X, retain_data.X])
        train_y = np.concatenate([forget_data.y, retain_data.y])
        train_data = Dataset(X=train_X, y=train_y)
        
        data_split = UnlearningDataSplit(
            train=train_data,
            test=test_data,
            forget=forget_data,
            retain=retain_data,
            forget_indices=list(range(forget_data.n_samples))
        )
        
        eval_result = evaluator.evaluate_unlearning(
            original_model=unlearning_result.original_model,
            unlearned_model=unlearning_result.unlearned_model,
            data_split=data_split
        )
        
        assert eval_result.original_metrics is not None
        assert eval_result.unlearned_metrics is not None
        assert eval_result.execution_time >= 0


class TestVerification:
    """Test verification functionality"""
    
    @pytest.fixture
    def verification_setup(self):
        """Setup for verification tests"""
        X, y = make_classification(n_samples=200, n_features=10, n_classes=2, random_state=42)
        
        # Create datasets
        forget_data = Dataset(X=X[:20], y=y[:20])
        retain_data = Dataset(X=X[20:120], y=y[20:120])
        test_data = Dataset(X=X[120:], y=y[120:])
        
        # Train models
        original_model = RandomForestClassifier(n_estimators=10, random_state=42)
        original_model.fit(X[:120], y[:120])
        
        unlearned_model = RandomForestClassifier(n_estimators=10, random_state=42)
        unlearned_model.fit(X[20:120], y[20:120])  # Train without forget data
        
        return original_model, unlearned_model, forget_data, retain_data, test_data
    
    def test_verification_basic(self, verification_setup):
        """Test basic verification functionality"""
        original_model, unlearned_model, forget_data, retain_data, test_data = verification_setup
        
        verifier = UnlearningVerifier()
        
        # Create data split for verification
        from lethe.tools.dataset import UnlearningDataSplit
        import numpy as np
        
        # Create combined dataset
        train_X = np.vstack([forget_data.X, retain_data.X])
        train_y = np.concatenate([forget_data.y, retain_data.y])
        train_data = Dataset(X=train_X, y=train_y)
        
        data_split = UnlearningDataSplit(
            train=train_data,
            test=test_data,
            forget=forget_data,
            retain=retain_data,
            forget_indices=list(range(forget_data.n_samples))
        )
        
        result = verifier.verify_unlearning(
            original_model=original_model,
            unlearned_model=unlearned_model,
            data_split=data_split
        )
        
        assert isinstance(result.overall_score, float)
        assert 0 <= result.overall_score <= 1
        assert isinstance(result.passed, bool)


class TestQuickUnlearn:
    """Test the quick_unlearn convenience function"""
    
    def test_quick_unlearn_basic(self):
        """Test quick_unlearn function"""
        X, y = make_classification(n_samples=100, n_features=5, n_classes=2, random_state=42)
        
        forget_data = Dataset(X=X[:10], y=y[:10])
        retain_data = Dataset(X=X[10:], y=y[10:])
        
        model = RandomForestClassifier(n_estimators=5, random_state=42)
        model.fit(X, y)
        
        result = quick_unlearn(
            model=model,
            method="naive_retraining",
            forget_data=forget_data,
            retain_data=retain_data
        )
        
        assert 'unlearning_result' in result
        assert 'evaluation' in result
        assert 'verification' in result
        
        assert result['unlearning_result'].method == "naive_retraining"
        assert result['evaluation'].unlearning_quality >= 0


class TestIntegration:
    """Integration tests"""
    
    def test_full_pipeline(self):
        """Test complete unlearning pipeline"""
        # Create synthetic dataset
        X, y = make_classification(
            n_samples=300, 
            n_features=15, 
            n_classes=3,
            n_informative=10,
            n_redundant=5,
            random_state=42
        )
        
        # Split data
        forget_size = 30
        retain_size = 200
        
        forget_data = Dataset(X=X[:forget_size], y=y[:forget_size])
        retain_data = Dataset(X=X[forget_size:forget_size+retain_size], y=y[forget_size:forget_size+retain_size])
        
        # Train original model
        original_model = RandomForestClassifier(n_estimators=20, random_state=42)
        original_model.fit(X[:forget_size+retain_size], y[:forget_size+retain_size])
        
        # Test multiple unlearning methods
        methods = ["naive_retraining"]  # Start with naive_retraining
        
        for method in methods:
            result = quick_unlearn(
                model=original_model,
                method=method,
                forget_data=forget_data,
                retain_data=retain_data
            )
            
            # Verify results structure
            assert 'unlearning_result' in result
            assert 'evaluation' in result
            assert 'verification' in result
            
            # Verify unlearning worked
            unlearning_result = result['unlearning_result']
            assert unlearning_result.unlearned_model is not None
            assert unlearning_result.execution_time > 0
            
            # Verify evaluation worked
            evaluation = result['evaluation']
            assert evaluation.original_metrics is not None
            assert evaluation.unlearned_metrics is not None
            
            # Verify verification worked
            verification = result['verification']
            assert isinstance(verification.overall_score, float)


if __name__ == "__main__":
    pytest.main([__file__, "-v"])
