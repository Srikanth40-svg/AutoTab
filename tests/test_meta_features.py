import numpy as np
from autotab.meta_features.basic import BasicExtractor
from autotab.meta_features.statistical import StatisticalExtractor
from autotab.meta_features.quality import QualityExtractor
from autotab.meta_features.extractor import CompositeExtractor


def test_basic_extractor(mock_dataset, mock_imbalanced_dataset):
    ext = BasicExtractor()
    features = ext.extract(mock_dataset)
    
    assert features["basic_n_samples"] == 5.0
    assert features["basic_n_features"] == 3.0
    assert features["basic_dimensionality"] == 3.0 / 5.0
    assert features["basic_missing_pct"] == 0.0
    assert features["basic_numeric_ratio"] == 2.0 / 3.0
    assert features["basic_categorical_ratio"] == 1.0 / 3.0
    assert features["basic_n_classes"] == 2.0
    # Classes: 3 zeros, 2 ones -> 3/2 = 1.5
    assert np.isclose(features["basic_class_imbalance"], 1.5)
    
    # Test imbalance edge case
    imb_features = ext.extract(mock_imbalanced_dataset)
    assert np.isclose(imb_features["basic_class_imbalance"], 99.0)


def test_statistical_extractor(mock_dataset):
    ext = StatisticalExtractor()
    features = ext.extract(mock_dataset)
    
    # Verify exact keys exist
    for name in ext.feature_names:
        assert name in features
        assert isinstance(features[name], float)
        
    assert features["stat_mean_of_means"] > 0
    assert features["stat_mean_of_variances"] > 0
    
    # Values should not be NaN
    assert not np.isnan(features["stat_mean_of_skewness"])
    assert not np.isnan(features["stat_mean_of_kurtosis"])


def test_quality_extractor(mock_dataset):
    ext = QualityExtractor()
    features = ext.extract(mock_dataset)
    
    assert "quality_feature_redundancy" in features
    assert "quality_zero_variance_ratio" in features
    assert "quality_intrinsic_dimensionality" in features
    
    assert features["quality_zero_variance_ratio"] == 0.0
    # Redundancy might be high since num1 and num2 are perfectly correlated in the mock dataset (10x multiplier)
    assert features["quality_feature_redundancy"] > 0.0


def test_composite_extractor(mock_dataset):
    ext = CompositeExtractor()
    features = ext.extract(mock_dataset)
    
    assert "basic_n_samples" in features
    assert "stat_mean_of_means" in features
    assert "quality_zero_variance_ratio" in features
    
    df = ext.to_dataframe(mock_dataset)
    assert len(df) == 1
    assert "basic_n_samples" in df.columns
    
    json_str = ext.to_json(mock_dataset)
    assert "basic_n_samples" in json_str
