import re

import numpy as np
import pandas as pd
import pytest

from causal_nest.dataset import (
    Dataset,
    FeatureType,
    FeatureTypeMap,
    MissingDataHandlingMethod,
    estimate_feature_importances,
    featured_only_data,
    handle_missing_data,
)
from causal_nest.discovery_models import BES


# Feature types
def test_feature_type_map_validates_type_as_enum_member():
    with pytest.raises(ValueError, match=r"Field type must be a FeatureType enum value"):
        _ = FeatureTypeMap(feature="foo", type="invalid")


def test_feature_type_map_with_valid_arguments_wont_raise_errors():
    tm = FeatureTypeMap(feature="foo", type=FeatureType.CATEGORICAL)
    assert tm


# Dataset
def test_dataset_initialization():
    df = pd.DataFrame([{"foo": "bar", "a": 1}])
    dataset = Dataset(
        data=df,
        target="foo",
        feature_mapping=[
            FeatureTypeMap(feature="foo", type=FeatureType.CATEGORICAL),
            FeatureTypeMap(feature="a", type=FeatureType.CONTINUOUS),
        ],
    )
    assert dataset.data["a"].equals(df["a"])
    assert dataset.target == "foo"
    assert len(dataset.feature_mapping) == 2
    assert dataset.feature_mapping[0].feature == "foo"
    assert dataset.feature_mapping[0].type == FeatureType.CATEGORICAL
    assert dataset.feature_mapping[1].feature == "a"
    assert dataset.feature_mapping[1].type == FeatureType.CONTINUOUS


def test_dataset_invalid_feature_mapping():
    df = pd.DataFrame([{"foo": "bar", "a": 1}])
    with pytest.raises(
        ValueError, match=r"Field 'feature_mapping' must not have keys that does not belong in the dataset."
    ):
        _ = Dataset(
            data=df,
            target="foo",
            feature_mapping=[
                FeatureTypeMap(feature="foo", type=FeatureType.CATEGORICAL),
                FeatureTypeMap(feature="test", type=FeatureType.CONTINUOUS),
            ],
        )


def test_dataset_with_no_missing_data():
    df = pd.DataFrame(
        [
            {"foo": 1, "bar": 2},
            {"foo": 3, "bar": 4},
            {"foo": 9, "bar": 8},
        ]
    )

    ds = Dataset(data=df, target="bar")
    updated_ds = handle_missing_data(ds, method=MissingDataHandlingMethod.DROP)
    assert updated_ds.data.shape[0] == 3
    assert updated_ds.data.isnull().sum().sum() == 0


def test_dataset_validates_data_field_as_pandas_dataframe():
    with pytest.raises(ValueError, match=r"Field 'data' must be a pandas dataframe"):
        _ = Dataset(data=[{"foo": "bar"}], target="foo", feature_mapping=[])


def test_dataset_validates_target_is_column_in_dataframe():
    with pytest.raises(ValueError, match=r"Field 'target' must exist in the dataframe"):
        _ = Dataset(data=pd.DataFrame([{"foo": "invalid"}]), target="bar", feature_mapping=[])


def test_dataset_with_valid_arguments_wont_raise_errors():
    dataset = Dataset(data=pd.DataFrame([{"foo": "bar"}]), target="foo", feature_mapping=[])
    assert dataset


def test_dataset_defines_a_default_feature_mapping():
    dataset = Dataset(data=pd.DataFrame([{"foo": "bar"}]), target="foo")
    assert dataset.feature_mapping == []


def test_dataset_validates_feature_mapping_has_no_duplicate_keys():
    with pytest.raises(
        ValueError, match=re.escape("Field 'feature_mapping' must not have duplicated keys. Found ['foo']")
    ):
        _ = Dataset(
            data=pd.DataFrame([{"foo": "bar", "a": 1}]),
            target="foo",
            feature_mapping=[
                FeatureTypeMap(feature="foo", type=FeatureType.CATEGORICAL),
                FeatureTypeMap(feature="foo", type=FeatureType.CONTINUOUS),
            ],
        )


def test_dataset_validates_feature_mapping_fields_belongs_to_dataset():
    with pytest.raises(
        ValueError,
        match=re.escape(
            "Field 'feature_mapping' must not have keys that does not belong in the dataset. Found ['test']"
        ),
    ):
        _ = Dataset(
            data=pd.DataFrame([{"foo": "bar", "a": 1}]),
            target="foo",
            feature_mapping=[
                FeatureTypeMap(feature="foo", type=FeatureType.CATEGORICAL),
                FeatureTypeMap(feature="test", type=FeatureType.CONTINUOUS),
            ],
        )


# Handle missing data
def test_handle_missing_data_does_not_mutate_the_dataset():
    df = pd.DataFrame(
        [
            {"foo": 1, "bar": 2},
            {"foo": None, "bar": None},
            {"foo": 9, "bar": 8},
        ]
    )

    ds = Dataset(data=df, target="bar")
    assert df.shape[0] == 3

    updated_ds = handle_missing_data(ds, method=MissingDataHandlingMethod.DROP)
    assert df.shape[0] == 3
    assert updated_ds.data.shape[0] == 2


def test_handle_missing_data_drop_method():
    df = pd.DataFrame(
        [
            {"foo": 1, "bar": 2},
            {"foo": None, "bar": None},
            {"foo": 9, "bar": 8},
        ]
    )

    ds = Dataset(data=df, target="bar")
    updated_ds = handle_missing_data(ds, method=MissingDataHandlingMethod.DROP)
    assert updated_ds.data.shape[0] == 2
    assert updated_ds.data.isnull().sum().sum() == 0


def test_handle_missing_data_fill_method():
    df = pd.DataFrame(
        [
            {"foo": 1, "bar": 2},
            {"foo": None, "bar": None},
            {"foo": 9, "bar": 8},
        ]
    )

    ds = Dataset(data=df, target="bar")
    updated_ds = handle_missing_data(ds, method=MissingDataHandlingMethod.FORWARD_FILL)
    assert updated_ds.data.shape[0] == 3
    assert updated_ds.data.isnull().sum().sum() == 0


def test_a_single_categorical_feature_is_encoded():
    df = pd.DataFrame({"c": ["x", "y", "x"], "n": [1.0, 2.0, 3.0]})
    ds = Dataset(data=df, target="n", feature_mapping=[FeatureTypeMap("c", FeatureType.CATEGORICAL)])
    assert ds.data["c"].tolist() == [0, 1, 0]


def test_encoding_does_not_modify_the_dataframe_of_the_caller():
    df = pd.DataFrame({"c": ["x", "y"], "d": ["k", "w"], "n": [1.0, 2.0]})
    mapping = [FeatureTypeMap(c, FeatureType.CATEGORICAL) for c in "cd"]
    Dataset(data=df, target="n", feature_mapping=mapping)
    assert df["c"].tolist() == ["x", "y"]


def test_ignorable_features_take_no_part_in_the_analysis():
    df = pd.DataFrame({"id": list("abcd") * 5, "x": np.arange(20.0), "y": np.arange(20.0) ** 2})
    ds = Dataset(
        data=df,
        target="y",
        feature_mapping=[FeatureTypeMap("id", FeatureType.IGNORABLE), FeatureTypeMap("x", FeatureType.CONTINUOUS)],
    )
    assert list(featured_only_data(ds).columns) == ["x", "y"]
    assert BES().is_method_allowed(ds)
    importances = {f.feature: f.importance for f in estimate_feature_importances(ds).feature_mapping}
    assert importances == {"id": 0.0, "x": 1.0}
