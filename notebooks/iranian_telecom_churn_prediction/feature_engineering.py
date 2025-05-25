"""
Feature engineering and selection strategies for telecom churn prediction.
This module contains additional feature engineering approaches with causal connections.
"""

import pandas as pd
import numpy as np

from sklearn.preprocessing import PowerTransformer
from sklearn.cluster import KMeans
from sklearn.feature_selection import SelectKBest, f_classif, RFE
from sklearn.decomposition import PCA
from sklearn.model_selection import train_test_split
from imblearn.over_sampling import SMOTE

def create_binned_features(df):
    """
    Create binned versions of numerical features.
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        pd.DataFrame: Dataframe with additional binned features
    """
    df_new = df.copy()
    
    # Select numerical columns excluding the target
    numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns
    numerical_cols = [col for col in numerical_cols if col != 'Churn']
    
    # Create binned features with adaptive number of bins
    for col in numerical_cols:
        # Determine number of bins based on data distribution
        unique_values = df[col].nunique()
        n_bins = min(5, max(2, int(np.sqrt(unique_values))))
        
        # Create binned feature
        df_new[f'{col}_binned'] = pd.qcut(df[col], n_bins, labels=False, duplicates='drop')
    
    return df_new

def create_power_transformed_features(df):
    """
    Apply power transformation to numerical features.
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        pd.DataFrame: Dataframe with additional power-transformed features
    """
    df_new = df.copy()
    
    # Select numerical columns excluding the target
    numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns
    numerical_cols = [col for col in numerical_cols if col != 'Churn']
    
    # Apply Yeo-Johnson transformation
    pt = PowerTransformer(method='yeo-johnson')
    transformed = pt.fit_transform(df[numerical_cols])
    
    # Add transformed features to dataframe
    for i, col in enumerate(numerical_cols):
        df_new[f'{col}_pt'] = transformed[:, i]
    
    return df_new

def create_log_features(df):
    """
    Create logarithmic transformations of numerical features.
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        pd.DataFrame: Dataframe with additional log-transformed features
    """
    df_new = df.copy()
    
    # Select numerical columns excluding the target
    numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns
    numerical_cols = [col for col in numerical_cols if col != 'Churn']
    
    # Create log features (with offset to handle zeros)
    for col in numerical_cols:
        min_val = df[col].min()
        offset = 1.0 if min_val >= 0 else abs(min_val) + 1.0
        df_new[f'log_{col}'] = np.log(df[col] + offset)
    
    return df_new

def create_cluster_features(df, n_clusters=5):
    """
    Create cluster membership features using KMeans.
    
    Args:
        df (pd.DataFrame): Input dataframe
        n_clusters (int): Number of clusters
        
    Returns:
        pd.DataFrame: Dataframe with additional cluster features
    """
    df_new = df.copy()
    
    # Select numerical columns excluding the target
    numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns
    numerical_cols = [col for col in numerical_cols if col != 'Churn']
    
    # Apply KMeans clustering
    kmeans = KMeans(n_clusters=n_clusters, random_state=42)
    clusters = kmeans.fit_predict(df[numerical_cols])
    
    # Add cluster membership as a feature
    df_new['cluster_membership'] = clusters
    
    # Add distance to cluster centers as features
    distances = kmeans.transform(df[numerical_cols])
    for i in range(n_clusters):
        df_new[f'distance_to_cluster_{i}'] = distances[:, i]
    
    return df_new

def create_customer_behavior_features(df):
    """
    Create features that capture customer behavior patterns with causal connections to churn.
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        pd.DataFrame: Dataframe with additional behavior features
    """
    df_new = df.copy()
    
    # Usage volatility (high volatility may indicate dissatisfaction)
    if 'Frequency of use' in df.columns and 'Seconds of Use' in df.columns:
        avg_call_duration = df['Seconds of Use'] / (df['Frequency of use'] + 1)
        df_new['usage_volatility'] = avg_call_duration.std() / (avg_call_duration.mean() + 1)
    
    # Customer engagement trend
    if 'Subscription  Length' in df.columns and 'Frequency of use' in df.columns:
        df_new['engagement_trend'] = df['Frequency of use'] / (df['Subscription  Length'] + 1)
    
    # Service problem severity
    if 'Call  Failure' in df.columns and 'Complains' in df.columns:
        df_new['service_problem_severity'] = df['Call  Failure'] * (df['Complains'] + 1)
    
    # Value for money perception
    if 'Customer Value' in df.columns and 'Charge  Amount' in df.columns:
        df_new['value_for_money'] = df['Customer Value'] / (df['Charge  Amount'] + 1)
    
    # Communication diversity
    if 'Distinct Called Numbers' in df.columns and 'Frequency of use' in df.columns:
        df_new['communication_diversity'] = df['Distinct Called Numbers'] / (df['Frequency of use'] + 1)
    
    # Customer lifecycle stage
    if 'Age' in df.columns and 'Subscription  Length' in df.columns:
        df_new['lifecycle_stage'] = df['Subscription  Length'] / (df['Age'] + 1)
    
    return df_new

def create_customer_satisfaction_index(df):
    """
    Create a customer satisfaction index based on service quality indicators.
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        pd.DataFrame: Dataframe with customer satisfaction features
    """
    df_new = df.copy()
    
    # Service quality components
    call_quality = 1 - (df['Call  Failure'] / (df['Frequency of use'] + 1))
    complaint_factor = 1 / (df['Complains'] + 1)
    
    # Usage satisfaction
    if 'Seconds of Use' in df.columns and 'Frequency of use' in df.columns:
        usage_satisfaction = np.minimum(1, df['Seconds of Use'] / (df['Frequency of use'] * 100 + 1))
    else:
        usage_satisfaction = 1
    
    # Value perception
    if 'Customer Value' in df.columns and 'Charge  Amount' in df.columns:
        value_perception = df['Customer Value'] / (df['Charge  Amount'] * 10 + 1)
        value_perception = np.minimum(1, value_perception)
    else:
        value_perception = 0.5
    
    # Calculate satisfaction index
    df_new['satisfaction_index'] = (call_quality * 0.3 + 
                                   complaint_factor * 0.3 + 
                                   usage_satisfaction * 0.2 + 
                                   value_perception * 0.2)
    
    # Normalize to 0-1 range
    df_new['satisfaction_index'] = (df_new['satisfaction_index'] - df_new['satisfaction_index'].min()) / \
                                  (df_new['satisfaction_index'].max() - df_new['satisfaction_index'].min() + 1e-10)
    
    return df_new

def create_customer_value_segments(df):
    """
    Create customer value segments based on usage and financial metrics.
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        pd.DataFrame: Dataframe with customer value segment features
    """
    df_new = df.copy()
    
    # Calculate value metrics
    if 'Customer Value' in df.columns and 'Subscription  Length' in df.columns:
        monthly_value = df['Customer Value'] / (df['Subscription  Length'] / 30 + 1)
        df_new['monthly_value'] = monthly_value
        
        # Create value segments
        df_new['value_segment'] = pd.qcut(monthly_value, 4, labels=[0, 1, 2, 3])
    
    # Calculate usage intensity
    if 'Frequency of use' in df.columns and 'Subscription  Length' in df.columns:
        usage_intensity = df['Frequency of use'] / (df['Subscription  Length'] + 1)
        df_new['usage_intensity'] = usage_intensity
        
        # Create usage segments
        df_new['usage_segment'] = pd.qcut(usage_intensity, 4, labels=[0, 1, 2, 3], duplicates='drop')
    
    # Combined value-usage matrix (2x2)
    if 'value_segment' in df_new.columns and 'usage_segment' in df_new.columns:
        # Convert to binary high/low
        high_value = (df_new['value_segment'] >= 2).astype(int)
        high_usage = (df_new['usage_segment'] >= 2).astype(int)
        
        # Create 2x2 segment matrix
        df_new['customer_segment'] = high_value * 2 + high_usage
        
        # Map to meaningful labels
        segment_map = {
            0: 'low_value_low_usage',
            1: 'low_value_high_usage',
            2: 'high_value_low_usage',
            3: 'high_value_high_usage'
        }
        
        # Create dummy variables for segments
        for segment_id, segment_name in segment_map.items():
            df_new[f'segment_{segment_name}'] = (df_new['customer_segment'] == segment_id).astype(int)
    
    return df_new

def create_causal_feature_set(df):
    """
    Create a comprehensive set of features with causal connections to churn.
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        pd.DataFrame: Dataframe with all causal features
    """
    # Apply all causal feature engineering steps
    df_new = df.copy()
    df_new = create_customer_behavior_features(df_new)
    df_new = create_customer_satisfaction_index(df_new)
    df_new = create_customer_value_segments(df_new)
    df_new = create_causal_features(df_new)
    
    return df_new

def create_all_feature_sets(df):
    """
    Create all feature sets from the original dataframe.
    
    Args:
        df (pd.DataFrame): Original dataframe
        
    Returns:
        dict: Dictionary of feature sets
    """
    
    
    feature_sets = {
        'baseline': df.astype('float'),
        'ratios': create_feature_ratios(df).astype('float'),
        'causal': create_causal_feature_set(df).astype('float'),
        'causal_ratios': create_feature_ratios(create_causal_feature_set(df)).astype('float'),
        'baseline_oversampled': create_oversampled(df).astype('float'),
        'causal_oversampled': create_oversampled(create_causal_feature_set(df)).astype('float'),
        'causal_univariate': create_feature_univariate(create_causal_feature_set(df)).astype('float'),
    }
    
    return feature_sets

# Feature engineering and selection functions
def create_feature_ratios(df):
    """
    Create ratio features from existing numerical features.
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        pd.DataFrame: Dataframe with additional ratio features
    """
    df_new = df.copy()
    
    # Usage intensity ratios
    df_new['Usage_per_Subscription'] = df['Seconds of Use'] / df['Subscription  Length']
    df_new['SMS_per_Call'] = df['Frequency of SMS'] / (df['Frequency of use'] + 1)  # Add 1 to avoid division by zero
    df_new['Distinct_Numbers_Ratio'] = df['Distinct Called Numbers'] / (df['Frequency of use'] + 1)
    
    # Customer value metrics
    df_new['Value_per_Second'] = df['Customer Value'] / (df['Seconds of Use'] + 1)
    df_new['Value_per_Call'] = df['Customer Value'] / (df['Frequency of use'] + 1)
    
    # Failure and complaint ratios
    df_new['Failure_per_Call'] = df['Call  Failure'] / (df['Frequency of use'] + 1)
    
    # Customer engagement metrics
    df_new['Call_Duration_Avg'] = df['Seconds of Use'] / (df['Frequency of use'] + 1)
    df_new['Calls_per_Day'] = df['Frequency of use'] / (df['Subscription  Length'] + 1)
    df_new['SMS_per_Day'] = df['Frequency of SMS'] / (df['Subscription  Length'] + 1)
    
    # Customer loyalty and value metrics
    df_new['Value_per_Month'] = df['Customer Value'] / (df['Subscription  Length'] / 30 + 1)
    df_new['Value_per_Age'] = df['Customer Value'] / (df['Age'] + 1)
    
    return df_new

def create_polynomial_features(df, degree=2, interaction_only=True):
    """
    Create polynomial features from existing numerical features.
    
    Args:
        df (pd.DataFrame): Input dataframe
        degree (int): Degree of polynomial features
        interaction_only (bool): Whether to include only interaction terms
        
    Returns:
        pd.DataFrame: Dataframe with additional polynomial features
    """
    from sklearn.preprocessing import PolynomialFeatures
    
    df_new = df.copy()
    
    # Select numerical columns excluding the target
    numerical_cols = df.select_dtypes(include=['int64', 'float64']).columns
    numerical_cols = [col for col in numerical_cols if col != 'Churn']
    
    # Create polynomial features
    poly = PolynomialFeatures(degree=degree, interaction_only=interaction_only, include_bias=False)
    poly_features = poly.fit_transform(df[numerical_cols])
    
    # Create feature names
    feature_names = poly.get_feature_names_out(numerical_cols)
    
    # Add polynomial features to dataframe
    poly_df = pd.DataFrame(poly_features, columns=feature_names)
    
    # Remove original features to avoid duplication
    poly_df = poly_df.iloc[:, len(numerical_cols):]
    
    # Concatenate with original dataframe
    df_new = pd.concat([df_new, poly_df], axis=1)
    
    return df_new

def create_causal_features(df):
    """
    Create features with potential causal relationships to churn.
    
    Args:
        df (pd.DataFrame): Input dataframe
        
    Returns:
        pd.DataFrame: Dataframe with additional causal features
    """
    df_new = df.copy()
    
    # Customer satisfaction and experience metrics
    # Higher complaint ratio and call failures likely cause dissatisfaction
    df_new['Complaint_Severity'] = df['Complains'] * (1 + df['Call  Failure'])
    
    # Customer loyalty metrics
    # Longer subscription with high usage indicates loyalty
    df_new['Loyalty_Index'] = df['Subscription  Length'] * df['Frequency of use'] / 100
    
    # Service quality metrics
    # Call failures per usage frequency indicates service quality issues
    df_new['Service_Quality'] = 1 - (df['Call  Failure'] / (df['Frequency of use'] + 1))
    
    # Value perception metrics
    # Higher charges with lower usage may cause perception of poor value
    df_new['Value_Perception'] = df['Seconds of Use'] / (df['Charge  Amount'] + 1)
    
    # Usage pattern changes
    # Ratio of SMS to calls may indicate changing communication preferences
    df_new['Communication_Preference'] = df['Frequency of SMS'] / (df['Frequency of use'] + 1)
    
    # Customer engagement depth
    # More distinct numbers called indicates broader network engagement
    df_new['Network_Breadth'] = df['Distinct Called Numbers'] / (df['Frequency of use'] + 1)
    
    # Customer lifecycle stage
    # Combination of age and subscription length indicates lifecycle stage
    df_new['Customer_Lifecycle'] = df['Age'] * df['Subscription  Length'] / 100
    
    # Price sensitivity
    # Charge amount relative to customer value indicates price sensitivity
    df_new['Price_Sensitivity'] = df['Charge  Amount'] / (df['Customer Value'] + 1)
    
    return df_new

def create_oversampled(df):
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df.drop('Churn', axis=1), df['Churn'], test_size=0.2, random_state=42, stratify=df['Churn']
    )

    feature_names = X_train.columns.tolist()

    oversampler = SMOTE(random_state=42)

    X_train_array, y_train_array = oversampler.fit_resample(X_train, y_train)
    X_train = pd.DataFrame(X_train_array, columns=feature_names)
    y_train = pd.Series(y_train_array)
    
    new_df = X_train.copy()
    new_df['Churn'] = y_train

    return new_df

def create_feature_univariate(df, k=10):
    selector = SelectKBest(score_func=f_classif, k=k)
    
    # Split data
    X_train, X_test, y_train, y_test = train_test_split(
        df.drop('Churn', axis=1), df['Churn'], test_size=0.2, random_state=42, stratify=df['Churn']
    )

    selector.fit_transform(X_train, y_train)
    selector.transform(X_test)
    
    # Get indices of selected features
    selected_indices = selector.get_support(indices=True)
    selected_feature_names = X_train.columns[selected_indices].tolist()
    columns_to_select = selected_feature_names + ['Churn']

    return df[columns_to_select]

def select_features_univariate(X_train, y_train, X_test, k=10):
    """
    Select top k features using univariate statistical tests.
    
    Args:
        X_train (pd.DataFrame): Training features
        y_train (pd.Series): Training target
        X_test (pd.DataFrame): Test features
        k (int): Number of features to select
        
    Returns:
        tuple: X_train_selected, X_test_selected, selected_feature_names
    """
    selector = SelectKBest(score_func=f_classif, k=k)
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_test_selected = selector.transform(X_test)
    
    # Get indices of selected features
    selected_indices = selector.get_support(indices=True)
    selected_feature_names = X_train.columns[selected_indices].tolist()
    
    # Convert to DataFrame with feature names
    X_train_selected = pd.DataFrame(X_train_selected, columns=selected_feature_names)
    X_test_selected = pd.DataFrame(X_test_selected, columns=selected_feature_names)
    
    return X_train_selected, X_test_selected, selected_feature_names

def select_features_rfe(X_train, y_train, X_test, estimator, n_features_to_select=10):
    """
    Select features using Recursive Feature Elimination.
    
    Args:
        X_train (pd.DataFrame): Training features
        y_train (pd.Series): Training target
        X_test (pd.DataFrame): Test features
        estimator: Estimator to use for feature selection
        n_features_to_select (int): Number of features to select
        
    Returns:
        tuple: X_train_selected, X_test_selected, selected_feature_names
    """
    selector = RFE(estimator=estimator, n_features_to_select=n_features_to_select)
    X_train_selected = selector.fit_transform(X_train, y_train)
    X_test_selected = selector.transform(X_test)
    
    # Get indices of selected features
    selected_indices = selector.get_support(indices=True)
    selected_feature_names = X_train.columns[selected_indices].tolist()
    
    # Convert to DataFrame with feature names
    X_train_selected = pd.DataFrame(X_train_selected, columns=selected_feature_names)
    X_test_selected = pd.DataFrame(X_test_selected, columns=selected_feature_names)
    
    return X_train_selected, X_test_selected, selected_feature_names

def apply_pca(X_train, X_test, n_components=None, variance_threshold=0.95):
    """
    Apply Principal Component Analysis for dimensionality reduction.
    
    Args:
        X_train (pd.DataFrame): Training features
        X_test (pd.DataFrame): Test features
        n_components (int, optional): Number of components to keep
        variance_threshold (float): Minimum cumulative explained variance
        
    Returns:
        tuple: X_train_pca, X_test_pca, pca, component_names
    """
    if n_components is None:
        # Determine number of components to keep based on variance threshold
        pca_full = PCA()
        pca_full.fit(X_train)
        cumulative_variance = np.cumsum(pca_full.explained_variance_ratio_)
        n_components = np.argmax(cumulative_variance >= variance_threshold) + 1
    
    pca = PCA(n_components=n_components)
    X_train_pca = pca.fit_transform(X_train)
    X_test_pca = pca.transform(X_test)
    
    # Create component names
    component_names = [f'PC{i+1}' for i in range(n_components)]
    
    # Convert to DataFrame with component names
    X_train_pca = pd.DataFrame(X_train_pca, columns=component_names)
    X_test_pca = pd.DataFrame(X_test_pca, columns=component_names)
    
    return X_train_pca, X_test_pca, pca, component_names