# =============================================================================
# COMP3134 Group Project: Customer Segmentation with K-Means Clustering
# Complete implementation from data preprocessing to clustering analysis
# =============================================================================

import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import StandardScaler
import warnings
import os
from sklearn.decomposition import PCA

warnings.filterwarnings('ignore')

category_list = []

# Load data
def load_data():
    """
    Load data, return dataframes
    """
    global category_list
    print("=" * 60)
    print("STEP 1: DATA LOADING AND BASIC EXPLORATION")
    print("=" * 60)
    
    # Load datasets
    try:
        customers_df = pd.read_csv("data/customers_5.csv")
        sales_df = pd.read_csv("data/sales_5.csv") 
        products_df = pd.read_csv("data/products_5.csv")
        print("[SUCCESS] Successfully loaded all datasets")
    except FileNotFoundError as e:
        print(f"[ERROR] Error loading files: {e}")
        return None, None, None
    
    # Basic information about each dataset
    print("-" * 40)
    print(f"Customers dataset's shape: {customers_df.shape}")
    print(f"Sales dataset's shape: {sales_df.shape}") 
    print(f"Products dataset's shape: {products_df.shape}")
    
    # Check for missing values
    customer_missing = customers_df.isnull().sum().sum()
    sales_missing = sales_df.isnull().sum().sum()
    products_missing = products_df.isnull().sum().sum() 
    if customer_missing or sales_missing or products_missing:
        print("\n[INFO] Missing values in each dataset:")
        print("Customers:", customer_missing)
        print("Sales:", sales_missing)
        print("Products:", products_missing)
    
    category_list = products_df['Category'].dropna().unique().tolist()
    
    return customers_df, sales_df, products_df


# data preprocessing and merging
def fill_missing_values(df, column, method):
    if df[column].isnull().sum() > 0:
        original_missing_count = df[column].isnull().sum()
        if method == 'mode':
            fill_value = df[column].mode()[0]
            df[column].fillna(fill_value, inplace=True)
            print(f"   - Filled {original_missing_count} missing '{column}' values with mode: {fill_value}")
        elif method == 'median':
            fill_value = df[column].median()
            df[column].fillna(fill_value, inplace=True)
            print(f"   - Filled {original_missing_count} missing '{column}' values with median: {fill_value}")
            
def preprocess_and_merge_data(customers_df, sales_df, products_df):
    """
    preprocess data
    """
    print("\n" + "=" * 60)
    print("STEP 2: DATA PREPROCESSING AND MERGING")
    print("=" * 60)
    
    # Create copies to avoid modifying original data
    customers = customers_df.copy()
    sales = sales_df.copy()
    products = products_df.copy()
    
    # Handle missing values in customers data
    print("\n[INFO] Handling missing values in customers data...")



    fill_missing_values(customers, 'Gender', 'mode')
    fill_missing_values(customers, 'Age', 'median')
    fill_missing_values(customers, 'Payment method', 'mode')

    # Handle missing values in products data
    print("\n[INFO] Handling missing values in products data...")
    fill_missing_values(products, 'Category', 'mode')

    # Fill missing price with median of the same category
    if products['Price'].isnull().sum() > 0:
        original_missing_count = products['Price'].isnull().sum()
        products['Price'] = products.groupby('Category')['Price'].transform(lambda x: x.fillna(x.median()))
        print(f"- Filled {original_missing_count} missing 'Price' values with category median")
    
    # Merge customers with sales data
    print("\n[INFO] Merging customers with sales data...")
    customer_sales = pd.merge(
        customers, 
        sales, 
        on='Customer id', 
        how='left'
    )
    print(f"- After merge: {customer_sales.shape[0]} rows")
    
    # Expand product id list and merge with products
    print("\n[INFO] Expanding product lists and merging with product data...")
    
    # Split product id list and expand to multiple rows
    customer_sales['Product id'] = customer_sales['Product id list'].str.split(',')
    customer_sales_expanded = customer_sales.explode('Product id').reset_index(drop=True)
    
    # Merge with product data
    final_df = pd.merge(
        customer_sales_expanded,
        products,
        on='Product id',
        how='left'
    )
    print(f"- After product merge: {final_df.shape[0]} rows")
    
    # Separate customers with and without purchases
    has_purchase_df = final_df[final_df['Invoice no'].notna()].copy()
    no_purchase_df = final_df[final_df['Invoice no'].isna()].copy()
    
    # Remove duplicates from no purchase customers
    no_purchase_customers = no_purchase_df[['Customer id', 'Gender', 'Age', 'Payment method']].drop_duplicates()
    
    print(f"\n[INFO] Final dataset breakdown:")
    print(f"- Customers with purchases: {has_purchase_df['Customer id'].nunique()}")
    print(f"- Customers without purchases: {no_purchase_customers.shape[0]}")
    print(f"- Total transaction records: {has_purchase_df.shape[0]}")
    
    return has_purchase_df, no_purchase_customers


def create_customer_features(has_purchase_df):
    """
    Create customer-level features for clustering analysis
    """
    print("\n" + "=" * 60)
    print("STEP 3: FEATURE ENGINEERING FOR CLUSTERING")
    print("=" * 60)
    
    # Convert date to datetime
    has_purchase_df['Invoice date'] = pd.to_datetime(has_purchase_df['Invoice date'], format='%d/%m/%Y')
    latest_date = has_purchase_df['Invoice date'].max()
    
    print("[INFO] Creating customer features...")
    
    features_dict = {
        'Customer id': [],
        'Age': [],
        'Gender': [],
        'Payment method': [],
        'Total_Purchase_Count': [],
        'Total_Spending_HKD': [],
        'Avg_Spending_Per_Purchase': [],
        'Days_Since_Last_Purchase': [],
        'Preferred_Mall': []
    }
    
    for category in category_list:
        features_dict[f'{category}_Ratio'] = []
    
    unique_customers = has_purchase_df['Customer id'].unique()
    print(f"Processing {len(unique_customers)} customers...")
    
    for i, customer_id in enumerate(unique_customers):
        if i % 200 == 0:
            print(f"Processed {i}/{len(unique_customers)} customers")
            
        customer_data = has_purchase_df[has_purchase_df['Customer id'] == customer_id]
        
        features_dict['Customer id'].append(customer_id)
        features_dict['Age'].append(customer_data['Age'].iloc[0])
        features_dict['Gender'].append(customer_data['Gender'].iloc[0])
        features_dict['Payment method'].append(customer_data['Payment method'].iloc[0])
        
        purchase_count = customer_data['Invoice no'].nunique()
        total_spending = customer_data['Price'].sum()
        avg_spending = total_spending / len(customer_data) if len(customer_data) > 0 else 0
        days_since_last = (latest_date - customer_data['Invoice date'].max()).days
        
        features_dict['Total_Purchase_Count'].append(purchase_count)
        features_dict['Total_Spending_HKD'].append(total_spending)
        features_dict['Avg_Spending_Per_Purchase'].append(avg_spending)
        features_dict['Days_Since_Last_Purchase'].append(days_since_last)
        
        total_items = len(customer_data)
        for category in category_list:
            features_dict[f'{category}_Ratio'].append((customer_data['Category'] == category).sum() / total_items)
        
        mall_counts = customer_data['Shopping mall'].value_counts()
        features_dict['Preferred_Mall'].append(mall_counts.index[0] if len(mall_counts) > 0 else 'Unknown')
    
    customer_features = pd.DataFrame(features_dict)
    
    print("[INFO] Encoding categorical variables...")
    
    customer_features['Gender_Encoded'] = customer_features['Gender'].map({'F': 1, 'M': 0})
    
    payment_dummies = pd.get_dummies(customer_features['Payment method'], prefix='Payment')
    customer_features = pd.concat([customer_features, payment_dummies], axis=1)
    
    mall_dummies = pd.get_dummies(customer_features['Preferred_Mall'], prefix='Mall')
    customer_features = pd.concat([customer_features, mall_dummies], axis=1)
    
    customer_features = customer_features.fillna(0)
    
    print(f"[SUCCESS] Successfully created features for {customer_features.shape[0]} customers")
    print(f"[SUCCESS] Total features: {customer_features.shape[1] - 1} (excluding Customer id)")
    
    return customer_features

# =============================================================================
# STEP 4: EXPLORATORY DATA ANALYSIS AND VISUALIZATION
# =============================================================================

def perform_eda(customer_features, has_purchase_df):
    """
    Perform exploratory data analysis and create visualizations
    """
    print("\n" + "=" * 60)
    print("STEP 4: EXPLORATORY DATA ANALYSIS AND VISUALIZATION")
    print("=" * 60)
    
    # Create visualizations directory
    if not os.path.exists('visualizations'):
        os.makedirs('visualizations')
    
    # Set style for better looking plots
    plt.style.use('default')
    
    # 4.1 Customer demographics
    print("\n[INFO] Analyzing customer demographics...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Age distribution
    axes[0,0].hist(customer_features['Age'], bins=15, color='skyblue', edgecolor='black', alpha=0.7)
    axes[0,0].axvline(customer_features['Age'].mean(), color='red', linestyle='--', 
                     label=f'Mean: {customer_features["Age"].mean():.1f} years')
    axes[0,0].set_title('Customer Age Distribution', fontsize=14, fontweight='bold')
    axes[0,0].set_xlabel('Age')
    axes[0,0].set_ylabel('Number of Customers')
    axes[0,0].legend()
    axes[0,0].grid(alpha=0.3)
    
    # Gender distribution
    gender_counts = customer_features['Gender'].value_counts()
    axes[0,1].pie(gender_counts.values, labels=gender_counts.index, autopct='%1.1f%%',
                 colors=['lightcoral', 'lightblue'], startangle=90)
    axes[0,1].set_title('Customer Gender Distribution', fontsize=14, fontweight='bold')
    
    # Payment method distribution
    payment_counts = customer_features['Payment method'].value_counts()
    axes[1,0].bar(payment_counts.index, payment_counts.values, color='lightgreen', alpha=0.7)
    axes[1,0].set_title('Payment Method Distribution', fontsize=14, fontweight='bold')
    axes[1,0].set_xlabel('Payment Method')
    axes[1,0].set_ylabel('Number of Customers')
    axes[1,0].tick_params(axis='x', rotation=45)
    
    # Total spending distribution
    axes[1,1].hist(customer_features['Total_Spending_HKD'], bins=20, color='orange', alpha=0.7, edgecolor='black')
    axes[1,1].set_title('Total Spending Distribution', fontsize=14, fontweight='bold')
    axes[1,1].set_xlabel('Total Spending (HKD)')
    axes[1,1].set_ylabel('Number of Customers')
    axes[1,1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('visualizations/customer_demographics.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4.2 Purchase behavior analysis
    print("[INFO] Analyzing purchase behavior...")
    
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # Purchase frequency distribution
    axes[0,0].hist(customer_features['Total_Purchase_Count'], bins=15, color='purple', alpha=0.7, edgecolor='black')
    axes[0,0].set_title('Purchase Frequency Distribution', fontsize=14, fontweight='bold')
    axes[0,0].set_xlabel('Number of Purchases')
    axes[0,0].set_ylabel('Number of Customers')
    axes[0,0].grid(alpha=0.3)
    
    # Category preference
    category_columns = [f'{category}_Ratio' for category in category_list]
    category_means = customer_features[category_columns].mean()
    axes[0,1].bar(category_means.index, category_means.values, color='teal', alpha=0.7)
    axes[0,1].set_title('Average Category Preference Ratios', fontsize=14, fontweight='bold')
    axes[0,1].set_xlabel('Product Category')
    axes[0,1].set_ylabel('Average Ratio')
    axes[0,1].tick_params(axis='x', rotation=45)
    axes[0,1].grid(alpha=0.3)
    
    # Age vs Total Spending
    axes[1,0].scatter(customer_features['Age'], customer_features['Total_Spending_HKD'], 
                     alpha=0.6, color='blue')
    axes[1,0].set_title('Age vs Total Spending', fontsize=14, fontweight='bold')
    axes[1,0].set_xlabel('Age')
    axes[1,0].set_ylabel('Total Spending (HKD)')
    axes[1,0].grid(alpha=0.3)
    
    # Purchase frequency vs Average spending
    axes[1,1].scatter(customer_features['Total_Purchase_Count'], 
                     customer_features['Avg_Spending_Per_Purchase'], 
                     alpha=0.6, color='red')
    axes[1,1].set_title('Purchase Frequency vs Average Spending', fontsize=14, fontweight='bold')
    axes[1,1].set_xlabel('Number of Purchases')
    axes[1,1].set_ylabel('Average Spending per Purchase (HKD)')
    axes[1,1].grid(alpha=0.3)
    
    plt.tight_layout()
    plt.savefig('visualizations/purchase_behavior.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 4.3 Time-based analysis
    print("[INFO] Analyzing temporal patterns...")
    
    # Monthly sales trend
    monthly_sales = has_purchase_df.groupby(has_purchase_df['Invoice date'].dt.to_period('M')).size()
    monthly_sales.index = monthly_sales.index.astype(str)
    
    plt.figure(figsize=(12, 6))
    plt.plot(monthly_sales.index, monthly_sales.values, marker='o', linewidth=2, markersize=6)
    plt.title('Monthly Sales Trend', fontsize=14, fontweight='bold')
    plt.xlabel('Month')
    plt.ylabel('Number of Transactions')
    plt.grid(alpha=0.3)
    plt.xticks(rotation=45)
    plt.tight_layout()
    plt.savefig('visualizations/monthly_sales_trend.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    print("[SUCCESS] EDA visualizations saved to 'visualizations' folder")

# =============================================================================
# STEP 5: K-MEANS CLUSTERING IMPLEMENTATION
# =============================================================================

def perform_kmeans_clustering(customer_features):
    """
    Perform K-means clustering with elbow method for optimal K selection
    """
    print("\n" + "=" * 60)
    print("STEP 5: K-MEANS CLUSTERING ANALYSIS")
    print("=" * 60)
    
    N_INIT = 10
    MIN_K = 2
    MAX_K = 10
    
    # Select features for clustering
    clustering_features = [
        'Age', 
        'Total_Purchase_Count', 
        'Total_Spending_HKD', 
        'Avg_Spending_Per_Purchase',
        'Electronics_Ratio', 
        'Clothing_Ratio',
        'Groceries_Ratio'
    ]
    
    X = customer_features[clustering_features].copy()
    
    print(f"Selected {len(clustering_features)} features for clustering:")
    for feature in clustering_features:
        print(f"- {feature}")
    
    # 5.1 Feature standardization
    print("\n[INFO] Standardizing features...")
    scaler = StandardScaler()
    X_scaled = scaler.fit_transform(X)
    X_scaled_df = pd.DataFrame(X_scaled, columns=clustering_features)
    
    # 5.2 Elbow method to determine optimal K
    print("[INFO] Determining optimal number of clusters using elbow method...")
    
    from sklearn.cluster import KMeans
    
    sse = []
    k_range = range(MIN_K, MAX_K + 1)
    
    for k in k_range:
        kmeans = KMeans(n_clusters=k, random_state=42, n_init=N_INIT)
        kmeans.fit(X_scaled)
        sse.append(kmeans.inertia_)
    
    # Plot elbow curve
    plt.figure(figsize=(10, 6))
    plt.plot(k_range, sse, 'bo-', linewidth=2, markersize=8)
    plt.xlabel('Number of Clusters (K)')
    plt.ylabel('Sum of Squared Errors (SSE)')
    plt.title('Elbow Method for Optimal K Selection', fontsize=14, fontweight='bold')
    plt.grid(alpha=0.3)
    plt.xticks(k_range)
    plt.savefig('visualizations/elbow_method.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # Find optimal K (using knee location detection)
    from kneed import KneeLocator
    kneedle = KneeLocator(k_range, sse, curve='convex', direction='decreasing')
    optimal_k = kneedle.elbow
    
    if optimal_k is None:
        optimal_k = 4  # Default value if knee not detected
        print(f"[WARNING]  Could not detect clear elbow, using default K={optimal_k}")
    
    # 5.3 Perform K-means clustering with optimal K
    print(f"\n[INFO] Performing K-means clustering with optimal K={optimal_k}...")
    kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init=N_INIT)
    cluster_labels = kmeans.fit_predict(X_scaled)
    
    # Add cluster labels to customer features
    customer_features['Cluster'] = cluster_labels
    
    # 5.4 Analyze cluster characteristics
    print("\n[INFO] Analyzing cluster characteristics...")
    
    # Cluster sizes
    cluster_sizes = customer_features['Cluster'].value_counts().sort_index()
    cluster_summary = pd.DataFrame({
        'Cluster': cluster_sizes.index,
        'Size': cluster_sizes.values,
        'Percentage': (cluster_sizes.values / len(customer_features) * 100).round(2)
    })
    
    print("\nCluster Size Distribution:")
    print(cluster_summary.to_string(index=False))
    
    # Cluster centroids (original scale)
    cluster_means = customer_features.groupby('Cluster')[clustering_features].mean()
    print(f"\nCluster Centroids (Original Scale):")
    print(cluster_means.round(2))
    
    return customer_features, kmeans, scaler, optimal_k

# =============================================================================
# STEP 6: CLUSTER VISUALIZATION AND ANALYSIS
# =============================================================================

def visualize_clusters(customer_features, optimal_k):
    """
    Create visualizations to understand cluster characteristics
    """
    print("\n" + "=" * 60)
    print("STEP 6: CLUSTER VISUALIZATION AND ANALYSIS")
    print("=" * 60)
    
    # 6.1 2D visualization using PCA
    N_COMPONENT = 2
    
    # Select features for visualization
    vis_features = ['Age', 'Total_Spending_HKD', 'Total_Purchase_Count', 
                   'Electronics_Ratio', 'Groceries_Ratio']
    X_vis = customer_features[vis_features]
    
    # Standardize for PCA
    scaler_vis = StandardScaler()
    X_vis_scaled = scaler_vis.fit_transform(X_vis)
    
    # Apply PCA
    pca = PCA(n_components=N_COMPONENT)
    X_pca = pca.fit_transform(X_vis_scaled)
    
    customer_features['PCA1'] = X_pca[:, 0]
    customer_features['PCA2'] = X_pca[:, 1]
    
    print(f"PCA explained variance ratio: {pca.explained_variance_ratio_}")
    
    # 6.2 Create cluster visualizations
    fig, axes = plt.subplots(2, 2, figsize=(15, 12))
    
    # PCA scatter plot
    scatter = axes[0,0].scatter(customer_features['PCA1'], customer_features['PCA2'], 
                               c=customer_features['Cluster'], cmap='viridis', alpha=0.7)
    axes[0,0].set_title('Customer Clusters (PCA Visualization)', fontsize=14, fontweight='bold')
    axes[0,0].set_xlabel(f'PC1 ({pca.explained_variance_ratio_[0]:.2%} variance)')
    axes[0,0].set_ylabel(f'PC2 ({pca.explained_variance_ratio_[1]:.2%} variance)')
    plt.colorbar(scatter, ax=axes[0,0])
    axes[0,0].grid(alpha=0.3)
    
    # Age vs Spending by cluster
    for cluster in range(optimal_k):
        cluster_data = customer_features[customer_features['Cluster'] == cluster]
        axes[0,1].scatter(cluster_data['Age'], cluster_data['Total_Spending_HKD'], 
                         label=f'Cluster {cluster}', alpha=0.7)
    axes[0,1].set_title('Age vs Total Spending by Cluster', fontsize=14, fontweight='bold')
    axes[0,1].set_xlabel('Age')
    axes[0,1].set_ylabel('Total Spending (HKD)')
    axes[0,1].legend()
    axes[0,1].grid(alpha=0.3)
    
    # Cluster size distribution
    cluster_sizes = customer_features['Cluster'].value_counts().sort_index()
    axes[1,0].bar(cluster_sizes.index, cluster_sizes.values, color='lightblue', alpha=0.7)
    axes[1,0].set_title('Cluster Size Distribution', fontsize=14, fontweight='bold')
    axes[1,0].set_xlabel('Cluster')
    axes[1,0].set_ylabel('Number of Customers')
    axes[1,0].set_xticks(range(optimal_k))
    axes[1,0].grid(alpha=0.3)
    
    # Average features by cluster (heatmap style)
    cluster_means = customer_features.groupby('Cluster')[['Age', 'Total_Spending_HKD', 
                                                         'Total_Purchase_Count', 
                                                         'Electronics_Ratio', 
                                                         'Groceries_Ratio']].mean()
    
    im = axes[1,1].imshow(cluster_means.T, cmap='YlOrRd', aspect='auto')
    axes[1,1].set_title('Average Feature Values by Cluster', fontsize=14, fontweight='bold')
    axes[1,1].set_xlabel('Cluster')
    axes[1,1].set_ylabel('Features')
    axes[1,1].set_xticks(range(optimal_k))
    axes[1,1].set_yticks(range(len(cluster_means.columns)))
    axes[1,1].set_yticklabels(cluster_means.columns)
    
    # Add value annotations on heatmap
    for i in range(len(cluster_means.columns)):
        for j in range(optimal_k):
            text = axes[1,1].text(j, i, f'{cluster_means.iloc[j, i]:.1f}',
                                ha="center", va="center", color="black", fontsize=10)
    
    plt.colorbar(im, ax=axes[1,1])
    plt.tight_layout()
    plt.savefig('visualizations/cluster_analysis.png', dpi=300, bbox_inches='tight')
    plt.close()
    
    # 6.3 Radar chart for cluster profiles
    create_radar_chart(customer_features, optimal_k)
    
    print("[SUCCESS] Cluster visualizations saved")

def create_radar_chart(customer_features, optimal_k):
    """
    Create radar chart to visualize cluster profiles
    """
    # Select features for radar chart
    radar_features = ['Age', 'Total_Spending_HKD', 'Total_Purchase_Count', 
                     'Electronics_Ratio', 'Groceries_Ratio', 'Clothing_Ratio']
    
    # Normalize features for radar chart (0-1 scale)
    cluster_means = customer_features.groupby('Cluster')[radar_features].mean()
    normalized_means = (cluster_means - cluster_means.min()) / (cluster_means.max() - cluster_means.min())
    
    # Set up radar chart
    angles = np.linspace(0, 2*np.pi, len(radar_features), endpoint=False).tolist()
    angles += angles[:1]  # Complete the circle
    
    fig, ax = plt.subplots(figsize=(10, 10), subplot_kw=dict(polar=True))
    
    # Plot each cluster
    for cluster in range(optimal_k):
        values = normalized_means.loc[cluster, radar_features].tolist()
        values += values[:1]  # Complete the circle
        ax.plot(angles, values, linewidth=2, label=f'Cluster {cluster}')
        ax.fill(angles, values, alpha=0.1)
    
    # Add feature labels
    ax.set_xticks(angles[:-1])
    ax.set_xticklabels(radar_features)
    ax.set_ylim(0, 1)
    ax.set_title('Cluster Profiles Radar Chart', size=14, fontweight='bold', pad=20)
    ax.legend(loc='upper right', bbox_to_anchor=(1.3, 1.1))
    
    plt.tight_layout()
    plt.savefig('visualizations/cluster_radar_chart.png', dpi=300, bbox_inches='tight')
    plt.close()

# =============================================================================
# STEP 7: CLUSTER INTERPRETATION AND BUSINESS INSIGHTS
# =============================================================================

def interpret_clusters(customer_features, optimal_k):
    """
    Interpret clusters and generate business insights
    """
    print("\n" + "=" * 60)
    print("STEP 7: CLUSTER INTERPRETATION AND BUSINESS INSIGHTS")
    print("=" * 60)
    
    # Key features for interpretation (guard against missing columns)
    base_features = [
        'Age',
        'Total_Spending_HKD',
        'Total_Purchase_Count',
        'Avg_Spending_Per_Purchase',
        'Days_Since_Last_Purchase',
        'Gender_Encoded',
    ]
    ratio_features = [c for c in customer_features.columns if c.endswith('_Ratio')]
    key_features = [c for c in (base_features + ratio_features) if c in customer_features.columns]
    cluster_profiles = customer_features.groupby('Cluster')[key_features].mean(numeric_only=True)
    
    print("\n[INFO] CLUSTER PROFILES ANALYSIS:")
    print("-" * 50)
    
    cluster_descriptions = []
    
    for cluster in range(optimal_k):
        profile = cluster_profiles.loc[cluster]
        
        # Build cluster description based on characteristics
        description = f"Cluster {cluster}:\n"
        
        # Age group
        age = profile['Age']
        if age < 30:
            age_group = "Young"
        elif age < 45:
            age_group = "Middle-aged" 
        else:
            age_group = "Older"
        description += f"  - {age_group} customers (avg age: {age:.1f} years)\n"
        
        # Spending level
        spending = profile['Total_Spending_HKD']
        if spending > cluster_profiles['Total_Spending_HKD'].quantile(0.75):
            spending_level = "High-spending"
        elif spending > cluster_profiles['Total_Spending_HKD'].quantile(0.25):
            spending_level = "Medium-spending"
        else:
            spending_level = "Low-spending"
        description += f"  - {spending_level} (avg total: HKD {spending:.0f})\n"
        
        # Purchase frequency
        frequency = profile['Total_Purchase_Count']
        if frequency > cluster_profiles['Total_Purchase_Count'].quantile(0.75):
            freq_level = "Frequent"
        elif frequency > cluster_profiles['Total_Purchase_Count'].quantile(0.25):
            freq_level = "Regular"
        else:
            freq_level = "Occasional"
        description += f"  - {freq_level} shoppers (avg {frequency:.1f} purchases)\n"
        
        # Category preferences
        preferences = []
        for category in category_list:
            col_name = f'{category}_Ratio'
            if col_name in profile.index and profile[col_name] > 0.3:
                preferences.append(category)
            
        if preferences:
            description += f"  - Prefers: {', '.join(preferences)}\n"
        
        # Gender composition
        female_ratio = profile.get('Gender_Encoded', np.nan)  # 1 = Female, 0 = Male
        if female_ratio > 0.6:
            gender_comp = "Predominantly female"
        elif female_ratio < 0.4:
            gender_comp = "Predominantly male" 
        else:
            gender_comp = "Balanced gender"
        if pd.isna(female_ratio):
            description += f"  - {gender_comp}\n"
        else:
            description += f"  - {gender_comp} ({female_ratio*100:.1f}% female)\n"
        
        cluster_size = len(customer_features[customer_features['Cluster'] == cluster])
        cluster_pct = (cluster_size / len(customer_features)) * 100
        description += f"  - Size: {cluster_size} customers ({cluster_pct:.1f}% of total)\n"
        
        cluster_descriptions.append(description)
        print(description)
    
    # Generate marketing recommendations
    print("\n[INFO] MARKETING RECOMMENDATIONS:")
    print("-" * 40)
    
    recommendations = []
    for cluster in range(optimal_k):
        profile = cluster_profiles.loc[cluster]
        
        rec = f"For Cluster {cluster}:\n"
        
        # High-spending electronics lovers
        if (profile['Total_Spending_HKD'] > cluster_profiles['Total_Spending_HKD'].median() and 
            profile['Electronics_Ratio'] > 0.3):
            rec += "  - Target with premium electronics offers and loyalty programs\n"
            rec += "  - Early access to new product launches\n"
            rec += "  - Bundle deals with accessories\n"
        
        # Frequent grocery shoppers
        elif (profile['Total_Purchase_Count'] > cluster_profiles['Total_Purchase_Count'].median() and 
              profile['Groceries_Ratio'] > 0.4):
            rec += "  - Weekly grocery promotions and discounts\n" 
            rec += "  - Loyalty card with point accumulation\n"
            rec += "  - Personalized recipe suggestions\n"
        
        # Young fashion-conscious customers
        elif (profile['Age'] < 35 and profile['Clothing_Ratio'] > 0.3):
            rec += "  - Social media fashion campaigns\n"
            rec += "  - Student discounts and seasonal sales\n"
            rec += "  - Influencer collaborations\n"
        
        # Occasional shoppers
        elif profile['Total_Purchase_Count'] < cluster_profiles['Total_Purchase_Count'].median():
            rec += "  - Reactivation campaigns with special discounts\n"
            rec += "  - Limited-time offers to increase visit frequency\n"
            rec += "  - Cross-selling suggestions based on past purchases\n"
        
        else:
            rec += "  - General promotions and seasonal campaigns\n"
            rec += "  - Newsletters with personalized recommendations\n"
        
        recommendations.append(rec)
        print(rec)
    
    return cluster_descriptions, recommendations

# =============================================================================
# STEP 8: RESULTS EXPORT AND SUMMARY
# =============================================================================

def export_results(customer_features, cluster_descriptions, recommendations):
    """
    Export all results and create summary report
    """
    print("\n" + "=" * 60)
    print("STEP 8: EXPORTING RESULTS AND SUMMARY")
    print("=" * 60)
    
    os.makedirs('report', exist_ok=True)
    
    # 8.1 Save clustered customer data
    output_columns = ['Customer id', 'Age', 'Gender', 'Payment method', 
                     'Total_Purchase_Count', 'Total_Spending_HKD', 
                     'Avg_Spending_Per_Purchase', 'Electronics_Ratio',
                     'Clothing_Ratio', 'Groceries_Ratio', 'Books_Ratio', 
                     'Toys_Ratio', 'Cluster']
    
    output_columns = [c for c in output_columns if c in customer_features.columns]
    clustered_customers = customer_features[output_columns].copy()
    clustered_customers.to_csv('data/customer_segmentation_results.csv', index=False)
    print("[SUCCESS] Saved customer segmentation results to 'data/customer_segmentation_results.csv'")
    
    # 8.2 Create summary report
    with open('report/clustering_analysis_report.txt', 'w') as f:
        f.write("CUSTOMER SEGMENTATION ANALYSIS REPORT\n")
        f.write("=" * 50 + "\n\n")
        
        f.write("EXECUTIVE SUMMARY\n")
        f.write("-" * 20 + "\n")
        f.write(f"Total customers analyzed: {len(customer_features)}\n")
        f.write(f"Number of segments identified: {customer_features['Cluster'].nunique()}\n")
        f.write(f"Date of analysis: {pd.Timestamp.now().strftime('%Y-%m-%d %H:%M')}\n\n")
        
        f.write("CLUSTER PROFILES\n")
        f.write("-" * 20 + "\n")
        for description in cluster_descriptions:
            f.write(description + "\n")
        
        f.write("\nMARKETING RECOMMENDATIONS\n")
        f.write("-" * 25 + "\n")
        for recommendation in recommendations:
            f.write(recommendation + "\n")
        
        f.write("\nKEY INSIGHTS\n")
        f.write("-" * 15 + "\n")
        f.write("1. Customer segments show distinct purchasing patterns\n")
        f.write("2. Different clusters respond to different marketing approaches\n") 
        f.write("3. Personalization can significantly improve campaign effectiveness\n")
        f.write("4. Regular re-clustering recommended to track changing customer behavior\n")
    
    print("[SUCCESS] Saved detailed analysis report to 'report/clustering_analysis_report.txt'")
    
    # 8.3 Print final summary
    print("\n[INFO] ANALYSIS COMPLETED SUCCESSFULLY!")
    print("=" * 40)
    print(f"[INFO] Output Files Generated:")
    print("   - customer_segmentation_results.csv (Clustered customer data)")
    print("   - clustering_analysis_report.txt (Detailed analysis report)")
    print("   - visualizations/ (All analysis charts and graphs)")
    print(f"\n[INFO] Summary Statistics:")
    print(f"   - Total customers: {len(customer_features)}")
    print(f"   - Number of segments: {customer_features['Cluster'].nunique()}")
    print(f"   - Features used for clustering: 7 key behavioral/demographic features")
    print(f"\n[INFO] Next Steps:")
    print("   - Review cluster profiles in the report")
    print("   - Implement targeted marketing strategies")
    print("   - Monitor cluster evolution over time")

# =============================================================================
# MAIN EXECUTION FUNCTION
# =============================================================================

def main():
    """
    Main function to execute the complete customer segmentation analysis
    """
    print("COMP3134 GROUP PROJECT: CUSTOMER SEGMENTATION ANALYSIS")
    print("=" * 60)
    
    # Replace with your actual group ID
    GROUP_ID = "your_group_id_here"  # Change this to your actual group ID
    
    try:
        # Step 1: Load and explore data
        customers_df, sales_df, products_df = load_data()
        if customers_df is None:
            return
        
        # Step 2: Preprocess and merge data
        has_purchase_df, no_purchase_customers = preprocess_and_merge_data(
            customers_df, sales_df, products_df
        )
        
        # Step 3: Create customer features
        customer_features = create_customer_features(has_purchase_df)
        
        # Step 4: Exploratory data analysis
        perform_eda(customer_features, has_purchase_df)
        
        # Step 5: K-means clustering
        customer_features, kmeans, scaler, optimal_k = perform_kmeans_clustering(customer_features)
        
        # Step 6: Cluster visualization
        visualize_clusters(customer_features, optimal_k)
        
        # Step 7: Cluster interpretation
        cluster_descriptions, recommendations = interpret_clusters(customer_features, optimal_k)
        
        # Step 8: Export results
        export_results(customer_features, cluster_descriptions, recommendations)
        
        print("\n[SUCCESS] Customer segmentation analysis completed successfully!")
        
    except Exception as e:
        print(f"\n[ERROR] Error during analysis: {e}")
        import traceback
        traceback.print_exc()

if __name__ == "__main__":
    main()