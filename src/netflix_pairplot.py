import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import warnings
warnings.filterwarnings('ignore')

print("="*80)
print("NETFLIX DATASET - PAIR PLOT ANALYSIS")
print("="*80)

# Load preprocessed data
df = pd.read_csv('netflix_preprocessed.csv')
print(f"\n✓ Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")

# Select key numerical features for pair plot
print("\nSelecting features for pair plot...")
pairplot_features = [
    'release_year',
    'duration_numeric',
    'num_genres',
    'num_cast',
    'rating_level',
    'content_age',
    'time_to_netflix',
    'type'
]

# Create subset with selected features
pairplot_data = df[pairplot_features].copy()

# Remove rows with missing values
pairplot_data = pairplot_data.dropna()
print(f"Data after removing NaN: {pairplot_data.shape}")

# Sample data if too large (for performance and readability)
max_sample_size = 2000
if len(pairplot_data) > max_sample_size:
    print(f"\nSampling {max_sample_size} records for visualization (from {len(pairplot_data)} total)")
    pairplot_data = pairplot_data.sample(n=max_sample_size, random_state=42)
else:
    print(f"\nUsing all {len(pairplot_data)} records for visualization")

# Rename columns for better readability
pairplot_data = pairplot_data.rename(columns={
    'release_year': 'Release Year',
    'duration_numeric': 'Duration/Seasons',
    'num_genres': 'Num Genres',
    'num_cast': 'Num Cast',
    'rating_level': 'Rating Level',
    'content_age': 'Content Age',
    'time_to_netflix': 'Time to Netflix',
    'type': 'Content Type'
})

print("\nCreating pair plot (this may take a few moments)...")

# Create the pair plot
pairplot_fig = sns.pairplot(
    pairplot_data,
    hue='Content Type',
    palette={'Movie': '#E50914', 'TV Show': '#221f1f'},
    diag_kind='kde',
    plot_kws={'alpha': 0.6, 's': 40, 'edgecolor': 'none'},
    diag_kws={'alpha': 0.7, 'linewidth': 2},
    height=2.8,
    aspect=1,
    corner=False
)

# Customize the plot
pairplot_fig.fig.suptitle('Netflix Content - Pair Plot Analysis', 
                          fontsize=18, fontweight='bold', y=1.01)

# Add grid to scatter plots
for ax in pairplot_fig.axes.flatten():
    ax.grid(True, alpha=0.3, linestyle='--', linewidth=0.5)

plt.tight_layout()
plt.savefig('06_netflix_pairplot.png', dpi=300, bbox_inches='tight')
print("\n✓ Pair plot saved: 06_netflix_pairplot.png")
plt.show()

# Print summary statistics by content type
print("\n" + "="*80)
print("SUMMARY STATISTICS BY CONTENT TYPE")
print("="*80)

for content_type in ['Movie', 'TV Show']:
    subset = pairplot_data[pairplot_data['Content Type'] == content_type]
    print(f"\n{content_type.upper()} ({len(subset)} samples)")
    print("-" * 60)
    
    numeric_cols = subset.select_dtypes(include=[np.number]).columns
    stats = subset[numeric_cols].describe().T[['mean', 'std', 'min', 'max']]
    print(stats.to_string())

# Calculate and display interesting correlations by type
print("\n" + "="*80)
print("CORRELATIONS BY CONTENT TYPE")
print("="*80)

for content_type in ['Movie', 'TV Show']:
    subset = pairplot_data[pairplot_data['Content Type'] == content_type]
    numeric_cols = subset.select_dtypes(include=[np.number]).columns
    
    print(f"\n{content_type.upper()}")
    print("-" * 60)
    
    corr_matrix = subset[numeric_cols].corr()
    
    # Find top 5 strongest correlations
    corr_pairs = []
    for i in range(len(corr_matrix.columns)):
        for j in range(i+1, len(corr_matrix.columns)):
            corr_pairs.append({
                'Feature 1': corr_matrix.columns[i],
                'Feature 2': corr_matrix.columns[j],
                'Correlation': corr_matrix.iloc[i, j]
            })
    
    corr_df = pd.DataFrame(corr_pairs)
    corr_df = corr_df.reindex(corr_df['Correlation'].abs().sort_values(ascending=False).index)
    
    print("\nTop 5 Strongest Correlations:")
    print(corr_df.head(5).to_string(index=False))

print("\n" + "="*80)
print("PAIR PLOT ANALYSIS COMPLETE!")
print("="*80)
print("\nKey Insights:")
print("  • Diagonal: Distribution of each feature by content type")
print("  • Off-diagonal: Relationships between feature pairs")
print("  • Red points: Movies | Black points: TV Shows")
print("  • Look for patterns, clusters, and separation between types")
print("="*80)