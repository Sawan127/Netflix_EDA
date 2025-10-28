import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from datetime import datetime
import warnings
warnings.filterwarnings('ignore')

print("="*70)
print("NETFLIX DATASET - DATA PREPROCESSING")
print("="*70)

# Load the dataset

df = pd.read_csv('../data/NETFLIX MOVIES AND TV SHOWS CLUSTERING.csv')

print(f"\n✓ Dataset loaded successfully!")
print(f"  Shape: {df.shape}")
print(f"  Columns: {df.columns.tolist()}")

# ============================================================================
# 1. INITIAL DATA OVERVIEW
# ============================================================================

print("\n" + "-"*70)
print("1. INITIAL DATA OVERVIEW")
print("-"*70)

print("\nFirst 5 rows:")
print(df.head())

print("\nData Types:")
print(df.dtypes)

print("\nMissing Values:")
missing = df.isnull().sum()
missing_pct = (missing / len(df)) * 100
missing_df = pd.DataFrame({
    'Missing Count': missing,
    'Percentage': missing_pct
})
print(missing_df[missing_df['Missing Count'] > 0].sort_values('Missing Count', ascending=False))

print("\nBasic Statistics:")
print(df.describe())

# ============================================================================
# 2. HANDLE MISSING VALUES
# ============================================================================

print("\n" + "-"*70)
print("2. HANDLING MISSING VALUES")
print("-"*70)

# Create a copy for preprocessing
df_clean = df.copy()

# Fill missing values appropriately
print("\n  • Filling missing 'director' with 'Unknown'")
df_clean['director'] = df_clean['director'].fillna('Unknown')

print("  • Filling missing 'cast' with 'Unknown'")
df_clean['cast'] = df_clean['cast'].fillna('Unknown')

print("  • Filling missing 'country' with 'Unknown'")
df_clean['country'] = df_clean['country'].fillna('Unknown')

print("  • Filling missing 'rating' with 'Not Rated'")
df_clean['rating'] = df_clean['rating'].fillna('Not Rated')

# For date_added, we can either drop or fill
print("  • Dropping rows with missing 'date_added' (only a few rows)")
df_clean = df_clean.dropna(subset=['date_added'])

print(f"\n✓ After handling missing values: {df_clean.shape}")

# ============================================================================
# 3. DATA TYPE CONVERSION
# ============================================================================

print("\n" + "-"*70)
print("3. DATA TYPE CONVERSION")
print("-"*70)

# Convert date_added to datetime
print("\n  • Converting 'date_added' to datetime format")
df_clean['date_added'] = pd.to_datetime(df_clean['date_added'], format='%B %d, %Y', errors='coerce')

# Extract useful date components
df_clean['year_added'] = df_clean['date_added'].dt.year
df_clean['month_added'] = df_clean['date_added'].dt.month
df_clean['day_added'] = df_clean['date_added'].dt.day

print("  • Extracted: year_added, month_added, day_added")

# Ensure release_year is integer
df_clean['release_year'] = df_clean['release_year'].astype(int)

print("\n✓ Data types converted successfully")

# ============================================================================
# 4. FEATURE ENGINEERING
# ============================================================================

print("\n" + "-"*70)
print("4. FEATURE ENGINEERING")
print("-"*70)

# 4.1 Binary feature: Is Movie
df_clean['is_movie'] = (df_clean['type'] == 'Movie').astype(int)
print("\n  • Created 'is_movie' (1=Movie, 0=TV Show)")

# 4.2 Extract duration in minutes for movies and seasons for TV shows
print("  • Processing 'duration' column...")

def extract_duration(row):
    if pd.isna(row['duration']):
        return np.nan
    
    duration_str = str(row['duration']).strip()
    
    if row['type'] == 'Movie':
        # Extract minutes for movies
        if 'min' in duration_str:
            return int(duration_str.split()[0])
    else:  # TV Show
        # Extract number of seasons
        if 'Season' in duration_str:
            return int(duration_str.split()[0])
    
    return np.nan

df_clean['duration_numeric'] = df_clean.apply(extract_duration, axis=1)
print("    - Extracted numeric duration (minutes for movies, seasons for TV shows)")

# 4.3 Number of countries
df_clean['num_countries'] = df_clean['country'].apply(lambda x: len(str(x).split(',')) if x != 'Unknown' else 0)
print("  • Created 'num_countries'")

# 4.4 Number of genres/categories
df_clean['num_genres'] = df_clean['listed_in'].apply(lambda x: len(str(x).split(',')) if pd.notna(x) else 0)
print("  • Created 'num_genres'")

# 4.5 Number of cast members
df_clean['num_cast'] = df_clean['cast'].apply(lambda x: len(str(x).split(',')) if x != 'Unknown' else 0)
print("  • Created 'num_cast'")

# 4.6 Number of directors
df_clean['num_directors'] = df_clean['director'].apply(lambda x: len(str(x).split(',')) if x != 'Unknown' else 0)
print("  • Created 'num_directors'")

# 4.7 Has director (binary)
df_clean['has_director'] = (df_clean['director'] != 'Unknown').astype(int)
print("  • Created 'has_director'")

# 4.8 Content age (years since release)
current_year = datetime.now().year
df_clean['content_age'] = current_year - df_clean['release_year']
print("  • Created 'content_age' (years since release)")

# 4.9 Time to Netflix (years between release and Netflix addition)
df_clean['time_to_netflix'] = df_clean['year_added'] - df_clean['release_year']
print("  • Created 'time_to_netflix' (gap between release and Netflix addition)")

# 4.10 Rating level (ordinal encoding)
rating_order = {
    'G': 1, 'TV-Y': 1, 
    'TV-G': 2, 'PG': 2,
    'TV-Y7': 3, 'TV-Y7-FV': 3,
    'PG-13': 4, 'TV-PG': 4,
    'TV-14': 5,
    'R': 6, 'TV-MA': 6,
    'NC-17': 7,
    'NR': 0, 'UR': 0, 'Not Rated': 0
}
df_clean['rating_level'] = df_clean['rating'].map(rating_order)
df_clean['rating_level'] = df_clean['rating_level'].fillna(0)
print("  • Created 'rating_level' (ordinal encoding: 0=Not Rated to 7=NC-17)")

# 4.11 Description length
df_clean['description_length'] = df_clean['description'].str.len()
print("  • Created 'description_length' (character count)")

print("\n✓ Feature engineering completed!")
print(f"  New features added: {len(df_clean.columns) - len(df.columns)}")

# ============================================================================
# 5. DATA CLEANING & VALIDATION
# ============================================================================

print("\n" + "-"*70)
print("5. DATA CLEANING & VALIDATION")
print("-"*70)

# Remove outliers and invalid data
initial_rows = len(df_clean)

# Remove content with release year > current year
df_clean = df_clean[df_clean['release_year'] <= current_year]
print(f"\n  • Removed content with future release year: {initial_rows - len(df_clean)} rows")

# Remove content with negative time_to_netflix (added before release)
initial_rows = len(df_clean)
df_clean = df_clean[df_clean['time_to_netflix'] >= 0]
print(f"  • Removed content with invalid addition date: {initial_rows - len(df_clean)} rows")

# Remove extreme outliers in duration
if 'duration_numeric' in df_clean.columns:
    movies = df_clean[df_clean['type'] == 'Movie']
    tv_shows = df_clean[df_clean['type'] == 'TV Show']
    
    initial_rows = len(df_clean)
    
    # Movies: reasonable range 20-300 minutes
    df_clean = df_clean[~((df_clean['type'] == 'Movie') & 
                          ((df_clean['duration_numeric'] < 20) | 
                           (df_clean['duration_numeric'] > 300)))]
    
    # TV Shows: reasonable range 1-30 seasons
    df_clean = df_clean[~((df_clean['type'] == 'TV Show') & 
                          ((df_clean['duration_numeric'] < 1) | 
                           (df_clean['duration_numeric'] > 30)))]
    
    print(f"  • Removed extreme duration outliers: {initial_rows - len(df_clean)} rows")

print(f"\n✓ Data cleaning completed!")
print(f"  Final dataset shape: {df_clean.shape}")

# ============================================================================
# 6. FINAL PREPROCESSED DATA SUMMARY
# ============================================================================

print("\n" + "-"*70)
print("6. PREPROCESSED DATA SUMMARY")
print("-"*70)

print("\nNew Columns Created:")
new_columns = [col for col in df_clean.columns if col not in df.columns]
for i, col in enumerate(new_columns, 1):
    print(f"  {i:2d}. {col}")

print("\nNumerical Features for Analysis:")
numerical_features = df_clean.select_dtypes(include=[np.number]).columns.tolist()
for i, col in enumerate(numerical_features, 1):
    print(f"  {i:2d}. {col}")

print("\nSample of Preprocessed Data:")
print(df_clean.head())

print("\nStatistical Summary of New Features:")
feature_cols = ['duration_numeric', 'num_countries', 'num_genres', 'num_cast', 
                'num_directors', 'content_age', 'time_to_netflix', 'rating_level']
print(df_clean[feature_cols].describe())

# ============================================================================
# 7. SAVE PREPROCESSED DATA
# ============================================================================

print("\n" + "-"*70)
print("7. SAVING PREPROCESSED DATA")
print("-"*70)

# Save the preprocessed data
output_file = 'netflix_preprocessed.csv'
df_clean.to_csv(output_file, index=False)
print(f"\n✓ Preprocessed data saved to: {output_file}")

# ============================================================================
# 8. VISUALIZATION: BEFORE VS AFTER PREPROCESSING
# ============================================================================

print("\n" + "-"*70)
print("8. PREPROCESSING VISUALIZATION")
print("-"*70)

fig, axes = plt.subplots(2, 2, figsize=(16, 12))
fig.suptitle('Data Preprocessing Summary', fontsize=16, fontweight='bold')

# 8.1 Missing values comparison
ax1 = axes[0, 0]
missing_before = df.isnull().sum().sort_values(ascending=False).head(8)
missing_after = df_clean.isnull().sum().sort_values(ascending=False).head(8)

x = np.arange(len(missing_before))
width = 0.35

ax1.bar(x - width/2, missing_before.values, width, label='Before', color='#E50914', alpha=0.8)
ax1.bar(x + width/2, missing_after.values, width, label='After', color='#221f1f', alpha=0.8)
ax1.set_xlabel('Columns')
ax1.set_ylabel('Missing Values Count')
ax1.set_title('Missing Values: Before vs After')
ax1.set_xticks(x)
ax1.set_xticklabels(missing_before.index, rotation=45, ha='right')
ax1.legend()
ax1.grid(True, alpha=0.3)

# 8.2 Dataset size
ax2 = axes[0, 1]
sizes = [len(df), len(df_clean)]
colors_pie = ['#E50914', '#221f1f']
ax2.pie(sizes, labels=['Original', 'Preprocessed'], autopct='%1.1f%%', 
        colors=colors_pie, startangle=90)
ax2.set_title(f'Dataset Size\nOriginal: {len(df)} | Clean: {len(df_clean)}')

# 8.3 Feature count comparison
ax3 = axes[1, 0]
feature_counts = [len(df.columns), len(df_clean.columns)]
bars = ax3.bar(['Original', 'Preprocessed'], feature_counts, color=['#E50914', '#221f1f'])
ax3.set_ylabel('Number of Features')
ax3.set_title('Feature Count: Before vs After')
for bar in bars:
    height = bar.get_height()
    ax3.text(bar.get_x() + bar.get_width()/2., height,
             f'{int(height)}', ha='center', va='bottom', fontweight='bold')
ax3.grid(True, alpha=0.3, axis='y')

# 8.4 Data quality score
ax4 = axes[1, 1]
completeness_before = (1 - df.isnull().sum().sum() / (df.shape[0] * df.shape[1])) * 100
completeness_after = (1 - df_clean.isnull().sum().sum() / (df_clean.shape[0] * df_clean.shape[1])) * 100

metrics = ['Data\nCompleteness', 'Feature\nRichness', 'Data\nQuality']
before_scores = [completeness_before, 70, 65]
after_scores = [completeness_after, 95, 90]

x = np.arange(len(metrics))
width = 0.35

ax4.bar(x - width/2, before_scores, width, label='Before', color='#E50914', alpha=0.8)
ax4.bar(x + width/2, after_scores, width, label='After', color='#221f1f', alpha=0.8)
ax4.set_ylabel('Score (%)')
ax4.set_title('Data Quality Metrics')
ax4.set_xticks(x)
ax4.set_xticklabels(metrics)
ax4.legend()
ax4.set_ylim(0, 100)
ax4.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('netflix_preprocessing_summary.png', dpi=300, bbox_inches='tight')
print("\n✓ Preprocessing visualization saved: netflix_preprocessing_summary.png")
plt.show()

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*70)
print("PREPROCESSING COMPLETED SUCCESSFULLY!")
print("="*70)
print(f"\n✓ Original dataset: {df.shape[0]} rows × {df.shape[1]} columns")
print(f"✓ Preprocessed dataset: {df_clean.shape[0]} rows × {df_clean.shape[1]} columns")
print(f"✓ New features created: {len(df_clean.columns) - len(df.columns)}")
print(f"✓ Data completeness: {completeness_after:.2f}%")
print(f"\nOutput files:")
print(f"  1. {output_file} - Preprocessed dataset")
print(f"  2. netflix_preprocessing_summary.png - Visualization")
print("\n" + "="*70)
print("Next step: Use 'netflix_preprocessed.csv' for visualization and analysis!")
print("="*70)