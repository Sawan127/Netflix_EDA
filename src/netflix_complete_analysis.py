import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
from collections import Counter
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.cluster import KMeans
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
import warnings
warnings.filterwarnings('ignore')

# Set style
sns.set_style("whitegrid")
plt.rcParams['figure.figsize'] = (15, 10)

print("="*80)
print("NETFLIX CONTENT ANALYSIS - COMPLETE PROJECT")
print("="*80)

# Load preprocessed data
df = pd.read_csv('netflix_preprocessed.csv')
print(f"\n✓ Dataset loaded: {df.shape[0]} rows × {df.shape[1]} columns")

# ============================================================================
# PART 1: EXPLORATORY DATA ANALYSIS (EDA)
# ============================================================================

print("\n" + "="*80)
print("PART 1: EXPLORATORY DATA ANALYSIS")
print("="*80)

fig1 = plt.figure(figsize=(20, 24))

# 1.1 Content Type Distribution
ax1 = plt.subplot(4, 3, 1)
type_counts = df['type'].value_counts()
colors = ['#E50914', '#221f1f']
plt.pie(type_counts, labels=type_counts.index, autopct='%1.1f%%', 
        colors=colors, startangle=90, textprops={'fontsize': 12, 'weight': 'bold'})
plt.title('Content Type Distribution', fontsize=14, fontweight='bold')

# 1.2 Content Added Over Time
ax2 = plt.subplot(4, 3, 2)
yearly_added = df.groupby(['year_added', 'type']).size().unstack(fill_value=0)
yearly_added.plot(kind='area', stacked=True, color=colors, alpha=0.7, ax=ax2)
plt.title('Content Added to Netflix Over Time', fontsize=14, fontweight='bold')
plt.xlabel('Year')
plt.ylabel('Number of Titles')
plt.legend(title='Type', loc='upper left')
plt.grid(True, alpha=0.3)

# 1.3 Top 15 Genres
ax3 = plt.subplot(4, 3, 3)
genres_list = df['listed_in'].str.split(',').explode().str.strip()
top_genres = genres_list.value_counts().head(15)
top_genres.plot(kind='barh', color='#E50914', ax=ax3)
plt.title('Top 15 Genres/Categories', fontsize=14, fontweight='bold')
plt.xlabel('Count')

# 1.4 Rating Distribution
ax4 = plt.subplot(4, 3, 4)
rating_counts = df['rating'].value_counts().head(10)
rating_counts.plot(kind='bar', color='#221f1f', ax=ax4)
plt.title('Content Rating Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Rating')
plt.ylabel('Count')
plt.xticks(rotation=45, ha='right')

# 1.5 Release Year Distribution
ax5 = plt.subplot(4, 3, 5)
df['release_year'].hist(bins=50, color='#E50914', edgecolor='black', ax=ax5)
plt.title('Release Year Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Release Year')
plt.ylabel('Frequency')
plt.grid(True, alpha=0.3)

# 1.6 Movie Duration Distribution
ax6 = plt.subplot(4, 3, 6)
movies_df = df[df['type'] == 'Movie']
movies_df['duration_numeric'].hist(bins=30, color='#E50914', edgecolor='black', ax=ax6)
plt.title('Movie Duration Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Duration (minutes)')
plt.ylabel('Frequency')
plt.grid(True, alpha=0.3)

# 1.7 TV Show Seasons Distribution
ax7 = plt.subplot(4, 3, 7)
tv_df = df[df['type'] == 'TV Show']
seasons_count = tv_df['duration_numeric'].value_counts().sort_index().head(10)
seasons_count.plot(kind='bar', color='#221f1f', ax=ax7)
plt.title('TV Show Seasons Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Number of Seasons')
plt.ylabel('Count')

# 1.8 Content Age Distribution
ax8 = plt.subplot(4, 3, 8)
df['content_age'].hist(bins=40, color='#E50914', edgecolor='black', ax=ax8)
plt.title('Content Age (Years Since Release)', fontsize=14, fontweight='bold')
plt.xlabel('Years')
plt.ylabel('Frequency')
plt.grid(True, alpha=0.3)

# 1.9 Time to Netflix Distribution
ax9 = plt.subplot(4, 3, 9)
df['time_to_netflix'].hist(bins=40, color='#221f1f', edgecolor='black', ax=ax9)
plt.title('Time from Release to Netflix Addition', fontsize=14, fontweight='bold')
plt.xlabel('Years')
plt.ylabel('Frequency')
plt.grid(True, alpha=0.3)

# 1.10 Top Directors
ax10 = plt.subplot(4, 3, 10)
directors_list = df[df['director'] != 'Unknown']['director'].str.split(',').explode().str.strip()
top_directors = directors_list.value_counts().head(10)
top_directors.plot(kind='barh', color='#E50914', ax=ax10)
plt.title('Top 10 Directors', fontsize=14, fontweight='bold')
plt.xlabel('Number of Titles')

# 1.11 Cast Size Distribution
ax11 = plt.subplot(4, 3, 11)
df['num_cast'].hist(bins=30, color='#221f1f', edgecolor='black', ax=ax11)
plt.title('Cast Size Distribution', fontsize=14, fontweight='bold')
plt.xlabel('Number of Cast Members')
plt.ylabel('Frequency')
plt.grid(True, alpha=0.3)

# 1.12 Monthly Addition Pattern
ax12 = plt.subplot(4, 3, 12)
monthly_pattern = df['month_added'].value_counts().sort_index()
month_names = ['Jan', 'Feb', 'Mar', 'Apr', 'May', 'Jun', 'Jul', 'Aug', 'Sep', 'Oct', 'Nov', 'Dec']
plt.bar(range(1, 13), [monthly_pattern.get(i, 0) for i in range(1, 13)], color='#E50914')
plt.xticks(range(1, 13), month_names, rotation=45)
plt.title('Content Addition by Month', fontsize=14, fontweight='bold')
plt.xlabel('Month')
plt.ylabel('Count')
plt.grid(True, alpha=0.3, axis='y')

plt.tight_layout()
plt.savefig('01_netflix_eda.png', dpi=300, bbox_inches='tight')
print("\n✓ EDA visualizations saved: 01_netflix_eda.png")
plt.show()

# ============================================================================
# PART 2: CONTENT AVAILABLE IN DIFFERENT COUNTRIES
# ============================================================================

print("\n" + "="*80)
print("PART 2: CONTENT TYPE BY COUNTRY ANALYSIS")
print("="*80)

# Extract individual countries
countries_expanded = df[df['country'] != 'Unknown'].copy()
countries_expanded = countries_expanded.assign(
    country=countries_expanded['country'].str.split(', ')
).explode('country')
countries_expanded['country'] = countries_expanded['country'].str.strip()

# Get top 15 countries
top_15_countries = countries_expanded['country'].value_counts().head(15).index

fig2 = plt.figure(figsize=(20, 16))

# 2.1 Top Countries by Total Content
ax1 = plt.subplot(3, 2, 1)
country_counts = countries_expanded['country'].value_counts().head(15)
country_counts.plot(kind='barh', color='#E50914', ax=ax1)
plt.title('Top 15 Countries by Total Content', fontsize=14, fontweight='bold')
plt.xlabel('Number of Titles')
plt.ylabel('Country')

# 2.2 Content Type by Top Countries
ax2 = plt.subplot(3, 2, 2)
top_countries_data = countries_expanded[countries_expanded['country'].isin(top_15_countries)]
country_type = top_countries_data.groupby(['country', 'type']).size().unstack(fill_value=0)
country_type = country_type.loc[top_15_countries]
country_type.plot(kind='barh', stacked=True, color=colors, ax=ax2)
plt.title('Content Type Distribution by Country', fontsize=14, fontweight='bold')
plt.xlabel('Number of Titles')
plt.ylabel('Country')
plt.legend(title='Type')

# 2.3 Movies vs TV Shows Ratio by Country
ax3 = plt.subplot(3, 2, 3)
country_type_pct = country_type.div(country_type.sum(axis=1), axis=0) * 100
country_type_pct['Movie'].sort_values().plot(kind='barh', color='#E50914', ax=ax3)
plt.title('Percentage of Movies by Country', fontsize=14, fontweight='bold')
plt.xlabel('Percentage (%)')
plt.ylabel('Country')
plt.xlim(0, 100)

# 2.4 Top Genres by Top 5 Countries
ax4 = plt.subplot(3, 2, 4)
top_5_countries = top_15_countries[:5]
for country in top_5_countries:
    country_data = countries_expanded[countries_expanded['country'] == country]
    genres = country_data['listed_in'].str.split(',').explode().str.strip()
    top_genre = genres.value_counts().head(1)
    
plt.axis('off')
table_data = []
for i, country in enumerate(top_5_countries):
    country_data = countries_expanded[countries_expanded['country'] == country]
    genres = country_data['listed_in'].str.split(',').explode().str.strip()
    top_3_genres = genres.value_counts().head(3)
    table_data.append([country, 
                      f"1. {top_3_genres.index[0]} ({top_3_genres.values[0]})",
                      f"2. {top_3_genres.index[1]} ({top_3_genres.values[1]})",
                      f"3. {top_3_genres.index[2]} ({top_3_genres.values[2]})"])

table = plt.table(cellText=table_data, 
                 colLabels=['Country', 'Top Genre', '2nd Genre', '3rd Genre'],
                 cellLoc='left', loc='center',
                 colWidths=[0.15, 0.28, 0.28, 0.28])
table.auto_set_font_size(False)
table.set_fontsize(9)
table.scale(1, 2)
plt.title('Top 3 Genres by Country', fontsize=14, fontweight='bold', pad=20)

# 2.5 Average Content Age by Country
ax5 = plt.subplot(3, 2, 5)
country_age = countries_expanded[countries_expanded['country'].isin(top_15_countries)].groupby('country')['content_age'].mean().sort_values()
country_age.plot(kind='barh', color='#221f1f', ax=ax5)
plt.title('Average Content Age by Country', fontsize=14, fontweight='bold')
plt.xlabel('Average Years Since Release')
plt.ylabel('Country')

# 2.6 Content Growth by Top Countries (2015-2021)
ax6 = plt.subplot(3, 2, 6)
recent_data = countries_expanded[countries_expanded['year_added'] >= 2015]
top_5_growth = recent_data[recent_data['country'].isin(top_5_countries)]
growth_data = top_5_growth.groupby(['year_added', 'country']).size().unstack(fill_value=0)
growth_data.plot(kind='line', marker='o', ax=ax6, linewidth=2)
plt.title('Content Growth Trend (Top 5 Countries)', fontsize=14, fontweight='bold')
plt.xlabel('Year')
plt.ylabel('Number of Titles Added')
plt.legend(title='Country', bbox_to_anchor=(1.05, 1), loc='upper left')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('02_netflix_country_analysis.png', dpi=300, bbox_inches='tight')
print("✓ Country analysis saved: 02_netflix_country_analysis.png")
plt.show()

# Print country insights
print("\n" + "-"*80)
print("KEY INSIGHTS: CONTENT BY COUNTRY")
print("-"*80)
print(f"\nTotal unique countries: {countries_expanded['country'].nunique()}")
print(f"\nTop 5 countries by content volume:")
for i, (country, count) in enumerate(country_counts.head().items(), 1):
    pct = (count / len(countries_expanded)) * 100
    print(f"  {i}. {country}: {count} titles ({pct:.1f}%)")

print(f"\nCountries with highest Movie ratio:")
for i, (country, ratio) in enumerate(country_type_pct['Movie'].sort_values(ascending=False).head().items(), 1):
    print(f"  {i}. {country}: {ratio:.1f}% movies")

# ============================================================================
# PART 3: NETFLIX FOCUS - TV SHOWS VS MOVIES OVER TIME
# ============================================================================

print("\n" + "="*80)
print("PART 3: NETFLIX FOCUS - TV vs MOVIES TREND ANALYSIS")
print("="*80)

fig3 = plt.figure(figsize=(20, 12))

# 3.1 Content Addition Trend by Type
ax1 = plt.subplot(2, 3, 1)
yearly_type = df.groupby(['year_added', 'type']).size().unstack(fill_value=0)
yearly_type.plot(kind='line', marker='o', linewidth=3, color=colors, ax=ax1)
plt.title('Netflix Content Addition: Movies vs TV Shows', fontsize=14, fontweight='bold')
plt.xlabel('Year')
plt.ylabel('Number of Titles Added')
plt.legend(title='Type', fontsize=11)
plt.grid(True, alpha=0.3)

# 3.2 Percentage Distribution Over Time
ax2 = plt.subplot(2, 3, 2)
yearly_type_pct = yearly_type.div(yearly_type.sum(axis=1), axis=0) * 100
yearly_type_pct.plot(kind='area', stacked=True, color=colors, alpha=0.7, ax=ax2)
plt.title('Content Type Distribution Over Time (%)', fontsize=14, fontweight='bold')
plt.xlabel('Year')
plt.ylabel('Percentage (%)')
plt.legend(title='Type', fontsize=11)
plt.ylim(0, 100)
plt.grid(True, alpha=0.3)

# 3.3 Year-over-Year Growth Rate
ax3 = plt.subplot(2, 3, 3)
growth_rate = yearly_type.pct_change() * 100
growth_rate.plot(kind='bar', color=colors, ax=ax3)
plt.title('Year-over-Year Growth Rate (%)', fontsize=14, fontweight='bold')
plt.xlabel('Year')
plt.ylabel('Growth Rate (%)')
plt.legend(title='Type')
plt.xticks(rotation=45)
plt.axhline(y=0, color='black', linestyle='-', linewidth=0.5)
plt.grid(True, alpha=0.3, axis='y')

# 3.4 TV Show to Movie Ratio Over Time
ax4 = plt.subplot(2, 3, 4)
tv_to_movie_ratio = yearly_type['TV Show'] / yearly_type['Movie']
plt.plot(tv_to_movie_ratio.index, tv_to_movie_ratio.values, 
         marker='o', linewidth=3, color='#E50914', markersize=8)
plt.title('TV Show to Movie Ratio Trend', fontsize=14, fontweight='bold')
plt.xlabel('Year')
plt.ylabel('Ratio (TV Shows / Movies)')
plt.axhline(y=1, color='black', linestyle='--', linewidth=1, label='Equal ratio')
plt.legend()
plt.grid(True, alpha=0.3)

# 3.5 Cumulative Content Addition
ax5 = plt.subplot(2, 3, 5)
cumulative = yearly_type.cumsum()
cumulative.plot(kind='area', color=colors, alpha=0.7, ax=ax5)
plt.title('Cumulative Content on Netflix', fontsize=14, fontweight='bold')
plt.xlabel('Year')
plt.ylabel('Cumulative Number of Titles')
plt.legend(title='Type')
plt.grid(True, alpha=0.3)

# 3.6 Recent Years Focus (Last 5 Years)
ax6 = plt.subplot(2, 3, 6)
recent_years = yearly_type.tail(5)
x = np.arange(len(recent_years))
width = 0.35
bars1 = plt.bar(x - width/2, recent_years['Movie'], width, label='Movie', color='#E50914')
bars2 = plt.bar(x + width/2, recent_years['TV Show'], width, label='TV Show', color='#221f1f')
plt.xlabel('Year')
plt.ylabel('Number of Titles')
plt.title('Recent 5 Years: Content Addition Comparison', fontsize=14, fontweight='bold')
plt.xticks(x, recent_years.index)
plt.legend()
plt.grid(True, alpha=0.3, axis='y')

# Add value labels on bars
for bars in [bars1, bars2]:
    for bar in bars:
        height = bar.get_height()
        plt.text(bar.get_x() + bar.get_width()/2., height,
                f'{int(height)}', ha='center', va='bottom', fontsize=9)

plt.tight_layout()
plt.savefig('03_netflix_tv_vs_movies_trend.png', dpi=300, bbox_inches='tight')
print("✓ TV vs Movies trend analysis saved: 03_netflix_tv_vs_movies_trend.png")
plt.show()

# Print trend insights
print("\n" + "-"*80)
print("KEY INSIGHTS: TV SHOWS VS MOVIES TREND")
print("-"*80)

recent_5_years = yearly_type.tail(5)
print(f"\nLast 5 years average content addition:")
print(f"  Movies: {recent_5_years['Movie'].mean():.0f} per year")
print(f"  TV Shows: {recent_5_years['TV Show'].mean():.0f} per year")

earliest_ratio = tv_to_movie_ratio.iloc[0]
latest_ratio = tv_to_movie_ratio.iloc[-1]
print(f"\nTV Show to Movie Ratio:")
print(f"  {tv_to_movie_ratio.index[0]}: {earliest_ratio:.2f}")
print(f"  {tv_to_movie_ratio.index[-1]}: {latest_ratio:.2f}")
print(f"  Change: {((latest_ratio - earliest_ratio) / earliest_ratio * 100):+.1f}%")

if latest_ratio > 1:
    print(f"\n✓ CONCLUSION: Netflix IS increasingly focusing on TV Shows in recent years")
    print(f"  (Adding {latest_ratio:.2f}x more TV Shows than Movies)")
else:
    print(f"\n✓ CONCLUSION: Netflix is still adding more Movies than TV Shows")

# ============================================================================
# PART 4: CLUSTERING SIMILAR CONTENT
# ============================================================================

print("\n" + "="*80)
print("PART 4: CLUSTERING SIMILAR CONTENT (TEXT-BASED)")
print("="*80)

# Combine text features
print("\nPreparing text features...")
df['text_features'] = (
    df['listed_in'].fillna('') + ' ' + 
    df['description'].fillna('') + ' ' + 
    df['rating'].fillna('')
)

# TF-IDF Vectorization
print("Performing TF-IDF vectorization...")
tfidf = TfidfVectorizer(
    max_features=500,
    stop_words='english',
    ngram_range=(1, 2),
    min_df=2
)
tfidf_matrix = tfidf.fit_transform(df['text_features'])
print(f"  TF-IDF matrix shape: {tfidf_matrix.shape}")

# Determine optimal number of clusters using elbow method
print("\nFinding optimal number of clusters...")
inertias = []
silhouette_scores = []
K_range = range(2, 11)

for k in K_range:
    kmeans = KMeans(n_clusters=k, random_state=42, n_init='auto')  # Changed n_init to 'auto'
    kmeans.fit(tfidf_matrix)
    inertias.append(kmeans.inertia_)
    silhouette_scores.append(silhouette_score(tfidf_matrix, kmeans.labels_))  # Removed sample_size for more accurate scores

# Plot elbow curve
fig4 = plt.figure(figsize=(20, 12))

ax1 = plt.subplot(2, 3, 1)
plt.plot(K_range, inertias, 'bo-', linewidth=2, markersize=8)
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Inertia')
plt.title('Elbow Method for Optimal k', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)

ax2 = plt.subplot(2, 3, 2)
plt.plot(K_range, silhouette_scores, 'ro-', linewidth=2, markersize=8)
plt.xlabel('Number of Clusters (k)')
plt.ylabel('Silhouette Score')
plt.title('Silhouette Score by Number of Clusters', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)

# Use optimal k (let's use 6 clusters)
optimal_k = 6
print(f"\nPerforming K-Means clustering with k={optimal_k}...")
kmeans = KMeans(n_clusters=optimal_k, random_state=42, n_init='auto')  # Changed n_init to 'auto'
df['cluster'] = kmeans.fit_predict(tfidf_matrix)

print(f"✓ Clustering completed!")
print(f"  Silhouette Score: {silhouette_score(tfidf_matrix, df['cluster']):.3f}")  # Removed sample_size

# PCA for visualization
print("\nPerforming PCA for visualization...")
pca = PCA(n_components=2, random_state=42)
pca_features = pca.fit_transform(tfidf_matrix.toarray())
df['pca1'] = pca_features[:, 0]
df['pca2'] = pca_features[:, 1]

# Visualize clusters
ax3 = plt.subplot(2, 3, 3)
scatter = plt.scatter(df['pca1'], df['pca2'], c=df['cluster'], 
                     cmap='Set1', alpha=0.6, s=30)
plt.xlabel('First Principal Component')
plt.ylabel('Second Principal Component')
plt.title('Content Clusters (PCA Visualization)', fontsize=14, fontweight='bold')
plt.colorbar(scatter, label='Cluster')
plt.grid(True, alpha=0.3)

# Cluster size distribution
ax4 = plt.subplot(2, 3, 4)
cluster_counts = df['cluster'].value_counts().sort_index()
bars = plt.bar(cluster_counts.index, cluster_counts.values, color='#E50914')
plt.xlabel('Cluster')
plt.ylabel('Number of Titles')
plt.title('Cluster Size Distribution', fontsize=14, fontweight='bold')
plt.xticks(range(optimal_k))
for bar in bars:
    height = bar.get_height()
    plt.text(bar.get_x() + bar.get_width()/2., height,
            f'{int(height)}', ha='center', va='bottom')
plt.grid(True, alpha=0.3, axis='y')

# Content type distribution by cluster
ax5 = plt.subplot(2, 3, 5)
cluster_type = df.groupby(['cluster', 'type']).size().unstack(fill_value=0)
cluster_type.plot(kind='bar', stacked=True, color=colors, ax=ax5)
plt.xlabel('Cluster')
plt.ylabel('Number of Titles')
plt.title('Content Type Distribution by Cluster', fontsize=14, fontweight='bold')
plt.legend(title='Type')
plt.xticks(rotation=0)

# Average rating level by cluster
ax6 = plt.subplot(2, 3, 6)
cluster_rating = df.groupby('cluster')['rating_level'].mean().sort_values()
cluster_rating.plot(kind='barh', color='#221f1f', ax=ax6)
plt.xlabel('Average Rating Level')
plt.ylabel('Cluster')
plt.title('Average Content Rating by Cluster', fontsize=14, fontweight='bold')
plt.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig('04_netflix_clustering.png', dpi=300, bbox_inches='tight')
print("✓ Clustering visualization saved: 04_netflix_clustering.png")
plt.show()

# Analyze cluster characteristics
print("\n" + "-"*80)
print("CLUSTER CHARACTERISTICS")
print("-"*80)

for cluster_id in range(optimal_k):
    cluster_data = df[df['cluster'] == cluster_id]
    print(f"\n{'='*60}")
    print(f"CLUSTER {cluster_id} ({len(cluster_data)} titles, {len(cluster_data)/len(df)*100:.1f}%)")
    print(f"{'='*60}")
    
    # Content type
    type_dist = cluster_data['type'].value_counts()
    print(f"\nContent Type:")
    for content_type, count in type_dist.items():
        print(f"  {content_type}: {count} ({count/len(cluster_data)*100:.1f}%)")
    
    # Top genres
    genres = cluster_data['listed_in'].str.split(',').explode().str.strip()
    top_genres_cluster = genres.value_counts().head(5)
    print(f"\nTop 5 Genres:")
    for i, (genre, count) in enumerate(top_genres_cluster.items(), 1):
        print(f"  {i}. {genre}: {count}")
    
    # Most common rating
    top_rating = cluster_data['rating'].mode()
    if len(top_rating) > 0:
        print(f"\nMost Common Rating: {top_rating.values[0]}")
    
    # Average statistics
    print(f"\nAverage Statistics:")
    print(f"  Release Year: {cluster_data['release_year'].mean():.0f}")
    print(f"  Content Age: {cluster_data['content_age'].mean():.1f} years")
    if len(cluster_data[cluster_data['type'] == 'Movie']) > 0:
        avg_duration = cluster_data[cluster_data['type'] == 'Movie']['duration_numeric'].mean()
        print(f"  Movie Duration: {avg_duration:.0f} minutes")

# ============================================================================
# CORRELATION HEATMAP
# ============================================================================

print("\n" + "="*80)
print("CORRELATION ANALYSIS")
print("="*80)

fig5 = plt.figure(figsize=(12, 10))  # Adjusted figure size

# Select numerical features
numerical_features = ['release_year', 'year_added', 'is_movie', 'duration_numeric',
                     'num_countries', 'num_genres', 'num_cast', 'num_directors',
                     'has_director', 'rating_level', 'content_age', 'time_to_netflix']

corr_data = df[numerical_features].dropna()
correlation_matrix = corr_data.corr()

# Create heatmap
sns.heatmap(correlation_matrix, annot=True, fmt='.2f', cmap='RdBu_r',
           center=0, square=True, linewidths=1, cbar_kws={"shrink": 0.8},
           vmin=-1, vmax=1)

plt.title('Netflix Dataset - Feature Correlation Heatmap', 
         fontsize=14, fontweight='bold', pad=15)  # Adjusted title parameters
plt.xticks(rotation=45, ha='right')  # Added rotation for x-axis labels
plt.yticks(rotation=0)

plt.tight_layout()
plt.savefig('05_netflix_correlation_heatmap.png', dpi=300, bbox_inches='tight')
print("\n✓ Correlation heatmap saved: 05_netflix_correlation_heatmap.png")
plt.show()

# Print strong correlations
print("\n" + "-"*80)
print("STRONG CORRELATIONS (|r| > 0.5)")
print("-"*80)
for i in range(len(correlation_matrix.columns)):
    for j in range(i+1, len(correlation_matrix.columns)):
        corr_value = correlation_matrix.iloc[i, j]
        if abs(corr_value) > 0.5:
            print(f"{correlation_matrix.columns[i]} <-> {correlation_matrix.columns[j]}: {corr_value:.3f}")

# ============================================================================
# FINAL SUMMARY
# ============================================================================

print("\n" + "="*80)
print("PROJECT SUMMARY - KEY FINDINGS")
print("="*80)

print("\n1. EXPLORATORY DATA ANALYSIS:")
print(f"   • Total content: {len(df)} titles")
print(f"   • Movies: {len(df[df['type']=='Movie'])} ({len(df[df['type']=='Movie'])/len(df)*100:.1f}%)")
print(f"   • TV Shows: {len(df[df['type']=='TV Show'])} ({len(df[df['type']=='TV Show'])/len(df)*100:.1f}%)")
print(f"   • Content from {df['release_year'].min()} to {df['release_year'].max()}")

print("\n2. CONTENT BY COUNTRY:")
print(f"   • Top country: {country_counts.index[0]} ({country_counts.values[0]} titles)")
print(f"   • Total countries represented: {countries_expanded['country'].nunique()}")
print(f"   • Countries vary in Movies vs TV Shows preference")

print("\n3. NETFLIX FOCUS TREND:")
if latest_ratio > 1:
    print(f"   • Netflix IS focusing more on TV Shows in recent years")
    print(f"   • Current ratio: {latest_ratio:.2f} TV Shows per Movie")
    print(f"   • Shift from {earliest_ratio:.2f} in {tv_to_movie_ratio.index[0]}")
else:
    print(f"   • Netflix still adds more Movies than TV Shows")
    print(f"   • Current ratio: {latest_ratio:.2f} TV Shows per Movie")

print("\n4. CONTENT CLUSTERING:")
print(f"   • {optimal_k} distinct content clusters identified")
print(f"   • Silhouette Score: {silhouette_score(tfidf_matrix, df['cluster'], sample_size=1000):.3f}")
print(f"   • Clusters based on genres, descriptions, and ratings")
print(f"   • Each cluster represents similar content types")

print("\n" + "="*80)
print("All visualizations saved:")
print("  1. 01_netflix_eda.png - Exploratory Data Analysis")
print("  2. 02_netflix_country_analysis.png - Content by Country")
print("  3. 03_netflix_tv_vs_movies_trend.png - TV vs Movies Trend")
print("  4. 04_netflix_clustering.png - Content Clustering")
print("  5. 05_netflix_correlation_heatmap.png - Correlation Analysis")
print("="*80)

# Save cluster results to CSV
cluster_summary = df[['show_id', 'type', 'title', 'listed_in', 'rating', 'cluster']].copy()
cluster_summary.to_csv('netflix_clustered_content.csv', index=False)
print("\n✓ Clustered content saved to: netflix_clustered_content.csv")

print("\n" + "="*80)
print("ANALYSIS COMPLETE!")
print("="*80)