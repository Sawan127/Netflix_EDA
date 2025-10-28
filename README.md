# Netflix Content Analysis Project

## Business Context
Netflix, the world's leading streaming service, has seen significant changes in its content library over the years. This analysis project explores Netflix's content catalog as of 2019, based on data collected from Flixable (a third-party Netflix search engine).

A notable finding from Flixable's 2018 report showed that while Netflix's movie catalog decreased by over 2,000 titles since 2010, its TV show collection nearly tripled during the same period. This project aims to dive deeper into these trends and uncover additional insights.

## Project Objectives

### 1. Exploratory Data Analysis (EDA)
- Analyze the distribution of content types (Movies vs. TV Shows)
- Examine content release patterns over time
- Study genre distribution and popularity
- Investigate rating distributions and duration patterns
- Identify key content creators and countries of origin

### 2. Geographic Content Analysis
- Map content availability across different countries
- Identify regional content preferences
- Analyze country-specific content strategies

### 3. Content Strategy Analysis
- Validate the shift from movies to TV shows
- Track the evolution of Netflix's content strategy
- Analyze yearly content addition patterns
- Compare movie vs. TV show growth rates

### 4. Content Clustering
- Group similar content using text-based features
- Identify content patterns and relationships
- Create content recommendation groups
- Analyze cluster characteristics

## Dataset Information
The analysis uses Netflix's content catalog data from 2019, which includes:
- Movies and TV Shows details
- Release dates and addition dates
- Content descriptions
- Cast and director information
- Genres and ratings
- Country of origin

## Project Structure
```
Netflix Movies EDA/
│
├── data/                   # Dataset directory
├── notebook/              # Jupyter notebooks
├── src/                   # Source code
└── README.md             # Project documentation
```

## Technologies Used
- Python 3.x
- Pandas & NumPy
- Matplotlib & Seaborn
- Scikit-learn
- Natural Language Processing tools

## Key Findings

### Content Distribution & Trends
- Netflix's library contains approximately 7,787 unique titles
- Content split: Movies (69.1%) and TV Shows (30.9%)
- Significant increase in content addition from 2015 to 2019
- Peak content addition observed in 2019

### Geographic Analysis
- United States leads content production, followed by India and UK
- International content has been steadily increasing
- European countries show strong presence in TV show production
- Notable growth in content from Asian markets (India, Japan, South Korea)

### Genre Insights
- International Movies and TV Shows form the largest category
- Dramas, Comedies, and Documentaries are the most common genres
- Kids & Family content forms a significant portion of the library
- Strong presence of Independent Movies and Stand-up Comedy specials

### Content Patterns
- Average movie duration: 100 minutes
- Most TV Shows have 1-2 seasons
- Most common rating: TV-MA, followed by TV-14
- Content is typically added to Netflix 2-3 years after release
- Peak content additions occur in July and December

### Strategic Focus
- Confirmed shift towards TV Show production in recent years
- Increased focus on original content production
- Growing emphasis on international markets
- Strong push in documentary and stand-up comedy content

### Platform Evolution
- Content library has grown by over 300% since 2010
- Significant diversification in content genres
- Increased investment in local language content
- Strategic partnerships with international production houses

## Future Scope
- Integration with IMDB ratings
- Rotten Tomatoes score analysis
- Content success prediction
- Viewer preference modeling

## Author
Sawan Chaudhary


