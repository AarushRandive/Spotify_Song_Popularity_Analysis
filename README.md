# Spotify Song Popularity Analysis

A machine learning project analyzing Spotify song data to predict track popularity and chart performance using various audio features.

## Project Overview

This project explores the relationship between audio features (danceability, energy, tempo, etc.) and a song's chart performance. Using machine learning algorithms, we attempt to predict how long a song will stay on charts based on its musical characteristics.

## Features Analyzed

- **Danceability**: How suitable a track is for dancing
- **Energy**: Intensity and activity measure
- **Loudness**: Overall loudness in decibels
- **Speechiness**: Presence of spoken words
- **Acousticness**: Confidence measure of acoustic sound
- **Instrumentalness**: Predicts if a track contains no vocals
- **Valence**: Musical positiveness (happiness/cheerfulness)
- **Tempo**: Overall estimated tempo in BPM

## Technologies Used

- **Python 3.14**
- **pandas** - Data manipulation and analysis
- **numpy** - Numerical computing
- **matplotlib** - Data visualization
- **seaborn** - Statistical data visualization
- **scikit-learn** - Machine learning algorithms

## Dataset

The dataset (`spotify_data.csv`) contains **6,513 songs** with the following information:
- Song metadata (ID, artist, track name, source)
- Audio features (danceability, energy, tempo, etc.)
- Performance metrics (weeks on chart, streams)
- Musical attributes (key, mode, time signature)

## Methodology

### 1. Data Preparation
```python
# Load and explore data
df = pd.read_csv("spotify_data.csv")
df.info()
```

### 2. Feature Selection
Selected 8 key audio features as predictors for chart performance.

### 3. Model Training
Trained two models:
- **Linear Regression** - Baseline model
- **Random Forest Regressor** - Advanced ensemble method

### 4. Classification Approach
Created a binary classification model to predict "hit" vs "non-hit" songs based on median chart performance.

## Results

### Regression Models (Predicting Weeks on Chart)

| Model | R² Score | Mean Absolute Error |
|-------|----------|---------------------|
| Linear Regression | 0.007 | 14.14 weeks |
| Random Forest | -0.006 | 14.62 weeks |

### Classification Model (Hit Prediction)

| Model | Accuracy |
|-------|----------|
| Random Forest Classifier | 59.3% |

## Key Findings

1. **Low R² Scores**: Audio features alone have limited predictive power for chart longevity
2. **Model Performance**: Both regression models struggled to predict exact chart duration
3. **Classification Accuracy**: 59.3% accuracy suggests moderate ability to distinguish hits from non-hits
4. **Feature Importance**: Visualized which audio characteristics correlate most with popularity

## Visualizations

The project includes several visualization outputs:
- **Actual vs Predicted Popularity**: Scatter plot comparing model predictions
- **Feature Importance**: Bar chart showing coefficient weights
- **Model Comparison**: Side-by-side comparison of Linear Regression vs Random Forest

## Getting Started

### Prerequisites
```bash
python 3.14+
pip install pandas numpy matplotlib seaborn scikit-learn
```

### Installation

1. Clone the repository:
```bash
git clone https://github.com/yourusername/spotify-popularity-analysis.git
cd spotify-popularity-analysis
```

2. Create virtual environment:
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. Install dependencies:
```bash
pip install -r requirements.txt
```

4. Run the analysis:
```bash
jupyter notebook Spotify_Song_Popularity_Analysis.ipynb
```

## Code Structure
```
spotify-popularity-analysis/
│
├── Spotify_Song_Popularity_Analysis.ipynb  # Main analysis notebook
├── spotify_data.csv                        # Dataset
├── requirements.txt                        # Python dependencies
└── README.md                               # Project documentation
```

## Learning Outcomes

This project demonstrates:
- Data preprocessing and exploration
- Feature engineering and selection
- Multiple regression techniques
- Model evaluation and comparison
- Binary classification
- Data visualization best practices
- Understanding limitations of predictive models

## Future Improvements

- Incorporate external factors (marketing spend, artist popularity, release timing)
- Add deep learning models (neural networks)
- Include lyrics sentiment analysis
- Time series analysis for trend prediction
- Genre-specific modeling
- Cross-validation for better performance estimates

## Contributing

Contributions are welcome. Please feel free to submit a Pull Request.

## Author

**Aarush Randive**

## Acknowledgments

- Spotify API for audio feature data
- scikit-learn documentation
- pandas community

---

**Note**: Star this repository if you found it helpful.
