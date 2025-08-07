# Twitter Sentiment Analysis

A comprehensive machine learning project for analyzing sentiment in Twitter data, specifically focused on detecting racist and sexist tweets. This project implements multiple text preprocessing techniques and various machine learning models to classify tweets as either normal (0) or racist/sexist (1).

## 📊 Project Overview

This project performs sentiment analysis on Twitter data using advanced NLP techniques and machine learning algorithms. The goal is to classify tweets as either normal or containing racist/sexist content, which is crucial for content moderation and social media safety.

## 🎯 Key Features

- **Text Preprocessing**: Advanced cleaning techniques including removal of usernames, special characters, and stemming
- **Multiple Feature Extraction Methods**:
  - Bag of Words (BoW)
  - TF-IDF Vectorization
  - Word2Vec embeddings
  - Doc2Vec document embeddings
- **Various ML Models**:
  - Logistic Regression
  - Support Vector Machine (SVM)
  - Random Forest
  - XGBoost (with hyperparameter tuning)
- **Comprehensive Analysis**: Word clouds, hashtag analysis, and model performance comparison

## 📁 Project Structure

```
twitter-sentiment-analysis/
├── twitterSentimentAnalysis.ipynb    # Main analysis notebook
├── train_E6oV3lV.csv                # Training dataset
├── test_tweets_anuFYb8.csv          # Test dataset
├── sub_lreg_bow.csv                 # Logistic Regression + BoW predictions
├── sub_rf_bow.csv                   # Random Forest + BoW predictions
├── sub_svm_bow.csv                  # SVM + BoW predictions
├── sub_xgb_bow.csv                  # XGBoost + BoW predictions
└── sub_xgb_w2v_finetuned.csv       # XGBoost + Word2Vec (tuned) predictions
```

## 🔧 Methodology

### 1. Data Preprocessing
- **Text Cleaning**: Remove usernames (@user), special characters, and short words
- **Tokenization**: Split text into individual words
- **Stemming**: Apply Porter Stemmer to reduce words to their root form
- **Feature Engineering**: Extract hashtags and analyze word frequencies

### 2. Feature Extraction
- **Bag of Words (BoW)**: Count-based vectorization with 1000 features
- **TF-IDF**: Term frequency-inverse document frequency vectorization
- **Word2Vec**: 200-dimensional word embeddings trained on the corpus
- **Doc2Vec**: 200-dimensional document embeddings

### 3. Machine Learning Models
The project implements and compares four different algorithms:

1. **Logistic Regression**: Linear classification with probability threshold tuning
2. **Support Vector Machine**: Linear kernel with C=1
3. **Random Forest**: 400 estimators with random state 11
4. **XGBoost**: Gradient boosting with hyperparameter optimization

### 4. Model Evaluation
- **Metric**: F1-Score (balanced precision and recall)
- **Validation**: 70-30 train-validation split
- **Threshold**: 0.3 probability threshold for positive class prediction

## 📈 Results

The project generates multiple submission files with predictions from different model-feature combinations:

| Model | Features | Submission File |
|-------|----------|----------------|
| Logistic Regression | BoW | `sub_lreg_bow.csv` |
| SVM | BoW | `sub_svm_bow.csv` |
| Random Forest | BoW | `sub_rf_bow.csv` |
| XGBoost | BoW | `sub_xgb_bow.csv` |
| XGBoost (Tuned) | Word2Vec | `sub_xgb_w2v_finetuned.csv` |

## 🚀 Getting Started

### Prerequisites
```bash
pip install pandas numpy scikit-learn nltk gensim matplotlib seaborn wordcloud xgboost tqdm
```

### Running the Analysis
1. Ensure all CSV files are in the project directory
2. Open `twitterSentimentAnalysis.ipynb` in Jupyter Notebook
3. Run all cells sequentially to reproduce the analysis

### Data Format
- **Training Data**: Contains `id`, `tweet`, and `label` columns
- **Test Data**: Contains `id` and `tweet` columns
- **Labels**: 0 (normal) or 1 (racist/sexist)

## 🔍 Key Insights

### Text Analysis
- **Word Clouds**: Visual representation of most frequent words in normal vs. racist/sexist tweets
- **Hashtag Analysis**: Comparison of popular hashtags between different sentiment classes
- **Text Length Distribution**: Analysis of tweet length patterns

### Model Performance
- **Feature Comparison**: Different feature extraction methods show varying performance
- **Algorithm Comparison**: XGBoost with Word2Vec features shows best performance
- **Hyperparameter Tuning**: Grid search optimization for XGBoost parameters

## 🛠️ Technical Details

### Hyperparameter Optimization
The XGBoost model was fine-tuned using:
- Grid search for `max_depth` (6-9) and `min_child_weight` (5-7)
- Custom F1-score evaluation function
- Early stopping to prevent overfitting

### Feature Engineering
- **Word2Vec Parameters**: 200 dimensions, window=5, min_count=2, skip-gram model
- **Doc2Vec Parameters**: 200 dimensions, distributed memory model
- **Vectorization**: 1000 features for BoW and TF-IDF

## 📝 Usage

1. **For Analysis**: Run the Jupyter notebook to explore the complete analysis
2. **For Predictions**: Use the generated CSV files for submission or further analysis
3. **For Custom Data**: Modify the data loading section to use your own Twitter dataset

## 🤝 Contributing

Feel free to contribute to this project by:
- Improving the preprocessing pipeline
- Adding new feature extraction methods
- Implementing additional ML algorithms
- Enhancing the visualization components

## 📄 License

This project is open source and available under the MIT License.

## 🙏 Acknowledgments

- NLTK for natural language processing tools
- Gensim for word embeddings
- Scikit-learn for machine learning algorithms
- XGBoost for gradient boosting implementation

---

**Note**: This project is designed for educational and research purposes. Always ensure ethical use of sentiment analysis tools and respect privacy guidelines when working with social media data.
