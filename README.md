# Fake News Detection

A machine learning project for detecting fake news using textual features and engineered news-content features.

## Project Overview

This project analyzes a news dataset and builds classification models to distinguish between real and fake news articles. The workflow includes data cleaning, exploratory data analysis, text preprocessing, feature engineering, TF-IDF vectorization, and comparison of multiple machine learning models.

## Dataset

The notebook loads a CSV dataset named `fake_news_dataset.csv`.

The dataset contains fields including:

- `title` - news article headline
- `text` - news article content
- `source` - news source
- `author` - author information
- `date` - publication date
- `category` - news category
- `label` - target variable used for classification

> **Note:** The notebook assumes the target column is named `label`.

## Workflow

### 1. Data Loading and Inspection

The dataset is loaded using Pandas and inspected using:

- `head()`
- `describe()`
- `isnull().sum()`
- `info()`

### 2. Data Cleaning

The notebook:

- Fills missing values in the `source` column using its mode.
- Removes the `author` column.
- Converts the `date` column to datetime format.

### 3. Feature Engineering

Additional numerical features are created from the article title and text:

- `title_length`
- `text_length`
- `title_sensationalism`
- `text_exclamations`
- `title_all_caps`

These features capture article length and simple indicators of sensationalized writing.

### 4. Exploratory Data Analysis

The project visualizes:

- News category counts
- Distribution of title lengths
- Distribution of text lengths
- Box plots for title and text length
- Relationships among engineered numerical features using a pair plot

### 5. Text Preprocessing

The title and article text are cleaned by:

- Converting text to lowercase
- Removing punctuation/non-word characters
- Tokenizing using `split()`
- Removing a manually defined set of stopwords
- Rejoining the remaining tokens into cleaned text

The resulting columns are:

- `cleaned_title`
- `cleaned_text`

### 6. TF-IDF Feature Extraction

`TfidfVectorizer` is used to convert the cleaned article text into numerical features.

The vectorizer is configured with:

```python
TfidfVectorizer(max_features=5000)
```

The TF-IDF features are combined with the five engineered numerical features.

### 7. Train-Test Split

The combined feature matrix is divided into:

- **80% training data**
- **20% testing data**

The split uses `random_state=42`.

### 8. Machine Learning Models

Four classification algorithms are trained and evaluated:

1. **K-Nearest Neighbors (KNN)** - `n_neighbors=5`
2. **Logistic Regression** - `max_iter=1000`
3. **Random Forest** - `n_estimators=100`
4. **Neural Network (MLP)** - one hidden layer with 100 neurons and `max_iter=300`

### 9. Evaluation

Each model is evaluated using:

- Accuracy
- Precision
- Recall
- F1-score
- Classification report

The notebook prints the accuracy and classification report for every model, allowing their performance to be compared.

## Technologies Used

- Python
- Pandas
- NumPy
- Matplotlib
- Seaborn
- Scikit-learn
- SciPy
- Jupyter Notebook

## Project Structure

```text
Fake-News-Detection/
│
├── Fake_news_detection.ipynb
├── fake_news_dataset.csv
└── README.md
```

## How to Run

1. Clone or download the project.
2. Place `fake_news_dataset.csv` in the project directory.
3. Open `Fake_news_detection.ipynb` in Jupyter Notebook or JupyterLab.
4. Update the dataset path in the notebook if required.
5. Run the cells from top to bottom.
6. Compare the accuracy and classification reports of the four models.

## Important Note

The notebook currently contains a local Windows file path for the dataset. For portability, replace it with a relative path such as:

```python
file_path = 'fake_news_dataset.csv'
```

## Results

The notebook calculates the results during execution rather than storing fixed performance values. Therefore, the accuracy and classification metrics should be taken directly from the notebook output after running the complete workflow.

## Future Improvements

Possible extensions include:

- Using both `cleaned_title` and `cleaned_text` for TF-IDF features.
- Applying stemming or lemmatization.
- Using stratified train-test splitting.
- Performing hyperparameter tuning.
- Adding a confusion matrix and ROC-AUC analysis.
- Testing additional models such as Linear SVM or Naive Bayes.
- Handling class imbalance if present.
- Saving the best-performing model for future predictions.

## Author

**Shivanshi**
