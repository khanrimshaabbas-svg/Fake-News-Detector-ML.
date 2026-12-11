# Fake News Detector using Machine Learning

A machine learning project that classifies news articles as **Fake** or **Real** using NLP text preprocessing, TF-IDF features and four classifiers.

## Pipeline

Raw Text → Text Preprocessing → TF-IDF Vectorization → ML Models → Fake / Not Fake

## Dataset

[Fake and Real News Dataset (Kaggle)](https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset)

- `Fake.csv` — 23,481 fake news articles
- `True.csv` — 21,417 real news articles

Download both files and place them in the project folder (same location as `fake_news_detector.py`). They are not included in this repository because of their size.

## Models and Results

Trained on a 75/25 train-test split (11,220 test articles):

| Model | Accuracy |
|-------|----------|
| Logistic Regression | 0.987 |
| Decision Tree | 0.997 |
| Gradient Boosting | 0.996 |
| Random Forest | 0.988 |

## Features

- Text cleaning: lowercase, remove links, HTML tags, punctuation, brackets and numbers
- TF-IDF feature extraction
- Comparison of four classifiers with classification reports
- Manual testing: paste any news text and see the prediction from all four models

## Installation

```bash
git clone https://github.com/<your-username>/<repo-name>.git
cd <repo-name>
pip install -r requirements.txt
```

## Usage

1. Download `Fake.csv` and `True.csv` from Kaggle and put them in the project folder.
2. Run:

```bash
python fake_news_detector.py
```

3. After training, paste a news article when prompted to get predictions. Type `q` to quit.

## Project Structure

```
├── fake_news_detector.py   # Main script
├── Fake_News_Detector.ipynb  # Original notebook (optional)
├── requirements.txt
├── .gitignore
├── LICENSE
└── README.md
```

## Tech Stack

Python, pandas, scikit-learn

## Author

**Rimsha Abbas**

## License

This project is licensed under the MIT License — see the [LICENSE](LICENSE) file for details.
