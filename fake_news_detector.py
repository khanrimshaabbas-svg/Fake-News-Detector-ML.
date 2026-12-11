"""
Fake News Detector using Machine Learning
Models: Logistic Regression, Decision Tree, Gradient Boosting, Random Forest
Features: TF-IDF

Dataset (download and place in the same folder as this script):
    Fake.csv and True.csv
    https://www.kaggle.com/datasets/clmentbisaillon/fake-and-real-news-dataset

Install dependencies first:
    pip install -r requirements.txt
"""

# ---------------------------------------------------------------
# Importing libraries
# ---------------------------------------------------------------
import re
import string
import warnings

import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.metrics import classification_report
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import GradientBoostingClassifier, RandomForestClassifier

warnings.filterwarnings("ignore")

# ---------------------------------------------------------------
# Loading the data
# ---------------------------------------------------------------
data_fake = pd.read_csv("Fake.csv")
data_true = pd.read_csv("True.csv")

# Add class labels: 0 = Fake, 1 = True
data_fake["class"] = 0
data_true["class"] = 1

print("Original shapes (fake, true):", data_fake.shape, data_true.shape)

# ---------------------------------------------------------------
# Keep the last 10 rows of each file aside for manual testing
# ---------------------------------------------------------------
data_fake_manual_testing = data_fake.tail(10)
for i in range(23480, 23470, -1):
    data_fake.drop([i], axis=0, inplace=True)

data_true_manual_testing = data_true.tail(10)
for i in range(21416, 21406, -1):
    data_true.drop([i], axis=0, inplace=True)

print("Shapes after removing manual-testing rows:", data_fake.shape, data_true.shape)

data_fake_manual_testing["class"] = 0
data_true_manual_testing["class"] = 1

# ---------------------------------------------------------------
# Merge fake and true data
# ---------------------------------------------------------------
data_merge = pd.concat([data_fake, data_true], axis=0)

# "title", "subject" and "date" are not required for detecting fake news
data = data_merge.drop(["title", "subject", "date"], axis=1)

# Count of missing values
print("\nMissing values:\n", data.isnull().sum())

# ---------------------------------------------------------------
# Randomly shuffling the dataframe
# ---------------------------------------------------------------
data = data.sample(frac=1)
data.reset_index(inplace=True)
data.drop(["index"], axis=1, inplace=True)


# ---------------------------------------------------------------
# Preprocessing text
# (lowercase, remove brackets, links, html tags, punctuation, numbers)
# ---------------------------------------------------------------
def wordopt(text):
    text = text.lower()
    text = re.sub(r"\[.*?\]", "", text)
    text = re.sub(r"\W", " ", text)
    text = re.sub(r"https?://\S+|www\.\S+", "", text)
    text = re.sub(r"<.*?>+", "", text)
    text = re.sub("[%s]" % re.escape(string.punctuation), "", text)
    text = re.sub(r"\w*\d\w*", "", text)
    return text


data["text"] = data["text"].apply(wordopt)

# Independent and dependent variables
x = data["text"]
y = data["class"]

# ---------------------------------------------------------------
# Splitting the dataset into training and testing sets
# ---------------------------------------------------------------
x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.25)

# ---------------------------------------------------------------
# Extracting features from the text (TF-IDF)
# ---------------------------------------------------------------
vectorization = TfidfVectorizer()
xv_train = vectorization.fit_transform(x_train)
xv_test = vectorization.transform(x_test)

# ---------------------------------------------------------------
# Logistic Regression
# ---------------------------------------------------------------
LR = LogisticRegression()
LR.fit(xv_train, y_train)
pred_lr = LR.predict(xv_test)
print("\n=== Logistic Regression ===")
print("Accuracy:", LR.score(xv_test, y_test))
print(classification_report(y_test, pred_lr))

# ---------------------------------------------------------------
# Decision Tree Classifier
# ---------------------------------------------------------------
DT = DecisionTreeClassifier()
DT.fit(xv_train, y_train)
pred_dt = DT.predict(xv_test)
print("\n=== Decision Tree ===")
print("Accuracy:", DT.score(xv_test, y_test))
print(classification_report(y_test, pred_dt))

# ---------------------------------------------------------------
# Gradient Boosting Classifier
# ---------------------------------------------------------------
GB = GradientBoostingClassifier(random_state=0)
GB.fit(xv_train, y_train)
pred_gb = GB.predict(xv_test)
print("\n=== Gradient Boosting ===")
print("Accuracy:", GB.score(xv_test, y_test))
print(classification_report(y_test, pred_gb))

# ---------------------------------------------------------------
# Random Forest Classifier
# ---------------------------------------------------------------
RF = RandomForestClassifier(random_state=0)
RF.fit(xv_train, y_train)
pred_rf = RF.predict(xv_test)
print("\n=== Random Forest ===")
print("Accuracy:", RF.score(xv_test, y_test))
print(classification_report(y_test, pred_rf))


# ---------------------------------------------------------------
# Testing the model
# ---------------------------------------------------------------
def output_lable(n):
    if n == 0:
        return "Fake News"
    elif n == 1:
        return "Not A Fake News"


def manual_testing(news):
    testing_news = {"text": [news]}
    new_def_test = pd.DataFrame(testing_news)
    new_def_test["text"] = new_def_test["text"].apply(wordopt)
    new_x_test = new_def_test["text"]
    new_xv_test = vectorization.transform(new_x_test)

    pred_LR = LR.predict(new_xv_test)
    pred_DT = DT.predict(new_xv_test)
    pred_GB = GB.predict(new_xv_test)
    pred_RF = RF.predict(new_xv_test)

    print(
        "\n\nLR Predicition: {} \nDT Prediction: {} \nGBC Prediction: {} \nRFC Prediction:{}".format(
            output_lable(pred_LR[0]),
            output_lable(pred_DT[0]),
            output_lable(pred_GB[0]),
            output_lable(pred_RF[0]),
        )
    )


# ---------------------------------------------------------------
# Model testing with manual entry
# ---------------------------------------------------------------
if __name__ == "__main__":
    print("\nPaste a news article to test (type 'q' and press Enter to quit).")
    while True:
        news = str(input("\nNews text: "))
        if news.strip().lower() == "q":
            break
        manual_testing(news)
