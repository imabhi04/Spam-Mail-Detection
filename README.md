# SpamShield – SMS Spam Detection System

SpamShield is a machine learning-based application designed to identify and classify text messages as **Spam** or **Ham (Legitimate)**. It uses Natural Language Processing (NLP) techniques and a trained machine learning model to analyse message content and predict its category.

The project provides a simple and interactive web interface built with Streamlit, allowing users to check individual messages and upload CSV files for bulk classification.

## Features

- **Spam Detection:** Classifies messages as Spam or Ham.
- **Text Preprocessing:** Uses tokenization, stopword removal, and stemming.
- **TF-IDF Vectorization:** Converts text into numerical features.
- **Machine Learning:** Uses Multinomial Naive Bayes for classification.
- **Interactive Interface:** Built using Streamlit.
- **Bulk Classification:** Supports CSV uploads for multiple messages.
- **Performance Evaluation:** Provides classification metrics such as accuracy, precision, and recall when labelled data is available.

## Technologies Used

- Python
- Pandas & NumPy
- NLTK
- Scikit-learn
- TF-IDF
- Multinomial Naive Bayes
- Streamlit
- Pickle

## How It Works

1. Load the labelled spam and ham dataset.
2. Clean and preprocess the message text.
3. Apply TF-IDF to extract numerical features.
4. Train the Multinomial Naive Bayes classifier.
5. Evaluate the model using test data.
6. Use the trained model to classify new messages through the Streamlit application.

## Project Structure

```text
Spam-mail-Detection/
│
├── app.py
├── spam.csv
├── model.pkl
├── vectorizer.pkl
├── Spam-mail-Detection.ipynb
├── requirements.txt
└── README.md
```

## Installation and Setup

**1. Clone the repository**

```bash
git clone https://github.com/imabhi04/Spam-mail-Detection.git
```

**2. Navigate to the project directory**

```bash
cd Spam-mail-Detection
```

**3. Install dependencies**

```bash
pip install -r requirements.txt
```

**4. Run the application**

```bash
streamlit run app.py
```

## Model

The application uses **Multinomial Naive Bayes**, a probabilistic machine learning algorithm commonly used for text classification.

TF-IDF is used to convert preprocessed messages into numerical representations before classification.

## Future Improvements

- Support for multiple languages.
- Improved detection of newly emerging spam patterns.
- Experimentation with advanced machine learning and deep learning models.
- Further improvement in model recall and overall performance.

## Disclaimer

This project is developed for educational and academic purposes as part of a BCA Machine Learning and Data Science project.

---

**Developed by:** Abhishek Maddheshiya
