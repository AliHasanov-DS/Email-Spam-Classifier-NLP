# 📧 Email Spam Detector (My First NLP Project!)

Hi there! 👋 I'm Ali, a Computer Engineering student at ASOIU. 

After finishing my previous project on NBA Salary Predictions (which was mostly regression and numbers), I really wanted to challenge myself and dive into **Text Data** and Natural Language Processing (NLP). So, I decided to build a classic Spam Classifier.

## 🤔 What is this?
It's a Machine Learning model that reads an email or SMS and predicts whether it's "Spam" or "Normal" (Ham). I wrote the code in Python, trying to keep the logic simple but effective.

## 🛠️ How I built it (and what I learned)
Instead of just throwing data at an algorithm, I tried to focus on the actual process:
- **Text to Numbers:** I used `TfidfVectorizer` to convert words into numerical weights. I also filtered out basic English stop words.
- **Keeping it Clean:** I learned how to use `sklearn.pipeline.Pipeline`. Chaining the vectorizer and the Logistic Regression model together made my code so much cleaner and prevented data leakage.
- **The "Imbalanced Data" Problem:** While looking at the dataset, I noticed there were way more normal messages than spam. To stop the model from just guessing "Normal" every time, I used `stratify=y` when splitting the data and added `class_weight='balanced'` to the classifier.

## 📊 The Results
The model reached **97% accuracy**, which is awesome! But the most fun part was plotting the data to see *how* the model actually thinks.

For example, here are the words my model relies on the most to catch Spam:
![Top Spam Words](top_spam_words.png)
*(Makes sense, right? "Free", "Call", "Txt", and "Urgent" are classic spam words!)*

And here is the Confusion Matrix showing exactly how many messages it got right vs wrong:
![Confusion Matrix](confusion_matrix.png)

*(You can find the other graphs, like top normal words and performance summary, in the files above).*

## 💻 Tech Stack
- **Python**
- **Libraries:** Pandas, Scikit-learn, Seaborn, Matplotlib

---
If you have any feedback or tips for a junior data enthusiast, let's connect! 
Here is my [LinkedIn](https://www.linkedin.com/in/ali-hasanov-3611933b5?utm_source=share&utm_campaign=share_via&utm_content=profile&utm_medium=android_app)
