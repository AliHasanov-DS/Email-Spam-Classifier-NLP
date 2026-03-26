import pandas as pd
import joblib
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.model_selection import train_test_split
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.metrics import classification_report, confusion_matrix, accuracy_score, precision_score, recall_score, \
    f1_score

sns.set_theme(style="whitegrid")


def build_visualized_spam_model(file_path):
    print(">>> Datanı yükləyirik...")
    df = pd.read_csv(file_path)

    df['Label'] = df['Category'].map({'ham': 0, 'spam': 1})

    X = df['Message']
    y = df['Label']

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    pipeline = Pipeline([
        ('tfidf', TfidfVectorizer(
            stop_words='english',
            max_df=0.9,
            min_df=2
        )),
        ('classifier', LogisticRegression(
            class_weight='balanced',
            C=1.0,
            random_state=42,
            max_iter=1000
        ))
    ])

    print(">>> Model təlim olunur (training)...")
    pipeline.fit(X_train, y_train)

    y_pred = pipeline.predict(X_test)

    print("\n--- Model Performansı ---")
    print(classification_report(y_test, y_pred, target_names=['Ham', 'Spam']))

    print("\n>>> Analitik qrafikləri hazırlayırıq...")

    #  Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    plt.figure(figsize=(8, 6))
    sns.heatmap(cm, annot=True, fmt='d', cmap='Blues', cbar=False,
                xticklabels=['HAM', 'SPAM'], yticklabels=['HAM', 'SPAM'],
                annot_kws={"size": 16, "weight": "bold"})
    plt.xlabel('Predicted (Təxmin edilən)', fontsize=14)
    plt.ylabel('Actual (Real)', fontsize=14)
    plt.title('Spam Detector Confusion Matrix', fontsize=16)
    plt.xticks(fontsize=12)
    plt.yticks(fontsize=12)
    plt.tight_layout()
    plt.savefig('confusion_matrix.png')
    plt.close()
    print("- 'confusion_matrix.png' yadda saxlanıldı.")

    tfidf = pipeline.named_steps['tfidf']
    classifier = pipeline.named_steps['classifier']

    feature_names = tfidf.get_feature_names_out()
    coefficients = classifier.coef_[0]

    feature_importance = pd.DataFrame({
        'Word': feature_names,
        'Coefficient': coefficients
    })

    top_spam = feature_importance.sort_values(by='Coefficient', ascending=False).head(10)
    plt.figure(figsize=(10, 6))

    sns.barplot(x='Coefficient', y='Word', data=top_spam, palette='Reds_d', hue='Word', legend=False)
    plt.title('Top 10 Words Indicating "Spam"', fontsize=16)
    plt.xlabel('Coefficient (Weight)', fontsize=14)
    plt.ylabel('Word', fontsize=14)
    plt.tight_layout()
    plt.savefig('top_spam_words.png')
    plt.close()
    print("- 'top_spam_words.png' yadda saxlanıldı.")

    top_ham = feature_importance.sort_values(by='Coefficient', ascending=True).head(10)
    top_ham['Coefficient'] = top_ham['Coefficient'].abs()

    plt.figure(figsize=(10, 6))
    sns.barplot(x='Coefficient', y='Word', data=top_ham, palette='Greens_d', hue='Word', legend=False)
    plt.title('Top 10 Words Indicating "Normal" (Ham)', fontsize=16)
    plt.xlabel('Coefficient (Abs Weight)', fontsize=14)
    plt.ylabel('Word', fontsize=14)
    plt.tight_layout()
    plt.savefig('top_ham_words.png')
    plt.close()
    print("- 'top_ham_words.png' yadda saxlanıldı.")

    metrics = {
        'Accuracy': accuracy_score(y_test, y_pred),
        'Precision': precision_score(y_test, y_pred),
        'Recall': recall_score(y_test, y_pred),
        'F1-Score': f1_score(y_test, y_pred)
    }

    metric_names = list(metrics.keys())
    metric_values = list(metrics.values())

    plt.figure(figsize=(8, 6))
    ax = sns.barplot(x=metric_names, y=metric_values, palette='viridis', hue=metric_names, legend=False)
    plt.title('Model Performance Summary', fontsize=16)
    plt.ylim(0, 1.1)
    plt.ylabel('Score', fontsize=14)

    for p in ax.patches:
        ax.annotate(format(p.get_height(), '.2f'),
                    (p.get_x() + p.get_width() / 2., p.get_height()),
                    ha='center', va='center',
                    xytext=(0, 9),
                    textcoords='offset points',
                    fontsize=12, weight='bold')
    plt.tight_layout()
    plt.savefig('model_performance_summary.png')
    plt.close()
    print("- 'model_performance_summary.png' yadda saxlanıldı.")

    joblib.dump(pipeline, 'spam_detector_model.pkl')
    print("\n>>> Model 'spam_detector_model.pkl' adı ilə yadda saxlanıldı.")

    return pipeline


if __name__ == "__main__":
    # 'mail_data.csv' faylı eyni qovluqda olmalıdır
    model = build_visualized_spam_model('mail_data.csv')

    print("\n" + "=" * 50)
    test_message = ["URGENT! Your mobile number has been selected for a free prize! Call 09061213237 now!"]
    prediction = model.predict(test_message)
    result = "SPAM" if prediction[0] == 1 else "Normal (Ham)"
    print(f"Test Mesajı: \"{test_message[0]}\"")
    print(f"Model Proqnozu: {result}")
    print("=" * 50)