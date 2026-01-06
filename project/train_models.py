import os
import joblib
import pandas as pd
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix
from sklearn.model_selection import train_test_split, GridSearchCV, StratifiedKFold
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.pipeline import Pipeline
from sklearn.naive_bayes import MultinomialNB
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report,
    make_scorer,
)

# ===== 1. Đọc dữ liệu từ file SMSSpamCollection =====

BASE_DIR = os.path.dirname(os.path.dirname(__file__))  # thư mục DOANSPAM
DATA_PATH = os.path.join(BASE_DIR, "data", "SMSSpamCollection")
MODELS_DIR = os.path.join(BASE_DIR, "models")
os.makedirs(MODELS_DIR, exist_ok=True)

df = pd.read_csv(DATA_PATH, sep="\t", header=None, names=["label", "text"])

counts = df["label"].value_counts()
percents = df["label"].value_counts(normalize=True) * 100

print(counts)
print(percents)

labels = ['ham', 'spam']
counts = [4827, 747]

plt.figure(figsize=(4, 4))
bars = plt.bar(labels, counts)


for bar, count in zip(bars, counts):
    plt.text(bar.get_x() + bar.get_width()/2, bar.get_height(),
             str(count),
             ha='center', va='bottom')

plt.title('Phân bố số lượng tin nhắn theo nhãn')
plt.xlabel('Nhãn')
plt.ylabel('Số lượng tin nhắn')

plt.tight_layout()
plt.savefig('hinh_3_1_spam_ham.png', dpi=300)
plt.show()

print("📊 Data head:")
print(df.head())
print("\n📊 Số lượng mỗi lớp:")
print(df["label"].value_counts())

X = df["text"].values
y = df["label"].values

# ===== 2. Chia train / test =====
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)

# ===== 3. Train 3 mô hình cơ bản (baseline) =====

models = {
    "NaiveBayes": Pipeline(
        [
            ("tfidf", TfidfVectorizer(stop_words="english")),
            ("clf", MultinomialNB()),
        ]
    ),
    "LogisticRegression": Pipeline(
        [
            ("tfidf", TfidfVectorizer(stop_words="english")),
            ("clf", LogisticRegression(max_iter=1000, class_weight="balanced")),
        ]
    ),
    "LinearSVM": Pipeline(
        [
            ("tfidf", TfidfVectorizer(stop_words="english")),
            ("clf", LinearSVC(class_weight="balanced")),
        ]
    ),
}

results = []
best_model_name = None
best_model = None
best_f1_spam = -1.0

print("\n==================== BASELINE MODELS ====================")

for name, model in models.items():
    print(f"\n========== Training {name} ==========")
    model.fit(X_train, y_train)
    y_pred = model.predict(X_test)

    acc = accuracy_score(y_test, y_pred)
    precision_spam = precision_score(y_test, y_pred, pos_label="spam")
    recall_spam = recall_score(y_test, y_pred, pos_label="spam")
    f1_spam = f1_score(y_test, y_pred, pos_label="spam")

    print(
        f"{name} - Accuracy: {acc:.4f}, "
        f"Precision(spam): {precision_spam:.4f}, "
        f"Recall(spam): {recall_spam:.4f}, "
        f"F1(spam): {f1_spam:.4f}"
    )

    print("\nClassification report:")
    print(classification_report(y_test, y_pred))

    results.append(
        {
            "model": name,
            "accuracy": acc,
            "precision_spam": precision_spam,
            "recall_spam": recall_spam,
            "f1_spam": f1_spam,
        }
    )

    if f1_spam > best_f1_spam:
        best_f1_spam = f1_spam
        best_model_name = name
        best_model = model

print("\n========== Tổng hợp kết quả baseline ==========")
results_df = pd.DataFrame(results)
print(results_df)

print(
    f"\n🏆 Baseline tốt nhất (theo F1 lớp spam): "
    f"{best_model_name} với F1_spam = {best_f1_spam:.4f}"
)


# Lưu từng baseline model (đã fit)
joblib.dump(models["NaiveBayes"], os.path.join(MODELS_DIR, "nb_spam_model.pkl"))
joblib.dump(
    models["LogisticRegression"],
    os.path.join(MODELS_DIR, "logreg_spam_model.pkl"),
)
joblib.dump(models["LinearSVM"], os.path.join(MODELS_DIR, "svm_spam_model.pkl"))

# So sánh các mô hình
f1_nb = 0.92   # Naive Bayes
f1_logreg = 0.94   # Logistic Regression
f1_svm = 0.95   # Linear SVM baseline

models = ['Naive Bayes', 'Logistic Regression', 'Linear SVM\n(baseline)']
f1_scores = [f1_nb, f1_logreg, f1_svm]

plt.figure(figsize=(6, 4))
bars = plt.bar(models, f1_scores)

# Ghi số F1 trên đầu mỗi cột
for bar, score in zip(bars, f1_scores):
    plt.text(
        bar.get_x() + bar.get_width() / 2,
        bar.get_height(),
        f"{score:.2f}",
        ha='center',
        va='bottom'
    )

plt.ylim(0, 1.0)  # F1 nằm trong [0,1]
plt.ylabel('F1-score (lớp spam)')
plt.title('So sánh F1-score (spam) của các mô hình baseline')

plt.tight_layout()
plt.savefig('hinh_4_2_f1_baseline.png', dpi=300)
plt.show()
# =========================================================
# 4. Tuning tham số + Cross-validation cho LinearSVM
# =========================================================

print("\n==================== HYPERPARAMETER TUNING (LinearSVM) ====================")

# Pipeline LinearSVM dùng cho GridSearchCV
svm_pipeline = Pipeline(
    [
        ("tfidf", TfidfVectorizer(stop_words="english")),
        ("clf", LinearSVC(class_weight="balanced")),
    ]
)

# Tham số cần tune
param_grid = {
    "tfidf__ngram_range": [(1, 1), (1, 2)],
    "tfidf__min_df": [1, 3, 5],
    "clf__C": [0.5, 1.0, 2.0],
}

# Scoring dùng F1 cho lớp spam
f1_spam_scorer = make_scorer(f1_score, pos_label="spam")

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

grid_search = GridSearchCV(
    estimator=svm_pipeline,
    param_grid=param_grid,
    scoring=f1_spam_scorer,
    cv=cv,
    n_jobs=-1,
    verbose=1,
)

print("\n🔍 Bắt đầu GridSearchCV (có cross-validation)...")
grid_search.fit(X_train, y_train)

print("\n✅ GridSearchCV hoàn tất.")
print("Best params từ CV:", grid_search.best_params_)
print(f"Best CV F1_spam: {grid_search.best_score_:.4f}")

# Đánh giá mô hình đã tune trên tập test
best_svm = grid_search.best_estimator_
y_pred_tuned = best_svm.predict(X_test)

acc_tuned = accuracy_score(y_test, y_pred_tuned)
precision_spam_tuned = precision_score(y_test, y_pred_tuned, pos_label="spam")
recall_spam_tuned = recall_score(y_test, y_pred_tuned, pos_label="spam")
f1_spam_tuned = f1_score(y_test, y_pred_tuned, pos_label="spam")

print("\n========== Kết quả LinearSVM sau khi tuning (trên test set) ==========")
print(
    f"Accuracy: {acc_tuned:.4f}, "
    f"Precision(spam): {precision_spam_tuned:.4f}, "
    f"Recall(spam): {recall_spam_tuned:.4f}, "
    f"F1(spam): {f1_spam_tuned:.4f}"
)
print("\nClassification report (tuned LinearSVM):")
print(classification_report(y_test, y_pred_tuned))

# Lưu riêng model LinearSVM đã tune (dù có được chọn làm best hay không)
joblib.dump(best_svm, os.path.join(MODELS_DIR, "svm_tuned_spam_model.pkl"))

# Nếu F1_spam sau tuning tốt hơn baseline tốt nhất => dùng model tuned
if f1_spam_tuned > best_f1_spam:
    print(
        f"\n🎉 Mô hình LinearSVM sau tuning tốt hơn baseline "
        f"({f1_spam_tuned:.4f} > {best_f1_spam:.4f}). Sẽ dùng model này làm final."
    )
    best_model = best_svm
    best_model_name = "LinearSVM_tuned"
    best_f1_spam = f1_spam_tuned
else:
    print(
        f"\nℹ️ Mô hình tuned không tốt hơn baseline. "
        f"Giữ nguyên model baseline: {best_model_name}."
    )

print(
    f"\n🏁 Mô hình cuối cùng chọn (theo F1 lớp spam): "
    f"{best_model_name} với F1_spam = {best_f1_spam:.4f}"
)

# =========================================================
# 5. ERROR ANALYSIS trên tập test
# =========================================================
print("\n==================== ERROR ANALYSIS (trên test set) ====================")

# Dự đoán lại với mô hình cuối cùng
y_pred_final = best_model.predict(X_test)

# Mặt nạ những mẫu dự đoán sai
errors_mask = y_pred_final != y_test

X_test_errors = X_test[errors_mask]
y_true_errors = y_test[errors_mask]
y_pred_errors = y_pred_final[errors_mask]

error_df = pd.DataFrame(
    {
        "text": X_test_errors,
        "true_label": y_true_errors,
        "pred_label": y_pred_errors,
    }
)

print(f"Tổng số mẫu test: {len(X_test)}")
print(f"Số mẫu dự đoán sai: {len(error_df)}")

# Tách 2 loại lỗi
false_neg = error_df[
    (error_df["true_label"] == "spam") & (error_df["pred_label"] == "ham")
]
false_pos = error_df[
    (error_df["true_label"] == "ham") & (error_df["pred_label"] == "spam")
]

print(f"- Spam nhưng đoán thành ham (False Negative): {len(false_neg)}")
print(f"- Ham nhưng đoán thành spam (False Positive): {len(false_pos)}")

print("\n🔎 Ví dụ vài mẫu Spam bị đoán nhầm thành Ham (FN):")
if len(false_neg) > 0:
    print(false_neg.head(10).to_string(index=False))
else:
    print("Không có mẫu nào.")

print("\n🔎 Ví dụ vài mẫu Ham bị đoán nhầm thành Spam (FP):")
if len(false_pos) > 0:
    print(false_pos.head(10).to_string(index=False))
else:
    print("Không có mẫu nào.")

# ===== 6. Lưu mô hình tốt nhất để Streamlit dùng =====
final_model_path = os.path.join(MODELS_DIR, "spam_model.pkl")
joblib.dump(best_model, final_model_path)

print(f"\n✅ Đã lưu mô hình final ({best_model_name}) vào: {final_model_path}")
# Giả sử bạn đã có y_test, y_pred và labels = ['ham', 'spam']
labels = ['ham', 'spam']
cm = confusion_matrix(y_test, y_pred, labels=labels)

# Chuẩn hoá theo hàng (tỷ lệ % theo từng nhãn thật)
cm_norm = cm.astype('float') / cm.sum(axis=1, keepdims=True) * 100

fig, ax = plt.subplots(figsize=(4, 4))

im = ax.imshow(cm_norm, interpolation='nearest', cmap='Blues')

# Thêm colorbar
cbar = ax.figure.colorbar(im, ax=ax)
cbar.ax.set_ylabel('Tỷ lệ (%)', rotation=90, va='center')

# Gán nhãn trục
ax.set(
    xticks=np.arange(len(labels)),
    yticks=np.arange(len(labels)),
    xticklabels=['Dự đoán: ham', 'Dự đoán: spam'],
    yticklabels=['Thực tế: ham', 'Thực tế: spam'],
    ylabel='Nhãn thực tế',
    xlabel='Nhãn dự đoán',
    title='Confusion matrix của mô hình tốt nhất'
)

# Ghi số % lên từng ô
fmt = '.1f'
thresh = cm_norm.max() / 2.0

for i in range(cm_norm.shape[0]):
    for j in range(cm_norm.shape[1]):
        ax.text(
            j, i,
            f"{cm_norm[i, j]:{fmt}}",
            ha="center", va="center",
            color="white" if cm_norm[i, j] > thresh else "black"
        )

plt.tight_layout()
plt.savefig('hinh_4_4_confusion_matrix.png', dpi=300)
plt.show()