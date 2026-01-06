import streamlit as st
import joblib
import os
import re

# ================== CẤU HÌNH ĐƯỜNG DẪN MODEL ==================

BASE_DIR = os.path.dirname(os.path.dirname(__file__))  # thư mục DOANSPAM
MODELS_DIR = os.path.join(BASE_DIR, "models")

# Các file model có thể có
MODEL_FILES = {
    "Best model (spam_model.pkl)": "spam_model.pkl",                 
    "Naive Bayes (nb_spam_model.pkl)": "nb_spam_model.pkl",          
    "Logistic Regression (logreg_spam_model.pkl)": "logreg_spam_model.pkl",  
    "Linear SVM baseline (svm_spam_model.pkl)": "svm_spam_model.pkl",
    "Linear SVM tuned (svm_tuned_spam_model.pkl)": "svm_tuned_spam_model.pkl",
}
MODEL_METRICS = {
    "Best model (spam_model.pkl)": {  
        "accuracy": 0.9803,
        "precision_spam": 0.9568,
        "recall_spam": 0.8926,
        "f1_spam": 0.9236,
    },
    "Naive Bayes (nb_spam_model.pkl)": {
        "accuracy": 0.9704,
        "precision_spam": 1.0000,
        "recall_spam": 0.7785,
        "f1_spam": 0.8755,
    },
    "Logistic Regression (logreg_spam_model.pkl)": {
        "accuracy": 0.9768,
        "precision_spam": 0.9128,
        "recall_spam": 0.9128,
        "f1_spam": 0.9128,
    },
    "Linear SVM baseline (svm_spam_model.pkl)": {
        "accuracy": 0.9803,
        "precision_spam": 0.9568,
        "recall_spam": 0.8926,
        "f1_spam": 0.9236,
    },
    "Linear SVM tuned (svm_tuned_spam_model.pkl)": {
        "accuracy": 0.98,
        "precision_spam": 0.95,
        "recall_spam": 0.90,
        "f1_spam": 0.93,
    },
}

@st.cache_resource
def load_models():
    """Load tất cả các model .pkl nếu tồn tại."""
    models = {}
    for label, filename in MODEL_FILES.items():
        path = os.path.join(MODELS_DIR, filename)
        if os.path.exists(path):
            try:
                models[label] = joblib.load(path)
            except Exception as e:
                # Nếu load lỗi, ghi log ra terminal, nhưng không làm crash app
                print(f"Không thể load {path}: {e}")
    return models


def extract_behavior_info(text: str) -> dict:
    """Tính các thông tin hành vi từ chuỗi tin nhắn (chỉ để hiển thị)."""
    if not isinstance(text, str):
        text = "" if text is None else str(text)

    length_chars = len(text)
    tokens = text.split()
    length_words = len(tokens)
    num_digits = sum(ch.isdigit() for ch in text)
    num_upper = sum(ch.isupper() for ch in text)
    num_exclam = text.count("!")

    url_pattern = re.compile(r"(http[s]?://|www\.)", re.IGNORECASE)
    has_url = bool(url_pattern.search(text))

    phone_pattern = re.compile(r"\d{3,}")
    has_phone = bool(phone_pattern.search(text))

    spam_keywords = [
        "free", "win", "winner", "prize", "cash", "urgent",
        "claim", "now", "call", "text", "offer"
    ]
    lower = text.lower()
    has_keyword = any(kw in lower for kw in spam_keywords)

    return {
        "length_chars": length_chars,
        "length_words": length_words,
        "num_digits": num_digits,
        "num_upper": num_upper,
        "num_exclam": num_exclam,
        "has_url": has_url,
        "has_phone": has_phone,
        "has_keyword": has_keyword,
    }


# ============ QUẢN LÝ STATE CHO Ô NHẬP ============

if "input_text" not in st.session_state:
    st.session_state["input_text"] = ""


def clear_text():
    """Callback dùng cho nút Xoá nội dung."""
    st.session_state["input_text"] = ""


# ===== SAMPLE MESSAGES =====
SAMPLE_SPAM_1 = (
    "WINNER!! As a valued network customer you have been selected to receive "
    "a £900 prize reward! To claim call 09061701461. Claim code KL341. "
    "Valid 12 hours only."
)

SAMPLE_SPAM_2 = (
    "Congratulations! You have won a FREE ticket to the Bahamas. "
    "Reply YES to claim now or visit www.free-trip.com."
)

SAMPLE_HAM_1 = "Hey, are we still meeting at 5pm today?"
SAMPLE_HAM_2 = "Don't forget to bring your book tomorrow. See you in class!"


def set_sample(text: str):
    """Callback để gán một sample text vào ô nhập."""
    st.session_state["input_text"] = text


# ================== GIAO DIỆN STREAMLIT ==================

st.set_page_config(page_title="SMS Spam Detector", page_icon="📱")

st.title("📱 SMS Spam Detector")
st.write(
    "Demo phân loại **SPAM** hay **KHÔNG SPAM** bằng mô hình học máy "
    "(UCI SMS Spam Collection)."
)

models_dict = load_models()

if not models_dict:
    st.error(
        "❌ Chưa tìm thấy bất kỳ model nào trong thư mục `models/`.\n\n"
        "Hãy chạy lại script `train_models.py` để train và lưu model."
    )
    st.stop()

# --- Chọn model ---
model_name = st.selectbox(
    "Chọn mô hình để dự đoán:",
    options=list(models_dict.keys()),
    index=0,  # mặc định chọn dòng đầu (thường là Best model)
)

model = models_dict[model_name]
st.caption(f"Đang sử dụng: **{model_name}**")
# Hiển thị các chỉ số đánh giá cho model đang chọn (nếu có trong bảng)
if model_name in MODEL_METRICS:
    m = MODEL_METRICS[model_name]
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("Accuracy", f"{m['accuracy']:.3f}")
    c2.metric("Precision", f"{m['precision_spam']:.3f}")
    c3.metric("Recall", f"{m['recall_spam']:.3f}")
    c4.metric("F1", f"{m['f1_spam']:.3f}")
else:
    st.info("Chưa có số liệu đánh giá cho mô hình này.")

# --- Nhập nội dung tin nhắn ---
user_input = st.text_area(
    "Nhập nội dung tin nhắn (tiếng Anh):",
    height=150,
    placeholder="Ví dụ: Congratulations! You have won a FREE prize. Call now...",
    value=st.session_state["input_text"],
)

# Cập nhật lại state theo giá trị người dùng đang gõ
st.session_state["input_text"] = user_input

# --- Các nút sample message ---
sample_col1, sample_col2, sample_col3, sample_col4 = st.columns(4)

with sample_col1:
    st.button("SPAM mẫu 1", on_click=set_sample, args=(SAMPLE_SPAM_1,))
with sample_col2:
    st.button("SPAM mẫu 2", on_click=set_sample, args=(SAMPLE_SPAM_2,))
with sample_col3:
    st.button("HAM mẫu 1", on_click=set_sample, args=(SAMPLE_HAM_1,))
with sample_col4:
    st.button("HAM mẫu 2", on_click=set_sample, args=(SAMPLE_HAM_2,))

# --- Hàng nút bấm: Kiểm tra + Xoá nội dung ---
btn_col1, btn_col2 = st.columns([1, 1])

with btn_col1:
    check_btn = st.button("Kiểm tra")

with btn_col2:
    # dùng callback clear_text, Streamlit sẽ tự rerun sau khi click
    st.button("Xoá nội dung", on_click=clear_text)

# --- Khu vực hiển thị kết quả + gợi ý ---
col_left, col_right = st.columns([1, 1])

if check_btn:
    current_text = st.session_state["input_text"]

    if current_text.strip() == "":
        st.warning("⚠️ Vui lòng nhập nội dung tin nhắn.")
    else:
        # Dự đoán
        pred = model.predict([current_text])[0]

        # Thử lấy probability nếu model có, còn không thì bỏ qua
        proba_text = ""
        if hasattr(model, "predict_proba"):
            try:
                proba = model.predict_proba([current_text])[0].max()
                proba_text = f" (độ tin cậy ~ {proba:.2f})"
            except Exception:
                pass  # phòng trường hợp model không hỗ trợ thật sự

        with col_left:
            if pred == "spam":
                st.error(f"⛔ KẾT QUẢ: **SPAM**{proba_text}")
            else:
                st.success(f"✅ KẾT QUẢ: **KHÔNG SPAM**{proba_text}")

            # --- Hiển thị thông tin hành vi ---
            info = extract_behavior_info(current_text)

            st.markdown("### 🔍 Phân tích nhanh tin nhắn")
            m1, m2, m3 = st.columns(3)

            m1.metric("Số ký tự", info["length_chars"])
            m1.metric("Số từ", info["length_words"])
            m2.metric("Số chữ số", info["num_digits"])
            m2.metric("Chữ in hoa", info["num_upper"])
            m3.metric("Dấu '!'", info["num_exclam"])

            st.write(
                f"- Có URL? **{'Có' if info['has_url'] else 'Không'}**  \n"
                f"- Có số điện thoại? **{'Có' if info['has_phone'] else 'Không'}**  \n"
                f"- Có keyword spam (free/win/prize/…)? "
                f"**{'Có' if info['has_keyword'] else 'Không'}**"
            )

with col_right:
    st.info(
        "💡 Gợi ý:\n\n"
        "- Đây là ứng dụng kiểm tra xem người dùng có spam hay không bằng tin nhắn"
        "- Thử nhập các tin nhắn kiểu quảng cáo, trúng thưởng và chọn các model phản ứng thế nào.\n"
    )
