Cài các thư viện như sau
pip install pandas numpy scikit-learn matplotlib nltk streamlit joblib
Chạy lệnh sau để kích hoạt venv
venv\Scripts\activate
di chuyển  thư mục doanspam và vào thư mục project để train model
cd doanspam 
cd project
python .\train_models.py
sau đó trở lại thư mục doanspam và chạy streamlit
cd ..
streamlit run project/app.py

