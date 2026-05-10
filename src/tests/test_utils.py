import pytest
import pandas as pd
from src.utils import mask_phone, mask_name, get_word_cloud_text
from src.data_loader import load_raw_data, preprocess_data
from src.models import SentimentClassifier
from src.recommendations import CollaborativeFiltering

# Тест 1: маскировка телефона
def test_mask_phone():
    assert mask_phone("+79991234567") == "+799***4567"
    assert mask_phone("+7 (999) 123-45-67") == "+7 (***4567"  # базовая реализация
    assert mask_phone("123") == "123"  # короткий номер

# Тест 2: маскировка имени
def test_mask_name():
    assert mask_name("Иван") == "И**н"
    assert mask_name("А") == "А"
    assert mask_name("Александр") == "Ал*****р"

# Тест 3: predict_sentiment
def test_predict_sentiment():
    # Создаём мини-датасет для теста
    texts = pd.Series(["excellent product love it", "terrible waste of money", "good quality"])
    labels = pd.Series([1, 0, 1])
    
    clf = SentimentClassifier(texts, labels)
    clf.prepare_data()
    clf.train_model('LogisticRegression')
    
    result = clf.predict_sentiment("amazing product highly recommend")
    assert 'sentiment' in result
    assert result['sentiment'] in ['позитивный', 'негативный']
    assert 'confidence' in result or result['confidence'] is None

# Тест 4: загрузка данных
def test_load_and_preprocess(tmp_path):
    # Создаём тестовый CSV
    test_csv = tmp_path / "test_reviews.csv"
    pd.DataFrame({
        'Id': [1, 2],
        'ProductId': ['P1', 'P2'],
        'UserId': ['U1', 'U2'],
        'Score': [5, 1],
        'Time': [1303862400, 1303862401],
        'Text': ["Great product!", "Terrible quality"],
        'ProfileName': ['User1', 'User2']
    }).to_csv(test_csv, index=False)
    
    df = load_raw_data(str(test_csv))
    df_clean = preprocess_data(df, sample_size=100)
    
    assert len(df_clean) >= 1
    assert 'sentiment' in df_clean.columns
    assert df_clean['rating'].between(1, 5).all()

# Тест 5: рекомендации
def test_collaborative_filtering():
    df = pd.DataFrame({
        'user_id': ['U1', 'U1', 'U2', 'U2', 'U3'],
        'product': ['A', 'B', 'A', 'C', 'B'],
        'rating': [5, 4, 5, 3, 4]
    })
    
    cf = CollaborativeFiltering(df)
    cf.build_matrix()
    
    recs = cf.recommend('U3', top_n=2)
    assert isinstance(recs, list)
    assert len(recs) <= 2