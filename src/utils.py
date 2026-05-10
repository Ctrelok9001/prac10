# src/utils.py
import logging
import re
import os
from functools import wraps
from typing import List, Optional
import pandas as pd  # ← ДОБАВЛЕНО: импорт pandas
import numpy as np   # ← ДОБАВЛЕНО: для надёжности

from src.config import LOG_FILE, LOG_FORMAT


def setup_logger():
    """Настройка логгера с кастомными полями"""
    os.makedirs(os.path.dirname(LOG_FILE), exist_ok=True)
    
    logger = logging.getLogger('ml_reviews')
    logger.setLevel(logging.INFO)
    
    # Очистка хендлеров, чтобы не дублировались при перезагрузке модуля
    if logger.hasHandlers():
        logger.handlers.clear()
    
    # File handler
    fh = logging.FileHandler(LOG_FILE, encoding='utf-8', mode='a')
    fh.setFormatter(logging.Formatter(LOG_FORMAT))
    
    # Console handler
    ch = logging.StreamHandler()
    ch.setFormatter(logging.Formatter('%(asctime)s | %(levelname)s | %(message)s'))
    
    logger.addHandler(fh)
    logger.addHandler(ch)
    
    # Адаптер для кастомных полей
    class CustomAdapter(logging.LoggerAdapter):
        def process(self, msg, kwargs):
            extra = kwargs.get('extra', {})
            kwargs['extra'] = {
                'user_id': extra.get('user_id', 'unknown'),
                'action': extra.get('action', 'unknown'),
                'result': extra.get('result', 'unknown')
            }
            return msg, kwargs
    
    return CustomAdapter(logger, {})


def mask_phone(phone: str) -> str:
    """Маскировка телефона: +79991234567 → +799***4567"""
    if not phone or len(str(phone)) < 10:
        return str(phone) if phone else ""
    phone = re.sub(r'[^0-9+]', '', str(phone))
    if len(phone) < 10:
        return phone
    return phone[:4] + '***' + phone[-4:]


def mask_name(name: str) -> str:
    """Маскировка имени: Иван Иванов → Ив***ов"""
    if not name:
        return ""
    name = str(name).strip()
    if len(name) <= 3:
        return name[0] + '*' * (len(name) - 1)
    return name[:2] + '*' * (len(name) - 4) + name[-2:]


def log_action(func):
    """Декоратор для логирования вызовов функций"""
    @wraps(func)
    def wrapper(*args, **kwargs):
        logger = setup_logger()
        # Пытаемся извлечь user_id из аргументов
        user_id = kwargs.get('user_id', 'unknown')
        if args and hasattr(args[0], 'get'):
            user_id = args[0].get('user_id', user_id)
        
        logger.info(f"Вызов {func.__name__}", extra={'action': func.__name__, 'user_id': user_id})
        try:
            result = func(*args, **kwargs)
            logger.info(f"{func.__name__} завершён успешно", 
                       extra={'action': func.__name__, 'user_id': user_id, 'result': 'success'})
            return result
        except Exception as e:
            logger.error(f"{func.__name__} ошибка: {str(e)}", 
                        extra={'action': func.__name__, 'user_id': user_id, 'result': 'error'})
            raise
    return wrapper


def get_word_cloud_text(df: pd.DataFrame, sentiment: Optional[int] = None) -> str:
    """Подготовка текста для облака слов"""
    if df is None or len(df) == 0 or 'text' not in df.columns:
        return ""
    
    texts = df['text'].dropna().astype(str).tolist()
    
    if sentiment is not None and 'sentiment' in df.columns:
        texts = [t for t, s in zip(texts, df['sentiment']) if s == sentiment]
    
    return ' '.join(texts)


def extract_top_words(texts: List[str], n: int = 5, min_word_len: int = 4) -> List[str]:
    """Извлечение топ-N слов из списка текстов"""
    import re
    from collections import Counter
    
    stop_words = {
        'the', 'this', 'that', 'with', 'have', 'been', 'very', 'really',
        'product', 'item', 'and', 'for', 'but', 'not', 'just', 'like',
        'one', 'also', 'would', 'could', 'should', 'will', 'just'
    }
    
    words = []
    for text in texts:
        if isinstance(text, str):
            found = re.findall(rf'\b[a-zA-Zа-яА-ЯёЁ]{{{min_word_len},}}\b', text.lower())
            words.extend([w for w in found if w not in stop_words])
    
    return [word for word, _ in Counter(words).most_common(n)]

def read_log_file(path: str = None, lines_count: int = 50, reverse: bool = True) -> list:
    """Чтение последних строк из файла лога"""
    from src.config import LOG_FILE
    import os
    
    log_path = path or LOG_FILE
    
    if not os.path.exists(log_path):
        return ["Файл лога не найден"]
    
    try:
        with open(log_path, 'r', encoding='utf-8') as f:
            all_lines = f.readlines()
        
        selected = all_lines[-lines_count:] if len(all_lines) > lines_count else all_lines
        
        if reverse:
            selected = selected[::-1]
        
        return [line.strip() for line in selected if line.strip()]
    
    except Exception as e:
        return [f"Ошибка чтения лога: {e}"]


def filter_log_by_level(log_lines: list, level: str = None) -> list:
    """Фильтрация логов по уровню (INFO, ERROR, WARNING)"""
    if not level:
        return log_lines
    return [line for line in log_lines if f"| {level} |" in line]