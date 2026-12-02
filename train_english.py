"""
train_english.py

Създава, обучава и оценява CNN за разпознаване на ръкописни
английски букви с набора от данни EMNIST.

Стартиране:
    python train_english.py

Резултат:
    models/english_cnn.keras         — обучената мрежа
    results/english/metrics.json     — точност, precision/recall/F1 и др.
    results/english/*.png            — графики
"""

import time

import numpy as np
import tensorflow_datasets as tfds
from sklearn.model_selection import train_test_split

import config
from cnn_model import build_cnn, train_model
from evaluation import evaluate_model


def load_emnist_split(split):
    """
    Зарежда една част ("train" или "test") от EMNIST Letters като numpy масиви.

    Използваме "emnist/letters" (само букви, 26 класа), а не "emnist/balanced"
    от примера в заданието, защото "balanced" съдържа и цифри.
    """
    # batch_size=-1 означава "върни целия набор наведнъж", а as_numpy го
    # превръща в обикновени numpy масиви. При първо пускане данните се
    # изтеглят от интернет (~500 MB) и се запазват локално.
    images, labels = tfds.as_numpy(
        tfds.load("emnist/letters", split=split, as_supervised=True, batch_size=-1)
    )

    # В EMNIST изображенията са записани транспонирани (обърнати по диагонала).
    # Връщаме ги в нормален вид, за да изглеждат като буквите, които
    # рисуваме с мишката. Формата е (брой, височина, ширина, канал).
    images = np.transpose(images, (0, 2, 1, 3))

    # Пикселите са от 0 до 255 -> мащабираме ги от 0 до 1 (мрежите учат по-добре).
    images = images.astype("float32") / 255.0

    # Етикетите в EMNIST Letters са от 1 (A) до 26 (Z).
    # Изместваме ги към 0..25, за да съвпадат с индексите в ENGLISH_LETTERS.
    labels = labels - 1
    return images, labels


def main():
    language = config.LANGUAGES["en"]
    letters = language["letters"]

    # 1) Зареждане на данните.
    print("Зареждане на EMNIST Letters...")
    x_train_full, y_train_full = load_emnist_split("train")
    x_test, y_test = load_emnist_split("test")

    # EMNIST няма отделни валидационни данни, затова отделяме 10% от
    # обучаващите. stratify запазва еднакъв дял на всяка буква в двете части.
    x_train, x_val, y_train, y_val = train_test_split(
        x_train_full, y_train_full, test_size=0.1,
        stratify=y_train_full, random_state=config.RANDOM_SEED,
    )
    print(f"Обучаващи: {len(x_train)}, валидационни: {len(x_val)}, тестови: {len(x_test)}")

    # 2) Създаване на мрежата.
    model = build_cnn(num_classes=len(letters))
    model.summary()

    # 3) Обучение.
    start = time.time()
    history = train_model(model, x_train, y_train, x_val, y_val)
    training_seconds = time.time() - start

    # 4) Записване на обучената мрежа.
    config.MODELS_DIR.mkdir(exist_ok=True)
    model.save(language["model_path"])
    print(f"Моделът е записан в: {language['model_path']}")

    # 5) Оценка на представянето.
    evaluate_model(
        model, history, x_test, y_test, letters,
        results_dir=language["results_dir"],
        training_seconds=training_seconds,
        dataset_sizes={"train": len(x_train), "val": len(x_val), "test": len(x_test)},
    )
    
if __name__ == "__main__":
    main()