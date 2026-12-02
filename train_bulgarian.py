"""
train_bulgarian.py

Създава, обучава и оценява CNN за разпознаване на ръкописни
български букви с набора от данни Cyrillic-MNIST (CMNIST).

Стартиране:
    python train_bulgarian.py

Резултат:
    models/bulgarian_cnn.keras        — обучената мрежа
    results/bulgarian/metrics.json    — точност, precision/recall/F1 и др.
    results/bulgarian/*.png           — графики
"""

import time

import numpy as np
import pandas as pd
from PIL import Image

import config
from cnn_model import build_cnn, train_model
from evaluation import evaluate_model


def load_cmnist_split(split):
    """
    Зарежда една част ("train", "validation" или "test") от Cyrillic-MNIST,
    като оставя само буквите от българската азбука.

    Как са подредени данните в хранилището:
      * cmnist/allgr/      — всички изображения (PNG, 28x28, в сиво);
      * cmnist/train.csv, validation.csv, test.csv — кои файлове са в коя част;
        колоната "unbalanced42class" е номерът на буквата (0..41).
    """
    table = pd.read_csv(config.CMNIST_DIR / f"{split}.csv")

    images = []
    labels = []
    for filename, class_42 in zip(table["filename"], table["unbalanced42class"]):
        letter = config.CMNIST_42_LETTERS[class_42]

        # Пропускаме буквите, които ги няма в българската азбука
        # (Ё, Ы, Э и деветте казахски букви).
        if letter not in config.BULGARIAN_LETTERS:
            continue

        # Четем изображението като сиво (режим "L" = 0..255).
        # Използваме PIL вместо cv2.imread, защото cv2 не може да отваря
        # файлове, ако в пътя има кирилица (напр. C:\Users\Николай\...).
        image = np.array(Image.open(config.CMNIST_DIR / "allgr" / filename).convert("L"))

        # В CMNIST буквите са черни върху бял фон, а в EMNIST — бели върху
        # черен. Обръщаме цветовете, за да работят двете мрежи еднакво.
        image = 255 - image

        images.append(image)
        labels.append(config.BULGARIAN_LETTERS.index(letter))

    # Превръщаме списъците в масиви с форма (брой, 28, 28, 1) и мащабираме 0..1.
    images = np.array(images, dtype="float32")[..., np.newaxis] / 255.0
    labels = np.array(labels)
    return images, labels


def main():
    language = config.LANGUAGES["bg"]
    letters = language["letters"]

    # 1) Зареждане на данните (CMNIST има готово разделение на 3 части).
    print("Зареждане на Cyrillic-MNIST (може да отнеме около минута)...")
    x_train, y_train = load_cmnist_split("train")
    x_val, y_val = load_cmnist_split("validation")
    x_test, y_test = load_cmnist_split("test")
    print(f"Обучаващи: {len(x_train)}, валидационни: {len(x_val)}, тестови: {len(x_test)}")

    # 2) Създаване на мрежата — същата архитектура като за английски.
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