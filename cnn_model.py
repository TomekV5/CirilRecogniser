"""
cnn_model.py — архитектурата на конволюционната невронна мрежа (CNN)
и функцията за обучение.

Една и съща архитектура се използва и за английските, и за българските
букви. Разликата е само в последния слой: 26 изхода за английски и
30 изхода за български (по един изход за всяка буква).
"""

import keras
from keras import layers

import config


def build_cnn(num_classes):
    """
    Създава CNN за класификация на изображения 28x28 в num_classes класа.

    Структура:
      1) Аугментация — леко завъртане, мащабиране и отместване на
         изображенията (само по време на обучение).
      2) Два конволюционни блока, които "извличат признаци" (черти,
         криви, ъгли, кръгчета...).
      3) Класификатор (плътни слоеве), който по признаците решава
         коя е буквата.
    """
    model = keras.Sequential(
        [
            # Вход: едно сиво изображение 28 x 28 пиксела (1 канал).
            layers.Input(shape=(config.IMAGE_SIZE, config.IMAGE_SIZE, 1)),

            # --- Аугментация на данните ---
            # Тези слоеве променят случайно всяко изображение при обучение
            # и НЕ правят нищо при разпознаване. Така мрежата свиква с
            # леко наклонени, по-малки/по-големи и изместени букви —
            # точно каквито ще бъдат буквите, нарисувани с мишката.
            layers.RandomRotation(0.05),              # до ±18 градуса
            layers.RandomZoom(0.1),                   # до ±10% мащаб
            layers.RandomTranslation(0.1, 0.1),       # до ±10% отместване

            # --- Конволюционен блок 1 ---
            # 32 филтъра 3x3 търсят прости шаблони (ръбове, линии).
            layers.Conv2D(32, kernel_size=3, activation="relu", padding="same"),
            layers.Conv2D(32, kernel_size=3, activation="relu", padding="same"),
            # MaxPooling намалява размера 2 пъти: 28x28 -> 14x14.
            layers.MaxPooling2D(pool_size=2),
            # Dropout "изключва" случайно 25% от невроните при обучение,
            # за да не "наизусти" мрежата обучаващите примери.
            layers.Dropout(0.25),

            # --- Конволюционен блок 2 ---
            # 64 филтъра търсят по-сложни шаблони (дъги, кръгчета, пресичания).
            layers.Conv2D(64, kernel_size=3, activation="relu", padding="same"),
            layers.Conv2D(64, kernel_size=3, activation="relu", padding="same"),
            layers.MaxPooling2D(pool_size=2),         # 14x14 -> 7x7
            layers.Dropout(0.25),

            # --- Класификатор ---
            # Flatten превръща картата 7x7x64 в един вектор от 3136 числа.
            layers.Flatten(),
            layers.Dense(256, activation="relu"),
            layers.Dropout(0.5),
            # Изходен слой: по един неврон за всяка буква.
            # Softmax превръща изходите във вероятности със сума 1.
            layers.Dense(num_classes, activation="softmax"),
        ]
    )

    model.compile(
        optimizer="adam",                         # алгоритъм за обучение
        loss="sparse_categorical_crossentropy",   # грешка при етикети 0, 1, 2, ...
        metrics=["accuracy"],                     # следим точността
    )
    return model


def train_model(model, x_train, y_train, x_val, y_val):
    """
    Обучава модела и връща историята на обучението (точност и грешка
    по епохи), която после използваме за графиките.
    """
    # EarlyStopping спира обучението, ако точността върху валидационните
    # данни не се подобри няколко епохи подред, и връща най-добрите тегла.
    early_stopping = keras.callbacks.EarlyStopping(
        monitor="val_accuracy",
        patience=config.EARLY_STOP_PATIENCE,
        restore_best_weights=True,
    )

    history = model.fit(
        x_train,
        y_train,
        validation_data=(x_val, y_val),
        epochs=config.EPOCHS,
        batch_size=config.BATCH_SIZE,
        callbacks=[early_stopping],
    )
    return history
