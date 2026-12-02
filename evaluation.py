"""
evaluation.py — оценка на представянето (performance evaluation)
на обучена мрежа върху тестовите данни.

Какво изчисляваме:
  * точност (accuracy) и грешка (loss) върху тестовите данни;
  * precision, recall и F1 за всяка буква;
  * матрица на объркванията (confusion matrix) — коя буква с коя се бърка;
  * графики на обучението по епохи;
  * примери за грешно разпознати букви.

Всичко се записва в папка results/<език>/, а числата — и в metrics.json,
откъдето ги чете compare_models.py.
"""

import json

import matplotlib

matplotlib.use("Agg")  # графиките се записват директно във файлове, без прозорци
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import classification_report, confusion_matrix


def evaluate_model(model, history, x_test, y_test, letters, results_dir,
                   training_seconds, dataset_sizes):
    """Оценява модела, записва графиките и metrics.json и връща метриките."""
    results_dir.mkdir(parents=True, exist_ok=True)

    # 1) Обща точност и грешка върху тестовите данни.
    #    Тестовите данни НЕ са използвани при обучението, затова те
    #    показват колко добре мрежата се справя с нови, непознати букви.
    test_loss, test_accuracy = model.evaluate(x_test, y_test, verbose=0)

    # 2) Предсказание за всяко тестово изображение.
    #    predict връща вероятност за всяка буква; argmax взима най-вероятната.
    probabilities = model.predict(x_test, verbose=0)
    y_pred = np.argmax(probabilities, axis=1)

    # 3) Precision / recall / F1 за всяка буква.
    print("\nОтчет по букви (precision, recall, f1-score):")
    print(classification_report(y_test, y_pred, target_names=letters,
                                digits=3, zero_division=0))
    report = classification_report(y_test, y_pred, target_names=letters,
                                   output_dict=True, zero_division=0)

    # 4) Матрица на объркванията и най-често бърканите двойки букви.
    matrix = confusion_matrix(y_test, y_pred, labels=range(len(letters)))
    confused_pairs = find_most_confused_pairs(matrix, letters)

    # 5) Графики.
    plot_training_history(history, results_dir / "training_history.png")
    plot_confusion_matrix(matrix, letters, results_dir / "confusion_matrix.png")
    plot_misclassified_examples(x_test, y_test, y_pred, letters,
                                results_dir / "errors.png")

    # 6) Записваме всички числа в metrics.json.
    metrics = {
        "test_accuracy": float(test_accuracy),
        "test_loss": float(test_loss),
        "macro_f1": float(report["macro avg"]["f1-score"]),
        "num_classes": len(letters),
        "chance_accuracy": 1.0 / len(letters),  # точност при случайно познаване
        "train_size": dataset_sizes["train"],
        "val_size": dataset_sizes["val"],
        "test_size": dataset_sizes["test"],
        "epochs_trained": len(history.history["loss"]),
        "training_minutes": round(training_seconds / 60, 1),
        "per_letter": {
            letter: {
                "precision": round(report[letter]["precision"], 4),
                "recall": round(report[letter]["recall"], 4),
                "f1": round(report[letter]["f1-score"], 4),
                "support": int(report[letter]["support"]),
            }
            for letter in letters
        },
        "most_confused_pairs": confused_pairs,
    }
    with open(results_dir / "metrics.json", "w", encoding="utf-8") as file:
        json.dump(metrics, file, ensure_ascii=False, indent=2)

    # 7) Кратко резюме в терминала.
    print(f"Точност върху тестовите данни: {test_accuracy:.2%}")
    print(f"Средно F1 (macro): {metrics['macro_f1']:.3f}")
    print("Най-често бъркани двойки (истинска -> предсказана):")
    for pair in confused_pairs[:5]:
        print(f"  {pair['true']} -> {pair['predicted']}: {pair['count']} пъти")
    print(f"Графиките и metrics.json са записани в: {results_dir}")
    return metrics


def find_most_confused_pairs(matrix, letters, top=10):
    """
    Намира двойките букви, които мрежата бърка най-често.
    matrix[i][j] = колко пъти буква i е разпозната като буква j.
    Диагоналът (i == j) са верните отговори, затова го нулираме.
    """
    errors = matrix.copy()
    np.fill_diagonal(errors, 0)

    pairs = []
    for i in range(len(letters)):
        for j in range(len(letters)):
            if errors[i, j] > 0:
                pairs.append({
                    "true": letters[i],
                    "predicted": letters[j],
                    "count": int(errors[i, j]),
                    # какъв дял от всички примери на буква i са сбъркани като j
                    "share": round(float(errors[i, j] / matrix[i].sum()), 4),
                })
    pairs.sort(key=lambda pair: pair["count"], reverse=True)
    return pairs[:top]


def plot_training_history(history, path):
    """Две графики: точност и грешка по епохи за обучаващите и валидационните данни."""
    fig, (ax_acc, ax_loss) = plt.subplots(1, 2, figsize=(11, 4))
    epochs = range(1, len(history.history["loss"]) + 1)

    ax_acc.plot(epochs, history.history["accuracy"], "o-", label="обучаващи")
    ax_acc.plot(epochs, history.history["val_accuracy"], "o-", label="валидационни")
    ax_acc.set_title("Точност (accuracy)")
    ax_acc.set_xlabel("Епоха")
    ax_acc.legend()
    ax_acc.grid(alpha=0.3)

    ax_loss.plot(epochs, history.history["loss"], "o-", label="обучаващи")
    ax_loss.plot(epochs, history.history["val_loss"], "o-", label="валидационни")
    ax_loss.set_title("Грешка (loss)")
    ax_loss.set_xlabel("Епоха")
    ax_loss.legend()
    ax_loss.grid(alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_confusion_matrix(matrix, letters, path):
    """
    Рисува матрицата на объркванията в проценти по редове:
    ред = истинската буква, колона = предсказаната буква.
    Идеалната мрежа има тъмен диагонал и празно навсякъде другаде.
    """
    row_totals = matrix.sum(axis=1, keepdims=True)
    percent = 100 * matrix / np.maximum(row_totals, 1)

    fig, ax = plt.subplots(figsize=(10, 9))
    image = ax.imshow(percent, cmap="Blues", vmin=0, vmax=100)
    ax.set_xticks(range(len(letters)), letters)
    ax.set_yticks(range(len(letters)), letters)
    ax.set_xlabel("Предсказана буква")
    ax.set_ylabel("Истинска буква")
    ax.set_title("Матрица на объркванията (% от реда)")
    fig.colorbar(image, ax=ax, fraction=0.046)

    # Пишем числото в клетките, в които има поне 3% попадения.
    for i in range(len(letters)):
        for j in range(len(letters)):
            if percent[i, j] >= 3:
                color = "white" if percent[i, j] > 50 else "black"
                ax.text(j, i, f"{percent[i, j]:.0f}", ha="center", va="center",
                        fontsize=6, color=color)

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def plot_misclassified_examples(x_test, y_test, y_pred, letters, path, count=24):
    """Показва примерни тестови изображения, които мрежата е разпознала грешно."""
    wrong_indices = np.where(y_test != y_pred)[0][:count]

    fig, axes = plt.subplots(3, 8, figsize=(12, 5))
    for ax in axes.flat:
        ax.axis("off")
    for ax, index in zip(axes.flat, wrong_indices):
        ax.imshow(x_test[index].squeeze(), cmap="gray")
        ax.set_title(f"{letters[y_test[index]]} → {letters[y_pred[index]]}", fontsize=10)

    fig.suptitle("Грешно разпознати примери (истинска → предсказана)")
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
