"""
compare_models.py

Сравнява резултатите на двете обучени мрежи. Не обучава нищо наново:
чете results/english/metrics.json и results/bulgarian/metrics.json,
които се създават от train_english.py и train_bulgarian.py.

Стартиране (след като двете мрежи са обучени):
    python compare_models.py

Резултат:
    таблица и наблюдения в терминала и в results/comparison.txt
    графика results/comparison.png
"""

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

import config


def load_metrics(language_code):
    path = config.LANGUAGES[language_code]["results_dir"] / "metrics.json"
    with open(path, encoding="utf-8") as file:
        return json.load(file)


def hardest_letters(metrics, count=5):
    """Буквите с най-нисък F1 — тези, които мрежата разпознава най-трудно."""
    per_letter = metrics["per_letter"]
    return sorted(per_letter, key=lambda letter: per_letter[letter]["f1"])[:count]


def build_report(en, bg):
    """Съставя текстовия отчет за сравнението."""
    lines = []
    lines.append("СРАВНЕНИЕ НА ДВЕТЕ МРЕЖИ")
    lines.append("=" * 60)

    # --- Таблица с основните числа ---
    rows = [
        ("Брой класове (букви)", en["num_classes"], bg["num_classes"]),
        ("Обучаващи примери", en["train_size"], bg["train_size"]),
        ("Примери на клас (средно)", en["train_size"] // en["num_classes"],
         bg["train_size"] // bg["num_classes"]),
        ("Тестови примери", en["test_size"], bg["test_size"]),
        ("Точност при случайно познаване", f"{en['chance_accuracy']:.1%}", f"{bg['chance_accuracy']:.1%}"),
        ("ТОЧНОСТ върху тестовите данни", f"{en['test_accuracy']:.2%}", f"{bg['test_accuracy']:.2%}"),
        ("Дял грешки", f"{1 - en['test_accuracy']:.2%}", f"{1 - bg['test_accuracy']:.2%}"),
        ("Средно F1 (macro)", f"{en['macro_f1']:.3f}", f"{bg['macro_f1']:.3f}"),
        ("Грешка (loss)", f"{en['test_loss']:.3f}", f"{bg['test_loss']:.3f}"),
        ("Изминати епохи", en["epochs_trained"], bg["epochs_trained"]),
        ("Време за обучение (мин.)", en["training_minutes"], bg["training_minutes"]),
    ]
    lines.append(f"{'':34}{'Английски':>12}{'Български':>12}")
    for name, en_value, bg_value in rows:
        lines.append(f"{name:34}{str(en_value):>12}{str(bg_value):>12}")

    # --- Най-трудни букви и най-често бъркани двойки ---
    for title, metrics in (("АНГЛИЙСКИ", en), ("БЪЛГАРСКИ", bg)):
        lines.append("")
        lines.append(f"{title}: най-трудно разпознавани букви (най-нисък F1):")
        for letter in hardest_letters(metrics):
            lines.append(f"  {letter}: F1 = {metrics['per_letter'][letter]['f1']:.3f}")
        lines.append(f"{title}: най-често бъркани двойки (истинска -> предсказана):")
        for pair in metrics["most_confused_pairs"][:5]:
            lines.append(f"  {pair['true']} -> {pair['predicted']}: {pair['count']} пъти "
                         f"({pair['share']:.1%} от примерите на {pair['true']})")

    # --- Кратки наблюдения, изчислени от числата ---
    lines.append("")
    lines.append("НАБЛЮДЕНИЯ")
    better, worse = ("български", "английски") if bg["test_accuracy"] > en["test_accuracy"] \
        else ("английски", "български")
    difference = abs(bg["test_accuracy"] - en["test_accuracy"]) * 100
    lines.append(f"* По-висока точност има мрежата за {better} букви — с {difference:.2f} "
                 f"процентни пункта пред тази за {worse}.")
    error_rates = {"английски": 1 - en["test_accuracy"], "български": 1 - bg["test_accuracy"]}
    error_ratio = error_rates[worse] / max(error_rates[better], 1e-9)
    lines.append(f"* Мрежата за {worse} греши {error_ratio:.1f} пъти по-често от тази за {better}.")
    for title, metrics in (("английски", en), ("български", bg)):
        total_errors = round((1 - metrics["test_accuracy"]) * metrics["test_size"])
        top5 = sum(pair["count"] for pair in metrics["most_confused_pairs"][:5])
        possible_pairs = metrics["num_classes"] * (metrics["num_classes"] - 1)
        lines.append(f"* {title}: {top5} от {total_errors} грешки ({top5 / max(total_errors, 1):.0%}) "
                     f"са само в 5 двойки букви от {possible_pairs} възможни -> грешките са "
                     f"съсредоточени при няколко двойки сходно изглеждащи букви.")
    lines.append("* И двете мрежи са далеч над случайното познаване, т.е. наистина са научили буквите.")
    lines.append("* Подробно обяснение на причините — в документа към проекта.")
    return "\n".join(lines)


def plot_comparison(en, bg, path):
    """Три графики: дял грешки, най-бъркани двойки и F1 за всяка буква."""
    fig = plt.figure(figsize=(14, 9))
    grid = fig.add_gridspec(2, 2, height_ratios=[1, 1.2])

    # 1) Дял грешни отговори (100% - точността). Стълбовете започват от 0,
    #    за да не преувеличават разликата.
    ax = fig.add_subplot(grid[0, 0])
    names = ["Английски\n(EMNIST)", "Български\n(CMNIST)"]
    error_percent = [100 * (1 - en["test_accuracy"]), 100 * (1 - bg["test_accuracy"])]
    ax.bar(names, error_percent, color=["C0", "C1"], width=0.5)
    for position, value in enumerate(error_percent):
        ax.text(position, value + 0.1, f"{value:.2f}%", ha="center", fontsize=11)
    ax.set_ylim(0, max(error_percent) * 1.25)
    ax.set_ylabel("% грешни отговори")
    ax.set_title("Грешки върху тестовите данни (по-малко е по-добре)")
    ax.grid(axis="y", alpha=0.3)

    # 2) Най-бърканите двойки за двата езика.
    ax = fig.add_subplot(grid[0, 1])
    labels, counts, colors = [], [], []
    for metrics, color, tag in ((en, "C0", "EN"), (bg, "C1", "BG")):
        for pair in metrics["most_confused_pairs"][:5]:
            labels.append(f"{tag}: {pair['true']} → {pair['predicted']}")
            counts.append(pair["share"] * 100)
            colors.append(color)
    ax.barh(labels[::-1], counts[::-1], color=colors[::-1])
    ax.set_xlabel("% от примерите на истинската буква")
    ax.set_title("Най-често бъркани двойки")
    ax.grid(axis="x", alpha=0.3)

    # 3) F1 за всяка буква, сортирано от най-трудната към най-лесната.
    sub = grid[1, :].subgridspec(1, 2)
    for column, (metrics, color, title) in enumerate(
            ((en, "C0", "Английски: F1 по букви"), (bg, "C1", "Български: F1 по букви"))):
        ax = fig.add_subplot(sub[0, column])
        per_letter = metrics["per_letter"]
        letters = sorted(per_letter, key=lambda letter: per_letter[letter]["f1"])
        f1_values = [per_letter[letter]["f1"] for letter in letters]
        ax.bar(letters, f1_values, color=color)
        lowest = min(0.7, min(f1_values) - 0.05)
        ax.set_ylim(lowest, 1.0)
        ax.set_ylabel(f"F1 (оста започва от {lowest:.2f})")
        ax.set_title(title + " (от най-трудната)")
        ax.grid(axis="y", alpha=0.3)

    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)


def main():
    en = load_metrics("en")
    bg = load_metrics("bg")

    report = build_report(en, bg)
    print(report)

    config.RESULTS_DIR.mkdir(exist_ok=True)
    (config.RESULTS_DIR / "comparison.txt").write_text(report, encoding="utf-8")
    plot_comparison(en, bg, config.RESULTS_DIR / "comparison.png")
    print(f"\nЗаписано: {config.RESULTS_DIR / 'comparison.txt'} и comparison.png")


if __name__ == "__main__":
    main()
