## Файлове

| Файл | Какво прави |
| --- | --- |
| `config.py` | настройки: пътища, азбуки, параметри |
| `cnn_model.py` | архитектурата на CNN и обучението |
| `evaluation.py` | оценка: точност, precision/recall/F1, матрица на объркванията, графики |
| `train_english.py` | обучение и оценка с EMNIST |
| `train_bulgarian.py` | обучение и оценка с Cyrillic-MNIST (30-те български букви) |
| `compare_models.py` | сравнение на двете мрежи |
| `app.py` | рисуване с мишката + разпознаване |

## Инсталиране

```
python -m venv venv
venv\Scripts\activate            
pip install -r requirements.txt

git clone --depth 1 --filter=blob:none --sparse https://github.com/bolattleubayev/cmnist.git
cd cmnist
git sparse-checkout set allgr
cd ..
```

EMNIST се изтегля автоматично при първото пускане на `train_english.py`.

## Стартиране (в този ред)

```
python train_english.py      # само първия път
python train_bulgarian.py    # само първия път
python compare_models.py     # сравнение -> results/comparison.txt и .png
python app.py bg             # или: python app.py en
```

В приложението: рисувайте с левия бутон на мишката; буквата се разпознава,
щом пуснете бутона. `Space`/`C` — изчистване, `Esc`/`Q` — изход.
