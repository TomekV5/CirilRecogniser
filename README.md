## Файлове

| Файл | Какво прави | Точка от заданието |
| --- | --- | --- |
| `config.py` | настройки: пътища, азбуки, параметри | — |
| `cnn_model.py` | архитектурата на CNN и обучението | 1, 2 |
| `evaluation.py` | оценка: точност, precision/recall/F1, матрица на объркванията, графики | 1, 2 |
| `train_english.py` | обучение и оценка с EMNIST | 1 |
| `train_bulgarian.py` | обучение и оценка с Cyrillic-MNIST (30-те български букви) | 2 |
| `compare_models.py` | сравнение на двете мрежи | 3 |
| `app.py` | рисуване с мишката + разпознаване | 4, 5 |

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
python train_english.py      
python train_bulgarian.py   
python compare_models.py     # сравнение -> results/comparison.txt и .png
python app.py bg             # или: python app.py en
```

В приложението: рисувайте с левия бутон на мишката; буквата се разпознава,
щом пуснете бутона. `Space`/`C` — изчистване, `Esc`/`Q` — изход.