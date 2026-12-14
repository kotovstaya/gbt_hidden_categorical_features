# GBT vs MLP на табличных данных: скрытые категориальные

## Проблема

Градиентный бустинг (CatBoost, XGBoost, LightGBM) стабильно превосходит MLP на табличных данных. Причины этого разрыва (gap) до конца не ясны.

## Гипотеза

Часть числовых признаков имеет мало уникальных значений (например, бинарные 0/1, порядковые 1–10). Деревья обрабатывают их оптимально через splits, а MLP — как непрерывные, теряя информацию. Если выделить эти "скрытые категориальные" и дать MLP embeddings, gap сократится. Чем больше доля таких признаков в датасете, тем больше сокращение.

---

## Проверка

### Шаг 1. Детекция скрытых категориальных

Для каждого числового столбца посчитать количество уникальных значений. Если `nunique <= threshold` (default 20) — считать скрытым категориальным.

### Шаг 2. Данные

9 датасетов (OpenML, все >= 10K строк, все с hidden categoricals). 5-fold CV (train до 10K на фолд).
- **binary (3):** adult (7%), higgs (14%), nomao (43%)
- **multiclass (3):** eye_movements (33%), covertype (81%), letter (100%)
- **regression (3):** elevators (22%), ailerons (38%), pol (46%)

Исключены датасеты без hidden cats (miniboone, MagicTelescope, bank-marketing, jannis, helena, house_16H) — сохранены в `DATASETS_NO_HIDDEN_CAT` как контроли.

### Шаг 3. Базовые модели

- **GBT** — CatBoost, XGBoost, LightGBM. Early stopping, 2000 итераций. Опционально: Optuna HPO (`--hpo-iters N`).
- **MLP** — все фичи как float32, StandardScaler, 3-слойный [256,256,256].
- Метрика: accuracy (clf) / RMSE (reg).
- Зафиксировать `gap_base = best_GBT - MLP`.
- Значимость: `|gap| > atol + rtol * |reference|` (default atol=0.005, rtol=0.01).

### Шаг 4a. MLP + emb(explicit only)

Явные категориальные — через `nn.Embedding`, скрытые категориальные — остаются числовыми.
- Изолирует эффект правильной обработки явных категориальных.

### Шаг 4b. MLP + emb(all cats)

Скрытые + явные категориальные — через `nn.Embedding`, остальные — StandardScaler.
- `gap_reduction_emb = gap_base - gap_emb`. Ожидание: > 0 (embeddings помогают).
- `gap_reduction_hidden_only = gap_emb_explicit - gap_emb`. Чистый вклад hidden cats.

### Шаг 5. GBT + шум (обратный тест)

Добавить гауссов шум (scale=0.3*std) к скрытым категориальным столбцам. Прогнать все 3 GBT модели.
- `noise_degrad = GBT(clean) - GBT(noisy)`. Ожидание: > 0, значимо.

### Шаг 6. MLP + PLR

PLR (Piecewise Linear) embeddings для всех числовых фичей — альтернативный способ закодировать нелинейности.
- `gap_reduction_plr = gap_base - gap_plr`.

### Шаг 7. Анализ корреляции

Scatter plots:
- X = `frac_hidden_cat`, Y = `gap_reduction_emb` — ожидание: r > 0.
- X = `frac_hidden_cat`, Y = `noise_degrad` — для каждой GBT модели.
- X = `frac_hidden_cat`, Y = `gap_reduction_hidden_only` — чистый эффект.

### Критерий успеха

- `gap_reduction_emb` значимо положительный на большинстве датасетов с hidden cats.
- `noise_degrad` значимо положительный — деревья используют дискретность.
- Корреляция `frac_hidden_cat` vs `gap_reduction_emb` положительная.
- `gap_reduction_hidden_only` > 0 — эффект именно от hidden cats, а не от explicit.

---

## Запуск

```bash
make mini                              # быстрая проверка (3 датасета, ~5 мин)
make run                               # полный прогон (15 датасетов, 5-fold)
python run.py --hpo-iters 20           # с подбором гиперпараметров GBT
python run.py --gbt catboost xgboost   # выбрать конкретные GBT модели
make analysis                          # таблицы + графики
```
