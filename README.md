# VOD Hybrid Recommender System

Магистерская ВКР: разработка и сравнительный анализ рекомендательной системы для платформы потокового видео.

> *A Master's thesis project: design and empirical comparison of a recommender system for a video streaming platform.*

---

## Главный результат

| Датасет | Лидер по NDCG@10 | Прирост над сильнейшим бейзлайном |
|---|---|---|
| **MovieLens-32M** | `Hybrid (weighted)` — 0.079 | Hybrid > ALS (`+0.0015`, paired-bootstrap 95% CI `[+0.0005, +0.0027]`) |
| **MTS Kion** | `Hybrid (adaptive learned + demo-pop)` — 0.198 | Hybrid > Popularity (`+0.0145`, CI `[+0.0103, +0.0188]`) |

Сравнение 14 моделей в едином протоколе (time-based split, NDCG@K / Recall@K / MAP@K / Coverage@K) — от тривиальных бейзлайнов (Random, Popularity) до sequential-нейронной архитектуры SASRec.

![cross-dataset](cross_dataset_comparison.png)

---

## Архитектура

**Hybrid (adaptive learned + demo-pop)** — четырёхсигнальная адаптивная схема со взвешиванием по пользователю:

```
score(u, i) = α(u) · s_content(u, i) # TF-IDF cosine, sklearn
            + β(u) · s_ALS(u, i) # implicit ALS
            + γ(u) · s_demo-pop(u, i) # log popularity within (age × sex × kids_flg) cluster
```

Веса α, β, γ предсказываются `MultiOutputRegressor(GradientBoostingRegressor)` по пятимерному
признаковому представлению пользователя (`log_history`, `mean_pop_history`, `genre_entropy`,
`recency_log`, `mean_watched`). Целевые значения для регрессора получены поиском по 3-симплексу
на валидации. Источник demo-сигнала (`users.csv` с возрастом, полом, флагом детей) недоступен
на академических бенчмарках — это и есть архитектурная возможность, открываемая переходом на
индустриальные VOD-данные.

Дополнительная параметризация — `γ-cap` (ограничение `γ ≤ 0.5`) — увеличивает `Coverage@10`
в 2.3× при потере NDCG ≈ 1.6%, формируя управляемый trade-off precision/diversity.

---

## Структура репозитория

```
.
├── kion_pipeline_v2_4.ipynb # KION pipeline (14 моделей, bootstrap, multi-seed, full-test)
├── thesis_pipeline_v2_3.ipynb # MovieLens-32M pipeline
├── recsys_utils.py # Общие утилиты: time-based split, метрики ранжирования
├── README.md
├── results/                      # Сохранённые точечные метрики (для reproducibility)
│   ├── combined_comparison.csv
│   ├── movielens_results.pkl
│   ├── kion_full_test.json
│   ├── movielens_full_test.json
│   └── multiseed_stability.json
└── plots/                        # Финальные графики из главы 4
    ├── kion_comparison_plots.png
    └── cross_dataset_comparison.png
```

---

## Датасеты
### MovieLens-32M
- Источник: <https://grouplens.org/datasets/movielens/32m/>

### MTS Kion
- Источник: <https://github.com/irsgroup/recsys_course_hse/blob/main/Practice/02_KION_Dataset.ipynb> или Kaggle

---

## Запуск в Google Colab

Эксперименты разрабатывались и запускались в Google Colab (требуется ≈25 ГБ ОЗУ).

### Шаги

1. **Скачать файлы из репозитория**:
   - `kion_pipeline_v2_4.ipynb`
   - `thesis_pipeline_v2_3.ipynb`
   - `recsys_utils.py`

2. **Открыть Colab** → <https://colab.research.google.com> → `File → Upload notebook` → загрузить нужный `.ipynb`.

3. **Включить расширенное ОЗУ окружение:**
   `Runtime → Change runtime type → Runtime shape: High-RAM` (опция доступна на Colab Pro / Pro+; на бесплатном уровне KION full-test на 212K пользователей упадёт по OOM).

4. **Загрузить данные и утилиты** в файловую систему Colab (вкладка `Files` слева, drag-and-drop):

   ```
   /content/
   ├── recsys_utils.py
   ├── thesis_data/
   │   ├── ratings.csv
   │   ├── movies.csv
   │   ├── links.csv
   │   └── tags.csv
   └── kion_data/
       ├── interactions.csv
       ├── items.csv
       └── users.csv
   ```

   Альтернатива для постоянного хранения — смонтировать Google Drive (`from google.colab import drive; drive.mount('/content/drive')`) и сложить данные туда, чтобы не загружать заново при каждом рестарте сессии.

5. **Запустить ноутбук** через `Runtime → Run all`. Зависимости (`implicit`, `lightfm`, `optuna`, `torch`) ставятся первой ячейкой через `!pip install` — отдельная установка не нужна.
