# ML Docker Trainer

Промежуточная работа №4: Контейнеризация пайплайна машинного обучения

## Описание проекта
Проект представляет собой Docker-контейнер, который при запуске
1. Читает подготовленный CSV-датасет iris.csv из папки data/
2. Обучает модель логистической регрессии LogisticRegression
3. Выводит в консоль метрики качества(Accuracy, Precision, Recall, F1-score, Confusion Matrix, Classification Report)
4. Сохраняет обученную модель в out/model.joblib и метрики в out/metrics.json

## Структура проекта
text
ml-container/
├── Dockerfile
├── requirements.txt
├── train.py
├── data/
│   └── iris.csv
└── out/
    ├── model.joblib
    └── metrics.json

## Сборка Docker-образа

1. git clone https://github.com/Julia-nova30/ml-container.git
2. docker build -t ml-trainer
3. docker run --rm -v "$(pwd)/data:/app/data:ro" -v "$(pwd)/out:/app/out" ml-trainer