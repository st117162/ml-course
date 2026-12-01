# Машинное обучение · st117162

[Задание 1. Мощность парогазовой установки — отчёт](assignment-01/REPORT.md)

## Как повторить расчёт

Из корня репозитория выполните в окружении Python 3.14:

```shell
cd assignment-01
python -m pip install -r requirements.txt
python run.py
```

Скрипт заново строит таблицы отчёта и рисунок. Данные включены в репозиторий. Файл data/ccpp.csv содержит первый лист Folds5x2_pp.xlsx из [архива UCI](https://archive.ics.uci.edu/static/public/294/combined+cycle+power+plant.zip), преобразованный в CSV без изменения значений. Авторы набора — Pınar Tüfekci и Heysem Kaya. [Лицензия CC BY 4.0](https://creativecommons.org/licenses/by/4.0/).
