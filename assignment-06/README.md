# Задание 6. Вычисление выражений по модулю 11

[Вариант 6](https://ckpeiika.github.io/pages/ml-assignments.html#problem6-variant-6) · [Отчёт](report.pdf) · [Результаты](extended.json) · [Веса](standalone/model.safetensors)

Самостоятельный трансформер читает строку и генерирует шаги и ответ.
В [гибридном варианте](model.py) программа выбирает действие, сеть выдаёт остаток.
Ввод — числа 0–10, знаки `+ - * /`, полные скобки и ненулевые по модулю 11 делители.
Проверены выражения до 12 действий. В конце каждого шага стоит его результат.

В основном тесте совпали 876 ответов и 856 полных решений из 1000. На выражениях из 7–10 действий полностью совпали только 3 решения из 500.

## Данные

[Словарь и учебный текст](vocabulary.py) составлены для этой задачи. [Генератор](tasks.py)
создаёт непересекающиеся выборки с состояниями 162 и 1162 и записывает их в `build/splits.json`.
Для проверки эталонов используются точные дроби. Скачивать данные не требуется.

## Воспроизведение

Python 3.14, CPU, два потока, Times New Roman для PDF. [Зависимости](requirements.txt).
Из корня репозитория в PowerShell выполните

```powershell
python -m venv .venv
Set-Location assignment-06
..\.venv\Scripts\python.exe -m pip install -r requirements.txt
..\.venv\Scripts\python.exe autonomous.py
..\.venv\Scripts\python.exe autonomous.py "((10+8)/(6-3))"
..\.venv\Scripts\python.exe -m unittest -v
```

Оба декодера без аргументов читают [примеры](examples.txt).
Полный запуск с переобучением и сборкой PDF — `..\.venv\Scripts\python.exe run.py`.
Далее команды предполагают активированное окружение в папке задания.

- `python model.py` загружает [исходные веса гибрида](model.safetensors).
- `python compare.py` проверяет итоговую сеть. Ключ `--base` проверяет [первую сеть](autonomous.safetensors).
- `python run.py --render` собирает графики и PDF из сохранённых результатов без обучения.

## Файлы

- [autonomous.py](autonomous.py) выполняет генерацию. [compare.py](compare.py) оценивает готовый вывод.
- [experiment.py](experiment.py) обучает гибрид. [learn.py](learn.py) и [extend.py](extend.py)
  обучают самостоятельную сеть сначала до шести, затем до десяти действий.
  Ключ `--pilot` запускает пробу, `--resume` продолжает прерванный этап из локальной копии в `build/`.
- В [первом сравнении](comparison.json) и [итоговом](extended.json) строки `stats` содержат число задач,
  верных ответов, верных цепочек, совпавших шагов и всех эталонных шагов. Префиксы n и d означают длину и глубину.
- [Результаты гибрида](hybrid.json) получены командой `python experiment.py`. [Первый опыт](initial.json) соответствует `python learn.py --initial` и `python compare.py --base` до продолжения обучения.
- [report.typ](report.typ) использует [общий шаблон](../layout.typ) и [модуль сборки](../reporting.py).
