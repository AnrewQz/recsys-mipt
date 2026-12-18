# Данные Дзена

Кузнецов Андрей

[Скачать zen_dataset.tar.gz с Google Drive](https://drive.google.com/file/d/1itZ3NfaDRVuEMFlUYctnzABiciK-d8aB/view?usp=drivesdk) · [Исходная ссылка из задания](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0)

Контрольная сумма SHA-256 архива `fccb1606c88648bfb991a92d15f94fa0fd789ccb0e1f74111f14915c28dcfeb3`

## Запуск

В папке `hw2` создайте окружение Python 3.12 и установите зависимости

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
mkdir -p data
```

Сохраните архив как `data/zen_dataset.tar.gz`. Откройте [experiments.ipynb](experiments.ipynb) в Jupyter или VS Code, выберите ядро из `.venv` и выполните все ячейки сверху вниз

Можно выполнить ноутбук из терминала с сохранением результатов в том же файле

```bash
jupyter-execute --inplace --timeout=-1 experiments.ipynb
```

Ноутбук сам извлекает два файла. Если они уже лежат в `data/`, архив не нужен

- `user_ratings.gz` содержит идентификатор пользователя `userId` и два словаря оценок по ID статьи, `trainRatings` и `testRatings`
- `item_meta.gz` содержит идентификатор статьи `itemId`, заголовок `title` и текст `content`. Отдельных полей для автора, канала и рубрики нет

## Подготовка

Использую данные всех 75 910 пользователей и 104 503 статей. В `trainRatings` хранятся 42 185 503 оценки. Заголовок беру целиком, текст очищаю от HTML

Временных меток нет. С зерном 42 перемешиваю оценки каждого пользователя и делю их в пропорции 8/1/1 на обучение FM, обучение ранжирования и валидацию. Оценки из `testRatings` использую только для проверки готовой выдачи

FM и поиск соседей работают на MPS. TF-IDF, SVD и катбуст работают на CPU
