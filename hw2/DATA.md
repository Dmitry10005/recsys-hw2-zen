# Данные (ДЗ 2)

Сосунов Дмитрий Анатольевич, Б05-326

Архив датасета Дзена: [zen_dataset.tar.gz](https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=0)

Ноутбук hw2/experiments.ipynb скачивает и распаковывает архив в hw2/data/ автоматически. Если нужно скачать заранее, из папки hw2:

```bash
mkdir -p data
curl -L -o data/zen_dataset.tar.gz "https://www.dropbox.com/s/5ugsinj434yzmu6/zen_dataset.tar.gz?dl=1"
tar -xzf data/zen_dataset.tar.gz -C data
```

Внутри архива лежат user_ratings.gz (trainRatings и testRatings с оценками 0 и 1) и item_meta.gz (заголовки и тексты статей). Полный архив большой (75 910 пользователей, 104 503 статьи), поэтому в ноутбуке берется воспроизводимая подвыборка по trainRatings: 10 000 пользователей с >= 10 лайками (seed = 137) и каталог статей с >= 8 лайками в history (14 023 статьи). Исходные testRatings для отобранных пользователей не меняются и используются только при итоговой оценке.
