# 5G NR Scheduler Lab

## Назначение проекта
Демонстрационное приложение для ВКР «Задача планировщика в сетях 5G NR» с аналитическим расчётом, моделированием Монте-Карло и экспортом графиков/таблиц.

## Как установить
```bash
pip install -r requirements.txt
```

## Как запустить из PyCharm
1. Откройте папку `5g_nr_scheduler_lab` как проект.
2. Запустите `main.py`.
3. Приложение автоматически поднимет Streamlit-сервер.

## Что считается
- Радиус соты и доступные PRB.
- Таблица CQI–MCS–SINR, `n_m = ceil(C/(e_m*w_p))`.
- PMF потребности `r2` для non-sequential allocation.
- Совместное распределение `p(r1, r2)`.
- Сравнение аналитики и Монте-Карло.
- Сравнение полос B и сопоставление с данными статьи.

## Какие графики можно вставить в ВКР
- PMF для non-sequential (включая репродукцию Fig.6).
- Сравнение Monte Carlo vs Analytical.
- Mean/STD PRB requirements vs bandwidth.
- Joint PMF `p(r1, r2)`.

## Где лежат результаты
- `results/plots` — PNG графики (300 DPI).
- `results/tables` — CSV и Excel.
- `results/reports` — HTML/MD отчёты.
