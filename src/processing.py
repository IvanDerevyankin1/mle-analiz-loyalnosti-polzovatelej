import os
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import seaborn as sns
import phik
from sqlalchemy import create_engine, URL
from dotenv import load_dotenv
from scipy.stats import chi2_contingency

sns.set_style('whitegrid')

import sys


class Tee:
    """Дублирует вывод: пишет и в терминал, и в файл."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, data):
        for s in self.streams:
            s.write(data)
            s.flush()

    def flush(self):
        for s in self.streams:
            s.flush()

class DataProcessor:

    def __init__(self):
        load_dotenv()
        self.engine = self._create_engine()
        self.df = None
        self.tenge = None
        self.profile = None
        self.retention = None
        self.overall = None
        self.phik_matrix = None
        self.phik_segments = None
        self._rev_one = None
        self._rev_two = None
        self.weekday_ru = {'Monday': 'Пн', 'Tuesday': 'Вт', 'Wednesday': 'Ср',
                           'Thursday': 'Чт', 'Friday': 'Пт', 'Saturday': 'Сб',
                           'Sunday': 'Вс'}
        self.plots_dir = 'plots'
        os.makedirs(self.plots_dir, exist_ok=True)
         # Логирование в файл
        self.reports_dir = 'reports'
        os.makedirs(self.reports_dir, exist_ok=True)
        self.report_path = os.path.join(self.reports_dir, 'report.txt')
        self._log_file = open(self.report_path, 'w', encoding='utf-8')
        self._original_stdout = sys.stdout
        sys.stdout = Tee(sys.stdout, self._log_file)
        self.plot_descriptions = {
            '01_total_orders_hist.png':
                'Распределение числа заказов на пользователя после фильтрации '
                '«суперпользователей». Шаг 3.2. Показывает, что большинство '
                'пользователей совершают 1–2 заказа, хвост скошен вправо.',
            '02_total_orders_box.png':
                'Boxplot числа заказов на пользователя. Шаг 3.2. Показывает медиану, '
                'квартили и выбросы — наглядно видно, что распределение скошено.',
            '03_segments_distribution.png':
                'Доли пользователей по типу первого мероприятия, устройству и топ-10 '
                'регионам. Шаг 4.1.1. Показывает «точки входа» — откуда приходит '
                'большинство пользователей.',
            '04_retention_event_type.png':
                'Число пользователей и доля вернувшихся по типу первого мероприятия. '
                'Шаг 4.1.2. Показывает, какие типы мероприятий дают лучший возврат.',
            '05_retention_device.png':
                'Число пользователей и доля вернувшихся по устройству первого заказа. '
                'Шаг 4.1.2. Сравнивает mobile и desktop по возврату.',
            '06_retention_region.png':
                'Число пользователей и доля вернувшихся по топ-10 регионов. '
                'Шаг 4.1.2. Показывает региональные различия в возврате.',
            '07_hypothesis_1.png':
                'Доля вернувшихся для спорта и концертов. Шаг 4.1.3. Проверка '
                'гипотезы 1: спорт возвращается чаще концертов?',
            '08_hypothesis_2.png':
                'Топ-5 регионов vs остальные + scatter «размер региона vs доля '
                'возврата». Шаг 4.1.3. Проверка гипотезы 2.',
            '09_revenue_per_ticket_hist.png':
                'Гистограммы средней выручки с билета для групп «1 заказ» и «2+ заказа». '
                'Шаг 4.2.1. Сравнивает распределения.',
            '10_revenue_per_ticket_box.png':
                'Boxplot выручки с билета по группам. Шаг 4.2.1. Сравнивает медианы '
                'и разброс.',
            '11_weekday.png':
                'Число пользователей и доля вернувшихся по дню недели первой покупки. '
                'Шаг 4.3.1. Проверка влияния дня недели на возврат.',
            '12_phik_matrix.png':
                'Тепловая карта phi_k между признаками профиля. Шаг 4.4.1. '
                'Показывает, какие признаки связаны с числом заказов.',
            '13_phik_segments.png':
                'Тепловая карта phi_k по сегментам числа заказов. Шаг 4.4.1. '
                'Показывает связи внутри однородных групп.',
        }


    def close(self):
        """Закрывает лог-файл и восстанавливает stdout."""
        if self._log_file is not None and not self._log_file.closed:
            self._log_file.flush()
            sys.stdout = self._original_stdout
            self._log_file.close()
            print(f'[report] отчёт сохранён: {os.path.abspath(self.report_path)}')

    def _create_engine(self):
        url_object = URL.create(
            "postgresql+psycopg2",
            username=os.getenv('DB_USER'),
            password=os.getenv('DB_PASSWORD'),
            host=os.getenv('DB_HOST'),
            port=int(os.getenv('DB_PORT')),
            database=os.getenv('DB_NAME'),
            query={"sslmode": "require"}
        )
        return create_engine(url_object)

    def _header(self, title):
        print('\n' + '=' * 70)
        print(title)
        print('=' * 70)

    def _save(self, name):
        path = os.path.join(self.plots_dir, name)
        plt.tight_layout()
        plt.savefig(path, dpi=120, bbox_inches='tight')
        plt.close()
        print(f'[plot] сохранён: {path}')

    # ================= ШАГ 1.1. ЗАГРУЗКА =================
    def load_data(self):
        self._header('ШАГ 1.1. SQL-выгрузка')
        query = """
        WITH purchases_with_prev AS (
          SELECT
            p.user_id, p.device_type_canonical, p.order_id,
            p.created_dt_msk AS order_dt, p.created_ts_msk AS order_ts,
            p.currency_code, p.revenue, p.tickets_count,
            CAST(p.created_dt_msk AS DATE)
              - LAG(CAST(p.created_dt_msk AS DATE)) OVER (
                  PARTITION BY p.user_id ORDER BY p.created_dt_msk
                ) AS days_since_prev,
            p.event_id, e.event_name_code AS event_name,
            e.event_type_main, p.service_name,
            r.region_name, c.city_name
          FROM afisha.purchases p
          JOIN afisha.events e ON e.event_id = p.event_id
          LEFT JOIN afisha.city c ON c.city_id = e.city_id
          LEFT JOIN afisha.regions r ON r.region_id = c.region_id
          WHERE p.device_type_canonical IN ('mobile', 'desktop')
            AND e.event_type_main <> 'фильм'
        )
        SELECT * FROM purchases_with_prev
        ORDER BY user_id
        """
        self.df = pd.read_sql_query(query, con=self.engine)
        print(f'shape: {self.df.shape}')
        print(self.df.head().to_string())
        return self.df

    def check_tables(self):
        self._header('Диагностика: таблицы в БД')
        q = """
        SELECT table_schema, table_name
        FROM information_schema.tables
        WHERE table_schema NOT IN ('pg_catalog', 'information_schema')
        ORDER BY table_schema, table_name;
        """
        print(pd.read_sql_query(q, con=self.engine).to_string())

    def load_currency_rates(self, path='data/final_tickets_tenge_df.csv'):
        self._header('ШАГ 2.1. Загрузка курса тенге')
        self.tenge = pd.read_csv(path)
        print(f'columns: {self.tenge.columns.tolist()}')
        print(f'shape: {self.tenge.shape}')
        print(self.tenge.head().to_string())
        return self.tenge

    # ================= ШАГ 1.2. ИНФОРМАЦИЯ =================
    def info(self):
        self._header('ШАГ 1.2. Общая информация')
        self.df.info()
        print('\nПропуски:')
        print(self.df.isna().sum().to_string())
        print('\nДубликаты order_id:', self.df['order_id'].duplicated().sum())
        print('Уникальных пользователей:', self.df['user_id'].nunique())
        print('Уникальных заказов:', self.df['order_id'].nunique())
        print('Валюты:', self.df['currency_code'].value_counts().to_dict())
        print('Устройства:', self.df['device_type_canonical'].value_counts().to_dict())
        print('Типы мероприятий:', self.df['event_type_main'].value_counts().to_dict())

    # ================= ШАГ 2.1. ВАЛЮТЫ =================
    def convert_currency(self):
        self._header('ШАГ 2.1. Пересчёт в рубли')
        tenge = self.tenge.copy()
        df = self.df.copy()

        tenge['data'] = pd.to_datetime(tenge['data'])
        tenge['rub_per_tenge'] = tenge['curs'] / tenge['nominal']

        df['order_dt'] = pd.to_datetime(df['order_dt'])
        df = df.merge(tenge[['data', 'rub_per_tenge']],
                      left_on='order_dt', right_on='data', how='left')

        df['revenue_rub'] = np.where(
            df['currency_code'] == 'kzt',
            df['revenue'] * df['rub_per_tenge'],
            df['revenue']
        )
        df = df.drop(columns=['data', 'rub_per_tenge'])

        print('Пропуски в revenue_rub:', df['revenue_rub'].isna().sum())
        print('Валюты:', df['currency_code'].value_counts().to_dict())
        print('\nПример rub:')
        print(df[df['currency_code'] == 'rub'][['revenue', 'revenue_rub']].head(3).to_string())
        print('\nПример kzt:')
        print(df[df['currency_code'] == 'kzt'][['revenue', 'revenue_rub']].head(3).to_string())
        print('\nrevenue_rub describe:')
        print(df['revenue_rub'].describe().to_string())

        self.df = df
        return df

    # ================= ШАГ 2.2. ПРЕДОБРАБОТКА =================
    def preprocess(self):
        self._header('ШАГ 2.2. Предобработка')
        df = self.df

        df['order_dt'] = pd.to_datetime(df['order_dt']).dt.date
        df['order_ts'] = pd.to_datetime(df['order_ts'])
        df['tickets_count'] = df['tickets_count'].astype('int32')
        df['days_since_prev'] = df['days_since_prev'].astype('Int32')

        print('Типы данных:')
        print(df.dtypes.to_string())
        print(f'\nПамять: {df.memory_usage(deep=True).sum() / 1024**2:.2f} МБ')

        for col in ['device_type_canonical', 'event_type_main',
                    'region_name', 'city_name', 'service_name']:
            print(f'\n--- {col} ---')
            print(df[col].value_counts(dropna=False).head(15).to_string())

        n_neg = (df['revenue_rub'] < 0).sum()
        print(f'\nЗаказов с отрицательной revenue_rub: {n_neg}')
        if n_neg > 0:
            print(df[df['revenue_rub'] < 0][['order_id', 'revenue', 'revenue_rub']]
                  .head(5).to_string())

        before = len(df)
        df = df[df['revenue_rub'] >= 0]
        print(f'Убрано возвратов: {before - len(df)}')

        p99 = df['revenue_rub'].quantile(0.99)
        print(f'99-й перцентиль revenue_rub: {p99:.2f}')
        before = len(df)
        df = df[df['revenue_rub'] <= p99]
        print(f'Отфильтровано выбросов: {before - len(df)} '
              f'({(before - len(df)) / before:.2%})')
        print('shape после фильтрации:', df.shape)

        dup_cols = ['user_id', 'order_ts', 'device_type_canonical',
                    'service_name', 'event_id', 'revenue']
        dups_mask = df.duplicated(subset=dup_cols, keep=False)
        n_dups = dups_mask.sum()
        print(f'\nСтрок, участвующих в дубликатах: {n_dups} ({n_dups / len(df):.4%})')
        n_extra = df.duplicated(subset=dup_cols, keep='first').sum()
        print(f'Лишних строк (будут удалены): {n_extra}')
        if n_dups > 0:
            print('\nПримеры дубликатов:')
            print(df[dups_mask].sort_values(dup_cols).head(20).to_string())

        before = len(df)
        df = df.drop_duplicates(subset=dup_cols, keep='first').reset_index(drop=True)
        print(f'\nУдалено неявных дубликатов: {before - len(df)} '
              f'({(before - len(df)) / before:.4%})')
        print('shape после удаления дубликатов:', df.shape)

        df = df.sort_values(['user_id', 'order_ts']).reset_index(drop=True)
        df['days_since_prev'] = (
            df.groupby('user_id')['order_ts'].diff().dt.days.astype('Int32')
        )
        print('\nПропуски в days_since_prev после пересчёта:',
              df['days_since_prev'].isna().sum())
        print('Пользователей:', df['user_id'].nunique())
        print(df[['user_id', 'order_ts', 'days_since_prev']].head(10).to_string())

        self.df = df
        return df

    # ================= ШАГ 3.1. ПРОФИЛЬ =================
    def build_profiles(self):
        self._header('ШАГ 3.1. Профиль пользователя')
        df = self.df.sort_values(['user_id', 'order_ts'])
        profile = df.groupby('user_id').agg(
            first_order_dt=('order_dt', 'min'),
            last_order_dt=('order_dt', 'max'),
            first_device=('device_type_canonical', 'first'),
            first_region=('region_name', 'first'),
            first_event_type=('event_type_main', 'first'),
            total_orders=('order_id', 'nunique'),
            avg_revenue_rub=('revenue_rub', 'mean'),
            avg_days_between=('days_since_prev', 'mean'),
        ).reset_index()
        profile['is_two'] = (profile['total_orders'] >= 2).astype(int)

        print('shape profile:', profile.shape)
        print('\nПропуски:')
        print(profile.isna().sum().to_string())
        print('\nprofile.head():')
        print(profile.head(10).to_string())
        print('\ndescribe():')
        print(profile.describe().to_string())

        self._header('ШАГ 3.2. Аномалии в total_orders')
        p99 = profile['total_orders'].quantile(0.99)
        print('99-й перцентиль total_orders:', p99)
        print('95-й перцентиль total_orders:', profile['total_orders'].quantile(0.95))
        print('\nТоп-10 по total_orders:')
        print(profile.nlargest(10, 'total_orders')[['user_id', 'total_orders']]
              .to_string(index=False))

        before = len(profile)
        profile = profile[profile['total_orders'] <= p99].reset_index(drop=True)
        print(f'\nОтфильтровано пользователей: {before - len(profile)} '
              f'({(before - len(profile)) / before:.2%})')
        print('shape profile после:', profile.shape)

        for col in ['total_orders', 'avg_days_between', 'avg_revenue_rub']:
            print(f'\n--- {col} после ---')
            print(profile[col].describe().to_string())

        profile['first_weekday'] = (
            pd.to_datetime(profile['first_order_dt']).dt.day_name()
            .map(self.weekday_ru)
        )
        self.profile = profile
        self.overall = profile['is_two'].mean()
        return profile

    def describe_profile(self):
        self._header('ШАГ 3.2. Репрезентативность')
        p = self.profile
        print(f'Пользователей: {p["user_id"].nunique()}')
        print(f'Средняя выручка с заказа: {p["avg_revenue_rub"].mean():.2f} ₽')
        print(f'Доля вернувшихся: {p["is_two"].mean():.4f}')
        print(f'Пропуски avg_days_between: {p["avg_days_between"].isna().sum()} '
              f'({p["avg_days_between"].isna().mean():.1%})')
        print('\ntotal_orders describe:')
        print(p['total_orders'].describe().to_string())
        print('\navg_days_between describe:')
        print(p['avg_days_between'].describe().to_string())

    # ================= ШАГ 4.1.1. СЕГМЕНТЫ =================
    def segment_stats(self):
        self._header('ШАГ 4.1.1. Распределение пользователей по сегментам')
        out = {}
        for col in ['first_event_type', 'first_device', 'first_region']:
            g = self.profile.groupby(col).agg(users=('user_id', 'nunique')).reset_index()
            g['share'] = g['users'] / g['users'].sum()
            g['share_pct'] = (g['share'] * 100).round(2)
            g = g.sort_values('users', ascending=False).reset_index(drop=True)
            out[col] = g
            print(f'\n=== {col} ===')
            print(g[['users', 'share_pct']].head(15).to_string(index=False))
        return out

    # ================= ШАГ 4.1.2. RETENTION =================
    def calculate_retention(self):
        self._header('ШАГ 4.1.2. Retention по сегментам')
        overall = self.overall
        print(f'Средняя доля вернувшихся: {overall:.4f} ({overall:.1%})')
        out = {}
        for col in ['first_event_type', 'first_device', 'first_region']:
            g = self.profile.groupby(col).agg(
                users=('user_id', 'nunique'),
                returned=('is_two', 'sum'),
                return_rate=('is_two', 'mean')
            ).reset_index().sort_values('users', ascending=False)
            g['diff_vs_avg'] = g['return_rate'] - overall
            g['diff_pct'] = (g['diff_vs_avg'] * 100).round(2)
            out[col] = g
            print(f'\n=== {col} ===')
            print(g[['users', 'returned', 'return_rate', 'diff_pct']]
                  .head(15).to_string(index=False))
        self.retention = out
        return out

    # ================= ШАГ 4.1.3. ГИПОТЕЗЫ =================
    def test_hypotheses(self):
        self._header('ШАГ 4.1.3. Гипотезы')
        p = self.profile
        overall = self.overall

        h1 = p[p['first_event_type'].isin(['спорт', 'концерты'])] \
            .groupby('first_event_type')['is_two'].agg(['mean', 'count'])
        h1.columns = ['return_rate', 'users']
        h1['diff_vs_avg'] = h1['return_rate'] - overall
        h1['diff_pct'] = (h1['diff_vs_avg'] * 100).round(2)
        print('=== Гипотеза 1: спорт vs концерты ===')
        print(h1.to_string())

        sport = h1.loc['спорт', 'return_rate']
        concert = h1.loc['концерты', 'return_rate']
        if sport > concert:
            print(f'\nВЫВОД: гипотеза ПОДТВЕРДИЛАСЬ — спорт ({sport:.1%}) '
                  f'возвращается чаще концертов ({concert:.1%}).')
        else:
            print(f'\nВЫВОД: гипотеза НЕ ПОДТВЕРДИЛАСЬ — спорт ({sport:.1%}) '
                  f'возвращается реже концертов ({concert:.1%}).')

        reg = p.groupby('first_region').agg(
            users=('user_id', 'nunique'),
            returned=('is_two', 'sum'),
            return_rate=('is_two', 'mean')
        ).reset_index().sort_values('users', ascending=False).reset_index(drop=True)
        reg['group'] = ['топ-5' if i < 5 else 'остальные' for i in range(len(reg))]
        h2 = reg.groupby('group').apply(
            lambda d: pd.Series({
                'users': d['users'].sum(),
                'returned': d['returned'].sum(),
                'return_rate': d['returned'].sum() / d['users'].sum()
            })
        ).reset_index()
        h2['diff_vs_avg'] = h2['return_rate'] - overall
        h2['diff_pct'] = (h2['diff_vs_avg'] * 100).round(2)
        print('\n=== Гипотеза 2: топ-5 регионов vs остальные ===')
        print(h2.to_string(index=False))

        top5 = h2.loc[h2['group'] == 'топ-5', 'return_rate'].values[0]
        rest = h2.loc[h2['group'] == 'остальные', 'return_rate'].values[0]
        if top5 > rest:
            print(f'\nВЫВОД: гипотеза ЧАСТИЧНО ПОДТВЕРДИЛАСЬ — в топ-5 регионов '
                  f'{top5:.1%} против {rest:.1%} в остальных. Однако внутри топ-5 '
                  f'есть провальные регионы (см. топ-10 ниже).')
        else:
            print(f'\nВЫВОД: гипотеза НЕ ПОДТВЕРДИЛАСЬ — в топ-5 регионов '
                  f'{top5:.1%} против {rest:.1%} в остальных.')

        print('\nТоп-10 регионов:')
        print(reg.head(10).to_string(index=False))
        return {'h1': h1, 'h2': h2, 'reg': reg}

    # ================= ШАГ 4.2. ВЫРУЧКА С БИЛЕТА =================
    def revenue_per_ticket(self):
        self._header('ШАГ 4.2. Выручка с билета')
        df = self.df.copy()
        df['revenue_per_ticket'] = df['revenue_rub'] / df['tickets_count']
        prof = df.groupby('user_id')['revenue_per_ticket'].mean().reset_index()
        prof = prof.merge(self.profile[['user_id', 'is_two']], on='user_id')
        one = prof[prof['is_two'] == 0]['revenue_per_ticket']
        two = prof[prof['is_two'] == 1]['revenue_per_ticket']

        print(f'Группа "1 заказ":   n={len(one)}, mean={one.mean():.2f}, '
              f'median={one.median():.2f}')
        print(f'Группа "2+ заказа": n={len(two)}, mean={two.mean():.2f}, '
              f'median={two.median():.2f}')
        print('\n--- describe: 1 заказ ---')
        print(one.describe().to_string())
        print('\n--- describe: 2+ заказа ---')
        print(two.describe().to_string())

        if two.median() > one.median():
            print(f'\nВЫВОД: медиана выручки с билета выше у вернувшихся '
                  f'({two.median():.0f} ₽ vs {one.median():.0f} ₽), '
                  f'но средние почти равны — связь слабая.')
        else:
            print(f'\nВЫВОД: медиана выручки с билета не выше у вернувшихся '
                  f'({two.median():.0f} ₽ vs {one.median():.0f} ₽).')

        self._rev_one = one
        self._rev_two = two
        return one, two

    # ================= ШАГ 4.3. ДЕНЬ НЕДЕЛИ =================
    def weekday_analysis(self):
        self._header('ШАГ 4.3. День недели первой покупки')
        order = list(self.weekday_ru.values())
        wd = self.profile.groupby('first_weekday').agg(
            users=('user_id', 'nunique'),
            returned=('is_two', 'sum'),
            return_rate=('is_two', 'mean')
        ).reindex(order).reset_index()
        wd['diff_vs_avg'] = wd['return_rate'] - self.overall
        wd['diff_pct'] = (wd['diff_vs_avg'] * 100).round(2)
        print(wd.to_string(index=False))

        # Хи-квадрат: день недели × вернулся/не вернулся
        contingency = pd.crosstab(
            self.profile['first_weekday'],
            self.profile['is_two']
        ).reindex(order)
        chi2, p_value, dof, expected = chi2_contingency(contingency)

        spread = (wd['return_rate'].max() - wd['return_rate'].min()) * 100
        print(f'\nРазброс доли возврата по дням: {spread:.2f} п.п.')
        print(f'Хи-квадрат: chi2 = {chi2:.3f}, p-value = {p_value:.4f}')

        if p_value < 0.05:
            print(f'ВЫВОД: различия по дням недели СТАТИСТИЧЕСКИ ЗНАЧИМЫ '
                f'(p = {p_value:.4f} < 0,05), хотя наблюдаемый разброс '
                f'невелик ({spread:.1f} п.п.).')
        else:
            print(f'ВЫВОД: различия по дням недели статистически незначимы '
                f'(p = {p_value:.4f} ≥ 0,05).')
        self.weekday_p_value = p_value
        self.weekday_spread = spread     
        return wd

    # ================= ШАГ 4.4. КОРРЕЛЯЦИЯ =================
    def correlation_analysis(self):
        self._header('ШАГ 4.4. Корреляция phi_k')
        p = self.profile.copy()
        cols = ['total_orders', 'avg_revenue_rub', 'avg_days_between',
                'first_device', 'first_region', 'first_event_type', 'first_weekday']
        interval_cols = ['total_orders', 'avg_revenue_rub', 'avg_days_between']
        matrix = p[cols].phik_matrix(interval_cols=interval_cols)
        print('=== Полная матрица phi_k ===')
        print(matrix.round(3).to_string())
        print('\n=== phi_k с total_orders (вся выборка) ===')
        print(matrix['total_orders'].sort_values(ascending=False).to_string())

        top_feature = matrix['total_orders'].drop('total_orders').idxmax()
        top_value = matrix['total_orders'].drop('total_orders').max()
        print(f'\nВЫВОД: сильнее всего с числом заказов связан '
              f'{top_feature} (phi_k = {top_value:.3f}).')

        def seg(n):
            if n == 1: return '1 заказ'
            if n == 2: return '2 заказа'
            if n <= 4: return '3-4 заказа'
            return '5+ заказов'
        p['orders_segment'] = p['total_orders'].apply(seg)
        seg_cols = ['avg_revenue_rub', 'avg_days_between',
                    'first_device', 'first_region', 'first_event_type', 'first_weekday']
        results = {}
        for s in ['1 заказ', '2 заказа', '3-4 заказа', '5+ заказов']:
            sub = p[p['orders_segment'] == s][seg_cols].copy()
            if sub['avg_days_between'].notna().sum() == 0:
                print(f'\n[{s}] avg_days_between не определён — пропуск '
                      f'(артефакт метода, не реальная связь)')
                continue
            m = sub.phik_matrix(interval_cols=['avg_revenue_rub', 'avg_days_between'])
            results[s] = m['avg_days_between']
            print(f'\n=== {s} (n={len(sub)}) ===')
            print(m.round(3).to_string())

        print('\nРазмеры сегментов:')
        print(p['orders_segment'].value_counts().reindex(
            ['1 заказ', '2 заказа', '3-4 заказа', '5+ заказов']).to_string())
        self.phik_matrix = matrix
        self.phik_segments = results
        return matrix, results

    # ================= ВИЗУАЛИЗАЦИИ =================
    def plot_all(self):
        self._header('ВИЗУАЛИЗАЦИИ')
        self._plot_profiles()
        self._plot_segments()
        self._plot_retention()
        self._plot_hypotheses()
        self._plot_revenue()
        self._plot_weekday()
        self._plot_correlation()

    def _plot_profiles(self):
        plt.figure(figsize=(10, 4))
        self.profile['total_orders'].plot(kind='hist', bins=50,
                                        title='Распределение числа заказов на пользователя')
        self._save('01_total_orders_hist.png')

        plt.figure(figsize=(6, 4))
        self.profile.boxplot(column='total_orders')
        plt.title('Boxplot числа заказов на пользователя')
        self._save('02_total_orders_box.png')

    def _plot_segments(self):
        fig, ax = plt.subplots(1, 3, figsize=(18, 5))

        g = self.profile.groupby('first_event_type').agg(users=('user_id', 'nunique')).reset_index()
        g['share'] = g['users'] / g['users'].sum()
        ax[0].barh(g['first_event_type'][::-1], g['share'][::-1], color='steelblue')
        ax[0].set_title('Доля по типу мероприятия')

        g = self.profile.groupby('first_device').agg(users=('user_id', 'nunique')).reset_index()
        ax[1].pie(g['users'], labels=g['first_device'], autopct='%1.1f%%',
                colors=['#4c72b0', '#dd8452'])
        ax[1].set_title('Устройство')

        g = self.profile.groupby('first_region').agg(users=('user_id', 'nunique')).reset_index()
        g['share'] = g['users'] / g['users'].sum()
        g = g.sort_values('users', ascending=False).head(10)
        ax[2].barh(g['first_region'][::-1], g['share'][::-1], color='steelblue')
        ax[2].set_title('Топ-10 регионов')
        self._save('03_segments_distribution.png')

    def _plot_retention(self):
        overall = self.overall
        for col, name in [('first_event_type', 'event_type'),
                        ('first_device', 'device'),
                        ('first_region', 'region')]:
            g = self.retention[col].head(10)
            fig, ax = plt.subplots(1, 2, figsize=(15, 5))
            ax[0].barh(g[col][::-1], g['users'][::-1], color='steelblue')
            ax[0].set_title(f'Пользователи по {col}')
            colors = ['#2e7d32' if v > overall else '#c62828' for v in g['return_rate']]
            ax[1].barh(g[col][::-1], g['return_rate'][::-1], color=colors[::-1])
            ax[1].axvline(overall, ls='--', c='k', label=f'Среднее={overall:.3f}')
            ax[1].set_title(f'Доля вернувшихся по {col}')
            ax[1].legend()
            num = {'event_type': '04', 'device': '05', 'region': '06'}[name]
            self._save(f'{num}_retention_{name}.png')

    def _plot_hypotheses(self):
        p = self.profile
        h1 = p[p['first_event_type'].isin(['спорт', 'концерты'])] \
            .groupby('first_event_type')['is_two'].mean().reset_index()
        fig, ax = plt.subplots(figsize=(7, 4))
        colors = ['#2e7d32' if v > self.overall else '#c62828' for v in h1['is_two']]
        ax.bar(h1['first_event_type'], h1['is_two'], color=colors)
        ax.axhline(self.overall, ls='--', c='k')
        ax.set_title('H1: доля вернувшихся — спорт vs концерты')
        self._save('07_hypothesis_1.png')

        reg = p.groupby('first_region').agg(
            users=('user_id', 'nunique'),
            return_rate=('is_two', 'mean')
        ).reset_index().sort_values('users', ascending=False).reset_index(drop=True)
        reg['group'] = ['топ-5' if i < 5 else 'остальные' for i in range(len(reg))]
        h2 = reg.groupby('group')['return_rate'].mean().reset_index()
        fig, axes = plt.subplots(1, 2, figsize=(14, 4))
        axes[0].bar(h2['group'], h2['return_rate'])
        axes[0].axhline(self.overall, ls='--', c='k')
        axes[0].set_title('H2: топ-5 регионов vs остальные')

        top10 = reg.head(10)
        axes[1].scatter(top10['users'], top10['return_rate'], s=80)
        for _, r in top10.iterrows():
            axes[1].annotate(r['first_region'][:15],
                            (r['users'], r['return_rate']), fontsize=8)
        axes[1].axhline(self.overall, ls='--', c='k')
        axes[1].set_title('Топ-10 регионов: размер vs доля возврата')
        self._save('08_hypothesis_2.png')

    def _plot_revenue(self):
        one, two = self._rev_one, self._rev_two
        bins = np.linspace(0, 1500, 50)
        plt.figure(figsize=(12, 5))
        plt.hist(one, bins=bins, alpha=0.5, density=True, label='1 заказ')
        plt.hist(two, bins=bins, alpha=0.5, density=True, label='2+ заказа')
        plt.axvline(one.mean(), ls='--', label=f'mean 1 = {one.mean():.0f}')
        plt.axvline(two.mean(), ls='--', label=f'mean 2+ = {two.mean():.0f}')
        plt.legend(); plt.title('Выручка с билета: 1 заказ vs 2+ заказа')
        self._save('09_revenue_per_ticket_hist.png')

        plt.figure(figsize=(8, 4))
        plt.boxplot([one, two], tick_labels=['1 заказ', '2+ заказа'])
        plt.title('Выручка с билета: boxplot')
        self._save('10_revenue_per_ticket_box.png')

    def _plot_weekday(self):
        order = list(self.weekday_ru.values())
        wd = self.profile.groupby('first_weekday').agg(
            users=('user_id', 'nunique'),
            return_rate=('is_two', 'mean')
        ).reindex(order).reset_index()
        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        axes[0].bar(wd['first_weekday'], wd['users'], color='steelblue')
        axes[0].set_title('Пользователи по дню недели')
        colors = ['#2e7d32' if v > self.overall else '#c62828' for v in wd['return_rate']]
        axes[1].bar(wd['first_weekday'], wd['return_rate'], color=colors)
        axes[1].axhline(self.overall, ls='--', c='k')
        axes[1].set_title('Доля вернувшихся по дню недели')
        self._save('11_weekday.png')

    def _plot_correlation(self):
        plt.figure(figsize=(10, 8))
        sns.heatmap(self.phik_matrix, annot=True, cmap='coolwarm', fmt='.2f',
                    vmin=0, vmax=1, square=True)
        plt.title('phi_k: признаки профиля')
        self._save('12_phik_matrix.png')

        summary = pd.DataFrame(self.phik_segments).T
        plt.figure(figsize=(12, 5))
        sns.heatmap(summary, annot=True, cmap='coolwarm', fmt='.2f',
                    vmin=0, vmax=1)
        plt.title('phi_k по сегментам')
        self._save('13_phik_segments.png')

    # ================= ИТОГОВЫЙ ОТЧЁТ =================
    def print_plots_report(self):
        self._header('СПРАВКА ПО СОХРАНЁННЫМ ГРАФИКАМ')
        print(f'Всего графиков: {len(self.plot_descriptions)}')
        print(f'Папка: {os.path.abspath(self.plots_dir)}')
        for filename, desc in self.plot_descriptions.items():
            path = os.path.join(self.plots_dir, filename)
            exists = '✓' if os.path.exists(path) else '✗'
            print(f'\n[{exists}] {filename}')
            print(f'    {desc}')

    def print_report(self):
        self._header('ИТОГОВЫЙ ОТЧЁТ')
        p = self.profile
        overall = p['is_two'].mean()

        print('=== Данные ===')
        print(f'Заказов после очистки: {len(self.df)}')
        print(f'Пользователей: {p["user_id"].nunique()}')
        print(f'Доля вернувшихся: {overall:.1%}')
        print(f'Средняя выручка с заказа: {p["avg_revenue_rub"].mean():.2f} ₽')
        print(f'Медиана выручки с заказа: {p["avg_revenue_rub"].median():.2f} ₽')
        print(f'Среднее время между заказами: {p["avg_days_between"].mean():.1f} дн.')
        print(f'Медиана времени между заказами: {p["avg_days_between"].median():.1f} дн.')
        print(f'Пользователей с 1 заказом: {p["avg_days_between"].isna().sum()} '
              f'({p["avg_days_between"].isna().mean():.1%})')

        print('\n=== Распределение по числу заказов ===')
        print(p['total_orders'].describe().to_string())

        # Вычисляемые значения для выводов
        ret_type = self.retention['first_event_type'].set_index('first_event_type')
        ret_dev = self.retention['first_device'].set_index('first_device')
        ret_reg = self.retention['first_region'].set_index('first_region')
        top_regions = self.retention['first_region'].head(10)['first_region'].tolist()

        print('\n=== Ключевые выводы ===')
        print(f'- Лучшие точки входа: выставки '
              f'({ret_type.loc["выставки","return_rate"]:.1%}) и театр '
              f'({ret_type.loc["театр","return_rate"]:.1%}). '
              f'У ёлок ({ret_type.loc["ёлки","return_rate"]:.1%}) мало пользователей — '
              f'вывод по ним осторожный.')
        print(f'- Худший сегмент: спорт ({ret_type.loc["спорт","return_rate"]:.1%}, '
              f'{ret_type.loc["спорт","diff_pct"]:+.1f} п.п. к среднему) — '
              f'сегмент достаточно крупный, вывод устойчив.')
        print(f'- Desktop возвращается чаще mobile '
              f'({ret_dev.loc["desktop","return_rate"]:.1%} vs '
              f'{ret_dev.loc["mobile","return_rate"]:.1%}).')
        print(f'- Гипотеза 1 (спорт > концерты): НЕ подтвердилась — '
              f'спорт {ret_type.loc["спорт","return_rate"]:.1%} против концертов '
              f'{ret_type.loc["концерты","return_rate"]:.1%}.')
        print(f'- Гипотеза 2 (в активных регионах возврат выше): ЧАСТИЧНО подтвердилась '
              f'на уровне групп; внутри топ-5 есть провальные регионы.')
        if self.weekday_p_value < 0.05:
           print(f'- День недели первой покупки: различия СТАТИСТИЧЕСКИ ЗНАЧИМЫ '
                 f'(p = {self.weekday_p_value:.4f} < 0,05), хотя наблюдаемый разброс '
                 f'невелик ({self.weekday_spread:.1f} п.п.).')
        else:
           print(f'- День недели первой покупки: различия статистически незначимы '
                 f'(p = {self.weekday_p_value:.4f} ≥ 0,05).')        
        print(f'- Выручка с билета: средние почти равны, но медиана у вернувшихся '
              f'выше — связь слабая.')
        print(f'- С числом заказов сильнее всего связаны avg_days_between '
              f'({self.phik_matrix.loc["total_orders","avg_days_between"]:.2f}) и '
              f'avg_revenue_rub ({self.phik_matrix.loc["total_orders","avg_revenue_rub"]:.2f}).')
        print(f'- Характеристики первого заказа — слабые предикторы (phi_k < 0,12).')
        print(f'- В сегменте «1 заказ» avg_days_between не определён — '
              f'высокие phi_k с его участием там артефакт метода.')

        print('\n=== Рекомендации ===')
        print('1. Приоритет для удержания — сегменты театра и выставок: '
              'доля возврата выше средней на 2–3 п.п.')
        print(f'2. Дополнительные маркетинговые усилия — спорт '
              f'({ret_type.loc["спорт","return_rate"]:.1%}) и регионы-аутсайдеры '
              f'({top_regions[3]}, {top_regions[4]}).')
        print('3. Поддержать desktop-канал: пользователи возвращаются чаще, '
              'несмотря на доминирование mobile по объёму.')
        print('4. В модели возврата опираться на поведенческие признаки '
              '(avg_days_between, avg_revenue_rub), а не на первый заказ.')
        print('5. Мониторить «суперпользователей» и фильтровать их в отчётности, '
              'чтобы не искажали средние.')