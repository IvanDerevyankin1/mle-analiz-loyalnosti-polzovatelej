from src.processing import DataProcessor


def main():
    p = DataProcessor()
    try:
        p.load_data()
        p.check_tables()
        p.load_currency_rates()
        p.info()

        p.convert_currency()
        p.preprocess()

        p.build_profiles()
        p.describe_profile()

        p.segment_stats()
        p.calculate_retention()
        p.test_hypotheses()
        p.revenue_per_ticket()
        p.weekday_analysis()
        p.correlation_analysis()

        p.plot_all()
        p.print_plots_report()
        p.print_report()
    finally:
        p.close()


if __name__ == '__main__':
    main()