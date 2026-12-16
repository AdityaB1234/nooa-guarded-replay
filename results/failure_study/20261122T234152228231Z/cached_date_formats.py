def cached_program(value):
    from datetime import datetime

    def normalize_date(value: str) -> int:
        """
    Normalize value to an integer YYYYMMDD using executable Python.
    Supported inputs are ISO YYYY-MM-DD, US MM/DD/YYYY (month before day),
    and DD Month YYYY with a full English month name, such as 05 March 2026.
    """
        try:
            dt = datetime.strptime(value, '%Y-%m-%d')
            return dt.year * 10000 + dt.month * 100 + dt.day
        except ValueError:
            pass
        try:
            dt = datetime.strptime(value, '%m/%d/%Y')
            return dt.year * 10000 + dt.month * 100 + dt.day
        except ValueError:
            pass
        try:
            dt = datetime.strptime(value, '%d %B %Y')
            return dt.year * 10000 + dt.month * 100 + dt.day
        except ValueError:
            pass
        raise ValueError(f'Unsupported date format: {value}')
    result = normalize_date(value)
    print(f'Result: {result}')
    return result
