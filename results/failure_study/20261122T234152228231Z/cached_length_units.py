def cached_program(value):
    total_mm = 0
    for record in value:
        amount = float(record['amount'])
        unit = record['unit']
        if unit == 'mm':
            total_mm += int(amount)
        elif unit == 'cm':
            total_mm += int(amount * 10)
        elif unit == 'm':
            total_mm += int(amount * 1000)
    print(f'Total: {total_mm} mm')
    return total_mm
