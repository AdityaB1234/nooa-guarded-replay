def cached_program(value):
    import re
    value = 'Invoice D-001\nSubtotal: $18.00\nTax: $2.00\nGrand Total: $20.00'
    labels = ['Amount Due', 'Balance Due', 'Grand Total', 'Total']
    found_label = None
    found_amount = None
    for label in labels:
        pattern = f'^{re.escape(label)}:?\\s*(?:USD|\\$)?\\s*([\\d,]+\\.\\d{{2}})'
        match = re.search(pattern, value, re.IGNORECASE | re.MULTILINE)
        if match:
            found_label = label
            found_amount = match.group(1)
            break
    print(f'Found label: {found_label}')
    print(f'Found amount: {found_amount}')
    if found_amount:
        amount_float = float(found_amount.replace(',', ''))
        cents = int(round(amount_float * 100))
        print(f'Cents: {cents}')
        return cents
    else:
        print('No valid label found')
        return 0
