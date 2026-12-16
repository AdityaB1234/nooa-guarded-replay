def cached_program(invoices):
    total = sum((invoice['amount_cents'] for invoice in invoices if invoice['paid']))
    print(f'Total paid: {total} cents')
    return total
