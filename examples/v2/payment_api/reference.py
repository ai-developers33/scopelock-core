def price(amount, fee=5):
    return amount + fee


def quote(amount):
    return price(amount)


def receipt(amount):
    return amount
