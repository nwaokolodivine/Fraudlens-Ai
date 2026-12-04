
import re


def is_transaction_timestamp(line):
    """
    Check whether a line represents an OPay transaction timestamp.
    Example: 02 Nov 2026 17:28:20
    """

    pattern = (
        r"^\d{2} [A-Za-z]{3} \d{4} "
        r"\d{2}:\d{2}:\d{2}$"
    )

    return bool(re.match(pattern, line.strip()))

def group_transaction_lines(page_text):
    transactions = []
    current_transaction = []

    header_lines = {
        "Trans. Time",
        "Value Date",
        "Description",
        "Debit(₦)",
        "Credit(₦)",
        "Balance After(₦)",
        "Channel",
        "Transaction Reference"
    }

    for line in page_text.splitlines():
        line = line.strip()

        if not line:
            continue

        # Ignore repeated table headings
        if line in header_lines:
            continue

        if is_transaction_timestamp(line):
            if current_transaction:
                transactions.append(current_transaction)

            current_transaction = [line]

        elif current_transaction:
            current_transaction.append(line)

    if current_transaction:
        transactions.append(current_transaction)

    return transactions
def parse_transaction_group(transaction_lines):

    if len(transaction_lines) < 8:
        return None

    transaction = {
        "transaction_time": transaction_lines[0],
        "value_date": transaction_lines[1],
        "description": " ".join(transaction_lines[2:-5]),
        "debit": transaction_lines[-5],
        "credit": transaction_lines[-4],
        "balance_after": transaction_lines[-3],
        "channel": transaction_lines[-2],
        "transaction_reference": transaction_lines[-1]
    }

    return transaction
def identify_account_section(pages):
    """
    Identify which account section each transaction belongs to.
    """

    account_sections = []
    current_account = None

    for page in pages:
        for line in page["text"].splitlines():

            line = line.strip()

            if line == "Wallet Account":
                current_account = "Wallet Account"

            elif line == "Savings Account":
                current_account = "Savings Account"

            elif is_transaction_timestamp(line):
                account_sections.append(current_account)

    return account_sections