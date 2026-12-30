#!/usr/bin/env python3
"""check_output.py INPUT.jsonl OFFERS.csv: columns, ids, order, amounts and reason text."""
import csv
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
from run import HEADER, parse  # noqa: E402
from models.secondloan.explanations import lint  # noqa: E402
from models.secondloan.risk_model import summarise  # noqa: E402


def problems(input_path, output_path):
    with open(input_path, 'rb') as f:
        cases = [parse(line, n) for n, line in enumerate(f, 1) if line.strip()]
    with open(output_path, encoding='utf-8', newline='') as f:
        reader = csv.DictReader(f)
        rows = list(reader)
    if reader.fieldnames != HEADER:
        return ['header is %s' % reader.fieldnames]
    if [r['case_id'] for r in rows] != [case_id for case_id, _ in cases]:
        return ['case ids or their order differ from the input']
    found = []
    for row, (case_id, record) in zip(rows, cases):
        amount, tenure = row['offer_amount'], row['offer_tenure_months']
        if not (amount.isdigit() and tenure.isdigit()):
            found.append('%s: amount and tenure must be whole numbers' % case_id)
        elif int(amount) > summarise(record)['request'] or (int(amount) == 0) != (int(tenure) == 0):
            found.append('%s: offer above request, or decline not written as 0,0' % case_id)
        for column in ('reason_en', 'reason_hi'):
            found += ['%s %s: %s' % (case_id, column, p) for p in lint(row[column])]
    return found


if __name__ == '__main__':
    errors = problems(sys.argv[1], sys.argv[2])
    if errors:
        sys.exit('\n'.join(errors))
    print('output ok')
