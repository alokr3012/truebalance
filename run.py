#!/usr/bin/env python3
"""PS-03 The Second Loan.

    python run.py --input borrowers.jsonl --output offers.csv

One output row per non-blank input line, in input order. A line that is not a JSON object with a
usable case_id is reported on stderr and written as a decline with case_id invalid-line-N.
A record with missing or odd fields is declined with a "not enough details" reason.
"""
import argparse
import csv
import json
import os
import sys

from models.secondloan.explanations import explain
from models.secondloan.policies import POLICIES, offer_tenure
from models.secondloan.risk_model import Model, summarise

MODEL_PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), 'models', 'model.json')
HEADER = ['case_id', 'offer_amount', 'offer_tenure_months', 'reason_en', 'reason_hi']


def decide(borrower, model):
    s = summarise(borrower)
    amount, code = POLICIES[model.data['default_policy']](s, model)
    tenure = offer_tenure(s, amount, model) if amount > 0 else 0
    reason_en, reason_hi = explain(s, code, amount, tenure)
    return int(amount), tenure, reason_en, reason_hi


def parse(line, number):
    """Return (case_id, record). `line` is raw bytes."""
    try:
        record = json.loads(line.decode('utf-8-sig'))
        case_id = record['case_id']
        if isinstance(case_id, bool) or not isinstance(case_id, (str, int)) or not str(case_id).strip():
            raise ValueError('case_id must be a non-empty string')
        case_id = str(case_id)
        case_id.encode('utf-8')  # rejects lone surrogates, which could not be written out
    except (ValueError, KeyError, TypeError, RecursionError) as error:
        print('line %d: %s: %s' % (number, type(error).__name__, error), file=sys.stderr)
        return 'invalid-line-%d' % number, {}
    return case_id, record


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--input', required=True)
    ap.add_argument('--output', required=True)
    args = ap.parse_args()
    model = Model.load(MODEL_PATH)
    with open(args.input, 'rb') as source, open(args.output, 'w', newline='', encoding='utf-8') as out:
        writer = csv.writer(out, lineterminator='\n')
        writer.writerow(HEADER)
        for number, line in enumerate(source, 1):
            if line.strip():
                case_id, record = parse(line, number)
                writer.writerow([case_id, *decide(record, model)])


if __name__ == '__main__':
    main()
