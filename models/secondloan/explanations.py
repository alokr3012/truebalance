"""English and Hindi reasons from fixed templates: decision, main reason, next step."""
import re

DECISION = {
    'full': ('We can offer you Rs {a}, the amount you asked for, to repay in {t} {unit}.',
             'हम आपको आपकी माँगी गई राशि ₹{a} का ऑफ़र {t} महीने में चुकाने के लिए दे सकते हैं।'),
    'part': ('We can offer you Rs {a} to repay in {t} {unit}, which is less than the Rs {r} you asked for.',
             'अभी हम आपको {t} महीने में चुकाने के लिए ₹{a} का ऑफ़र दे सकते हैं, जो आपके माँगे ₹{r} से कम है।'),
    'none': ('We are not able to offer a new loan at this time.',
             'इस समय हम आपको नया लोन नहीं दे पा रहे हैं।'),
}
# reason code -> (why_en, why_hi, next_step key)
WHY = {
    'writeoff': ('Your record shows an earlier loan that was not repaid.',
                 'आपके रिकॉर्ड में पहले का एक लोन ऐसा दिखता है जो चुकाया नहीं गया।', 'support'),
    'serious_late': ('Your record shows a payment that was many days late.',
                     'आपके रिकॉर्ड में एक भुगतान कई दिन देर से हुआ दिखता है।', 'check_record'),
    'late': ('Some earlier payments were made after the due date.',
             'पहले के कुछ भुगतान तय तारीख के बाद हुए थे।', 'check_record'),
    'active': ('You still have a loan that is open.', 'आपका एक लोन अभी चल रहा है।', 'close_open'),
    'income': ('The monthly payment needs to stay comfortable for the income you told us.',
               'हर महीने की किस्त आपकी बताई गई आय के हिसाब से आरामदायक रहनी चाहिए।', 'income'),
    'short': ('You have repaid one loan with us so far, so we are keeping this offer small.',
              'आपने अब तक हमारा एक लोन चुकाया है, इसलिए हम यह ऑफ़र छोटा रख रहे हैं।', 'repay'),
    'step': ('We base this offer on the amount you last repaid and change limits in small steps.',
             'यह ऑफ़र आपकी पिछली चुकाई गई राशि पर आधारित है और हम सीमा छोटे कदमों में बदलते हैं।', 'repay'),
    'full': ('Your repayment record supports this amount.',
             'आपके भुगतान के रिकॉर्ड के आधार पर यह राशि ठीक बैठती है।', 'repay'),
    'risk': ('From your loan record, a new loan does not look safe for you right now.',
             'आपके लोन रिकॉर्ड के आधार पर अभी नया लोन सुरक्षित रूप से देना संभव नहीं है।', 'check_record'),
    'no_data': ('We do not have enough loan details to review this request.',
                'इस अनुरोध को जाँचने के लिए हमारे पास लोन की पूरी जानकारी नहीं है।', 'complete'),
}
NEXT = {
    'support': ('Please contact support to check this record and clear any amount still due, which may help a later request.',
                'कृपया सहायता टीम से यह रिकॉर्ड जाँचें और बाकी राशि चुकाएँ, इससे आगे के अनुरोध में मदद मिल सकती है।'),
    'check_record': ('Please ask our support team to check this record, as correcting any mistake could help a later request.',
                     'कृपया सहायता टीम से यह रिकॉर्ड जाँचने को कहें, क्योंकि कोई गलती सुधरने से आगे के अनुरोध में मदद मिल सकती है।'),
    'close_open': ('Pay your open loan on time and close it, then ask again for a higher limit.',
                   'चालू लोन की किस्तें समय पर भरकर उसे पूरा करें, फिर ज़्यादा सीमा के लिए दोबारा अनुरोध करें।'),
    'income': ('If your income has gone up, please update it, as this can help with a higher limit.',
               'अगर आपकी आय बढ़ी है तो उसे अपडेट करें, इससे ज़्यादा सीमा पाने में मदद मिल सकती है।'),
    'repay': ('Repay this loan by each due date to help your case for a higher limit next time.',
              'अगली बार ज़्यादा सीमा पाने के लिए इस लोन की हर किस्त तय तारीख तक भरें।'),
    'complete': ('Please check that your loan and income details are complete, then ask again.',
                 'कृपया जाँचें कि आपके लोन और आय की जानकारी पूरी है, फिर दोबारा अनुरोध करें।'),
}
BANNED = [r'\bguarantee', r'\bpromise', r'\bassured\b', r'\bwill\b', r'\bdefinitely\b', r'\bor else\b',
          r'\blegal action\b', r'\bpenalt', r'\bpolice\b', r'\bcourt\b', r'\bblacklist', r'\bseize',
          r'\bPD\b', r'\bEMI\b', r'\balgorithm', r'\bscore\b', r'\bprobability\b', r'\bunderwrit',
          r'गारंटी', r'वादा', r'पक्का', r'ज़रूर मिलेग', r'मिलेगी', r'मिलेगा', r'कानूनी', r'पुलिस',
          r'जुर्माना', r'एल्गोरिदम']


def explain(s, code, amount, tenure):
    kind = 'none' if amount <= 0 else 'full' if amount >= s['request'] else 'part'
    why_en, why_hi, step = WHY[code]
    values = {'a': int(amount), 'r': int(s['request']), 't': tenure, 'unit': 'month' if tenure == 1 else 'months'}
    return tuple(' '.join((DECISION[kind][i].format(**values), (why_en, why_hi)[i], NEXT[step][i]))
                 for i in (0, 1))


def sentences(text):
    return [p for p in re.split(r'(?<=[.!?।])\s+', text.strip()) if p]


def lint(text):
    """Problems with a reason string; an empty list means it passes."""
    if not text or not text.strip():
        return ['empty']
    problems = []
    if any(c in text for c in '\r\n"'):
        problems.append('newline or double quote')
    if len(sentences(text)) != 3:
        problems.append('not 3 sentences')
    return problems + ['banned wording: ' + p for p in BANNED if re.search(p, text, re.I)]
