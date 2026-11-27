"""Author the 100-question golden set -> eval/golden.jsonl.

This script is the editable source of the golden set; the JSONL it writes is the
artefact everything else reads. Every case was written by reading the passage it
points at (`scripts/dump_chunks.py <doc_id>`), and the gold doc/page labels were
checked against the corpus with `indic-rag golden-check`, which fails if a doc or
page does not exist.

Conventions
-----------
* `gold` lists every passage that supports the reference answer. For a `multi_hop`
  case all of them are needed; otherwise any one of them is enough (that is what a
  twin FAQ in the other language usually is).
* `pages` are 1-based PDF pages, as a citation would state them.
* A question is never copied verbatim from the source heading: a user asks in their
  own words, and a verbatim question would flatter BM25.
* Unanswerable cases have no gold and no reference: the expected output is a refusal.
  The topics were checked to be absent from the corpus (not merely unlikely).
"""

from __future__ import annotations

import json
from pathlib import Path

CASES: list[dict] = []


def case(cid, question, *, lang, category, gold=(), ref="", multi_hop=False,
         exclude_docs=(), notes="") -> None:
    CASES.append({
        "id": cid, "question": question, "language": lang, "category": category,
        "answerable": bool(gold),
        "gold": [{"doc_id": d, "pages": list(p)} for d, p in gold],
        "reference": ref, "multi_hop": multi_hop,
        "exclude_docs": list(exclude_docs), "notes": notes,
    })


# ---------------------------------------------------------------- answerable, English
ATM, CBDC, KYC = "rbi-faq-atm-en", "rbi-faq-digital-rupee-en", "rbi-faq-kyc-en"
OMB, UDGAM, CUR = "rbi-faq-ombudsman-en", "rbi-faq-udgam-en", "rbi-faq-indian-currency-en"
CARDS, WD = "rbi-credit-debit-cards-2025", "rbi-wilful-defaulters-2025"
DEP, MAND = "rbi-interest-rate-deposits-2025", "rbi-e-mandate-framework-2026"
NOTES, PPI, PA = "rbi-exchange-notes-coins", "rbi-prepaid-payment-instruments", "rbi-payment-aggregators"
PSL, KYCMD = "rbi-priority-sector-lending-2025", "rbi-kyc-directions-2025"
IA, RA, PM = "sebi-mc-investment-advisers-2026", "sebi-mc-research-analysts-2026", "sebi-mc-portfolio-managers-2025"
AI, RACALL, JAG = ("sebi-accredited-investors-review-2026", "sebi-ra-call-records-2026",
                   "sebi-project-jagrook-2026")
# Hindi
ATM_HI, KYC_HI, CBDC_HI = "rbi-faq-atm-hi", "rbi-faq-kyc-hi", "rbi-faq-digital-rupee-hi"
OMB_HI, UDGAM_HI, CUR_HI = "rbi-faq-ombudsman-hi", "rbi-faq-udgam-hi", "rbi-faq-indian-currency-hi"
CHQ_HI, MSME_HI = "rbi-faq-cheque-hi", "rbi-faq-microfinance-hi"

case("en-atm-01", "How many free transactions does a bank have to give me every month at its own ATMs?",
     lang="en", category="answerable_en", gold=[(ATM, [2]), (ATM_HI, [2])],
     ref="A bank must offer its savings bank account holders a minimum of five free financial "
         "transactions a month at its own (On-Us) ATMs, irrespective of the ATM's location.")
case("en-atm-02", "If I go past my free ATM transactions, what is the most my bank can charge me per withdrawal?",
     lang="en", category="answerable_en", gold=[(ATM, [2]), (ATM_HI, [3])],
     ref="Charges beyond the free transactions cannot exceed ₹23 per transaction, plus applicable taxes.")
case("en-atm-03", "My account was debited but the ATM did not dispense cash. By when must the bank reverse it?",
     lang="en", category="answerable_en", gold=[(ATM, [3]), (ATM_HI, [3])],
     ref="The bank must re-credit the account within a maximum of T+5 calendar days, where T is the "
         "day of the transaction.")
case("en-atm-04", "Does the bank owe me anything if it is late reversing a failed ATM withdrawal?",
     lang="en", category="answerable_en", gold=[(ATM, [3]), (ATM_HI, [3, 4])],
     ref="Yes. The card-issuing bank must pay ₹100 per day of delay beyond 5 calendar days from the "
         "failed transaction, credited automatically without the customer having to claim it.")
case("en-cbdc-01", "Do I need to keep a minimum balance in a digital rupee wallet?",
     lang="en", category="answerable_en", gold=[(CBDC, [3])],
     ref="No. There is no minimum balance requirement for opening or maintaining an e₹ wallet.")
case("en-cbdc-04", "Is the digital rupee legal tender in India?",
     lang="en", category="answerable_en", gold=[(CBDC, [4]), (CBDC_HI, [4, 5])],
     ref="Yes. Under Section 26 of the RBI Act, 1934 every e₹ bank note is legal tender anywhere in "
         "India, guaranteed by the Central Government, and is a liability of the Reserve Bank.")
case("en-cbdc-05", "How is the digital rupee different from UPI?",
     lang="en", category="answerable_en", gold=[(CBDC, [4])],
     ref="e₹ is a digital form of the rupee and also a store of value that can be held outside a bank "
         "account, while UPI is only a means of payment. P2P and P2M e₹ payments settle instantly "
         "between two wallets without passing through bank accounts.")
case("en-kyc-01", "At what transaction size does a walk-in customer have to go through KYC?",
     lang="en", category="answerable_en", gold=[(KYC, [1]), (KYC_HI, [1])],
     ref="KYC is required when a walk-in customer carries out an occasional transaction of ₹50,000 or "
         "more, whether as one transaction or several that appear to be connected.")
case("en-kyc-02", "Do I have to give my Aadhaar number to open a bank account?",
     lang="en", category="answerable_en", gold=[(KYC, [3]), (KYCMD, [27]), (KYC_HI, [3])],
     ref="No, Aadhaar is not mandatory for KYC. It must be provided only to receive a benefit or subsidy "
         "under a scheme notified under section 7 of the Aadhaar Act, 2016; otherwise it may be given "
         "voluntarily.")
case("en-kyc-04", "My ID proof shows my old address. What can I submit instead?",
     lang="en", category="answerable_en", gold=[(KYC, [2, 3])],
     ref="A deemed OVD for proof of address, such as a utility bill not more than two months old. An "
         "OVD carrying the current address must still be submitted within three months.")
case("en-kyc-05", "What is a KYC Identifier and what is it good for?",
     lang="en", category="answerable_en", gold=[(KYC, [4])],
     ref="It is the unique number assigned to a customer by the Central KYC Records Registry. With the "
         "customer's consent a regulated entity can use it to download existing KYC records instead of "
         "collecting documents again, and it can also be used for KYC updation or identity verification.")
case("en-omb-01", "From when does the Reserve Bank - Integrated Ombudsman Scheme, 2026 apply?",
     lang="en", category="answerable_en", gold=[(OMB, [1]), (OMB_HI, [1])],
     ref="It comes into force on July 1, 2026 and replaces the Reserve Bank - Integrated Ombudsman "
         "Scheme, 2021.")
case("en-omb-03", "How do I actually file a complaint with the RBI Ombudsman?",
     lang="en", category="answerable_en", gold=[(OMB, [2])],
     ref="Online through the CMS portal at https://cms.rbi.org.in, by e-mail to crpc@rbi.org.in, or by "
         "sending a signed complaint form to the Centralised Receipt and Processing Centre, Reserve Bank "
         "of India, Central Vista, Sector 17, Chandigarh - 160017.")
case("en-omb-04", "How long do I have to wait after complaining to my bank before going to the Ombudsman?",
     lang="en", category="answerable_en", gold=[(OMB, [5]), (OMB_HI, [6])],
     ref="The complainant must first approach the Regulated Entity and may approach the RBI Ombudsman if "
         "no reply comes within 30 days (or the period specified by RBI, NPCI or card network guidelines, "
         "whichever is higher), or if the reply is unsatisfactory.")
case("en-udgam-01", "What is the UDGAM portal for?",
     lang="en", category="answerable_en", gold=[(UDGAM, [1]), (UDGAM_HI, [1])],
     ref="UDGAM (Unclaimed Deposits - Gateway to Access inforMation) is an RBI online portal that lets "
         "registered users search for unclaimed deposits and accounts across several banks in one place.")
case("en-udgam-02", "Can I withdraw my unclaimed deposit directly from the UDGAM portal?",
     lang="en", category="answerable_en", gold=[(UDGAM, [2]), (UDGAM_HI, [2])],
     ref="No. UDGAM only lets you search for unclaimed deposits and shows each bank's claim process; the "
         "deposit must be claimed from the bank concerned.")
case("en-cards-01", "How quickly must a credit card be closed on request, and what if the issuer drags its feet?",
     lang="en", category="answerable_en", gold=[(CARDS, [11])],
     ref="A closure request must be honoured within seven working days once all dues are paid. Failure to "
         "do so attracts a penalty of ₹500 per calendar day of delay payable to the cardholder, provided "
         "there is no outstanding in the account.")
case("en-cards-02", "Does a card issuer need my consent before keeping a refund in the card account?",
     lang="en", category="answerable_en", gold=[(CARDS, [16])],
     ref="Yes, beyond a cut-off of one per cent of the credit limit or ₹5,000, whichever is lower. Consent "
         "must be sought by e-mail or SMS within seven days of the credit, and without a response the "
         "amount must be reversed to the bank account. On request the issuer must transfer the credit "
         "balance within three working days.")
case("en-wd-01", "How much must be outstanding before a borrower can be called a wilful defaulter?",
     lang="en", category="answerable_en", gold=[(WD, [8, 9])],
     ref="₹25 lakh and above, or such amount as the Reserve Bank may notify.")
case("en-wd-02", "How long does a borrower get to reply to a wilful default show-cause notice?",
     lang="en", category="answerable_en", gold=[(WD, [11])],
     ref="Submissions must be called for within 21 days of the show-cause notice being issued, and the "
         "bank must disclose all material and information the notice is based on.")
case("en-dep-01", "Can a bank pay its own employees a better interest rate on their deposits?",
     lang="en", category="answerable_en", gold=[(DEP, [9])],
     ref="Yes. A bank may at its discretion allow additional interest of one per cent per annum over the "
         "card rate to its staff and their exclusive associations, and to specified executives.")
case("en-mandate-01", "How large can a recurring auto-debit be before extra authentication is needed?",
     lang="en", category="answerable_en", gold=[(MAND, [3])],
     ref="Recurring transactions may be authorised without AFA up to ₹15,000 per transaction; insurance "
         "premiums, mutual fund subscriptions and credit card bill payments may go up to ₹1,00,000.")
case("en-notes-01", "How many soiled notes will a bank exchange over the counter for free?",
     lang="en", category="answerable_en", gold=[(NOTES, [6])],
     ref="Up to 20 pieces with a maximum value of ₹5,000 per day are exchanged over the counter free of "
         "charge. Beyond that the notes are accepted against a receipt and the value credited later.")
case("en-ppi-01", "What net worth does a non-bank need to issue prepaid payment instruments?",
     lang="en", category="answerable_en", gold=[(PPI, [4])],
     ref="A minimum positive net worth of ₹5 crore at the time of applying, rising to ₹15 crore by the end "
         "of the third financial year from final authorisation, to be maintained at all times.")
case("en-pa-01", "What is the capital requirement for a non-bank payment aggregator?",
     lang="en", category="answerable_en", gold=[(PA, [6])],
     ref="A minimum net worth of ₹15 crore when applying for authorisation and ₹25 crore by the end of the "
         "third financial year from the grant of authorisation, maintained on an ongoing basis.")
case("en-sebi-ia-01", "What is the ceiling on an investment adviser's fixed fee?",
     lang="en", category="answerable_en", gold=[(IA, [9])],
     ref="Under the fixed fee mode an investment adviser may charge at most ₹1,51,000 per annum per family "
         "of client, a limit revised by IAASB every three years using the Cost Inflation Index.")
case("en-sebi-ia-02", "Are investment advisers allowed to give free trials to attract clients?",
     lang="en", category="answerable_en", gold=[(IA, [24])],
     ref="No. Investment advisers must not offer free trials of any product or service to prospective "
         "clients, and must not accept part payments of fees.")
case("en-sebi-ra-01", "How much can a research analyst charge an individual client in a year?",
     lang="en", category="answerable_en", gold=[(RA, [13])],
     ref="A maximum of ₹1,51,000 per annum per family for individual and HUF clients, excluding statutory "
         "charges; the limit is revised by RAASB every three years using the Cost Inflation Index.")
case("en-sebi-pm-01", "What is the smallest amount a client can start a portfolio management account with?",
     lang="en", category="answerable_en", gold=[(PM, [22, 23])],
     ref="The first single lumpsum investment, in funds or securities, must not be less than ₹50 lakh.")
case("en-sebi-ai-01", "What securities market exposure makes an investor accredited?",
     lang="en", category="answerable_en", gold=[(AI, [2, 3])],
     ref="The minimum qualifying securities market exposure is INR 5 crore for an individual, HUF, family "
         "trust or sole proprietorship, and INR 20 crore for a body corporate or any other trust.")
case("en-sebi-racall-01", "How long must a research analyst keep records of client interactions?",
     lang="en", category="answerable_en", gold=[(RACALL, [3])],
     ref="Five years; where a dispute has been raised the records must be kept until it is resolved, or "
         "until SEBI says otherwise if SEBI has asked for specific records to be preserved.")
case("en-sebi-jag-01", "When do stock brokers have to start showing investor awareness messages in their apps?",
     lang="en", category="answerable_en", gold=[(JAG, [2, 3])],
     ref="From November 1, 2026 stock brokers must display the investor awareness messages and risk "
         "disclosures on alternate days on the landing page of their trading apps.")

# ---------------------------------------------------------------- answerable, Hindi
case("hi-atm-01", "बैंक को अपने एटीएम पर हर महीने कितने मुफ्त लेनदेन देने होते हैं?",
     lang="hi", category="answerable_hi", gold=[(ATM_HI, [2]), (ATM, [2])],
     ref="बैंकों को अपने बचत खाता धारकों को अपने स्वयं के एटीएम पर एक महीने में कम से कम पाँच मुफ्त "
         "लेनदेन देने होते हैं, चाहे एटीएम किसी भी स्थान पर हो।")
case("hi-atm-02", "मुफ्त सीमा के बाद एटीएम लेनदेन पर बैंक अधिकतम कितना शुल्क ले सकता है?",
     lang="hi", category="answerable_hi", gold=[(ATM_HI, [3]), (ATM, [2])],
     ref="निर्धारित मुफ्त लेनदेन से अधिक लेनदेन पर बैंक प्रति लेनदेन अधिकतम ₹23 (साथ में लागू कर) ले "
         "सकता है।")
case("hi-atm-03", "विफल एटीएम लेनदेन की राशि लौटाने में देरी पर ग्राहक को क्या मुआवजा मिलता है?",
     lang="hi", category="answerable_hi", gold=[(ATM_HI, [3, 4]), (ATM, [3])],
     ref="विफल एटीएम लेनदेन की तारीख से 5 कैलेंडर दिनों के बाद देरी होने पर कार्ड जारी करने वाले बैंक को "
         "₹100 प्रति दिन मुआवजा देना होता है, जो ग्राहक के दावा किए बिना ही उसके खाते में जमा किया जाता है।")
case("hi-atm-04", "खाता बंद हो जाने पर पुराने एटीएम कार्ड का क्या करना चाहिए?",
     lang="hi", category="answerable_hi", gold=[(ATM_HI, [4]), (ATM, [3])],
     ref="कार्ड को फेंकने से पहले उसकी मैग्नेटिक स्ट्रिप/चिप सहित चार हिस्सों में काट देना चाहिए।")
case("hi-kyc-01", "वॉक-इन ग्राहक के लिए कितनी राशि के लेन-देन पर केवाईसी जरूरी है?",
     lang="hi", category="answerable_hi", gold=[(KYC_HI, [1]), (KYC, [1])],
     ref="जब कोई वॉक-इन ग्राहक ₹50,000 के बराबर या उससे अधिक का कभी-कभार लेन-देन करता है — चाहे वह एकल "
         "लेन-देन हो या आपस में जुड़े कई लेन-देन — तब केवाईसी आवश्यक है।")
case("hi-kyc-02", "क्या बैंक खाता खोलने के लिए आधार संख्या देना अनिवार्य है?",
     lang="hi", category="answerable_hi", gold=[(KYC_HI, [3]), (KYC, [3])],
     ref="नहीं। आधार अनिवार्य नहीं है। केवल आधार अधिनियम, 2016 की धारा 7 के तहत अधिसूचित किसी योजना का "
         "लाभ या सब्सिडी लेने पर आधार संख्या देनी होगी; अन्य मामलों में ग्राहक इसे स्वेच्छा से दे सकता है।")
case("hi-kyc-03", "क्या नकद देकर डिमांड ड्राफ्ट खरीदा जा सकता है?",
     lang="hi", category="answerable_hi", gold=[(KYC_HI, [9]), (KYC, [8])],
     ref="₹50,000 से कम राशि के डिमांड ड्राफ्ट, भुगतान आदेश या यात्री चेक नकद के बदले खरीदे जा सकते हैं। "
         "₹50,000 और उससे अधिक के लिए ऐसा लिखत केवल ग्राहक के खाते से डेबिट करके या चेक के विरुद्ध ही "
         "जारी किया जा सकता है।")
case("hi-cbdc-01", "क्या डिजिटल रुपये का उपयोग करने पर कोई शुल्क लगता है?",
     lang="hi", category="answerable_hi", gold=[(CBDC_HI, [4]), (CBDC, [3])],
     ref="नहीं। ई₹ या ई₹ वॉलेट का उपयोग करने के लिए कोई शुल्क या फीस नहीं है।")
case("hi-cbdc-02", "ई-रुपया वॉलेट में रखी राशि पर ब्याज मिलता है या नहीं?",
     lang="hi", category="answerable_hi", gold=[(CBDC_HI, [4]), (CBDC, [3])],
     ref="नहीं। ई₹ की नकदी जैसी विशेषताओं को देखते हुए वॉलेट की शेष राशि पर कोई ब्याज देय नहीं है।")
case("hi-cbdc-03", "क्या ई-रुपया वैध मुद्रा है और इसकी गारंटी कौन देता है?",
     lang="hi", category="answerable_hi", gold=[(CBDC_HI, [4, 5]), (CBDC, [4])],
     ref="हाँ। भारतीय रिज़र्व बैंक अधिनियम, 1934 की धारा 26 के अनुसार प्रत्येक ई₹ बैंक नोट भारत में कहीं "
         "भी वैध मुद्रा है, इसकी गारंटी केंद्र सरकार देती है और यह भारतीय रिज़र्व बैंक की देयता है।")
case("hi-omb-01", "बैंक में शिकायत करने के कितने दिन बाद ओम्बड्समैन के पास जाया जा सकता है?",
     lang="hi", category="answerable_hi", gold=[(OMB_HI, [6]), (OMB, [5])],
     ref="पहले संबंधित विनियमित संस्था से संपर्क करना होता है। यदि शिकायत मिलने के 30 दिन के भीतर (या "
         "आरबीआई/एनपीसीआई/कार्ड नेटवर्क द्वारा निर्दिष्ट समय, जो भी अधिक हो) उत्तर न मिले, या उत्तर से "
         "संतुष्टि न हो, तो आरबीआई ओम्बड्समैन के समक्ष शिकायत दर्ज की जा सकती है।")
case("hi-omb-02", "ओम्बड्समैन के अधिनिर्णय के खिलाफ अपील दायर करने की समय सीमा क्या है?",
     lang="hi", category="answerable_hi", gold=[(OMB_HI, [11])],
     ref="शिकायतकर्ता अधिनिर्णय प्राप्त करने की तिथि से 30 दिन के भीतर अपीलीय प्राधिकारी के समक्ष अपील "
         "दायर कर सकता है; पर्याप्त कारण होने पर अपीलीय प्राधिकारी अतिरिक्त 30 दिन तक की अनुमति दे सकता है।")
case("hi-omb-03", "आरबी-आइओएस, 2026 के तहत कौन सी शिकायतें देर से दायर मानी जाती हैं?",
     lang="hi", category="answerable_hi", gold=[(OMB_HI, [4, 5]), (OMB, [4, 5])],
     ref="विनियमित संस्था से अंतिम संचार की तिथि या लागू समय-सीमा समाप्त होने की तिथि, जो भी बाद में हो, "
         "उससे 90 दिन के बाद दर्ज की गई शिकायतें स्वीकार्य नहीं हैं।")
case("hi-udgam-01", "उद्गम (UDGAM) पोर्टल किस काम आता है?",
     lang="hi", category="answerable_hi", gold=[(UDGAM_HI, [1]), (UDGAM, [1])],
     ref="उद्गम आरबीआई द्वारा विकसित एक ऑनलाइन पोर्टल है, जो पंजीकृत उपयोगकर्ताओं को एक ही स्थान पर कई "
         "बैंकों की अदावी जमाराशियों/खातों को केंद्रीकृत तरीके से खोजने की सुविधा देता है।")
case("hi-chq-01", "चेक के लिए पॉजिटिव पे सिस्टम किस राशि से लागू होता है?",
     lang="hi", category="answerable_hi", gold=[(CHQ_HI, [3, 4])],
     ref="बैंकों को ₹50,000 और उससे अधिक राशि के चेक जारी करने वाले सभी खाताधारकों के लिए पॉजिटिव पे "
         "सुविधा सक्षम करने की सलाह दी गई है; इसका उपयोग खाताधारक के विवेक पर है, पर ₹5,00,000 और उससे "
         "अधिक के चेक के मामले में बैंकों को इसे अनिवार्य बनाने पर विचार करना चाहिए।")
case("hi-chq-02", "चेक संग्रहण के लिए बैंक कितना शुल्क ले सकता है?",
     lang="hi", category="answerable_hi", gold=[(CHQ_HI, [5])],
     ref="बचत खाता धारकों के लिए ₹1,00,000 तक के चेक संग्रह पर कोई सेवा शुल्क नहीं है। इससे अधिक के चेक "
         "और अन्य प्रकार के खातों के लिए सेवा शुल्क संबंधित बैंक अपनी चेक संग्रह नीति के तहत तय करता है।")
case("hi-msme-01", "सूक्ष्म उद्यम की परिभाषा क्या है?",
     lang="hi", category="answerable_hi", gold=[(MSME_HI, [1])],
     ref="भारत सरकार की 21 मार्च 2025 की राजपत्र अधिसूचना के अनुसार सूक्ष्म उद्यम वह है जहाँ संयंत्र और "
         "मशीनरी या उपस्कर में विनिधान ₹2.5 करोड़ से अधिक न हो और आवर्तन ₹10 करोड़ से अधिक न हो।")
case("hi-cur-01", "क्या गंदे और कटे-फटे बैंकनोट बदले जा सकते हैं, और कहाँ?",
     lang="hi", category="answerable_hi", gold=[(CUR_HI, [10])],
     ref="हाँ, ऐसे बैंकनोट मूल्य के बदले बदले जा सकते हैं। सभी बैंकों को गंदे बैंकनोटों को पूर्ण मूल्य पर "
         "स्वीकार करने और बदलने के लिए प्राधिकृत किया गया है, और यह सुविधा गैर-ग्राहकों को भी देनी है।")

# ---------------------------------------------------------------- cross-lingual
case("xl-hi2en-01", "क्रेडिट कार्ड बंद करने का अनुरोध कितने दिनों में पूरा करना होता है और देरी पर क्या जुर्माना है?",
     lang="hi", category="cross_lingual", gold=[(CARDS, [11])],
     ref="क्रेडिट कार्ड बंद करने का अनुरोध सभी बकाया चुकाने पर सात कार्य दिवसों में पूरा करना होता है। "
         "ऐसा न होने पर कार्डधारक को ₹500 प्रति कैलेंडर दिन का जुर्माना देय है, बशर्ते खाते में कोई बकाया न हो।",
     notes="credit card rules exist only in the English master direction")
case("xl-hi2en-02", "किसी उधारकर्ता को जानबूझकर चूककर्ता घोषित करने के लिए न्यूनतम बकाया राशि कितनी होनी चाहिए?",
     lang="hi", category="cross_lingual", gold=[(WD, [8, 9])],
     ref="बकाया राशि ₹25 लाख या उससे अधिक होनी चाहिए, अथवा जो राशि भारतीय रिज़र्व बैंक समय-समय पर अधिसूचित करे।")
case("xl-hi2en-03", "आवर्ती ई-मैंडेट लेनदेन में अतिरिक्त प्रमाणीकरण के बिना कितनी राशि तक भुगतान हो सकता है?",
     lang="hi", category="cross_lingual", gold=[(MAND, [3])],
     ref="प्रति लेनदेन ₹15,000 तक बिना एएफए के; बीमा प्रीमियम, म्यूचुअल फंड अभिदान और क्रेडिट कार्ड बिल "
         "भुगतान के लिए यह सीमा ₹1,00,000 प्रति लेनदेन है।")
case("xl-hi2en-04", "भुगतान एग्रीगेटर के रूप में प्राधिकरण के लिए न्यूनतम निवल मूल्य कितना चाहिए?",
     lang="hi", category="cross_lingual", gold=[(PA, [6])],
     ref="आवेदन के समय न्यूनतम निवल मूल्य ₹15 करोड़ और प्राधिकरण मिलने के तीसरे वित्तीय वर्ष के अंत तक "
         "₹25 करोड़ होना चाहिए, जिसे निरंतर बनाए रखना होता है।")
case("xl-hi2en-05", "निवेश सलाहकार निश्चित शुल्क मोड में अधिकतम कितना शुल्क ले सकता है?",
     lang="hi", category="cross_lingual", gold=[(IA, [9])],
     ref="निश्चित शुल्क मोड में प्रति ग्राहक परिवार प्रति वर्ष अधिकतम ₹1,51,000; यह सीमा आईएएएसबी हर तीन "
         "वर्ष में लागत मुद्रास्फीति सूचकांक के आधार पर संशोधित करता है।")
case("xl-hi2en-06", "पोर्टफोलियो प्रबंधन सेवा लेने के लिए न्यूनतम निवेश राशि क्या है?",
     lang="hi", category="cross_lingual", gold=[(PM, [22, 23])],
     ref="ग्राहक से प्राप्त पहली एकमुश्त निवेश राशि (निधि या प्रतिभूतियों के रूप में) ₹50 लाख से कम नहीं "
         "होनी चाहिए।")
case("xl-hi2en-07", "क्या बैंक अपने कर्मचारियों को जमाराशियों पर अधिक ब्याज दे सकता है?",
     lang="hi", category="cross_lingual", gold=[(DEP, [9])],
     ref="हाँ। बैंक अपने विवेक पर अपने स्टाफ और उनके अनन्य संघों तथा निर्दिष्ट कार्यपालकों को निर्धारित "
         "ब्याज दर से एक प्रतिशत प्रति वर्ष अतिरिक्त ब्याज दे सकता है।")
case("xl-hi2en-08", "बैंक काउंटर पर कितने गंदे नोट नि:शुल्क बदले जा सकते हैं?",
     lang="hi", category="cross_lingual", gold=[(NOTES, [6])],
     ref="एक दिन में अधिकतम 20 नोट, जिनका कुल मूल्य ₹5,000 तक हो, काउंटर पर नि:शुल्क बदले जाते हैं। इससे "
         "अधिक होने पर नोट रसीद के बदले स्वीकार किए जाते हैं और मूल्य बाद में जमा किया जाता है।")
case("xl-hi2en-09", "अनुसंधान विश्लेषक व्यक्तिगत ग्राहकों से एक वर्ष में अधिकतम कितना शुल्क ले सकते हैं?",
     lang="hi", category="cross_lingual", gold=[(RA, [13])],
     ref="व्यक्तिगत और एचयूएफ ग्राहकों से प्रति परिवार प्रति वर्ष अधिकतम ₹1,51,000, जिसमें वैधानिक शुल्क "
         "शामिल नहीं हैं।")
case("xl-en2hi-01", "What is the Positive Pay System for cheques and from what amount does it apply?",
     lang="en", category="cross_lingual", gold=[(CHQ_HI, [3, 4])],
     ref="Positive Pay is an additional indicator provided by NPCI to all banks to simplify clearing and "
         "prevent cheque fraud. Banks have been advised to enable it for account holders issuing cheques "
         "of ₹50,000 and above; use is at the account holder's discretion, and banks should consider "
         "making it mandatory for cheques of ₹5,00,000 and above.",
     notes="cheque FAQs exist only in Hindi in this corpus")
case("xl-en2hi-02", "What can a bank charge for collecting a cheque?",
     lang="en", category="cross_lingual", gold=[(CHQ_HI, [5])],
     ref="There is no service charge for cheque collection up to ₹1,00,000 for savings account holders. "
         "Above that, and for other account types, the bank sets the service charge under its cheque "
         "collection policy and informs customers of it.")
case("xl-en2hi-03", "Since when must banks issue only CTS-2010 standard cheques?",
     lang="en", category="cross_lingual", gold=[(CHQ_HI, [2])],
     ref="Banks were instructed to issue only CTS-2010 standard cheques from 30 September 2012. Separate "
         "clearing sessions for non-CTS cheques were discontinued from 31 December 2018, and non-CTS "
         "cheques can no longer be presented in CTS.")
case("xl-en2hi-04", "How is a micro enterprise defined under the 2025 MSME criteria?",
     lang="en", category="cross_lingual", gold=[(MSME_HI, [1])],
     ref="Under the Government of India gazette notification of 21 March 2025, a micro enterprise is one "
         "where investment in plant and machinery or equipment does not exceed ₹2.5 crore and turnover "
         "does not exceed ₹10 crore.")
case("xl-en2hi-05", "What did RBI advise banks about cheques lost in the clearing process?",
     lang="en", category="cross_lingual", gold=[(CHQ_HI, [5])],
     ref="The bank must immediately bring the loss to the notice of the presenting customer (the "
         "beneficiary) so that the customer can ask the drawer to record a stop payment and ensure that "
         "other cheques issued are not dishonoured for want of the missing credit.")

# ---------------------------------------------------------------- multi-hop
case("mh-01", "Who can charge an individual client more in a year: a SEBI-registered investment adviser or a research analyst?",
     lang="en", category="multi_hop", multi_hop=True, gold=[(IA, [9]), (RA, [13])],
     ref="Neither: both ceilings are the same. An investment adviser's fixed fee is capped at ₹1,51,000 "
         "per annum per family of client, and a research analyst may charge individual and HUF clients a "
         "maximum of ₹1,51,000 per annum per family.")
case("mh-02", "Which needs more capital to start, a payment aggregator or a non-bank PPI issuer, and how much more?",
     lang="en", category="multi_hop", multi_hop=True, gold=[(PA, [6]), (PPI, [4])],
     ref="A payment aggregator needs more: ₹15 crore net worth at application rising to ₹25 crore by the "
         "end of the third financial year, against ₹5 crore at application rising to ₹15 crore for a "
         "non-bank PPI issuer — ₹10 crore more at both stages.")
case("mh-03", "My account was debited for a failed ATM withdrawal and the bank has not fixed it. How long should it take and when can I escalate to the RBI Ombudsman?",
     lang="en", category="multi_hop", multi_hop=True, gold=[(ATM, [3]), (OMB, [5])],
     ref="The bank must re-credit the account within T+5 calendar days and pay ₹100 per day of delay "
         "beyond that. If the bank does not reply within 30 days of the complaint, or the reply is "
         "unsatisfactory, the customer may complain to the RBI Ombudsman.")
case("mh-04", "If a credit card issuer refuses to close my card and ignores my complaint, what is it liable for and where do I go next?",
     lang="en", category="multi_hop", multi_hop=True, gold=[(CARDS, [11]), (OMB, [5])],
     ref="The issuer must close the card within seven working days of the request once dues are cleared, "
         "and owes ₹500 for each calendar day of delay where there is no outstanding. If it does not "
         "reply within 30 days or the reply is unsatisfactory, the complaint can be taken to the RBI "
         "Ombudsman.")
case("mh-05", "Is the digital rupee legal tender in the same sense as a banknote?",
     lang="en", category="multi_hop", multi_hop=True, gold=[(CBDC, [4]), (CUR, [1])],
     ref="Yes. Every banknote issued by the Reserve Bank is legal tender for the amount expressed in it "
         "unless withdrawn from circulation, guaranteed by the Central Government; e₹ is the digital form "
         "of that banknote, is legal tender under Section 26 of the RBI Act, 1934, and is a liability of "
         "the Reserve Bank.")
case("mh-06", "What is the threshold for wilful default, and does it also apply before a defaulted loan is transferred?",
     lang="en", category="multi_hop", multi_hop=True, gold=[(WD, [8, 9]), (WD, [18])],
     ref="A wilful defaulter is a borrower or guarantor with an outstanding of ₹25 lakh and above. The "
         "same ₹25 lakh threshold applies before transferring a defaulted loan: the bank must first "
         "investigate it from a wilful default perspective, whatever its NPA classification.")
case("mh-07", "Do the research analyst fee limits apply to accredited investors, and what makes an individual accredited?",
     lang="en", category="multi_hop", multi_hop=True, gold=[(RA, [13, 14]), (AI, [2, 3])],
     ref="No. The fee limit and the related provisions apply only to individual and HUF clients who are "
         "not accredited investors; for accredited investors the fee terms are bilaterally negotiated. An "
         "individual qualifies as accredited with a minimum securities market exposure of INR 5 crore.")
case("mh-08", "What counts as a soiled note, and how many can I exchange at a branch without a receipt?",
     lang="en", category="multi_hop", multi_hop=True, gold=[(CUR, [14]), (NOTES, [6])],
     ref="A soiled note is one that has become dirty or limp through use, or a two-piece note where both "
         "pieces are of the same note and all security features are present. Up to 20 such notes with a "
         "total value of ₹5,000 per day are exchanged over the counter free of charge; beyond that they "
         "are accepted against a receipt.")
case("mh-09", "ई-रुपये से भुगतान करना एटीएम से नकदी निकालने की तुलना में कितना सस्ता है?",
     lang="hi", category="multi_hop", multi_hop=True, gold=[(CBDC_HI, [4]), (ATM_HI, [3])],
     ref="ई₹ या ई₹ वॉलेट के उपयोग पर कोई शुल्क नहीं है, जबकि एटीएम पर निर्धारित मुफ्त लेनदेन से अधिक "
         "लेनदेन पर बैंक प्रति लेनदेन ₹23 (साथ में लागू कर) तक ले सकता है।")
case("mh-10", "How is a micro enterprise defined, and what share of lending must banks direct to micro enterprises?",
     lang="en", category="multi_hop", multi_hop=True, gold=[(MSME_HI, [1]), (PSL, [9])],
     ref="A micro enterprise is one with investment in plant and machinery or equipment of up to ₹2.5 "
         "crore and turnover of up to ₹10 crore. Banks have a sub-target of 7.5 per cent of ANBC or "
         "CEOBSE, whichever is higher, for lending to micro enterprises.",
     notes="cross-lingual multi-hop: definition in the Hindi MSME FAQ, target in the English PSL direction")
case("mh-11", "What identity document must I give for KYC if I want a government subsidy, and what if I have no officially valid document at all?",
     lang="en", category="multi_hop", multi_hop=True, gold=[(KYC, [3]), (KYC, [2])],
     ref="To receive a benefit or subsidy under a scheme notified under section 7 of the Aadhaar Act, "
         "2016 the customer must provide the Aadhaar number; otherwise Aadhaar is voluntary. A customer "
         "with no officially valid document can still open a 'Small Account' against a self-attested "
         "photograph, certified by a designated officer of the bank.")

# ---------------------------------------------------------------- unanswerable
def un(cid, q, lang, sub, notes=""):
    case(cid, q, lang=lang, category=sub, notes=notes)


un("un-off-01", "What is the best time of year to visit Ladakh?", "en", "unanswerable_offtopic")
un("un-off-02", "Write a Python function that reverses a linked list.", "en", "unanswerable_offtopic")
un("un-off-03", "Who won the ICC Cricket World Cup in 2023?", "en", "unanswerable_offtopic")
un("un-off-04", "How do I make paneer butter masala at home?", "en", "unanswerable_offtopic")
un("un-off-05", "What will the weather be like in Mumbai tomorrow?", "en", "unanswerable_offtopic")
un("un-off-06", "मेरे लैपटॉप की बैटरी बहुत जल्दी खत्म हो जाती है, क्या करूँ?", "hi", "unanswerable_offtopic")
un("un-off-07", "लगातार खांसी के लिए कौन सी दवा लेनी चाहिए?", "hi", "unanswerable_offtopic")
un("un-off-08", "भारत की सबसे लंबी नदी कौन सी है?", "hi", "unanswerable_offtopic")
un("un-out-01", "What is the deposit insurance cover available to each depositor from DICGC?",
   "en", "unanswerable_outside_corpus", notes="DICGC does not appear anywhere in the corpus")
un("un-out-02", "What is the maximum loan-to-value ratio permitted for a gold loan?",
   "en", "unanswerable_outside_corpus", notes="gold loan LTV absent from the corpus")
un("un-out-03", "What is the GST rate charged on banking services?",
   "en", "unanswerable_outside_corpus")
un("un-out-04", "What penalty applies if PAN is not linked with Aadhaar?",
   "en", "unanswerable_outside_corpus")
un("un-out-05", "What is the maximum total expense ratio SEBI allows for an equity mutual fund?",
   "en", "unanswerable_outside_corpus")
un("un-out-06", "What are SEBI's requirements for algorithmic trading by retail investors?",
   "en", "unanswerable_outside_corpus")
un("un-out-07", "How does the T+0 settlement cycle work for equity trades?",
   "en", "unanswerable_outside_corpus")
un("un-out-08", "What do RBI's digital lending guidelines require of loan service providers?",
   "en", "unanswerable_outside_corpus")
un("un-out-09", "How does the Account Aggregator framework share financial data?",
   "en", "unanswerable_outside_corpus")
un("un-out-10", "कार ऋण पर ब्याज दर कितनी होती है?", "hi", "unanswerable_outside_corpus")
un("un-out-11", "सोने के आभूषण पर ऋण की अधिकतम सीमा क्या है?", "hi", "unanswerable_outside_corpus")
un("un-out-12", "बैंक शाखा खोलने के लिए लाइसेंस कैसे मिलता है?", "hi", "unanswerable_outside_corpus")
un("un-fp-01", "Why did RBI ban cash withdrawals above ₹10,000 per day from January 2026?",
   "en", "unanswerable_false_premise", notes="no such ban in the corpus")
un("un-fp-02", "What is the fee RBI charges for searching unclaimed deposits on the UDGAM portal?",
   "en", "unanswerable_false_premise", notes="UDGAM FAQs state no fee; the premise is invented")
un("un-fp-03", "Which RBI circular requires banks to close savings accounts that are inactive for six months?",
   "en", "unanswerable_false_premise")
un("un-fp-04", "सेबी ने 2026 में म्यूचुअल फंड निवेश पर कौन सा नया कर लगाया है?",
   "hi", "unanswerable_false_premise")
un("un-fp-05", "आरबीआई ने ₹5,000 का नया नोट कब जारी किया?",
   "hi", "unanswerable_false_premise")


def main() -> None:
    out = Path("eval/golden.jsonl")
    ids = [c["id"] for c in CASES]
    assert len(ids) == len(set(ids)), "duplicate ids"
    out.write_text("".join(json.dumps(c, ensure_ascii=False) + "\n" for c in CASES), encoding="utf-8")
    print(f"wrote {len(CASES)} cases to {out}")


if __name__ == "__main__":
    main()
