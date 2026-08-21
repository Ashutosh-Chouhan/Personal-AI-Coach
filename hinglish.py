"""Make Hinglish *sound* like Hinglish.

The problem this solves: a Hinglish sentence written in Roman script — "ye
concept thoda mushkil hai" — handed to an English voice gets read with English
letter-to-sound rules. You hear an American or British speaker guessing at Hindi
spelling. Even the Indian-English voices only soften it; the vowels stay wrong.

The fix is not a different engine. It is to give the engine script it can
actually pronounce:

    display  (what the student reads)   "RAG me embeddings store hote hain"
    spoken   (what the voice receives)  "RAG में embeddings स्टोर होते हैं"

A Hindi voice reads Devanagari with native phonetics and still handles the Latin
English words, because these voices are trained on code-mixed speech. So Hindi
words get transliterated and English words are deliberately left alone.

Only the *speech* path is converted. Nothing on screen changes — the student
still reads Roman Hinglish, which is what they typed and what they expect.

Two deliberate limits:

`LEXICON` is a fixed word list, not a general transliterator. Words it does not
know stay in Latin. That is the safe direction to fail: an unknown Hindi word
sounds slightly English, whereas a general transliterator that guesses wrong
turns "database" into something unintelligible. `rule_transliterate` exists for
the greedy version and is off by default — `voice_lab.py` can A/B it.

Ambiguous words are excluded on purpose. "to", "do", "is", "us", "main" and "hi"
are all common English words *and* common Hindi words, and this text is mixed by
definition, so there is no context-free right answer. They stay Latin.
"""

from __future__ import annotations

import re

# --------------------------------------------------------------------------
# Words that must never be transliterated
# --------------------------------------------------------------------------

# Technical vocabulary the coach uses constantly. Even if a rule-based pass
# could render these in Devanagari, it should not: the student needs to hear
# the English term they will be asked about in an interview.
TECH_TERMS = frozenset(
    """
    rag llm ai ml nlp api sdk cli ui ux gui http https json yaml xml csv sql
    embedding embeddings vector vectors database databases index indexing
    chunk chunks chunking retrieval generation transformer transformers
    attention token tokens tokenizer prompt prompts context window
    python java javascript typescript html css node react streamlit flask
    django fastapi pandas numpy sklearn pytorch tensorflow keras
    model models training inference dataset epoch batch gradient descent
    loss accuracy precision recall overfitting underfitting regression
    classification clustering neural network layer layers
    function functions class classes method methods variable loop array
    list dict tuple string integer boolean recursion algorithm complexity
    git github commit branch merge repository docker kubernetes cloud aws
    server client backend frontend endpoint request response cache memory
    thread process async await debug debugging exception error log logging
    interview resume project quiz score feedback
    chroma ollama whisper fastembed sqlite
    """.split()
)

# Read letter by letter, not as a word. A Hindi voice otherwise tries to
# pronounce "SQL" as a syllable.
ACRONYMS = frozenset(
    """
    llm api sdk cli ui ux gui http https json yaml xml csv sql ast tts stt
    cpu gpu ram vram pdf url id io os np pd ml ai nlp cnn rnn lstm gan
    mcp rest crud jwt ssh ftp ide vs orm etl kpi faq
    """.split()
)

# --------------------------------------------------------------------------
# Roman Hinglish -> Devanagari
# --------------------------------------------------------------------------

def _pairs(raw: str) -> dict[str, str]:
    """Parse the compact "roman=देवनागरी" blocks below into a dict."""
    out: dict[str, str] = {}
    for item in raw.split():
        roman, _, deva = item.partition("=")
        if deva:
            out[roman] = deva
    return out


LEXICON: dict[str, str] = _pairs(
    # question words
    """
    kya=क्या kyu=क्यों kyun=क्यों kyon=क्यों kyunki=क्योंकि kyonki=क्योंकि
    kaise=कैसे kaisa=कैसा kaisi=कैसी kaun=कौन kahan=कहाँ kaha=कहाँ kab=कब
    kitna=कितना kitne=कितने kitni=कितनी kaunsa=कौनसा kaunsi=कौनसी konsa=कौनसा
    kis=किस kisne=किसने kisko=किसको kiska=किसका kiski=किसकी jis=जिस jo=जो
    """
    # to be
    """
    hai=है hain=हैं ho=हो hoon=हूँ hun=हूँ hoga=होगा hogi=होगी honge=होंगे
    hota=होता hoti=होती hote=होते hona=होना tha=था thi=थी the=थे
    """
    # negation and limiters
    """
    nahi=नहीं nahin=नहीं nhi=नहीं na=ना mat=मत bina=बिना sirf=सिर्फ़ bas=बस
    kam=कम zyada=ज़्यादा jyada=ज़्यादा thoda=थोड़ा thodi=थोड़ी thode=थोड़े
    bahut=बहुत bohot=बहुत kaafi=काफ़ी kafi=काफ़ी
    """
    # pronouns and possessives
    """
    maine=मैंने mujhe=मुझे mujhko=मुझको mera=मेरा meri=मेरी mere=मेरे
    hum=हम humein=हमें hamara=हमारा hamari=हमारी hamare=हमारे
    tum=तुम tumhe=तुम्हें tumhara=तुम्हारा tumhari=तुम्हारी
    aap=आप aapka=आपका aapki=आपकी aapko=आपको
    apna=अपना apni=अपनी apne=अपने tera=तेरा tere=तेरे teri=तेरी
    ye=ये yeh=यह wo=वो woh=वह unko=उनको inko=इनको uska=उसका iska=इसका
    unka=उनका inka=इनका usko=उसको isko=इसको usme=उसमें isme=इसमें
    yahan=यहाँ wahan=वहाँ jahan=जहाँ usne=उसने unhone=उन्होंने
    """
    # connectives and discourse markers
    """
    aur=और lekin=लेकिन par=पर phir=फिर fir=फिर agar=अगर warna=वरना
    matlab=मतलब yaani=यानी bilkul=बिल्कुल jaise=जैसे waise=वैसे taki=ताकि
    isliye=इसलिए ya=या toh=तो shayad=शायद zaroor=ज़रूर balki=बल्कि
    """
    # judgements
    """
    accha=अच्छा acha=अच्छा achha=अच्छा achhi=अच्छी achhe=अच्छे
    theek=ठीक thik=ठीक badhiya=बढ़िया galat=ग़लत sahi=सही sach=सच
    mushkil=मुश्किल aasan=आसान asaan=आसान
    """
    # verbs of teaching and talking
    """
    samajh=समझ samjha=समझा samjhi=समझी samjho=समझो samjhao=समझाओ
    samajhna=समझना samajhte=समझते batao=बताओ bata=बता bataya=बताया
    bolo=बोलो bola=बोला bolna=बोलना bolta=बोलता bolte=बोलते
    suno=सुनो sunna=सुनना suna=सुना dekho=देखो dekha=देखा dekhna=देखना
    dekhte=देखते karo=करो kiya=किया karna=करना karte=करते karta=करता
    karti=करती karenge=करेंगे karega=करेगा karegi=करेगी karke=करके kar=कर
    padho=पढ़ो padhna=पढ़ना padhao=पढ़ाओ likho=लिखो likhna=लिखना
    seekh=सीख seekhna=सीखना sikho=सीखो yaad=याद bhool=भूल
    socho=सोचो socha=सोचा sochna=सोचना pata=पता maloom=मालूम
    jaanta=जानता jaanti=जानती jante=जानते puchna=पूछना pucho=पूछो
    """
    # auxiliaries and motion
    """
    raha=रहा rahi=रही rahe=रहे diya=दिया liya=लिया gaya=गया gayi=गई
    gaye=गए dena=देना lena=लेना chahiye=चाहिए chahta=चाहता chahti=चाहती
    chahte=चाहते sakta=सकता sakte=सकते sakti=सकती milta=मिलता
    milega=मिलेगा milegi=मिलेगी lagta=लगता lagti=लगती lagega=लगेगा
    jayega=जाएगा jayegi=जाएगी jaunga=जाऊँगा jaana=जाना aana=आना
    aaya=आया aayi=आई aage=आगे peeche=पीछे chalo=चलो chalta=चलता
    banata=बनाता banaya=बनाया banaye=बनाए banate=बनाते
    """
    # time
    """
    abhi=अभी baad=बाद pehle=पहले pehla=पहला jaldi=जल्दी dhire=धीरे
    aaj=आज ab=अब tab=तब jab=जब roz=रोज़ hamesha=हमेशा kabhi=कभी
    """
    # quantity and scope
    """
    ek=एक teen=तीन paanch=पाँच sab=सब sabhi=सभी kuch=कुछ kuchh=कुछ
    koi=कोई har=हर dono=दोनों poora=पूरा pura=पूरा aadha=आधा
    wapas=वापस shuru=शुरू khatam=ख़त्म itna=इतना itni=इतनी utna=उतना
    khud=ख़ुद
    """
    # nouns the coach actually uses
    """
    sawal=सवाल jawab=जवाब uttar=उत्तर udaharan=उदाहरण prakriya=प्रक्रिया
    kaam=काम cheez=चीज़ cheezein=चीज़ें baat=बात baatein=बातें tarah=तरह
    tareeka=तरीक़ा tarike=तरीक़े madad=मदद koshish=कोशिश dhyan=ध्यान
    zaroori=ज़रूरी jaruri=ज़रूरी zarurat=ज़रूरत faayda=फ़ायदा
    farak=फ़र्क़ antar=अंतर kaaran=कारण wajah=वजह natija=नतीजा
    hissa=हिस्सा dikkat=दिक्कत galti=ग़लती upay=उपाय
    """
    # particles and postpositions
    """
    ka=का ki=की ke=के se=से ko=को bhi=भी tak=तक liye=लिए me=में mein=में
    """
    # address and interjections
    """
    bhai=भाई bhaiya=भैया yaar=यार arre=अरे ji=जी haan=हाँ han=हाँ
    """
    # the wala family
    """
    wala=वाला wali=वाली waale=वाले wale=वाले
    """
    # relative pronouns
    """
    jisme=जिसमें jinme=जिनमें jisse=जिससे jiska=जिसका jiski=जिसकी
    jinka=जिनका jinke=जिनके jisko=जिसको jinhone=जिन्होंने
    """
    # more everyday verbs, harvested from what the model actually writes
    """
    todte=तोड़ते todna=तोड़ना todo=तोड़ो banao=बनाओ banana=बनाना
    rakho=रखो rakhna=रखना dete=देते lete=लेते chalte=चलते
    dalna=डालना dalo=डालो nikalna=निकालना nikalo=निकालो
    jodna=जोड़ना jodo=जोड़ो badalna=बदलना badlo=बदलो
    kehte=कहते kehna=कहना kehta=कहता kaha=कहा sunte=सुनते
    dhoondho=ढूँढो dhoondhna=ढूँढना kholo=खोलो khol=खोल
    mano=मानो maana=माना paye=पाए paya=पाया miljata=मिल जाता
    """
    # a few more nouns and adverbs
    """
    baar=बार dobara=दोबारा jagah=जगह cheezon=चीज़ों logon=लोगों
    log=लोग aadmi=आदमी tarike=तरीक़े shuruat=शुरुआत ant=अंत
    matra=मात्रा sankhya=संख्या sthiti=स्थिति kshetra=क्षेत्र
    waghera=वग़ैरह lagbhag=लगभग takreeban=तक़रीबन
    """
    # size, position and the bana- family
    """
    bana=बना bane=बने bani=बनी banake=बनाके lagao=लगाओ lagana=लगाना
    hatao=हटाओ chhota=छोटा chhoti=छोटी bada=बड़ा badi=बड़ी
    naya=नया nayi=नई purana=पुराना alag=अलग saath=साथ
    upar=ऊपर neeche=नीचे andar=अंदर bahar=बाहर beech=बीच
    """
    # spelling variants and words the model actually produced in real answers
    """
    tarika=तरीक़ा tariqa=तरीक़ा jaankari=जानकारी jankari=जानकारी
    padta=पड़ता padti=पड़ती padte=पड़ते hisse=हिस्से hisson=हिस्सों
    nikaalna=निकालना nikalna=निकालना milti=मिलती milte=मिलते
    jata=जाता jati=जाती jate=जाते karni=करनी
    samjhna=समझना yakeen=यक़ीन waqt=वक़्त
    dikhaya=दिखाया dikhata=दिखाता dikhti=दिखती rakhta=रखता
    lagte=लगते
    """
)

# Consonant and vowel clusters for the greedy fallback. Order matters: longest
# match first, so "chh" beats "ch" beats "c".
_ONSETS: list[tuple[str, str]] = [
    ("chh", "छ"), ("shr", "श्र"), ("gya", "ज्ञ"),
    ("kh", "ख"), ("gh", "घ"), ("ch", "च"), ("jh", "झ"), ("th", "थ"),
    ("dh", "ध"), ("ph", "फ"), ("bh", "भ"), ("sh", "श"), ("ng", "ंग"),
    ("k", "क"), ("q", "क़"), ("g", "ग"), ("j", "ज"), ("z", "ज़"),
    ("t", "त"), ("d", "द"), ("n", "न"), ("p", "प"), ("f", "फ़"),
    ("b", "ब"), ("m", "म"), ("y", "य"), ("r", "र"), ("l", "ल"),
    ("v", "व"), ("w", "व"), ("s", "स"), ("h", "ह"), ("c", "क"),
    ("x", "क्स"),
]

# (roman, standalone form, matra)
_VOWELS: list[tuple[str, str, str]] = [
    ("aa", "आ", "ा"), ("ai", "ऐ", "ै"), ("au", "औ", "ौ"),
    ("ee", "ई", "ी"), ("ii", "ई", "ी"), ("oo", "ऊ", "ू"),
    ("uu", "ऊ", "ू"), ("a", "अ", ""), ("i", "इ", "ि"),
    ("u", "उ", "ु"), ("e", "ए", "े"), ("o", "ओ", "ो"),
]


def rule_transliterate(word: str) -> str:
    """Greedy syllable-wise Roman -> Devanagari for words outside `LEXICON`.

    Deliberately not wired into the default path. Casual Hinglish spelling does
    not distinguish dental त from retroflex ट, so this guesses, and a wrong
    guess is audible. Kept so `voice_lab.py` can demonstrate the trade-off.
    """
    text, out, first = word.lower(), [], True
    i = 0
    while i < len(text):
        for roman, glyph in _ONSETS:
            if text.startswith(roman, i):
                out.append(glyph)
                i += len(roman)
                # A consonant carries an inherent "a"; an explicit vowel
                # replaces it with a matra.
                for vowel, _standalone, matra in _VOWELS:
                    if text.startswith(vowel, i):
                        out.append(matra)
                        i += len(vowel)
                        break
                else:
                    # No vowel follows. Kill the inherent "a" unless this is
                    # the last syllable, where Hindi drops it anyway.
                    if i < len(text):
                        out.append("्")
                first = False
                break
        else:
            for vowel, standalone, matra in _VOWELS:
                if text.startswith(vowel, i):
                    out.append(standalone if first else matra)
                    i += len(vowel)
                    first = False
                    break
            else:
                out.append(text[i])
                i += 1
    return "".join(out)


# --------------------------------------------------------------------------
# Normalisation shared by every language
# --------------------------------------------------------------------------

# Things that read badly out loud.
_EXPANSIONS = [
    (re.compile(r"\be\.g\.", re.I), "for example"),
    (re.compile(r"\bi\.e\.", re.I), "matlab"),
    (re.compile(r"\betc\.?", re.I), "waghera"),
    (re.compile(r"\bvs\.?\b", re.I), "versus"),
    (re.compile(r"\bw\.r\.t\.?", re.I), "with respect to"),
    (re.compile(r"&"), " and "),
    (re.compile(r"%"), " percent"),
    (re.compile(r"[→⟶]"), " se "),
    (re.compile(r"[≈~]"), " lagbhag "),
    (re.compile(r"\+"), " plus "),
    (re.compile(r"[=]"), " equals "),
]

_EMOJI = re.compile(
    "[\U0001F300-\U0001FAFF\U00002600-\U000027BF\U0001F1E6-\U0001F1FF]+"
)

# Discourse markers a person pauses after. A comma is enough — the neural
# voices lengthen it into a natural breath.
_BREATH_AFTER = re.compile(
    r"\b(dekho|dekhiye|toh|matlab|basically|actually|yaani|suno|ab|phir|"
    r"lekin|isliye|haan|achha|accha|okay|so|right)\b(?!\s*$)(?!\s*[,.!?])",
    re.I,
)

_WORD = re.compile(r"[A-Za-z][A-Za-z'’\-]*")


def _space_acronym(word: str) -> str:
    """LLM -> L L M, so the voice spells it instead of chewing it."""
    return " ".join(word.upper())


def normalise(text: str, *, breaths: bool = True) -> str:
    """Language-independent cleanup applied before any transliteration."""
    text = _EMOJI.sub(" ", text)
    for pattern, replacement in _EXPANSIONS:
        text = pattern.sub(replacement, text)
    if breaths:
        text = _BREATH_AFTER.sub(lambda m: m.group(0) + ",", text)
    # Em dashes become commas; the voices treat a dash as no pause at all.
    text = re.sub(r"\s*[—–]\s*", ", ", text)
    text = re.sub(r"\s*\n+\s*", ". ", text)
    text = re.sub(r"\.{2,}", "…", text)
    text = re.sub(r"[ \t]{2,}", " ", text)
    return text.strip()


def to_devanagari(
    text: str, *, aggressive: bool = False, spell_acronyms: bool = True
) -> str:
    """Convert the Hindi words of a Roman Hinglish string, leave English alone.

    `aggressive` additionally runs `rule_transliterate` over unknown words —
    louder Hindi, but it will mispronounce some English words that dodged
    `TECH_TERMS`.
    """

    def convert(match: re.Match) -> str:
        word = match.group(0)
        lower = word.lower()

        if spell_acronyms and word.isupper() and lower in ACRONYMS:
            return _space_acronym(word)
        if lower in TECH_TERMS:
            return word
        if lower in LEXICON:
            return LEXICON[lower]
        # ALL-CAPS or CamelCase almost always means an identifier or acronym.
        if word.isupper() or (word[:1].isupper() and not word.islower()):
            return word
        if aggressive and len(lower) > 2:
            return rule_transliterate(lower)
        return word

    return _WORD.sub(convert, text)


def for_speech(
    text: str,
    *,
    devanagari: bool = True,
    aggressive: bool = False,
    breaths: bool = True,
    spell_acronyms: bool = True,
) -> str:
    """Full Hinglish speech pipeline: normalise, then script-convert."""
    spoken = normalise(text, breaths=breaths)
    if devanagari:
        spoken = to_devanagari(
            spoken, aggressive=aggressive, spell_acronyms=spell_acronyms
        )
    return spoken


def coverage(text: str) -> tuple[int, int, list[str]]:
    """(converted, total Hindi-ish candidates, unknown words).

    A quick way to see whether `LEXICON` is keeping up with what the model
    actually writes — the unknown list is the shopping list for new entries.
    """
    words = [w.lower() for w in _WORD.findall(text)]
    candidates = [w for w in words if w not in TECH_TERMS and w.islower()]
    hits = [w for w in candidates if w in LEXICON]
    unknown = sorted({w for w in candidates if w not in LEXICON})
    return len(hits), len(candidates), unknown
