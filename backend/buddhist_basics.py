"""
Core Theravada teachings, written out in full with their sutta references.

Vector search alone is unreliable for questions such as "What are the four noble
truths?": it returns long passages that mention the topic without listing it.
Matching cards from this file go to the model ahead of the retrieved passages.

Each card: title (en, si), reference, SuttaCentral id, keywords, facts.
Keywords are matched against the English search query and the user's own words.
"""

import re

CARDS = [
    {
        "title": "The Four Noble Truths", "title_si": "චතුරාර්ය සත්‍යය",
        "ref": "Dhammacakkappavattana Sutta, SN 56.11", "sc": "sn56.11",
        "keywords": ["four noble truth", "noble truths", "dukkha", "suffering", "cause of suffering",
                     "චතුරාර්ය", "ආර්ය සත්‍ය", "දුක්ඛ", "நான்கு உன்னத"],
        "facts": (
            "1. Dukkha (දුක්ඛ සත්‍යය): birth, ageing, illness, death, sorrow, being with what is disliked, being "
            "apart from what is loved, not getting what one wants; in brief, the five aggregates of clinging. "
            "To be fully understood.\n"
            "2. Samudaya (සමුදය සත්‍යය): the origin of dukkha is craving (tanha): for sense pleasure, for existence, "
            "for non-existence. To be abandoned.\n"
            "3. Nirodha (නිරෝධ සත්‍යය): the ending of dukkha is the complete fading and ending of that craving, "
            "Nibbana. To be realised.\n"
            "4. Magga (මාර්ග සත්‍යය): the path to the ending of dukkha is the Noble Eightfold Path. To be developed."
        ),
    },
    {
        "title": "The Noble Eightfold Path", "title_si": "ආර්ය අෂ්ටාංගික මාර්ගය",
        "ref": "Vibhanga Sutta, SN 45.8", "sc": "sn45.8",
        "keywords": ["eightfold path", "eight fold path", "middle way", "middle path", "right speech", "right view",
                     "right livelihood", "right effort", "right intention",
                     "අෂ්ටාංගික", "අටඟි", "මධ්‍යම ප්‍රතිපදා", "எண்வகை"],
        "facts": (
            "1. Right view (සම්මා දිට්ඨි): understanding the Four Noble Truths.\n"
            "2. Right intention (සම්මා සංකප්ප): renunciation, non-ill-will, harmlessness.\n"
            "3. Right speech (සම්මා වාචා): no lying, divisive speech, harsh speech or idle chatter.\n"
            "4. Right action (සම්මා කම්මන්ත): no killing, stealing or sexual misconduct.\n"
            "5. Right livelihood (සම්මා ආජීව): giving up wrong ways of earning a living.\n"
            "6. Right effort (සම්මා වායාම): preventing and abandoning unwholesome states, arousing and keeping wholesome ones.\n"
            "7. Right mindfulness (සම්මා සති): the four foundations of mindfulness.\n"
            "8. Right concentration (සම්මා සමාධි): the four jhanas.\n"
            "Grouped as wisdom (1-2), virtue (3-5) and concentration (6-8)."
        ),
    },
    {
        "title": "The Five Precepts", "title_si": "පංච ශීලය",
        "ref": "Abhisanda Sutta, AN 8.39", "sc": "an8.39",
        "keywords": ["five precepts", "precepts", "pansil", "panchasila", "pancha seela", "alcohol", "drinking", "stealing",
                     "lying", "killing", "පන්සිල්", "පංච ශීල", "පංච සීල", "ஐந்து ஒழுக்க"],
        "facts": (
            "A lay follower undertakes to refrain from: 1. killing living beings (ප්‍රාණඝාතය), "
            "2. taking what is not given (අදත්තාදානය), 3. sexual misconduct (කාමමිථ්‍යාචාරය), "
            "4. lying (මුසාවාදය), 5. intoxicating drinks and drugs that cause heedlessness (සුරාපානය). "
            "They are training rules taken up voluntarily, not commandments. The sutta calls them great gifts: "
            "keeping them gives safety to countless beings."
        ),
    },
    {
        "title": "The Eight Precepts and observing sil on Poya", "title_si": "අටසිල් සහ පෝය දිනය",
        "ref": "Sankhittuposatha Sutta, AN 8.41", "sc": "an8.41",
        "keywords": ["eight precepts", "uposatha", "poya", "observing sil", "ata sil", "full moon",
                     "අටසිල්", "පෝය", "උපෝසථ", "සිල් සමාදන්"],
        "facts": (
            "On the uposatha (Poya) day lay followers may keep eight precepts for a day and a night: refrain from killing; "
            "taking what is not given; all sexual activity; lying; intoxicants; eating after midday; dancing, singing, "
            "music, shows, garlands, scent and cosmetics; and high or luxurious beds. "
            "They reflect that arahants live this way all their lives, and that they follow them for that day."
        ),
    },
    {
        "title": "The three marks of existence", "title_si": "ත්‍රිලක්ෂණය",
        "ref": "Anattalakkhana Sutta, SN 22.59", "sc": "sn22.59",
        "keywords": ["three marks", "three characteristics", "impermanence", "anicca", "anatta", "non-self", "not-self",
                     "no self", "soul", "ත්‍රිලක්ෂණ", "අනිත්‍ය", "අනිච්ච", "අනාත්ම", "அநித்திய"],
        "facts": (
            "1. Anicca (අනිත්‍යය): all conditioned things are impermanent.\n"
            "2. Dukkha (දුක්ඛය): what is impermanent is unsatisfactory and cannot be relied on.\n"
            "3. Anatta (අනාත්මය): none of the five aggregates is fit to be regarded as 'this is mine, this I am, this is "
            "my self'; if they were self, one could command them to be as one wishes.\n"
            "Seeing this brings disenchantment, dispassion and release."
        ),
    },
    {
        "title": "The five aggregates", "title_si": "පංචස්කන්ධය",
        "ref": "Khandha Sutta, SN 22.48", "sc": "sn22.48",
        "keywords": ["five aggregates", "aggregates", "khandha", "skandha", "පංචස්කන්ධ", "පඤ්චස්කන්ධ"],
        "facts": (
            "What we take to be a person is five groups: form (රූප), feeling (වේදනා), perception (සඤ්ඤා), "
            "volitional formations (සංඛාර), consciousness (විඤ්ඤාණ). When clung to they are the five aggregates of clinging."
        ),
    },
    {
        "title": "Kamma and its results", "title_si": "කර්මය සහ කර්ම විපාක",
        "ref": "Nibbedhika Sutta, AN 6.63, and Culakammavibhanga Sutta, MN 135", "sc": "mn135",
        "keywords": ["karma", "kamma", "good deeds", "bad deeds", "merit", "rebirth", "next life",
                     "කර්ම", "කම්ම", "පින්", "පව්", "පුනර්භව", "கர்ம"],
        "facts": (
            "Kamma means intentional action: 'It is intention that I call kamma', done by body, speech and mind (AN 6.63). "
            "Beings are owners and heirs of their actions; actions divide beings as low and excellent (MN 135). "
            "Wholesome action comes from non-greed, non-hatred and non-delusion, unwholesome action from greed, hatred and "
            "delusion. Results may ripen in this life, the next, or later. Kamma is not fate: not everything felt is caused "
            "by past kamma (SN 36.21), and present choices matter. It must not be used to blame people for their suffering."
        ),
    },
    {
        "title": "The ten courses of wholesome action", "title_si": "දස කුසල කර්ම පථ",
        "ref": "Saleyyaka Sutta, MN 41", "sc": "mn41",
        "keywords": ["ten wholesome", "ten unwholesome", "ten good", "kusala", "akusala", "දස කුසල", "දස අකුසල", "කුසල"],
        "facts": (
            "By body: 1. not killing, 2. not stealing, 3. no sexual misconduct. By speech: 4. not lying, 5. not speaking "
            "divisively, 6. not speaking harshly, 7. no idle chatter. By mind: 8. non-covetousness, 9. non-ill-will, "
            "10. right view. Their opposites are the ten unwholesome courses."
        ),
    },
    {
        "title": "Dependent origination", "title_si": "පටිච්චසමුප්පාදය",
        "ref": "Paticcasamuppada Vibhanga Sutta, SN 12.2", "sc": "sn12.2",
        "keywords": ["dependent origination", "dependent arising", "paticca", "twelve links", "පටිච්ච", "පටිච්චසමුප්පාද"],
        "facts": (
            "Each arises with the one before as its condition: ignorance (අවිජ්ජා), volitional formations (සංඛාර), "
            "consciousness (විඤ්ඤාණ), name-and-form (නාමරූප), six sense bases (සළායතන), contact (ඵස්ස), feeling (වේදනා), "
            "craving (තණ්හා), clinging (උපාදාන), becoming (භව), birth (ජාති), ageing and death (ජරාමරණ) with sorrow. "
            "With the complete ending of ignorance the whole chain ends."
        ),
    },
    {
        "title": "Loving-kindness and the four divine abidings", "title_si": "මෛත්‍රිය සහ සතර බ්‍රහ්ම විහරණ",
        "ref": "Karaniya Metta Sutta, Snp 1.8", "sc": "snp1.8",
        "keywords": ["loving-kindness", "loving kindness", "metta", "compassion", "brahmavihara", "divine abiding", "equanimity",
                     "මෛත්‍රි", "මෙත්තා", "කරුණාව", "බ්‍රහ්ම විහරණ", "මුදිතා", "උපේක්ෂා", "அன்பு"],
        "facts": (
            "Four abidings: metta (මෛත්‍රිය, goodwill), karuna (කරුණාව, compassion), mudita (මුදිතාව, gladness at others' "
            "success), upekkha (උපේක්ෂාව, equanimity). The Metta Sutta: as a mother would protect her only child with her life, "
            "so one should develop a boundless heart towards all beings, above, below and all around, standing, walking, "
            "sitting or lying down. Traditional practice begins with goodwill to oneself, then a loved one, a neutral "
            "person, a difficult person and all beings."
        ),
    },
    {
        "title": "Mindfulness of breathing and the four foundations of mindfulness", "title_si": "ආනාපානසතිය සහ සතර සතිපට්ඨානය",
        "ref": "Satipatthana Sutta, MN 10, and Anapanasati Sutta, MN 118", "sc": "mn10",
        "keywords": ["meditat", "mindful", "satipatthana", "anapanasati", "breathing", "vipassana", "samatha", "bhavana", "concentrat",
                     "භාවනා", "සතිපට්ඨාන", "ආනාපාන", "සිහිය", "විපස්සනා", "தியான"],
        "facts": (
            "Four foundations: contemplating body (කායානුපස්සනා), feelings (වේදනානුපස්සනා), mind (චිත්තානුපස්සනා) and "
            "phenomena (ධම්මානුපස්සනා). Breathing practice: go to a quiet place, sit upright, set mindfulness before you; "
            "breathe in and out mindfully; know a long breath as long and a short breath as short; experience the whole "
            "body; calm the body. When the mind wanders, notice it and return gently to the breath."
        ),
    },
    {
        "title": "The five hindrances", "title_si": "පංච නීවරණ",
        "ref": "Avarana Sutta, AN 5.51", "sc": "an5.51",
        "keywords": ["hindrance", "sleepy", "drowsy", "restless", "distracted", "can't focus", "cannot focus", "නීවරණ"],
        "facts": (
            "Five things that block meditation and weaken wisdom: sensual desire (කාමච්ඡන්ද), ill will (ව්‍යාපාද), "
            "dullness and drowsiness (ථීනමිද්ධ), restlessness and remorse (උද්ධච්ච කුක්කුච්ච), doubt (විචිකිච්ඡා)."
        ),
    },
    {
        "title": "The seven factors of awakening", "title_si": "සප්ත බොජ්ඣංග",
        "ref": "Bojjhanga Samyutta, SN 46", "sc": "sn46.14",
        "keywords": ["factors of awakening", "factors of enlightenment", "bojjhanga", "බොජ්ඣංග"],
        "facts": (
            "Mindfulness (සති), investigation of dhammas (ධම්මවිචය), energy (විරිය), joy (පීති), tranquillity (පස්සද්ධි), "
            "concentration (සමාධි), equanimity (උපේක්ඛා). The suttas tell of the sick recovering on hearing them, which is "
            "why Bojjhanga is chanted as paritta."
        ),
    },
    {
        "title": "The Triple Gem and going for refuge", "title_si": "තුන් සරණය",
        "ref": "Mahanama Sutta, AN 8.25", "sc": "an8.25",
        "keywords": ["triple gem", "three refuges", "three jewels", "refuge", "become a buddhist", "become buddhist",
                     "තුන් සරණ", "තෙරුවන්", "තිසරණ", "ත්‍රිවිධ රත්නය"],
        "facts": (
            "Buddha, Dhamma and Sangha. One becomes a lay follower by going for refuge to the Buddha, the Dhamma and the Sangha; "
            "virtue as a lay follower is keeping the five precepts."
        ),
    },
    {
        "title": "Duties in family, friendship and work", "title_si": "සිඟාලෝවාද සූත්‍රයේ ගිහි යුතුකම්",
        "ref": "Sigalovada Sutta, DN 31", "sc": "dn31",
        "keywords": ["parents", "marriage", "husband", "wife", "children", "friend", "employer", "employee", "teacher", "family", "divorce",
                     "relationship", "සිඟාල", "දෙමාපිය", "විවාහ", "සැමියා", "බිරිඳ", "මිතුර", "පවුල", "பெற்றோர்", "குடும்ப"],
        "facts": (
            "The six directions: parents (east), teachers (south), spouse (west), friends (north), workers (below), monastics "
            "and brahmins (above), each with duties owed in both directions. Children support their parents, keep up the "
            "family; parents restrain from evil, encourage good, educate. Husband and wife honour, are faithful to and are kind to "
            "each other. Employers give work by capacity, fair wages, sick care and leave. True friends help, stay the same in good and "
            "bad times, give good advice and are sympathetic; false friends take, flatter and lead one to ruin."
        ),
    },
    {
        "title": "Wealth and well-being for lay people", "title_si": "ව්‍යග්ඝපජ්ජ සූත්‍රය",
        "ref": "Dighajanu (Byagghapajja) Sutta, AN 8.54", "sc": "an8.54",
        "keywords": ["money", "wealth", "business", "job", "debt", "poor", "rich", "success", "career",
                     "මුදල්", "ධනය", "ව්‍යාපාර", "රැකියා", "ණය", "ව්‍යග්ඝපජ්ජ", "பணம்"],
        "facts": (
            "Welfare in this life: diligence in work (උට්ඨාන සම්පදා), protecting what is rightly earned (ආරක්ඛ සම්පදා), good "
            "friends (කල්‍යාණමිත්තතා), balanced living within one's income (සමජීවිකතා). Welfare in future lives: faith, "
            "virtue, generosity, wisdom. Wealth drains away through womanising, drunkenness, gambling and bad company."
        ),
    },
    {
        "title": "The eight worldly conditions", "title_si": "අටලෝ දහම",
        "ref": "Dutiyalokadhamma Sutta, AN 8.6", "sc": "an8.6",
        "keywords": ["worldly conditions", "worldly winds", "praise", "blame", "loss", "failure", "criticism",
                     "අටලෝ දහම", "අට ලෝ දහම", "නින්දා", "පාඩුව"],
        "facts": (
            "Gain and loss, fame and disrepute, blame and praise, pleasure and pain. They turn for everyone. The wise "
            "reflect that each is impermanent, so they are neither carried away by the welcome nor crushed by the unwelcome."
        ),
    },
    {
        "title": "Grief and death", "title_si": "මරණය සහ වියෝ දුක",
        "ref": "Salla Sutta, Snp 3.8, and Abhinhapaccavekkhitabbathana Sutta, AN 5.57", "sc": "snp3.8",
        "keywords": ["death", "died", "dying", "grief", "funeral", "passed away", "mourning", "loss of",
                     "මරණ", "මිය ගිය", "මියගිය", "වියෝ", "මළ", "மரண"],
        "facts": (
            "Snp 3.8: life is short and uncertain; as ripe fruit may fall at any time, so the born are always at risk of "
            "death. Weeping does not bring back the dead and harms the living; one draws out the arrow of sorrow. AN 5.57: "
            "everyone should often reflect on ageing, illness, death, separation from all that is dear, and being heir to "
            "one's own actions. In Sri Lanka families give alms and transfer merit (පින් අනුමෝදන් කිරීම) to the departed; "
            "see also the Tirokudda Sutta (Khp 7)."
        ),
    },
    {
        "title": "Overcoming anger", "title_si": "ක්‍රෝධය දුරු කිරීම",
        "ref": "Aghatavinaya Sutta, AN 5.161, and Dhammapada 5 and 223", "sc": "an5.161",
        "keywords": ["anger", "angry", "hatred", "hate", "revenge", "forgive", "resentment", "enemy",
                     "තරහ", "ක්‍රෝධ", "කේන්ති", "වෛර", "සමාව", "கோபம்"],
        "facts": (
            "Dhp 5: hatred is never stilled by hatred; it is stilled by non-hatred. Dhp 223: overcome anger with non-anger, "
            "evil with good, the miser with giving, the liar with truth. AN 5.161, five ways to remove resentment towards a person: "
            "develop goodwill, compassion or equanimity towards them, pay them no attention, or reflect that they are the owner of "
            "their own actions."
        ),
    },
    {
        "title": "Freedom of inquiry", "title_si": "කාලාම සූත්‍රය",
        "ref": "Kesamutti (Kalama) Sutta, AN 3.65", "sc": "an3.65",
        "keywords": ["kalama", "blind faith", "believe", "free inquiry", "question the buddha", "කාලාම"],
        "facts": (
            "Do not go by oral tradition, lineage, hearsay, scripture, logic or inference alone, a speaker's seeming competence, or "
            "'this ascetic is our teacher'. When you know for yourselves that things are unwholesome, blamed by the wise and lead to "
            "harm, give them up; when you know they are wholesome and lead to welfare, take them up. It is not a licence to "
            "believe whatever one likes: greed, hatred and delusion are the test."
        ),
    },
    {
        "title": "Nibbana", "title_si": "නිවන",
        "ref": "Nibbana Sutta, SN 38.1", "sc": "sn38.1",
        "keywords": ["nibbana", "nirvana", "enlighten", "liberation", "නිවන", "නිර්වාණ", "නිබ්බාන", "நிர்வாண"],
        "facts": (
            "Asked what Nibbana is, Venerable Sariputta answers: the ending of greed, the ending of hatred, the ending of delusion "
            "(රාගක්ඛය, දෝසක්ඛය, මෝහක්ඛය). The way to it is the Noble Eightfold Path. It is not a heaven or a place."
        ),
    },
    {
        "title": "The life of the Buddha", "title_si": "බුදුරජාණන් වහන්සේගේ චරිතය",
        "ref": "Ariyapariyesana Sutta, MN 26, and Mahaparinibbana Sutta, DN 16", "sc": "mn26",
        "keywords": ["life of the buddha", "who was the buddha", "who is the buddha", "siddhartha", "siddhattha", "gautama", "gotama", "vesak",
                     "සිද්ධාර්ථ", "බුද්ධ චරිත", "වෙසක්", "ගෞතම", "புத்தர் யார்"],
        "facts": (
            "Siddhattha Gotama was born at Lumbini to King Suddhodana and Queen Mahamaya, left home at 29, practised austerities for six "
            "years, awakened under the Bodhi tree near Uruvela (Bodh Gaya) at 35, gave the first discourse at Isipatana "
            "(Sarnath) to the five ascetics, taught for 45 years and passed into parinibbana at Kusinara at 80. Tradition places his birth, awakening "
            "and parinibbana on Vesak full moon. His last words: conditioned things are subject to decay; strive on with heedfulness."
        ),
    },
    {
        "title": "Buddhism reaches Sri Lanka", "title_si": "මහින්දාගමනය",
        "ref": "Mahavamsa, chapters 13 to 20 (chronicle, not a sutta)", "sc": "",
        "keywords": ["mahinda", "sanghamitta", "sri lanka", "ceylon", "poson", "mihintale", "bodhi tree", "sri maha bodhi", "devanampiya", "kandy", "tooth relic",
                     "මහින්ද", "පොසොන්", "මිහින්තලා", "සංඝමිත්තා", "ශ්‍රී මහා බෝධි", "උඳුවප්", "දළදා"],
        "facts": (
            "Arahant Mahinda, son of Emperor Asoka, met King Devanampiyatissa at Mihintale on Poson full moon in the 3rd century BCE. "
            "Theri Sanghamitta later brought a sapling of the Bodhi tree, planted at Anuradhapura as Jaya Sri Maha Bodhi, remembered on "
            "Unduvap Poya. The Tipitaka was written down at Aluvihare in the 1st century BCE. The Tooth Relic is kept at the Dalada Maligawa in Kandy."
        ),
    },
    {
        "title": "Giving", "title_si": "දානය",
        "ref": "Dakkhinavibhanga Sutta, MN 142, and Dhammapada 354", "sc": "mn142",
        "keywords": ["dana", "giving", "generos", "alms", "donat", "charity", "දානය", "දන් දී", "පූජා", "தானம்"],
        "facts": (
            "MN 142 describes gifts to individuals and to the Sangha; a gift to the Sangha as a whole is greatest, and a gift is purified by the "
            "virtue of the giver, the receiver, or both. Dhp 354: the gift of Dhamma surpasses all gifts. Giving weakens greed and "
            "is the first of the three bases of merit: giving (දාන), virtue (සීල), meditation (භාවනා)."
        ),
    },
]

_WORD_START = {}


def _matches(keyword: str, text: str) -> bool:
    if not keyword.isascii():
        return keyword in text
    pattern = _WORD_START.setdefault(keyword, re.compile(r"\b" + re.escape(keyword)))
    return bool(pattern.search(text))


def find_cards(*texts: str, limit: int = 2) -> list[dict]:
    """Return the cards whose keywords best match any of the texts, best first."""
    text   = " ".join(t for t in texts if t).lower()
    scored = []
    for order, card in enumerate(CARDS):
        # Longer keywords are more specific, so they count for more
        score = sum(len(k) for k in card["keywords"] if _matches(k, text))
        if score:
            scored.append((-score, order, card))
    return [card for _, _, card in sorted(scored, key=lambda s: s[:2])[:limit]]
