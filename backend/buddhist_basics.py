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
            "apart from what is loved, not getting what one wants; in brief, the five aggregates of clinging (ඉපදීම, වයසට යාම, රෝග, මරණය, "
            "අප්‍රිය අය හා එක්වීම, ප්‍රියයන්ගෙන් වෙන්වීම, කැමති දේ නොලැබීම). To be fully understood (පිරිසිඳ දත යුතුය).\n"
            "2. Samudaya (සමුදය සත්‍යය): the origin of dukkha is craving, tanha (තණ්හාව): for sense pleasure (කාම තණ්හා), for existence "
            "(භව තණ්හා), for non-existence (විභව තණ්හා). To be abandoned (දුරු කළ යුතුය).\n"
            "3. Nirodha (නිරෝධ සත්‍යය): the ending of dukkha is the complete fading and ending of that craving, "
            "Nibbana (තණ්හාව මුළුමනින්ම නැති වීම, එනම් නිවන). To be realised (සාක්ෂාත් කළ යුතුය).\n"
            "4. Magga (මාර්ග සත්‍යය): the path to the ending of dukkha is the Noble Eightfold Path (ආර්ය අෂ්ටාංගික මාර්ගය). To be developed "
            "(වැඩිය යුතුය)."
        ),
    },
    {
        "title": "The Noble Eightfold Path", "title_si": "ආර්ය අෂ්ටාංගික මාර්ගය",
        "ref": "Vibhanga Sutta, SN 45.8", "sc": "sn45.8",
        "keywords": ["eightfold path", "eight fold path", "middle way", "middle path", "right speech", "right view",
                     "right livelihood", "right effort", "right intention",
                     "අෂ්ටාංගික", "අටඟි", "මධ්‍යම ප්‍රතිපදා", "எண்வகை"],
        "facts": (
            "1. Right view (සම්මා දිට්ඨි): understanding the Four Noble Truths (චතුරාර්ය සත්‍යය අවබෝධ කිරීම).\n"
            "2. Right intention (සම්මා සංකප්ප): renunciation, non-ill-will, harmlessness (අත්හැරීම, තරහ නැති බව, හිංසා නොකිරීම පිළිබඳ සිතුවිලි).\n"
            "3. Right speech (සම්මා වාචා): no lying, divisive speech, harsh speech or idle chatter (බොරු, කේළාම්, පරුෂ වචන සහ හිස් වචන නොකීම).\n"
            "4. Right action (සම්මා කම්මන්ත): no killing, stealing or sexual misconduct (සතුන් නොමැරීම, සොරකම් නොකිරීම, කාමයේ වරදවා නොහැසිරීම).\n"
            "5. Right livelihood (සම්මා ආජීව): giving up wrong ways of earning a living (වැරදි රැකියාවලින් වැළකී යහපත් ලෙස ජීවත් වීම).\n"
            "6. Right effort (සම්මා වායාම): preventing and abandoning unwholesome states, arousing and keeping wholesome ones (අකුසල් වැළැක්වීමට "
            "සහ දුරු කිරීමට, කුසල් ඉපදවීමට සහ රැකීමට වීර්ය කිරීම).\n"
            "7. Right mindfulness (සම්මා සති): the four foundations of mindfulness (සතර සතිපට්ඨානය වැඩීම).\n"
            "8. Right concentration (සම්මා සමාධි): the four jhanas (සතර ධ්‍යාන).\n"
            "Grouped as wisdom (ප්‍රඥා, 1-2), virtue (සීල, 3-5) and concentration (සමාධි, 6-8)."
        ),
    },
    {
        "title": "The Five Precepts", "title_si": "පංච ශීලය",
        "ref": "Abhisanda Sutta, AN 8.39", "sc": "an8.39",
        "keywords": ["five precepts", "precepts", "pansil", "panchasila", "pancha seela", "alcohol", "drinking", "stealing",
                     "lying", "killing", "පන්සිල්", "මත්පැන්", "අරක්කු", "සිල් බිඳ", "මැරීම", "මරන", "පංච ශීල", "පංච සීල", "ஐந்து ஒழுக்க"],
        "facts": (
            "A lay follower undertakes to refrain from: 1. killing living beings (ප්‍රාණඝාතය), "
            "2. taking what is not given (අදත්තාදානය), 3. sexual misconduct (කාමමිථ්‍යාචාරය), "
            "4. lying (මුසාවාදය), 5. intoxicating drinks and drugs that cause heedlessness (සුරාපානය). "
            "They are training rules taken up voluntarily, not commandments. The sutta calls them great gifts: "
            "keeping them gives safety to countless beings.\n"
            "The commentaries say the first precept is broken when five things come together: a living being, knowing it is alive, the "
            "intention to kill (මැරීමේ චේතනාව), the effort, and its death. This covers insects such as mosquitoes too, though the weight of the "
            "deed differs; killing by accident does not break it. The fifth precept is about taking intoxicants at all, not only about "
            "becoming drunk."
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
            "music, shows, garlands, scent and cosmetics; and high or luxurious beds (1. සතුන් මැරීම, 2. සොරකම, 3. අබ්‍රහ්මචරියාව, 4. බොරු "
            "කීම, 5. මත්පැන් මත්ද්‍රව්‍ය, 6. දහවල් කාලයෙන් පසු ආහාර ගැනීම, 7. නැටුම් ගැයුම් වැයුම් සහ මල් සුවඳ විලවුන් පැළඳීම, 8. උස් වූ සහ "
            "සුඛෝපභෝගී ආසන, යන මේවායින් වැළකීම). In Sri Lanka one usually takes them from a monk at the temple in the morning, or recites "
            "them at home before a Buddha image. "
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
            "3. Anatta (අනාත්මය): none of the five aggregates should be regarded as 'this is mine, this I am, this is my self' "
            "(මෙය මගේ නොවේ, මෙය මම නොවෙමි, මෙය මගේ ආත්මය නොවේ); if they were self, one could command them to be as one wishes. "
            "It does not mean that the person does not exist at all: it means no lasting, unchanging owner or controller is found in "
            "body or mind.\n"
            "Seeing this brings disenchantment, dispassion and release."
        ),
    },
    {
        "title": "The five aggregates", "title_si": "පංචස්කන්ධය",
        "ref": "Khandha Sutta, SN 22.48", "sc": "sn22.48",
        "keywords": ["five aggregates", "aggregates", "khandha", "skandha", "පංචස්කන්ධ", "පඤ්චස්කන්ධ"],
        "facts": (
            "What we take to be a person is five groups:\n"
            "1. Form (රූප): the body and material things (ශරීරය සහ භෞතික දේ).\n"
            "2. Feeling (වේදනා): pleasant, painful or neutral feeling (සැප, දුක් හෝ මධ්‍යස්ථ විඳීම).\n"
            "3. Perception (සඤ්ඤා): recognising things, such as a colour (හඳුනා ගැනීම).\n"
            "4. Volitional formations (සංඛාර): intentions and mental habits (චේතනා ඇතුළු සිතේ ක්‍රියාකාරීත්වය).\n"
            "5. Consciousness (විඤ්ඤාණ): being aware through eye, ear, nose, tongue, body and mind (දැනගැනීම).\n"
            "When clung to they are the five aggregates of clinging (පංච උපාදානස්කන්ධ)."
        ),
    },
    {
        "title": "Kamma and its results", "title_si": "කර්මය සහ කර්ම විපාක",
        "ref": "Nibbedhika Sutta, AN 6.63, Culakammavibhanga Sutta, MN 135, and Sivaka Sutta, SN 36.21", "sc": "mn135",
        "keywords": ["past kamma", "caused by past",
                     "karma", "kamma", "good deeds", "bad deeds", "merit", "rebirth", "next life",
                     "කර්ම", "කම්ම", "පින්", "පව්", "පුනර්භව", "கர்ம"],
        "facts": (
            "Kamma means intentional action: 'It is intention that I call kamma', done by body, speech and mind (AN 6.63). "
            "Beings are owners and heirs of their actions; actions divide beings as low and excellent (MN 135). "
            "Wholesome action comes from non-greed, non-hatred and non-delusion, unwholesome action from greed, hatred and "
            "delusion. Results may ripen in this life, the next, or later.\n"
            "Not everything felt is caused by past kamma. SN 36.21 (Sivaka Sutta, සීවක සූත්‍රය) names eight causes: bile (පිත), phlegm "
            "(සෙම), wind (වාතය), these combined, change of season (සෘතු වෙනස්වීම), careless behaviour (නොසැලකිලිමත් හැසිරීම), harm by "
            "others (අන් අයගෙන් වන හිරිහැර) and the result of kamma (කර්ම විපාක). Kamma is not fate, and present choices matter. "
            "It must not be used to blame people for their suffering."
        ),
    },
    {
        "title": "The ten courses of wholesome action", "title_si": "දස කුසල කර්ම පථ",
        "ref": "Saleyyaka Sutta, MN 41", "sc": "mn41",
        "keywords": ["ten wholesome", "ten unwholesome", "ten good", "kusala", "akusala", "දස කුසල", "දස අකුසල", "කුසල"],
        "facts": (
            "By body (කයින්): 1. not killing (සතුන් මැරීමෙන් වැළකීම), 2. not stealing (සොරකමෙන් වැළකීම), 3. no sexual misconduct (කාමයේ වරදවා "
            "හැසිරීමෙන් වැළකීම). By speech (වචනයෙන්): 4. not lying (බොරු කීමෙන් වැළකීම), 5. not speaking divisively (කේළාම් කීමෙන් වැළකීම), "
            "6. not speaking harshly (පරුෂ වචනයෙන් වැළකීම), 7. no idle chatter (හිස් වචනයෙන් වැළකීම). By mind (සිතින්): 8. non-covetousness "
            "(අන් අයගේ දේට ලෝභ නොකිරීම), 9. non-ill-will (තරහ නැති බව), 10. right view (සම්මා දිට්ඨිය). Their opposites are the ten "
            "unwholesome courses (දස අකුසල්)."
        ),
    },
    {
        "title": "Dependent origination", "title_si": "පටිච්චසමුප්පාදය",
        "ref": "Paticcasamuppada Vibhanga Sutta, SN 12.2", "sc": "sn12.2",
        "keywords": ["dependent origination", "dependent arising", "paticca", "twelve links", "පටිච්ච", "පටිච්චසමුප්පාද"],
        "facts": (
            "Each arises with the one before as its condition (එකක් හේතුවෙන් ඊළඟ එක හටගනී): ignorance (අවිජ්ජා, නොදැනීම), volitional formations "
            "(සංඛාර, චේතනා), consciousness (විඤ්ඤාණ, දැනගැනීම), name-and-form (නාමරූප, සිත සහ කය), six sense bases (සළායතන, ඉන්ද්‍රිය හය), "
            "contact (ඵස්ස, ස්පර්ශය), feeling (වේදනා, විඳීම), craving (තණ්හා, ආශාව), clinging (උපාදාන, තදින් අල්ලා ගැනීම), becoming (භව, පැවැත්ම), "
            "birth (ජාති, ඉපදීම), ageing and death (ජරාමරණ) with sorrow. "
            "With the complete ending of ignorance the whole chain ends."
        ),
    },
    {
        "title": "Loving-kindness and the four divine abidings", "title_si": "මෛත්‍රිය සහ සතර බ්‍රහ්ම විහරණ",
        "ref": "Karaniya Metta Sutta, Snp 1.8", "sc": "snp1.8",
        "keywords": ["loving-kindness", "loving kindness", "metta", "compassion", "brahmavihara", "divine abiding", "equanimity",
                     "මෛත්‍රි", "මෛත්‍රී", "මෙත්තා", "කරුණාව", "බ්‍රහ්ම විහරණ", "මුදිතා", "උපේක්ෂා", "அன்பு"],
        "facts": (
            "Four abidings: metta (මෛත්‍රිය, goodwill), karuna (කරුණාව, compassion), mudita (මුදිතාව, gladness at others' "
            "success), upekkha (උපේක්ෂාව, equanimity). The Metta Sutta: as a mother would protect her only child with her life, "
            "so one should develop a boundless heart towards all beings, above, below and all around, standing, walking, "
            "sitting or lying down.\n"
            "The usual order of practice comes from the Visuddhimagga (chapter 9, a commentary), not from the sutta: 1. oneself (තමා), "
            "2. a respected or dear person (ගෞරවනීය හෝ ප්‍රිය කෙනෙක්), 3. a neutral person (මධ්‍යස්ථ කෙනෙක්), 4. a hostile person "
            "(අමනාප කෙනෙක්), 5. all beings (සියලු සත්ත්වයෝ). A wish to repeat: may I, and may they, be free from enmity, free from "
            "ill will, free from distress, and live happily (වෛර නැත්තෝ වෙත්වා, ව්‍යාපාද නැත්තෝ වෙත්වා, දුක් නැත්තෝ වෙත්වා, සුවපත් වෙත්වා)."
        ),
    },
    {
        "title": "Mindfulness of breathing and the four foundations of mindfulness", "title_si": "ආනාපානසතිය සහ සතර සතිපට්ඨානය",
        "ref": "Satipatthana Sutta, MN 10, and Anapanasati Sutta, MN 118", "sc": "mn10",
        "keywords": ["meditat", "mindful", "satipatthana", "anapanasati", "breathing", "vipassana", "samatha", "bhavana", "concentrat",
                     "භාවනා", "සතිපට්ඨාන", "ආනාපාන", "සිහිය", "විපස්සනා", "தியான"],
        "facts": (
            "Four foundations: contemplating body (කායානුපස්සනා), feelings (වේදනානුපස්සනා), mind (චිත්තානුපස්සනා) and "
            "phenomena (ධම්මානුපස්සනා).\n"
            "Breathing practice: 1. go to a quiet place and sit upright with mindfulness set before you (නිස්කලංක තැනක කය ඍජුව තබා සිහිය "
            "පිහිටුවා වාඩි වීම); 2. breathe in and breathe out mindfully (සිහියෙන් හුස්ම ගැනීම සහ හෙළීම); 3. know a long breath as long and a "
            "short breath as short (දිග හුස්ම දිග බවත් කෙටි හුස්ම කෙටි බවත් දැනගැනීම); 4. experience the whole body while breathing "
            "(මුළු කයම දැනෙමින් හුස්ම ගැනීම; the commentary takes it as the whole breath, මුළු හුස්මම); 5. calm the bodily activity (කයේ "
            "ක්‍රියාකාරීත්වය සංසිඳුවීම). When the mind wanders, notice it and return gently to the breath (සිත වෙනතක ගියොත් එය දැන නැවත "
            "හුස්මට සිත යොමු කිරීම). A beginner can start with five or ten minutes a day."
        ),
    },
    {
        "title": "The five hindrances", "title_si": "පංච නීවරණ",
        "ref": "Avarana Sutta, AN 5.51, and Pacalayamana Sutta, AN 7.61", "sc": "an5.51",
        "keywords": ["නිදිමත", "නිදිබර",
                     "hindrance", "sleepy", "drowsy", "restless", "distracted", "can't focus", "cannot focus", "නීවරණ"],
        "facts": (
            "Five things that block meditation and weaken wisdom:\n"
            "1. Kamacchanda (කාමච්ඡන්ද): desire for sense pleasures (පංච කාමයන්ට ඇති ආශාව).\n"
            "2. Vyapada (ව්‍යාපාද): ill will, anger (තරහව සහ ද්වේෂය).\n"
            "3. Thina-middha (ථීනමිද්ධ): dullness and drowsiness (සිතේ කම්මැලිකම සහ නිදිබර බව).\n"
            "4. Uddhacca-kukkucca (උද්ධච්ච කුක්කුච්ච): restlessness and remorse (සිතේ නොසන්සුන්කම සහ කළ නොකළ දේ ගැන පසුතැවීම).\n"
            "5. Vicikiccha (විචිකිච්ඡා): doubt (සැකය).\n"
            "For drowsiness AN 7.61 suggests, among other things: change what you attend to, recall a teaching, rub the limbs, wash the "
            "face and look around, attend to light, walk up and down, and if it stays, lie down mindfully and rest (අරමුණ වෙනස් කිරීම, දහම් කරුණක් "
            "සිහි කිරීම, අත් පා පිරිමැදීම, මුහුණ සේදීම, ආලෝකය සිහි කිරීම, සක්මන් කිරීම, නිදිමත නොයන්නේ නම් සිහියෙන් සැතපීම)."
        ),
    },
    {
        "title": "The seven factors of awakening", "title_si": "සප්ත බොජ්ඣංග",
        "ref": "Bojjhanga Samyutta, SN 46", "sc": "sn46.14",
        "keywords": ["factors of awakening", "factors of enlightenment", "bojjhanga", "බොජ්ඣංග"],
        "facts": (
            "Mindfulness (සති, සිහිය), investigation of dhammas (ධම්මවිචය, ධර්මය නුවණින් විමසීම), energy (විරිය, වීර්යය), joy (පීති, ප්‍රීතිය), "
            "tranquillity (පස්සද්ධි, කය සහ සිත සංසිඳීම), concentration (සමාධි, සිත එකඟ වීම), equanimity (උපේක්ඛා, මැදහත් බව). The suttas tell of "
            "the sick recovering on hearing them, which is why Bojjhanga is chanted as paritta (පිරිත්)."
        ),
    },
    {
        "title": "The Triple Gem and going for refuge", "title_si": "තුන් සරණය",
        "ref": "Mahanama Sutta, AN 8.25", "sc": "an8.25",
        "keywords": ["triple gem", "three refuges", "three jewels", "refuge", "become a buddhist", "become buddhist",
                     "තුන් සරණ", "තෙරුවන්", "තිසරණ", "ත්‍රිවිධ රත්නය"],
        "facts": (
            "Buddha, Dhamma and Sangha (බුද්ධ, ධම්ම, සංඝ, එනම් තෙරුවන්). One becomes a lay follower by going for refuge to the Buddha, the Dhamma and the Sangha; "
            "virtue as a lay follower is keeping the five precepts."
        ),
    },
    {
        "title": "Duties in family, friendship and work", "title_si": "සිඟාලෝවාද සූත්‍රයේ ගිහි යුතුකම්",
        "ref": "Sigalovada Sutta, DN 31", "sc": "dn31",
        "keywords": ["duties", "යුතුකම්", "අඹු සැමි", "දරුව",
                     "parents", "marriage", "husband", "wife", "children", "friend", "employer", "employee", "teacher", "family", "divorce",
                     "relationship", "සිඟාල", "දෙමාපිය", "විවාහ", "සැමියා", "බිරිඳ", "මිතුර", "පවුල", "பெற்றோர்", "குடும்ப"],
        "facts": (
            "The six directions, each with duties owed both ways.\n"
            "Children to parents (දරුවන්ගේ යුතුකම්), five: support them who supported me (පෝෂණය කිරීම), do their work (වැඩ කටයුතු කර දීම), "
            "keep up the family line (පරපුර රැක ගැනීම), be worthy of the inheritance (දායාදයට සුදුසු වීම), give alms for them after death "
            "(මියගිය පසු පින් දීම).\n"
            "Parents to children (දෙමාපියන්ගේ යුතුකම්), five: keep them from evil (පවෙන් වැළැක්වීම), settle them in good (යහපතෙහි යෙදවීම), "
            "teach them a skill (ශිල්ප ඉගැන්වීම), find a suitable spouse (සුදුසු විවාහයක් කර දීම), hand over the inheritance in time (නිසි "
            "කල දායාදය දීම).\n"
            "Husband to wife (සැමියාගේ යුතුකම්), five: honour her (ගෞරව කිරීම), do not despise her (අවමන් නොකිරීම), be faithful (අනාචාරයේ "
            "නොයෙදීම), give her authority at home (ගෙදර අධිකාරිය පැවරීම), give her adornments (ඇඳුම් පැළඳුම් දීම).\n"
            "Wife to husband (බිරිඳගේ යුතුකම්), five: organise the work well (වැඩ කටයුතු මනාව සංවිධානය කිරීම), be kind to relatives and "
            "helpers (නෑදෑයන්ට සහ සේවකයන්ට සංග්‍රහ කිරීම), be faithful (අනාචාරයේ නොයෙදීම), protect what is earned (උපයන ධනය රැකීම), be "
            "skilled and diligent (සියලු කටයුතුවල දක්ෂ සහ අනලස් වීම).\n"
            "Employers give work by capacity, food and wages, sick care, treats and leave. True friends (කල්‍යාණ මිත්‍රයෝ) help, stay the "
            "same in good and bad times, give good advice and are sympathetic; false friends only take, only talk, flatter, or lead one "
            "to ruin."
        ),
    },
    {
        "title": "Wealth and well-being for lay people", "title_si": "ව්‍යග්ඝපජ්ජ සූත්‍රය",
        "ref": "Dighajanu (Byagghapajja) Sutta, AN 8.54", "sc": "an8.54",
        "keywords": ["money", "wealth", "business", "job", "debt", "poor", "rich", "success", "career",
                     "මුදල්", "ධනය", "ව්‍යාපාර", "රැකියා", " ණය", "ණය බර", "ණය ගෙව", "ව්‍යග්ඝපජ්ජ", "பணம்"],
        "facts": (
            "Welfare in this life: diligence in work (උට්ඨාන සම්පදා), protecting what is rightly earned (ආරක්ඛ සම්පදා), good "
            "friends (කල්‍යාණමිත්තතා), balanced living within one's income (සමජීවිකතා). Welfare in future lives: faith, "
            "virtue, generosity, wisdom. Wealth drains away through womanising, drunkenness, gambling and bad company."
        ),
    },
    {
        "title": "The eight worldly conditions", "title_si": "අටලෝ දහම",
        "ref": "Dutiyalokadhamma Sutta, AN 8.6", "sc": "an8.6",
        "keywords": ["lost my job", "lose my job", "losing a job", "failed", "failing", "exam", "රැකියාව නැති", "අසමත්", "විභාග",
                     "worldly conditions", "worldly winds", "praise", "blame", "loss", "failure", "criticism",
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
            "death. Weeping does not bring back the dead and harms the living; one draws out the arrow of sorrow (ශෝකය නමැති ඊතලය). AN 5.57: "
            "everyone should often reflect on ageing, illness, death, separation from all that is dear, and being heir to "
            "one's own actions. In Sri Lanka families give alms and transfer merit (පින් අනුමෝදන් කිරීම) to the departed; "
            "see also the Tirokudda Sutta (Khp 7)."
        ),
    },
    {
        "title": "Overcoming anger", "title_si": "ක්‍රෝධය දුරු කිරීම",
        "ref": "Aghatavinaya Sutta, AN 5.161, and Dhammapada 5 and 223", "sc": "an5.161",
        "keywords": ["තරහා", "නපුරු",
                     "anger", "angry", "hatred", "hate", "revenge", "forgive", "resentment", "enemy",
                     "තරහ", "ක්‍රෝධ", "කේන්ති", "වෛර", "සමාව", "கோபம்"],
        "facts": (
            "Dhp 5: hatred is never stilled by hatred; it is stilled by non-hatred (වෛරයෙන් වෛරය නොසංසිඳේ, අවෛරයෙන් පමණක් සංසිඳේ). "
            "Dhp 223: overcome anger with non-anger, evil with good, the miser with giving, the liar with truth. AN 5.161, five ways to "
            "remove resentment towards a person: 1. develop goodwill (මෛත්‍රිය වැඩීම), 2. compassion (කරුණාව වැඩීම) or 3. equanimity "
            "(උපේක්ෂාව වැඩීම) towards them, 4. pay them no attention (ඒ ගැන සිහි නොකිරීම), 5. reflect that they are the owner of their own "
            "actions (ඔහු හෝ ඇය තම කර්මයට හිමිකරු බව සිහි කිරීම). Forgiving does not mean calling the wrong right, or staying where one "
            "is being harmed."
        ),
    },
    {
        "title": "Freedom of inquiry", "title_si": "කාලාම සූත්‍රය",
        "ref": "Kesamutti (Kalama) Sutta, AN 3.65", "sc": "an3.65",
        "keywords": ["kalama", "blind faith", "believe", "free inquiry", "question the buddha", "කාලාම"],
        "facts": (
            "Do not accept something only because of oral tradition (පරම්පරාවෙන් ආ නිසා), lineage, hearsay (ආරංචිය නිසා), scripture (පොතේ "
            "ඇති නිසා), logic or inference alone (තර්කය නිසා), a speaker's seeming competence, or 'this ascetic is our teacher' (අපේ ගුරුවරයා "
            "නිසා). When you know for yourselves that things are unwholesome, blamed by the wise and lead to harm, give them up; when you know "
            "they are wholesome, praised by the wise and lead to welfare, take them up. It is not a licence to believe whatever one likes: "
            "greed, hatred and delusion (ලෝභ, ද්වේෂ, මෝහ) are the test."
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
        "ref": "Ariyapariyesana Sutta, MN 26, Mahaparinibbana Sutta, DN 16, and later tradition", "sc": "mn26",
        "keywords": ["life story of the buddha", "බුදුරජාණන් වහන්සේගේ ජීවිත", "බුදුරජාණන් වහන්සේගේ චරිත", "බුදුන්ගේ ජීවිත", "බුදු චරිත", "බුදු හාමුදුරුවන්ගේ ජීවිත", "බුදුරජාණන් වහන්සේ කවුද", "සිදුහත්",
                     "life of the buddha", "who was the buddha", "who is the buddha", "siddhartha", "siddhattha", "gautama", "gotama", "vesak",
                     "සිද්ධාර්ථ", "බුද්ධ චරිත", "වෙසක්", "ගෞතම", "புத்தர் யார்"],
        "facts": (
            "1. Birth (උපත): born as Prince Siddhattha (සිද්ධාර්ථ කුමාරයා) at Lumbini (ලුම්බිණිය) to King Suddhodana (සුද්ධෝදන රජතුමා) and "
            "Queen Mahamaya (මහාමායා දේවිය).\n"
            "2. Renunciation (අභිනිෂ්ක්‍රමණය): left home at 29 and practised austerities (දුෂ්කර ක්‍රියා) for six years.\n"
            "3. Awakening (සම්බුද්ධත්වය): at 35 under the Bodhi tree near Uruvela, Bodh Gaya (බුද්ධගයාව).\n"
            "4. First discourse (ධම්මචක්කප්පවත්තන සූත්‍රය): at Isipatana, Sarnath (ඉසිපතනය), to the five ascetics (පස්වග තවුසන්).\n"
            "5. Taught for 45 years (වසර 45ක්).\n"
            "6. Parinibbana (පරිනිර්වාණය): at Kusinara (කුසිනාරාව) at 80. Last words: conditioned things are subject to decay; strive on "
            "with heedfulness (අප්‍රමාදව කටයුතු කරන්න).\n"
            "The ages 29 and 80 and the last words are in DN 16; the parents are named in DN 14; other details come from later tradition, "
            "which places his birth, awakening and parinibbana on Vesak full moon."
        ),
    },
    {
        "title": "Buddhism reaches Sri Lanka", "title_si": "මහින්දාගමනය",
        "ref": "Mahavamsa, chapters 13 to 20 (chronicle, not a sutta)", "sc": "",
        "keywords": ["මිහිඳු", "මිහින්තල", "අනුරාධපුර",
                     "mahinda", "sanghamitta", "sri lanka", "ceylon", "poson", "mihintale", "bodhi tree", "sri maha bodhi", "devanampiya", "kandy", "tooth relic",
                     "මහින්ද", "පොසොන්", "මිහින්තලා", "සංඝමිත්තා", "ශ්‍රී මහා බෝධි", "උඳුවප්", "දළදා"],
        "facts": (
            "Arahant Mahinda (මිහිඳු මහරහතන් වහන්සේ), son of Emperor Asoka, met King Devanampiyatissa (දේවානම්පියතිස්ස රජතුමා) at Mihintale "
            "(මිහින්තලාව) on Poson full moon (පොසොන් පුර පසළොස්වක පෝය දිනය) in the 3rd century BCE (ක්‍රිස්තු පූර්ව තුන්වන සියවස). "
            "Theri Sanghamitta (සංඝමිත්තා තෙරණිය) later brought a sapling of the Bodhi tree, planted at Anuradhapura as Jaya Sri Maha Bodhi "
            "(ජය ශ්‍රී මහා බෝධිය), remembered on Unduvap Poya (උඳුවප් පෝය). The Tipitaka was written down at Aluvihare in the 1st century BCE. "
            "The Tooth Relic is kept at the Dalada Maligawa in Kandy."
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
    {
        "title": "Paritta chanting", "title_si": "පිරිත් දේශනාව",
        "ref": "Ahiraja Sutta, AN 4.67, Ratana Sutta, Snp 2.1, and Milindapanha", "sc": "an4.67",
        "keywords": ["paritta", "pirith", "pirit", "protective chant", "chanting", "පිරිත", "පිරිත්", "සෙත් පිරිත්"],
        "facts": (
            "Paritta (පිරිත) means protection (ආරක්ෂාව). Monks and lay people recite discourses of the Buddha, chiefly the Mangala, Ratana "
            "and Karaniya Metta Suttas (මංගල, රතන, කරණීයමෙත්ත), for blessing and protection, at new homes, in illness, at funerals and on "
            "important days. In AN 4.67, after a monk died of snakebite, the Buddha taught the monks to spread goodwill (මෛත්‍රිය) to the "
            "families of snakes, for their protection. The Ratana Sutta wishes well-being through the truth (සත්‍ය ක්‍රියාව) of the "
            "qualities of the Buddha, Dhamma and Sangha. Listening attentively calms the mind and strengthens confidence (සැදැහැව). "
            "The Milindapanha says paritta does not help everyone: past kamma, defilements and lack of faith can obstruct it (පෙර කර්මය, කෙලෙස් හෝ ශ්‍රද්ධාව නැතිකම එයට බාධා විය හැකිය). It does not "
            "replace medical care."
        ),
    },
    {
        "title": "Sharing merit with the departed", "title_si": "මියගිය අයට පින් අනුමෝදන් කිරීම",
        "ref": "Tirokudda Sutta, Khp 7, and Janussoni Sutta, AN 10.177", "sc": "kp7",
        "keywords": ["transfer merit", "transferring merit", "transfer of merit", "share merit", "sharing merit", "dedicate merit", "departed", "dead relatives",
                     "almsgiving for the dead", "පින් අනුමෝදන්", "පින් දෙන", "මතක බණ", "මතක දාන", "තිරෝකුඩ්ඩ", "මියගිය අයට"],
        "facts": (
            "Khp 7 (තිරෝකුඩ්ඩ සූත්‍රය): departed relatives (මියගිය ඥාතීන්) rejoice in gifts given on their behalf; weeping and grief do not "
            "help them, but a gift well placed in the Sangha does. The words used: 'Idam me natinam hotu, sukhita hontu natayo' (ඉදං මේ "
            "ඤාතීනං හෝතු, සුඛිතා හොන්තු ඤාතයෝ): may this be for my relatives, may my relatives be happy. AN 10.177: such a gift reaches "
            "those reborn in the realm of departed spirits (ප්‍රේත ලෝකය), not other realms, but the giver never goes without the fruit.\n"
            "How: do something good, such as giving alms (දානය), keeping precepts or listening to Dhamma, then with a calm mind wish that "
            "the departed may rejoice in that merit (පින් අනුමෝදන් වේවා). In Sri Lanka the family commonly holds a sermon (මතක බණ) about the "
            "sixth day and an almsgiving (මතක දානය) on the seventh day, at three months and at one year. These days are custom, not a rule "
            "of the Buddha."
        ),
    },
    {
        "title": "Rebirth without a self", "title_si": "ආත්මයක් නැතිව පුනර්භවය",
        "ref": "Mahatanhasankhaya Sutta, MN 38, and Milindapanha", "sc": "mn38",
        "keywords": ["who is reborn", "what is reborn", "rebirth", "reborn", "without a self", "without a soul", "reincarnat",
                     "නැවත උපදි", "නැවත ඉපද", "පුනර්භව", "පුනරුත්පත්ති"],
        "facts": (
            "MN 38: the monk Sati said the same consciousness travels from life to life. The Buddha corrected him: consciousness (විඤ්ඤාණය) "
            "arises only through conditions. So no soul crosses over (ආත්මයක් එහා මෙහා යන්නේ නැත); craving and kamma are the conditions for a new "
            "birth (තණ්හාව සහ කර්මය හේතුවෙන් නව උපතක් සිදු වේ). Milindapanha: the one reborn is neither the same nor another (එයම ද නොවේ, අන් "
            "අයෙක් ද නොවේ), as one lamp is lit from another without anything passing over (එක් පහනකින් තවත් පහනක් දල්වනවා සේ). When craving "
            "ends, there is no further birth."
        ),
    },
    {
        "title": "Serenity and insight meditation", "title_si": "සමථ සහ විදර්ශනා භාවනාව",
        "ref": "Vijjabhagiya Sutta, AN 2.31, and Yuganaddha Sutta, AN 4.170", "sc": "an4.170",
        "keywords": ["samatha", "vipassana", "serenity", "insight meditation", "difference between samatha", "සමථ", "විදර්ශනා", "විපස්සනා"],
        "facts": (
            "Samatha (සමථ, serenity) calms and gathers the mind on one object, such as the breath or metta; it develops the mind and leads to the "
            "giving up of lust (රාගය). Vipassana (විදර්ශනා, insight) sees body and mind as impermanent, unsatisfactory and not-self (අනිත්‍ය, "
            "දුක්ඛ, අනාත්ම); it develops wisdom and leads to the giving up of ignorance (අවිද්‍යාව). AN 4.170: the path may open with serenity "
            "first, with insight first, or with both joined together (යුගනද්ධ). They support each other and are not rivals."
        ),
    },
    {
        "title": "The ten perfections", "title_si": "දස පාරමිතා",
        "ref": "Buddhavamsa 2 and Cariyapitaka", "sc": "",
        "keywords": ["ten perfections", "perfections", "paramita", "parami", "පාරමිතා", "පාරමී"],
        "facts": (
            "Qualities a Bodhisatta completes on the way to Buddhahood: 1. giving (දාන), 2. virtue (සීල), 3. renunciation (නෙක්ඛම්ම), "
            "4. wisdom (පඤ්ඤා, ප්‍රඥාව), 5. energy (විරිය, වීර්යය), 6. patience (ඛන්ති, ඉවසීම), 7. truthfulness (සච්ච, සත්‍යය), "
            "8. determination (අධිට්ඨාන, අධිෂ්ඨානය), 9. loving-kindness (මෙත්තා, මෛත්‍රිය), 10. equanimity (උපෙක්ඛා, උපේක්ෂාව)."
        ),
    },
    {
        "title": "Offering flowers and honouring the Bodhi tree", "title_si": "මල් පූජාව සහ බෝධි පූජාව",
        "ref": "Mahaparinibbana Sutta, DN 16, and Dhammapada 195-196", "sc": "dn16",
        "keywords": ["offer flowers", "offering flowers", "flower offering", "bodhi puja", "bodhi pooja", "bodhi tree", "worship the bodhi", "මල් පූජා", "බෝධි පූජා", "පහන් පූජා", "බෝධිය"],
        "facts": (
            "Flowers, lamps and water are offered out of respect and gratitude (ගෞරවය සහ කෘතගුණ සැලකීම) for the Buddha's qualities, not to ask "
            "him for favours. Dhp 195-196: the merit of honouring those worthy of honour cannot be measured. Offering a flower, one also "
            "reflects that this body will fade as the flower fades (මේ මල පරවන්නා සේ මේ කයත් දිරා යයි). DN 16: the highest honour to the "
            "Buddha is to live by the Dhamma (ප්‍රතිපත්ති පූජාව).\n"
            "The Bodhi tree is honoured because the Buddha awakened beneath one. Bodhi puja as done today, with water, flowers, lamps and "
            "chanting, is a Sri Lankan tradition that grew over time. It can calm the mind and gather merit, but no sutta promises that it "
            "removes planetary bad luck or illness."
        ),
    },
    {
        "title": "Gods and offerings to them", "title_si": "දෙවියන් සහ දේව පූජා",
        "ref": "Uposatha Sutta, AN 3.70, Mahaparinibbana Sutta, DN 16, and Dhammapada 188-192", "sc": "an3.70",
        "keywords": ["deities", "deity", "gods", "devas", "deva worship", "worship god", "දෙවිය", "දෙවිවරු", "දේවාල", "දේව පූජා"],
        "facts": (
            "The suttas accept that devas (දෙවිවරු) exist, but they too are impermanent, are reborn, and cannot give liberation (නිවන ලබා දිය "
            "නොහැක). Dhp 188-192: frightened people go to many refuges, but the safe refuge is the Buddha, Dhamma and Sangha. AN 3.70: one "
            "recollects the faith, virtue, learning, generosity and wisdom by which devas came to be so. DN 16: a wise person gives to the virtuous "
            "and shares that merit with the local devas (දෙවියන්ට පින් අනුමෝදන් කිරීම). So respect and sharing merit fit the teaching; "
            "relying on gods in place of the Triple Gem and one's own actions does not. Animal sacrifice breaks the first precept."
        ),
    },
    {
        "title": "Astrology and lucky times", "title_si": "කේන්දර සහ නැකත්",
        "ref": "Nakkhatta Jataka, Ja 49, Pubbanha Sutta, AN 3.155, and DN 2", "sc": "ja49",
        "keywords": ["astrolog", "horoscope", "auspicious time", "lucky time", "planets", "omens", "fortune tell", "කේන්දර", "නැකත", "නැකැත්", "ග්‍රහ", "අපල", "ජ්‍යොති"],
        "facts": (
            "Ja 49: a family missed a wedding because an ascetic called the day unlucky; the verse says that good fortune passes by the fool who "
            "waits for the stars; the good itself is its own lucky star, and what can the stars do? (යහපතම යහපතට නැකතයි, තාරකා කුමක් කරන්නද?) "
            "AN 3.155: whoever acts well by body, speech and mind in the morning, at noon or in the evening has a good morning, noon "
            "or evening. DN 2 lists astrology and fortune-telling among wrong ways for monks to earn a living. Lay people are not forbidden to "
            "follow custom, and many in Sri Lanka use nakath at New Year and weddings, but the teaching puts one's own actions (තමන්ගේ "
            "ක්‍රියා) above the stars."
        ),
    },
    {
        "title": "Eating meat and fish", "title_si": "මස් මාළු අනුභවය",
        "ref": "Jivaka Sutta, MN 55, Vanijja Sutta, AN 5.177, and Amagandha Sutta, Snp 2.2", "sc": "mn55",
        "keywords": ["meat", "vegetarian", "eating fish", "eating animals", "vegan", "මස් ", "මාළු", "නිර්මාංශ"],
        "facts": (
            "Killing breaks the first precept; eating meat is not itself named as a breach. MN 55: a monk may not eat meat if he has seen, "
            "heard or suspects that the animal was killed for him (දැක, අසා හෝ සැක කර ඇති විට); otherwise he may. This is called "
            "threefold purity (ත්‍රිකෝටි පාරිශුද්ධිය). One who has an animal killed for the Buddha or his disciples makes much demerit. "
            "AN 5.177: a lay follower should not trade in meat, living beings, weapons, intoxicants or poisons. Snp 2.2: cruelty and "
            "deceit defile a person, not meat. Views differ: many Buddhists choose to eat no meat out of compassion (කරුණාව), which is praiseworthy "
            "but not required."
        ),
    },
    {
        "title": "Abortion", "title_si": "ගබ්සාව",
        "ref": "First precept, AN 8.39; Vinaya, Parajika 3; Mahatanhasankhaya Sutta, MN 38", "sc": "mn38",
        "keywords": ["abortion", "terminate a pregnancy", "termination of pregnancy", "miscarriage", "ගබ්සා"],
        "facts": (
            "MN 38 describes conception as the coming together of mother, father and a being to be reborn, and the Vinaya (Parajika 3) counts "
            "human life from the first consciousness in the womb. So deliberate abortion is traditionally held to break the first precept "
            "(ප්‍රාණඝාතය). A miscarriage is not a deed and carries no blame (ස්වභාවිකව ගබ්සා වීම වරදක් නොවේ). Kamma depends on intention and "
            "circumstances, and when the mother's life is in danger the question is hard, so views differ. Do not condemn anyone: whoever has "
            "been through it deserves compassion, and good can be done from now on. Someone who is pregnant and worried should speak "
            "to a doctor (වෛද්‍යවරයෙක්) and someone they trust."
        ),
    },
    {
        "title": "Women and awakening", "title_si": "කාන්තාවන් සහ නිවන",
        "ref": "Gotami Sutta, AN 8.51, Soma Sutta, SN 5.2, and Therigatha", "sc": "an8.51",
        "keywords": ["women", "can women", "women attain", "woman", "female", "nuns", "bhikkhuni", "කාන්තා", "ස්ත්‍රී", "ගැහැනු", "භික්ෂුණී", "මෙහෙණ"],
        "facts": (
            "Yes, women can. AN 8.51: asked by Ananda, the Buddha says that women who go forth can realise stream-entry, once-return, "
            "non-return and arahantship (සෝවාන්, සකදාගාමී, අනාගාමී, අරහත් ඵල). SN 5.2: the nun Soma says that womanhood makes no difference when the mind is "
            "well concentrated and sees the Dhamma. The Therigatha (ථේරී ගාථා) holds the verses of awakened nuns. Khema (ඛේමා) was foremost in wisdom and "
            "Uppalavanna (උප්පලවණ්ණා) in psychic powers."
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
