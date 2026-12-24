// Poya days, https://www.officeholidays.com/countries/sri-lanka/2027
// Check against the government gazette each year and add the next year here.
const POYA_DAYS = [
  ["2027-01-22", "දුරුතු", "Duruthu", "துருது"],
  ["2027-02-20", "නවම්", "Navam", "நவம்"],
  ["2027-03-22", "මැදින්", "Medin", "மெதின்"],
  ["2027-04-20", "බක්", "Bak", "பக்"],
  ["2027-05-19", "වෙසක්", "Vesak", "வெசாக்"],
  ["2027-06-18", "පොසොන්", "Poson", "பொசன்"],
  ["2027-07-18", "ඇසළ", "Esala", "எசல"],
  ["2027-08-16", "නිකිණි", "Nikini", "நிகினி"],
  ["2027-09-15", "බිනර", "Binara", "பினர"],
  ["2027-10-15", "වප්", "Vap", "வப்"],
  ["2027-11-13", "ඉල්", "Il", "இல்"],
  ["2027-12-13", "උඳුවප්", "Unduvap", "உந்துவப்"],
];

const DAY_MS = 86_400_000;

/** Today in Sri Lanka as YYYY-MM-DD, whatever the visitor's own time zone. */
function sriLankaDate(now = new Date()) {
  return new Intl.DateTimeFormat("en-CA", { timeZone: "Asia/Colombo" }).format(now);
}

/** { days, name: {si, en, ta} } for the next Poya day, or null once the list runs out. */
export function nextPoya(now = new Date()) {
  const today = sriLankaDate(now);
  const found = POYA_DAYS.find(([date]) => date >= today);
  if (!found) return null;
  const [date, si, en, ta] = found;
  return { days: Math.round((Date.parse(date) - Date.parse(today)) / DAY_MS), name: { si, en, ta } };
}

/** 0 = new moon, 0.5 = full moon, counted from the new moon of 6 January 2000. */
export function moonPhase(now = new Date()) {
  const synodicMonth = 29.530588853 * DAY_MS;
  const age = (now.getTime() - Date.UTC(2000, 0, 6, 18, 14)) % synodicMonth;
  return age / synodicMonth;
}

const VERSES = [
  {
    n: "5", pali: "Na hi verena verāni, sammantīdha kudācanaṃ; averena ca sammanti, esa dhammo sanantano.",
    paliSi: "න හි වේරේන වේරානි, සම්මන්තීධ කුදාචනං; අවේරේන ච සම්මන්ති, ඒස ධම්මෝ සනන්තනෝ.",
    en: "Hatred is never stilled by hatred. It is stilled by its absence. This is an ancient law.",
    si: "වෛරයෙන් වෛරය කිසිදා නොසන්සිඳේ. සන්සිඳෙන්නේ අවෛරයෙන්මය. මෙය සනාතන ධර්මයකි.",
    ta: "பகைமையால் பகைமை ஒருபோதும் தணியாது. பகைமையின்மையாலேயே தணியும். இது என்றும் உள்ள அறம்.",
  },
  {
    n: "183", pali: "Sabbapāpassa akaraṇaṃ, kusalassa upasampadā; sacittapariyodapanaṃ, etaṃ buddhāna sāsanaṃ.",
    paliSi: "සබ්බපාපස්ස අකරණං, කුසලස්ස උපසම්පදා; සචිත්තපරියෝදපනං, ඒතං බුද්ධාන සාසනං.",
    en: "To do no evil, to cultivate good, to purify one's own mind: this is the teaching of the Buddhas.",
    si: "කිසිදු පවක් නොකිරීම, කුසල් වැඩීම, තම සිත පිරිසිදු කර ගැනීම: මෙය බුදුවරුන්ගේ අනුශාසනයයි.",
    ta: "எந்தத் தீமையும் செய்யாதிருத்தல், நன்மையை வளர்த்தல், தன் மனதைத் தூய்மையாக்குதல்: இதுவே புத்தர்களின் போதனை.",
  },
  {
    n: "204", pali: "Ārogyaparamā lābhā, santuṭṭhiparamaṃ dhanaṃ; vissāsaparamā ñāti, nibbānaṃ paramaṃ sukhaṃ.",
    paliSi: "ආරෝග්‍යපරමා ලාභා, සන්තුට්ඨිපරමං ධනං; විස්සාසපරමා ඤාති, නිබ්බානං පරමං සුඛං.",
    en: "Health is the greatest gain, contentment the greatest wealth, a trusted friend the best of kin, Nibbana the highest happiness.",
    si: "නිරෝගීකම උතුම්ම ලාභයයි. ලද දෙයින් සතුටු වීම උතුම්ම ධනයයි. විශ්වාසය උතුම්ම නෑකමයි. නිවන උතුම්ම සැපයයි.",
    ta: "ஆரோக்கியமே மிகப்பெரிய பேறு. மனநிறைவே மிகப்பெரிய செல்வம். நம்பிக்கைக்குரியவரே சிறந்த உறவினர். நிர்வாணமே உயர்ந்த இன்பம்.",
  },
  {
    n: "223", pali: "Akkodhena jine kodhaṃ, asādhuṃ sādhunā jine; jine kadariyaṃ dānena, saccenālikavādinaṃ.",
    paliSi: "අක්කෝධේන ජිනේ කෝධං, අසාධුං සාධුනා ජිනේ; ජිනේ කදරියං දානේන, සච්චේනාලිකවාදිනං.",
    en: "Overcome anger with calm, wrong with good, the miser with giving, the liar with truth.",
    si: "ක්‍රෝධය අක්‍රෝධයෙන් ද, නපුර යහපතින් ද, මසුරුකම දානයෙන් ද, බොරුව සත්‍යයෙන් ද ජය ගන්න.",
    ta: "கோபத்தை அமைதியாலும், தீமையை நன்மையாலும், கஞ்சத்தனத்தைக் கொடையாலும், பொய்யை உண்மையாலும் வெல்லுங்கள்.",
  },
  {
    n: "122", pali: "Māvamaññetha puññassa, na mantaṃ āgamissati; udabindunipātena, udakumbhopi pūrati.",
    paliSi: "මාවමඤ්ඤේථ පුඤ්ඤස්ස, න මන්තං ආගමිස්සති; උදබින්දුනිපාතේන, උදකුම්භෝපි පූරති.",
    en: "Do not think lightly of doing good, saying “it will not come to me.” Falling drop by drop, water fills the pot.",
    si: "“මට එහි විපාක නොලැබේවි” යි සිතා පින සුළු කොට නොතකන්න. බිංදුව බිංදුව වැටීමෙන් දිය කළය ද පිරේ.",
    ta: "“அது என்னை வந்தடையாது” என்று நற்செயலை அற்பமாக எண்ணாதீர்கள். துளித்துளியாக விழும் நீரால் குடமும் நிறையும்.",
  },
  {
    n: "50", pali: "Na paresaṃ vilomāni, na paresaṃ katākataṃ; attanova avekkheyya, katāni akatāni ca.",
    paliSi: "න පරේසං විලෝමානි, න පරේසං කතාකතං; අත්තනෝව අවෙක්ඛෙය්‍ය, කතානි අකතානි ච.",
    en: "Look not at the faults of others, at what they have done or left undone, but at what you yourself have done and left undone.",
    si: "අනුන්ගේ වරද ද, ඔවුන් කළ නොකළ දේ ද නොබලා, තමා කළ දේ සහ නොකළ දේ ගැන පමණක් සලකා බලන්න.",
    ta: "பிறரின் குறைகளையோ, அவர்கள் செய்ததையும் செய்யாததையுமோ பார்க்காமல், நீங்கள் செய்ததையும் செய்யாததையும் பாருங்கள்.",
  },
  {
    n: "103", pali: "Yo sahassaṃ sahassena, saṅgāme mānuse jine; ekañca jeyyamattānaṃ, sa ve saṅgāmajuttamo.",
    paliSi: "යෝ සහස්සං සහස්සේන, සඞ්ගාමේ මානුසේ ජිනේ; ඒකඤ්ච ජෙය්‍යමත්තානං, ස වේ සඞ්ගාමජුත්තමෝ.",
    en: "One may conquer a thousand times a thousand in battle, yet the one who conquers just themselves is the greatest victor.",
    si: "යුද්ධයේදී දහස් වාරයක් දහසක් මිනිසුන් දිනුවත්, තමා දිනූ තැනැත්තා ම උතුම්ම ජයග්‍රාහකයා ය.",
    ta: "போரில் ஆயிரம் முறை ஆயிரம் பேரை வென்றாலும், தன்னை வென்றவரே மிகச் சிறந்த வெற்றியாளர்.",
  },
  {
    n: "160", pali: "Attā hi attano nātho, ko hi nātho paro siyā.",
    paliSi: "අත්තා හි අත්තනෝ නාථෝ, කෝ හි නාථෝ පරෝ සියා.",
    en: "You are your own refuge. Who else could your refuge be?",
    si: "තමාට පිහිට තමා ම ය. අන් කවරෙක් නම් පිහිට වන්නේ ද?",
    ta: "உங்களுக்கு நீங்களே அடைக்கலம். வேறு யார் அடைக்கலமாக இருக்க முடியும்?",
  },
  {
    n: "276", pali: "Tumhehi kiccamātappaṃ, akkhātāro tathāgatā.",
    paliSi: "තුම්හේහි කිච්චමාතප්පං, අක්ඛාතාරෝ තථාගතා.",
    en: "You yourselves must make the effort. The Buddhas only show the way.",
    si: "උත්සාහ කළ යුත්තේ ඔබ විසින්මය. තථාගතයන් වහන්සේලා මග පෙන්වන සේක.",
    ta: "முயற்சி செய்ய வேண்டியது நீங்களே. புத்தர்கள் வழியை மட்டுமே காட்டுகிறார்கள்.",
  },
  {
    n: "354", pali: "Sabbadānaṃ dhammadānaṃ jināti, sabbarasaṃ dhammaraso jināti.",
    paliSi: "සබ්බදානං ධම්මදානං ජිනාති, සබ්බරසං ධම්මරසෝ ජිනාති.",
    en: "The gift of the Dhamma surpasses every gift. The taste of the Dhamma surpasses every taste.",
    si: "ධර්ම දානය සියලු දාන පරදවයි. ධර්ම රසය සියලු රස පරදවයි.",
    ta: "தம்ம தானம் எல்லா தானங்களையும் விஞ்சும். தம்மத்தின் சுவை எல்லாச் சுவைகளையும் விஞ்சும்.",
  },
];

export function verseOfTheDay(now = new Date()) {
  return VERSES[Math.floor(Date.parse(sriLankaDate(now)) / DAY_MS) % VERSES.length];
}
