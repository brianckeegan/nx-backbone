"""Who sat on the boards of the S&P 500 on December 31, 2025.

Used by ``build_datasets.py``.  Everything comes from filings with the U.S.
Securities and Exchange Commission (SEC):

1. **Companies:** what the SPDR S&P 500 ETF Trust held on that day.
2. **People:** the insider reports (Forms 3, 4 and 5) of 2024 to June 2026, where
   everyone who reports has a number (CIK) and says whether they are a director.
3. **Boards:** the signatures under the annual reports.  A report shows when someone
   was a director, not until when, but the whole board signs the annual report.  For
   a company whose report is not from the first three months of 2026, the reports on
   both sides of December 31 are used.

The tables ``CHIEFS``, ``STAYED`` and ``NO_REPORTS`` hold what these files do not
say.  They were filled by reading proxy statements and signature pages.

The SEC wants a contact address in every request and at most ten requests a second.
The first run asks for two a second and takes about ten minutes.
"""

import csv
import datetime
import gzip
import html
import io
import json
import re
import time
import unicodedata
import urllib.request
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter, defaultdict

DAY = "2025-12-31"
SETS = "https://www.sec.gov/files/{}/data/insider-transactions-data-sets/{}_form345.zip"
QUARTERS = {f"{y}q{q}": "structureddata" for y in (2024, 2025) for q in (1, 2, 3, 4)}
QUARTERS |= {"2026q1": "structureddata", "2026q2": "datastandardsinnovation"}
FUND = (
    "https://www.sec.gov/Archives/edgar/data/884394/000141036826020131/primary_doc.xml"
)
TICKERS = "https://www.sec.gov/files/company_tickers.json"
FILINGS = "https://data.sec.gov/submissions/CIK{}.json"
ARCHIVE = "https://www.sec.gov/Archives/edgar/data/{}/{}/{}"

# Companies that the fund and the SEC spell too differently.
COMPANIES = {
    "Amazon.com Inc": 1018724,
    "W R Berkley Corp": 11544,
    "CH Robinson Worldwide Inc": 1043277,
    "Cooper Cos Inc/The": 711404,
    "DR Horton Inc": 882184,
    "JB Hunt Transport Services Inc": 728535,
    "Estee Lauder Cos Inc/The": 1001250,
    "Lowe's Cos Inc": 60667,
    "Marsh & McLennan Cos Inc": 62709,
    "T Rowe Price Group Inc": 1113169,
    "Charles Schwab Corp/The": 316709,
    "A O Smith Corp": 91142,
    "TJX Cos Inc/The": 109198,
    "Travelers Cos Inc/The": 86312,
    "Vertex Pharmaceuticals Inc": 875320,
    "Williams Cos Inc/The": 107263,
    "CRH PLC": 849395,
}
# On the board by the end of 2025, but their reports of that time name only their
# office, mostly chief executive, or do not exist.
CHIEFS = {
    (66740, 1350633),  # 3M Co: Brown
    (91142, 1771264),  # A O Smith Corp: Shafer
    (2969, 1411350),  # Air Products and Chemicals Inc: Menezes
    (1748790, 1413007),  # Amcor PLC: Konieczny
    (1410636, 1927369),  # American Water Works Co Inc: Griffith
    (8670, 1608466),  # Automatic Data Processing Inc: Black
    (866787, 1657348),  # AutoZone Inc: Daniele
    (9389, 1638254),  # Ball Corp: Lewis
    (10795, 1621793),  # Becton Dickinson & Co: Polen
    (1067983, 1646348),  # Berkshire Hathaway Inc: Abel
    (1383312, 1296187),  # Broadridge Financial Solutions Inc: Gokey
    (721371, 1687858),  # Cardinal Health Inc: Hollar
    (1058090, 1716538),  # Chipotle Mexican Grill Inc: Boatwright
    (315189, 1556144),  # Deere & Co: May
    (1090012, 1555889),  # Devon Energy Corp: Gaspar
    (936340, 1891662),  # DTE Energy Co: Harris
    (920522, 1654413),  # Essex Property Trust Inc: Kleiman
    (1001250, 1955038),  # Estee Lauder Cos Inc/The: De
    (746515, 1303014),  # Expeditors International of Washington Inc: Wall
    (1136893, 1672787),  # Fidelity National Information Services Inc: Ferris
    (798354, 1534574),  # Fiserv Inc: Lyons
    (1659166, 1876361),  # Fortive Corp: Soroye
    (40987, 1708996),  # Genuine Parts Co: Stengel
    (49071, 2006065),  # Humana Inc: Rechtin
    (49196, 1251487),  # Huntington Bancshares Inc/OH: Torgow
    (51434, 1485532),  # International Paper Co: Silvernail
    (728535, 1406572),  # JB Hunt Transport Services Inc: Simpson
    (833444, 1364231),  # Johnson Controls International plc: Weidemanis
    (1506307, 1033442),  # Kinder Morgan Inc: Smith
    (319201, 1196898),  # KLA Corp: Wallace
    (707549, 1343600),  # Lam Research Corp: Archer
    (60086, 1953579),  # Loews Corp: Tisch
    (62709, 1580963),  # Marsh & McLennan Cos Inc: Doyle
    (63754, 1644562),  # McCormick & Co Inc/MD: Foley
    (73309, 1706490),  # Nucor Corp: Topalian
    (906163, 1234014),  # NVR Inc: Bailey
    (906163, 1212711),  # NVR Inc: Saville
    (1413447, 2066642),  # NXP Semiconductors NV: Sotomayor
    (1341439, 2071873),  # Oracle Corp: Magouyrk
    (1341439, 2071965),  # Oracle Corp: Sicilia
    (723531, 1420794),  # Paychex Inc: Gibson
    (945841, 1693782),  # Pool Corp: Arvan
    (922224, 1488215),  # PPL Corp: Sorgi
    (1126328, 1278726),  # Principal Financial Group Inc: Strable-Soethout
    (1045609, 1960640),  # Prologis Inc: Letter
    (1137774, 1795452),  # Prudential Financial Inc: Sullivan
    (884887, 1568915),  # Royal Caribbean Cruises Ltd: Liberty
    (92122, 1195423),  # Southern Co/The: Womack
    (1113169, 1693713),  # T Rowe Price Group Inc: Sharps
    (1116132, 1607592),  # Tapestry Inc: Crevoiserat
    (1094285, 1555599),  # Teledyne Technologies Inc: Bobb
    (100493, 1415534),  # Tyson Foods Inc: King
    (1403568, 1866021),  # Ulta Beauty Inc: Steelman
    (104169, 1696737),  # Walmart Inc: Furner
    (823768, 1523568),  # Waste Management Inc: Fish
}
# Signed the report before December 31 but not the one after it, and were still on
# the board on that day: they left at a meeting in 2026.
STAYED = {
    (1467373, 1495757),  # Accenture PLC: Ardila
    (6281, 1795645),  # Analog Devices Inc: Wee
    (10795, 1261141),  # Becton Dickinson & Co: Burzik
    (10795, 1382031),  # Becton Dickinson & Co: Fraser
    (721371, 1179497),  # Cardinal Health Inc: Kenny
    (858877, 1215315),  # Cisco Systems Inc: Schulman
    (23217, 1450656),  # Conagra Brands Inc: Connolly
    (900075, 1429516),  # Copart Inc: Liaw
    (882184, 1251158),  # DR Horton Inc: Buchanan
    (1001250, 1050985),  # Estee Lauder Cos Inc/The: Forester
    (1048911, 2005074),  # FedEx Corp: Davila
    (898293, 1342518),  # Jabil Inc: Walters
    (898293, 1981820),  # Jabil Inc: Siminoff
    (779152, 1610501),  # Jack Henry & Associates Inc: Foss
    (723125, 1224905),  # Micron Technology Inc: Beyer
    (723125, 1565570),  # Micron Technology Inc: Mccarthy
    (1341439, 1106231),  # Oracle Corp: Conrades
    (1341439, 1192761),  # Oracle Corp: Seligman
    (1327567, 1565570),  # Palo Alto Networks Inc: Mccarthy
    (720005, 1500125),  # Raymond James Financial Inc: Johnson
    (100493, 1200996),  # Tyson Foods Inc: Mcnamara
    (1403161, 1630253),  # Visa Inc: Laguarta
}
# Directors who filed no insider report for the company.
NO_REPORTS = {
    "Alliant Energy Corp": {"Carol P. Sanders": 1343486},
    "Apollo Global Management Inc": {"Patrick Toomey": None},
    "Berkshire Hathaway Inc": {
        "Howard G. Buffett": None,
        "Susan A. Buffett": None,
        "Stephen B. Burke": 1203694,
        "Kenneth I. Chenault": 1180524,
        "Christopher C. Davis": 1350384,
        "Susan L. Decker": 1234655,
        "Thomas S. Murphy, Jr.": None,
        "Wallace R. Weitz": 911742,
    },
    "Franklin Resources Inc": {"Rupert H. Johnson, Jr.": 1010261},
    "Host Hotels & Resorts Inc": {"Richard E. Marriott": None},
    "IQVIA Holdings Inc": {"Todd B. Sisitsky": 1407884},
    "Kinder Morgan Inc": {
        "Ted A. Gardner": 1228680,
        "Anthony W. Hall": None,
        "Steven J. Kean": None,
        "Arthur C. Reichstetter": None,
    },
    "MGM Resorts International": {"Barry Diller": 927067},
    "Morgan Stanley": {"Hironori Kamezawa": 1862786, "Masato Miyachi": None},
    "T-Mobile US Inc": {
        "Timotheus Höttges": None,
        "Christian P. Illek": None,
        "Raphael Kübler": None,
        "Thorsten Langheim": None,
        "Dominique Leroy": None,
    },
    "Tapestry Inc": {"Annabelle Yu Long": 1662661},
    "Tesla Inc": {"JB Straubel": 1494727},
    "United Airlines Holdings Inc": {"Richard Johnsen": None},
    "United Rentals Inc": {"Michael J. Kneeland": 1265485},
}

# Names that the reports write surname first and the signatures not clearly enough.
NAMES = {
    "0001044584": "S. P. Johnson IV",
    "0001174963": "Sally Jewell",
    "0001180495": "Ronald P. O'Hanley",
    "0001180610": "Maggie Wilderotter",
    "0001182051": "Rudy F. de Leon",
    "0001183597": "Tunç Doluca",
    "0001185947": "A. D. David Mackay",
    "0001213577": "J. C. Watts Jr.",
    "0001275613": "Kurt P. Kuehn",
    "0001351761": "John B. Hill III",
    "0001613133": "Mary Lynn Ferguson-McHugh",
    "0001680881": "April Miller Boise",
    "0001691983": "Judith Amanda Sourry Knox",
    "0001704666": "Kaes Van't Hof",
    "0001795545": "Ganesh Ramaswamy",
    "0001892179": "Ellen de Brabander",
    "0001899671": "Kelly Campbell",
    "0001930818": "Julia Denman",
    "0002013082": "Jim Mintern",
    "0002034202": "Luiz Antonio dos Santos Pretti",
    "0002048488": "Jonathan D. Rolph",
    "0002099648": "Dylan Jadeja",
}

COMMON = set(
    "inc corp co plc ltd the company corporation incorporated limited holdings holding "
    "group nv sa new de llc lp trust class cl a b c com and".split()
)
SUFFIXES = {"JR", "SR", "II", "III", "IV", "V", "MD", "PHD", "DR", "ESQ", "CPA"}
SUFFIXES |= {"THE", "HON", "GEN", "ADM"}
FIRM = re.compile(
    r"\b(l\.?l?\.?[pc]\.?|llc|inc|fund|partners|trust|corp|corporation|holdings?|bank|"
    r"management|partnership|ltd|gmbh|ag|b\.?v|publications|group|capital|limited|s\.?a|company|gp|"
    r"foundation|investments?|advisors?|SPV-2)\b",
    re.I,
)
NOT_A_NAME = re.compile(
    r"\b(director|chair\w*|chief|officer|president|vice|principal|attorney|fact|"
    r"dated?|signature|title|name|pursuant|securities|exchange|act|report|company|inc|"
    r"corporation|corp|group|table|contents|page|january|february|march|april|june|"
    r"july|august|september|october|november|december|by|controller|treasurer|"
    r"secretary|accounting|financial|executive|board|lead|independent|member|"
    r"capacity|capacities|requirements|registrant|persons|behalf|llc|plc|ltd|trust|"
    r"holdings|counsel|general|form|item|exhibit|trustees?|manager|the|and|of|as|in|"
    r"on|to|energy|bank|partners?|limited|additional|directors|information|bancorp|"
    r"prairie)\b",
    re.I,
)
PARTICLES = {
    "de",
    "van",
    "von",
    "der",
    "la",
    "du",
    "del",
    "den",
    "di",
    "da",
    "bin",
    "al",
}


class Sec:
    """Downloads that name a contact, two a second, kept in *folder*."""

    def __init__(self, folder, contact):
        self.folder, self.contact, self.next = folder, contact, 0.0

    def __call__(self, url, keep=None):
        """The bytes at *url*, or what *keep* leaves of them."""
        path = self.folder / re.sub(r"\W+", "_", url)[-150:]
        if not path.exists():
            if not self.contact:
                raise SystemExit("set SEC_CONTACT to an address the SEC can write to")
            time.sleep(max(0.0, self.next - time.monotonic()))
            self.next = time.monotonic() + 0.5
            agent = f"nx-backbone dataset builder {self.contact}"
            headers = {"User-Agent": agent, "Accept-Encoding": "gzip"}
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=120) as response:
                data = response.read()
                if response.headers.get("Content-Encoding") == "gzip":
                    data = gzip.decompress(data)
            path.write_bytes(keep(data) if keep else data)
        return path.read_bytes()


def table(archive, name):
    text = io.TextIOWrapper(archive.open(name), "utf-8", errors="replace")
    return csv.DictReader(text, delimiter="\t")


def date(text):
    return datetime.datetime.strptime(text, "%d-%b-%Y").date().isoformat()


# -- names ------------------------------------------------------------------------
def words(name):
    """Capital letters only, without accents: ``O'Neill, José`` is ONEILL, JOSE."""
    name = unicodedata.normalize("NFKD", name)
    name = "".join(c for c in name if not unicodedata.combining(c)).upper()
    return re.findall(r"[A-Z]+", re.sub(r"['’.]", "", name))


def tidy(text):
    """Join names in small capitals, which arrive as ``J OHN S MITH``."""
    return re.sub(r"\b([A-Z]) ([A-Z]{2,})\b", r"\1\2", text)


def appears(name, text):
    """Whether *name*, surname first, is in *text*, first name first."""
    parts = [w for w in words(name) if w not in SUFFIXES]
    for k in (1, 2):  # a surname can have two words
        if len(parts) <= k:
            break
        first = parts[k]
        for match in re.finditer(rf"\b{' '.join(parts[:k])}\b", text):
            before = text[max(0, match.start() - 60) : match.start()]
            if re.search(rf"\b{first[:3]}", before):
                return True
            if re.search(rf"\b{first[0]}[A-Z]*\b", before[-30:]):
                return True
    return False


def closeness(name, spelling):
    """How well *name*, surname first, fits a written name: 0 is not at all."""
    parts = [w for w in words(name) if w not in SUFFIXES]
    written = [w for w in words(spelling) if w not in SUFFIXES]
    best = 0
    for k in range(1, len(parts)):
        surname = "".join(parts[:k])  # O HANLEY is O'Hanley
        ends = (n for n in range(1, len(written)) if "".join(written[n:]) == surname)
        given = written[: next(ends, 0)]
        if not given:
            continue
        first, middle = parts[k], parts[k + 1 : k + 2]
        if given[0] == first:
            score = 5
            if middle and len(given) > 1:
                score += 1 if middle[0][0] == given[1][0] else -1
        elif first in given or given[0][:3] == first[:3]:
            score = 3
        else:
            score = int(given[0][0] == first[0])
        best = max(best, score)
    return best


def signs(name, text):
    return appears(name, text) or appears(name, tidy(text))


def written_names(text):
    """What looks like the name of a person in the text of a signature page."""
    found = {}
    split = r"(?i)\n|/s/|[*;():]|_{2,}|\s{3,}|,(?! *(?:jr|sr|i+v?|m\.?d|ph|esq|cpa)\b)"
    for part in re.split(split, text):
        name = part.strip(" ,.*\t-–—|0123456789")
        suffix = r"(?i),?\s*\b(jr|sr|ii|iii|iv|m\.?d|ph\.?d|esq|cpa|dr|mr|ms|mrs|sir|dame)\b\.?"
        name = re.sub(suffix, "", name).strip(" ,.")
        pieces = name.split()
        if not 2 <= len(pieces) <= 6 or NOT_A_NAME.search(name):
            continue
        if re.search(r"[\d$%&@/]", name):
            continue
        if any(
            not (p[0].isupper() or p[0] in "“\"'" or p in PARTICLES) for p in pieces
        ):
            continue
        letters = words(name)
        key = (letters[0], letters[-1]) if letters else None
        if key and key[1] not in SUFFIXES and len(name) > len(found.get(key, "")):
            found[key] = name
    return list(found.values())


# -- sources ----------------------------------------------------------------------
def insiders(sec):
    """``{(company, person): reports}``, and names and symbols of the companies.

    A report is ``(filed, form, event, is a director, left, name)``.
    """
    reports, issuers = defaultdict(list), defaultdict(set)
    symbols = defaultdict(Counter)
    csv.field_size_limit(10**9)
    for quarter, place in QUARTERS.items():
        with zipfile.ZipFile(io.BytesIO(sec(SETS.format(place, quarter)))) as archive:
            filed = {r["ACCESSION_NUMBER"]: r for r in table(archive, "SUBMISSION.tsv")}
            for r in filed.values() if quarter.startswith("2025") else ():
                issuers[r["ISSUERCIK"]].add(r["ISSUERNAME"])
                symbol = r["ISSUERTRADINGSYMBOL"].upper().split(":")[-1]
                symbols[r["ISSUERCIK"]].update(re.findall(r"[A-Z][A-Z./]*", symbol)[:1])
            for r in table(archive, "REPORTINGOWNER.tsv"):
                form = filed[r["ACCESSION_NUMBER"]]
                role = r["RPTOWNER_RELATIONSHIP"]
                more = f"{r['RPTOWNER_TXT'] or ''} {r['RPTOWNER_TITLE'] or ''}"
                director = "Director" in role
                if "Other" in role and re.search(r"(?i)trustee|^\s*director", more):
                    director = True
                if re.search(r"(?i)emeritus|honorary", more):
                    director = False
                report = (
                    date(form["FILING_DATE"]),
                    form["DOCUMENT_TYPE"],
                    date(form["PERIOD_OF_REPORT"]),
                    director,
                    form["NOT_SUBJECT_SEC16"] in ("1", "true"),
                    r["RPTOWNERNAME"],
                )
                reports[form["ISSUERCIK"], r["RPTOWNERCIK"]].append(report)
    for filings in reports.values():
        filings.sort()
    return reports, issuers, symbols


def companies(sec, issuers):
    """``{CIK: name}`` of the companies in the fund."""

    def short(name):
        name = re.sub(r"/[a-z]{2,3}/?$|\\[a-z]{2}\\?$", "", name.lower())
        name = re.sub(r"['.]", "", name.replace("&", " and "))
        parts = re.findall(r"[a-z0-9]+", name)
        return "".join(p for p in parts if p not in COMMON) or "".join(parts)

    filers, listed = defaultdict(set), defaultdict(set)
    for cik, names in issuers.items():
        for name in names:
            filers[short(name)].add(cik)
    for company in json.loads(sec(TICKERS)).values():
        listed[short(company["title"])].add(f"{company['cik_str']:010d}")
    found = {}
    for holding in ET.fromstring(sec(FUND)).iterfind(".//{*}invstOrSec"):
        name = holding.findtext("{*}name")
        a, b = filers[short(name)], listed[short(name)]
        match = (a & b) or a or b
        if name in COMPANIES:
            match = {f"{COMPANIES[name]:010d}"}
        (cik,) = match  # exactly one
        found[cik] = name
    return found


def signature_page(document):
    """The text of an annual report from where the signatures start."""
    text = document.decode("utf-8", "replace")
    text = re.sub(r"(?is)<(script|style|ix:header)\b.*?</\1>", " ", text)
    text = re.sub(r"(?i)</(tr|p|div|td)>|<br[^>]*>", "\n", text)
    text = html.unescape(re.sub(r"<[^>]+>", " ", text))
    text = re.sub(r"\s*\n\s*", "\n", re.sub(r"[ \t\xa0]+", " ", text))
    start = (
        r"(?i)pursuant to the requirements of (the )?(section|securities exchange act)"
    )
    match = re.search(start, text)
    return text[match.start() if match else -30_000 :].encode()


def annual_reports(sec, cik):
    """The filing dates and signatures of the one or two reports around the day."""
    about = json.loads(sec(FILINGS.format(cik)))
    pages = [about["filings"]["recent"]]
    if min(pages[0]["filingDate"]) > "2025-01-01":
        for older in about["filings"]["files"]:
            if older["filingTo"] >= "2025-01-01":
                url = f"https://data.sec.gov/submissions/{older['name']}"
                pages.append(json.loads(sec(url)))
    filings = [
        dict(zip(page, values, strict=True))
        for page in pages
        for values in zip(*page.values(), strict=True)
    ]
    filings = [
        f
        for f in filings
        if f["form"] == "10-K" and "2025-01-01" <= f["filingDate"] <= "2026-12-01"
    ]

    def days(filing):
        filed = datetime.date.fromisoformat(filing["filingDate"])
        return abs((filed - datetime.date.fromisoformat(DAY)).days)

    chosen = [min(filings, key=days)]
    first = chosen[0]["filingDate"]
    if not DAY < first < "2026-04-01":
        early = first <= DAY
        other = [f for f in filings if (f["filingDate"] > DAY) == early]
        if other:
            chosen.append((min if early else max)(other, key=lambda f: f["filingDate"]))
    found = []
    for f in chosen:
        number = f["accessionNumber"].replace("-", "")
        url = ARCHIVE.format(int(cik), number, f["primaryDocument"])
        found.append((f["filingDate"], sec(url, signature_page).decode()))
    return about, sorted(found)


# -- boards -----------------------------------------------------------------------
def who_signed(text, people):
    """Which of *people* signed, on what part of *text*, and unexpected spellings."""
    starts = [0]
    phrase = r"(?i)requirements of|signed (below )?by|as required by"
    starts += [m.start() for m in re.finditer(phrase, text)]
    page, signed = "", set()
    for start in starts[:40]:
        part = text[start : start + 9000]
        letters = " ".join(words(part))
        some = {
            p for p, r in people.items() if any(signs(n, letters) for n in names(r))
        }
        if len(some) > len(signed):
            page, signed = part, some
    page = tidy(page)
    # A signature belongs to the closest name only: relatives can share an initial.
    fits = defaultdict(dict)
    for spelling in written_names(page):
        for p in signed:
            score = max(closeness(n, spelling) for n in names(people[p]))
            if score:
                fits[p][spelling] = score
    for p, mine in fits.items():
        rivals = [f for q, f in fits.items() if q != p]
        if all(any(f.get(k, 0) > v for f in rivals) for k, v in mine.items()):
            signed.discard(p)
    # Nicknames, married names and other spellings: one shared name will do, if it
    # belongs to only one director of the company who has no closer one.
    good = {p for p, mine in fits.items() if max(mine.values()) > 1}
    other = {}
    for name in written_names(page):
        letters = " ".join(words(name))
        if any(signs(n, letters) for r in people.values() for n in (r[0][5], r[-1][5])):
            continue
        start = page.find(name)
        near = re.sub(r"\s+", " ", page[max(0, start - 5) : start + len(name) + 70])
        if not re.search(r"(?i)director|trustee", near):
            continue
        if re.search(r"(?i)attorney|item|column|schedule|registrant", near):
            continue
        shared = {w for w in words(name) if len(w) > 3}
        some = [
            p
            for p, r in people.items()
            if p not in good
            and any(x[3] for x in r)
            and any(shared & set(words(n)) for n in names(r))
        ]
        if len(some) == 1:
            other[some[0]] = name
    return page, signed | set(other), other


def names(reports):
    return {r[5] for r in reports}


def on_the_board(reports, before, after):
    """Whether someone was a director on the day.

    *before* and *after* say if they signed the annual report on that side of the
    day; None means that there is no such report.
    """
    past = [r for r in reports if r[3] and min(r[0], r[2]) <= DAY]
    past = [r for r in past if r[0] <= DAY or r[1] == "3"]
    if not past:
        return False
    later = any(r[3] and r[0] > DAY for r in reports)
    if after or (later and not past[-1][4]):
        return True
    return bool(before) and after is None


def spelled(name):
    """``MARY MCKAY`` as a name in the text: Mary McKay."""
    if re.sub(r"\bMc", "MC", name).isupper():
        name = re.sub(r"[^\W\d_]+", lambda m: m.group().capitalize(), name)
        name = re.sub(r"['’]S\b", "'s", name)
        name = re.sub(r"\bMc([a-z])", lambda m: "Mc" + m.group(1).upper(), name)
        name = re.sub(r"\b(Ii|Iii|Iv)\b", lambda m: m.group().upper(), name)
    return re.sub(r"\s+", " ", name).strip()


def full_name(own, written):
    """The best of the ``(closeness, name)`` in *written*, or else *own* turned round."""
    # The closest, with lower case letters if possible, then the longest.
    order = sorted((w > 1, w, n.upper() != n, len(n), n) for w, n in written)
    if order and order[-1][0]:
        name = order[-1][-1]
    else:
        parts = [w for w in own.split() if w.strip(".").upper() not in SUFFIXES]
        name = " ".join([*parts[1:], parts[0]])
    name = spelled(name)
    for suffix in ("Jr", "Sr", "II", "III", "IV"):
        if suffix.upper() in re.findall(r"[A-Z]+", own.upper()):
            name = re.sub(rf"(?i),? {suffix}\b\.?", "", name)
            name += f" {suffix}." if suffix in ("Jr", "Sr") else f" {suffix}"
    return name


def boards(folder, contact):
    """Companies, people and seats.

    ``({CIK: (name, ticker, industry)}, {person: name}, {(CIK, person)})``, where a
    person is a CIK or, without one, a name.
    """
    sec = Sec(folder, contact)
    reports, issuers, symbols = insiders(sec)
    held = companies(sec, issuers)
    staff = defaultdict(dict)
    for (company, person), filings in reports.items():
        if company in held and not FIRM.search(filings[-1][5]):
            staff[company][person] = filings
    firms, seats, written = {}, set(), defaultdict(list)
    for company, name in held.items():
        about, annual = annual_reports(sec, company)
        name = re.sub(r"^(.*)/The$", r"The \1", name)
        name = re.sub(r"/[A-Z]{2}$", "", name)
        symbol = symbols[company].most_common(1)[0][0]
        firms[company] = name, symbol, about["sicDescription"]
        sides = {True: None, False: None}
        for filed, text in annual:
            page, signed, other = who_signed(text, staff[company])
            sides[filed <= DAY] = signed
            for person, spelling in other.items():
                written[person].append((2, spelling))
            for spelling in written_names(page):
                scores = {
                    p: max(closeness(n, spelling) for n in names(staff[company][p]))
                    for p in signed
                }
                for person, score in scores.items():
                    if score and score == max(scores.values()):
                        written[person].append((score, spelling))
        for person, filings in staff[company].items():
            before, after = (s if s is None else person in s for s in sides.values())
            key = int(company), int(person)
            if on_the_board(filings, before, after) or key in CHIEFS or key in STAYED:
                seats.add((company, person))
        for person, cik in NO_REPORTS.get(held[company], {}).items():
            key = f"{cik:010d}" if cik else person
            seats.add((company, key))
            written[key].append((9, person))
    people = {}
    latest = {}
    for (_, person), filings in reports.items():
        latest[person] = max(latest.get(person, ("",)), filings[-1])
    for person in {p for _, p in seats}:
        own = latest[person][5] if person in latest else person
        people[person] = NAMES.get(person) or full_name(own, written.get(person, ()))
    return firms, people, seats
