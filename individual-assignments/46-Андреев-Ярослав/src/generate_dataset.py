import random
from pathlib import Path
import pandas as pd

random.seed(42)

TOPICS = {
    "tech": {
        "bigrams": [
            "machine learning", "neural network", "source code", "graphics card",
            "operating system", "data science", "server pressure", "web network",
            "memory bank", "beta trial", "power station", "control system",
            "open code", "cloud network", "virtual machine"
        ],
        "unigrams": [
            "algorithm", "database", "python", "compiler", "hardware",
            "processor", "protocol", "debug", "framework", "kernel"
        ],
    },
    "space": {
        "bigrams": [
            "black hole", "solar system", "space station", "launch vehicle",
            "deep space", "lunar orbit", "dark matter", "rocket engine",
            "mars rover", "solar wind", "star field", "orbit rate",
            "space network", "star card", "cosmic radiation"
        ],
        "unigrams": [
            "galaxy", "planet", "asteroid", "telescope", "astronaut",
            "satellite", "gravity", "nebula", "cosmos", "supernova"
        ],
    },
    "finance": {
        "bigrams": [
            "stock market", "interest rate", "credit card", "exchange rate",
            "central bank", "mutual fund", "market pressure", "venture capital",
            "balance sheet", "gross profit", "real estate", "bond yield",
            "trade network", "cash flow", "public offering"
        ],
        "unigrams": [
            "inflation", "dividend", "portfolio", "currency", "investor",
            "equity", "mortgage", "revenue", "asset", "liquidity"
        ],
    },
    "sports": {
        "bigrams": [
            "ice hockey", "world cup", "penalty kick", "final score",
            "gold medal", "training camp", "home team", "free throw",
            "extra time", "yellow card", "win rate", "time trial",
            "team pressure", "olympic games", "overtime win"
        ],
        "unigrams": [
            "tournament", "stadium", "athlete", "coach", "goalkeeper",
            "referee", "playoff", "defender", "marathon", "trophy"
        ],
    },
    "medicine": {
        "bigrams": [
            "blood pressure", "heart rate", "immune system", "clinical trial",
            "side effects", "public health", "mental health", "medical care",
            "gene therapy", "chronic pain", "emergency room", "blood bank",
            "care network", "stem cell", "medical card"
        ],
        "unigrams": [
            "patient", "diagnosis", "vaccine", "symptom", "hospital",
            "therapy", "surgery", "infection", "doctor", "antibiotic"
        ],
    },
}

# Многозначные слова, из которых строятся биграммы в разных темах
AMBIGUOUS_WORDS = [
    "system", "network", "rate", "market", "bank", "cell", "pressure",
    "orbit", "code", "trial", "field", "power", "card", "station",
    "control", "data", "time", "score", "team", "health", "space"
]

# Фоновый словарь для разреженности
SYLLABLES_1 = ["re", "con", "pro", "de", "in", "ex", "dis", "pre", "sub", "trans"]
SYLLABLES_2 = ["ver", "lat", "mon", "tact", "form", "spect", "port", "ject", "duct", "struct"]
SYLLABLES_3 = ["ion", "ive", "ent", "al", "ous", "ing", "ed", "er", "ic", "ate"]
BACKGROUND_WORDS = [
    f"{a}{b}{c}" for a in SYLLABLES_1 for b in SYLLABLES_2 for c in SYLLABLES_3
]

all_unigrams = [w for v in TOPICS.values() for w in v["unigrams"]]

rows = []
for label, vocab in TOPICS.items():
    for _ in range(500):  # 2500 текстов (по 500 на каждый из 5 классов)
        tokens = []
        # В части текстов уникальных униграмм нет вообще — решают только биграммы
        n_uni = random.choices([0, 1, 2], weights=[0.35, 0.45, 0.20])[0]
        if n_uni > 0:
            tokens.extend(random.sample(vocab["unigrams"], k=n_uni))
        
        n_bi = random.choices([1, 2], weights=[0.55, 0.45])[0]
        tokens.extend(random.sample(vocab["bigrams"], k=n_bi))
        
        # Добавляем общие многозначные слова и немного межклассового шума
        tokens.extend(random.sample(AMBIGUOUS_WORDS, k=random.randint(3, 5)))
        if random.random() < 0.15:
            tokens.append(random.choice(all_unigrams))
            
        tokens.extend(random.sample(BACKGROUND_WORDS, k=random.randint(14, 20)))
        random.shuffle(tokens)
        rows.append({"text": " ".join(tokens), "category": label})

random.shuffle(rows)
df = pd.DataFrame(rows)

out_path = Path(__file__).resolve().parent / "texts_dataset.csv"
df.to_csv(out_path, index=False, encoding="utf-8")
print(f"Сохранено {len(df)} текстов в {out_path}")