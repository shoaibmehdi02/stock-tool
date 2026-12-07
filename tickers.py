"""Top ~100 US-listed companies by market cap (approximate, late 2026).
Edit this list freely - add or remove tickers (Yahoo Finance symbols)."""

TOP_100 = [
    "NVDA", "AAPL", "GOOGL", "MSFT", "AMZN", "AVGO", "META", "TSLA", "BRK-B", "LLY",
    "JPM", "WMT", "V", "ORCL", "MA", "XOM", "NFLX", "COST", "JNJ", "PLTR",
    "HD", "ABBV", "BAC", "PG", "AMD", "UNH", "KO", "GE", "CVX", "CSCO",
    "WFC", "IBM", "CRM", "MS", "TMUS", "PM", "AXP", "GS", "MU", "ABT",
    "LIN", "MCD", "DIS", "RTX", "T", "MRK", "PEP", "INTU", "UBER", "CAT",
    "NOW", "ISRG", "VZ", "BKNG", "TMO", "QCOM", "C", "SCHW", "BLK", "APP",
    "ANET", "AMGN", "TXN", "SPGI", "BA", "ACN", "GILD", "BSX", "NEE", "ADBE",
    "LRCX", "PFE", "AMAT", "SYK", "KLAC", "TJX", "DHR", "HON", "UNP", "PGR",
    "LOW", "ETN", "COF", "PANW", "DE", "MDT", "CRWD", "BX", "ADP", "COP",
    "LMT", "KKR", "CMCSA", "VRTX", "MO", "PLD", "SO", "CB", "ADI", "HCA",
]

# Fallback names (Yahoo sometimes blocks the company-info request on cloud servers)
NAMES = {
    "NVDA": "Nvidia", "AAPL": "Apple", "GOOGL": "Alphabet (Google)", "MSFT": "Microsoft", "AMZN": "Amazon",
    "AVGO": "Broadcom", "META": "Meta Platforms", "TSLA": "Tesla", "BRK-B": "Berkshire Hathaway", "LLY": "Eli Lilly",
    "JPM": "JPMorgan Chase", "WMT": "Walmart", "V": "Visa", "ORCL": "Oracle", "MA": "Mastercard",
    "XOM": "Exxon Mobil", "NFLX": "Netflix", "COST": "Costco", "JNJ": "Johnson & Johnson", "PLTR": "Palantir",
    "HD": "Home Depot", "ABBV": "AbbVie", "BAC": "Bank of America", "PG": "Procter & Gamble", "AMD": "AMD",
    "UNH": "UnitedHealth", "KO": "Coca-Cola", "GE": "GE Aerospace", "CVX": "Chevron", "CSCO": "Cisco",
    "WFC": "Wells Fargo", "IBM": "IBM", "CRM": "Salesforce", "MS": "Morgan Stanley", "TMUS": "T-Mobile US",
    "PM": "Philip Morris", "AXP": "American Express", "GS": "Goldman Sachs", "MU": "Micron", "ABT": "Abbott",
    "LIN": "Linde", "MCD": "McDonald's", "DIS": "Disney", "RTX": "RTX", "T": "AT&T",
    "MRK": "Merck", "PEP": "PepsiCo", "INTU": "Intuit", "UBER": "Uber", "CAT": "Caterpillar",
    "NOW": "ServiceNow", "ISRG": "Intuitive Surgical", "VZ": "Verizon", "BKNG": "Booking Holdings", "TMO": "Thermo Fisher",
    "QCOM": "Qualcomm", "C": "Citigroup", "SCHW": "Charles Schwab", "BLK": "BlackRock", "APP": "AppLovin",
    "ANET": "Arista Networks", "AMGN": "Amgen", "TXN": "Texas Instruments", "SPGI": "S&P Global", "BA": "Boeing",
    "ACN": "Accenture", "GILD": "Gilead", "BSX": "Boston Scientific", "NEE": "NextEra Energy", "ADBE": "Adobe",
    "LRCX": "Lam Research", "PFE": "Pfizer", "AMAT": "Applied Materials", "SYK": "Stryker", "KLAC": "KLA",
    "TJX": "TJX", "DHR": "Danaher", "HON": "Honeywell", "UNP": "Union Pacific", "PGR": "Progressive",
    "LOW": "Lowe's", "ETN": "Eaton", "COF": "Capital One", "PANW": "Palo Alto Networks", "DE": "Deere",
    "MDT": "Medtronic", "CRWD": "CrowdStrike", "BX": "Blackstone", "ADP": "ADP", "COP": "ConocoPhillips",
    "LMT": "Lockheed Martin", "KKR": "KKR", "CMCSA": "Comcast", "VRTX": "Vertex Pharma", "MO": "Altria",
    "PLD": "Prologis", "SO": "Southern Co", "CB": "Chubb", "ADI": "Analog Devices", "HCA": "HCA Healthcare",
}
