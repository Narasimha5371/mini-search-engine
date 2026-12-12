"""Fetch 150+ Wikipedia articles via MediaWiki API with an offline synthetic fallback."""

from __future__ import annotations

import argparse
import json
import re
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

MEDIAWIKI_API = "https://en.wikipedia.org/w/api.php"
USER_AGENT = "MiniSearchEngine/1.0 (Educational Information Retrieval Project)"

DOMAIN_TOPICS: dict[str, list[str]] = {
    "Space Exploration": [
        "James Webb Space Telescope",
        "Hubble Space Telescope",
        "Apollo 11",
        "Voyager 1",
        "Mars Exploration Rover",
        "Perseverance (rover)",
        "Curiosity (rover)",
        "International Space Station",
        "SpaceX Starship",
        "Falcon 9",
        "Artemis program",
        "Saturn V",
        "Kepler space telescope",
        "Exoplanet",
        "Black hole",
        "Event Horizon Telescope",
        "Cassini-Huygens",
        "New Horizons",
        "Parker Solar Probe",
        "Juno (spacecraft)",
        "Chandrayaan-3",
        "Europa Clipper",
        "Orbital mechanics",
        "Rocket propulsion",
        "Space Shuttle",
        "Sputnik 1",
        "Cosmic microwave background",
        "Gravitational wave",
    ],
    "Artificial Intelligence": [
        "Artificial intelligence",
        "Machine learning",
        "Deep learning",
        "Artificial neural network",
        "Transformer (deep learning architecture)",
        "Large language model",
        "Natural language processing",
        "Computer vision",
        "Reinforcement learning",
        "Backpropagation",
        "Convolutional neural network",
        "Recurrent neural network",
        "Gradient descent",
        "Support vector machine",
        "Random forest",
        "Decision tree learning",
        "K-means clustering",
        "Principal component analysis",
        "Generative adversarial network",
        "Diffusion model",
        "Attention (machine learning)",
        "Alan Turing",
        "Turing test",
        "AlphaGo",
        "Autonomous car",
        "Robotics",
        "Information retrieval",
        "Tf-idf",
    ],
    "World History": [
        "Roman Empire",
        "Roman Republic",
        "Julius Caesar",
        "Augustus",
        "Fall of the Western Roman Empire",
        "Byzantine Empire",
        "Ancient Greece",
        "Alexander the Great",
        "Ancient Egypt",
        "Mesopotamia",
        "Silk Road",
        "Mongol Empire",
        "Genghis Khan",
        "Renaissance",
        "Industrial Revolution",
        "Age of Enlightenment",
        "French Revolution",
        "American Revolution",
        "Printing press",
        "Ottoman Empire",
        "Ming dynasty",
        "Han dynasty",
        "Maurya Empire",
        "Indus Valley Civilisation",
        "World War I",
        "World War II",
        "Cold War",
        "Magna Carta",
    ],
    "Financial Markets": [
        "Stock market",
        "New York Stock Exchange",
        "NASDAQ",
        "Central bank",
        "Federal Reserve",
        "Monetary policy",
        "Inflation",
        "Interest rate",
        "Bond (finance)",
        "Government bond",
        "Derivative (finance)",
        "Option (finance)",
        "Futures contract",
        "Exchange-traded fund",
        "Mutual fund",
        "Index fund",
        "Market liquidity",
        "Market capitalization",
        "Initial public offering",
        "Venture capital",
        "Foreign exchange market",
        "Cryptocurrency",
        "Apple Inc.",
        "S&P 500",
        "Dow Jones Industrial Average",
        "2008 financial crisis",
        "Great Depression",
        "Efficient-market hypothesis",
    ],
    "Climate Science": [
        "Climate change",
        "Global warming",
        "Greenhouse effect",
        "Greenhouse gas",
        "Carbon dioxide",
        "Methane",
        "Paris Agreement",
        "Intergovernmental Panel on Climate Change",
        "Renewable energy",
        "Solar power",
        "Wind power",
        "Hydroelectricity",
        "Geothermal power",
        "Nuclear power",
        "Electric vehicle",
        "Battery electric vehicle",
        "Smart grid",
        "Carbon capture and storage",
        "Ocean acidification",
        "Sea level rise",
        "Permafrost",
        "Albedo",
        "El Nino",
        "Deforestation",
        "Reforestation",
        "Biodiversity",
        "Coral bleaching",
        "Arctic sea ice decline",
    ],
    "Sports": [
        "Olympic Games",
        "Summer Olympic Games",
        "FIFA World Cup",
        "Association football",
        "UEFA Champions League",
        "Basketball",
        "National Basketball Association",
        "Tennis",
        "Wimbledon Championships",
        "Cricket",
        "Cricket World Cup",
        "Baseball",
        "Major League Baseball",
        "Marathon",
        "Athletics (sport)",
        "Tour de France",
        "Formula One",
        "Swimming (sport)",
        "Gymnastics",
        "Rugby union",
        "Ice hockey",
        "Golf",
        "Badminton",
        "Table tennis",
        "Volleyball",
        "Decathlon",
        "Usain Bolt",
        "World record",
    ],
}

CURATED_QUERIES: list[str] = [
    "space telescope launch",
    "neural network training",
    "apple market release",
    "history of the roman empire",
    "global climate carbon emissions",
    "olympic marathon world record",
    "quantum computing cryptography",
    "central bank interest rates",
    "mars rover mission discovery",
    "deep learning transformer architecture",
    "solar renewable energy grid",
    "championship football tournament",
]


def _safe_filename(title: str) -> str:
    slug = re.sub(r"[^a-zA-Z0-9]+", "_", title).strip("_").lower()
    return f"{slug[:80]}.txt"


def ensure_queries_file(queries_path: str | Path) -> Path:
    """Create `data/queries.txt` with 12 curated queries if missing or empty."""
    path = Path(queries_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text("\n".join(CURATED_QUERIES) + "\n", encoding="utf-8")
    return path


def fetch_wikipedia_batch(titles: list[str], timeout: float = 15.0) -> dict[str, str]:
    """Fetch plain-text extracts for a batch of Wikipedia titles."""
    params = urllib.parse.urlencode(
        {
            "action": "query",
            "prop": "extracts",
            "explaintext": "1",
            "exsectionformat": "plain",
            "redirects": "1",
            "format": "json",
            "titles": "|".join(titles),
        }
    )
    url = f"{MEDIAWIKI_API}?{params}"
    req = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        data = json.loads(resp.read().decode("utf-8"))

    pages = data.get("query", {}).get("pages", {})
    articles: dict[str, str] = {}
    for page in pages.values():
        if "missing" in page:
            continue
        title = page.get("title", "").strip()
        extract = page.get("extract", "").strip()
        if title and len(extract) >= 300:
            articles[title] = f"{title}\n\n{extract}"
    return articles


def fetch_wikipedia_corpus(output_dir: str | Path, min_docs: int = 150) -> int:
    """Download multi-topic Wikipedia articles into `output_dir`."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    all_titles = [title for titles in DOMAIN_TOPICS.values() for title in titles]
    saved = 0

    for i in range(0, len(all_titles), 20):
        batch = all_titles[i : i + 20]
        try:
            articles = fetch_wikipedia_batch(batch)
        except (urllib.error.URLError, TimeoutError, OSError, json.JSONDecodeError):
            continue

        for title, content in articles.items():
            file_path = out_path / _safe_filename(title)
            file_path.write_text(content, encoding="utf-8")
            saved += 1

    if saved < min_docs:
        return saved
    return saved


def generate_synthetic_corpus(output_dir: str | Path, count: int = 156) -> int:
    """Generate realistic multi-paragraph articles offline for all 6 domains."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    domain_templates: dict[str, dict[str, list[str]]] = {
        "Space Exploration": {
            "subjects": [
                "Deep Space Infrared Telescope", "Lunar South Pole Lander",
                "Mars Sample Return Rover", "Orbital Cryogenic Propulsion",
                "Exoplanet Transit Observatory", "Solar Corona Probe",
                "Jupiter Icy Moons Explorer", "Heavy Lift Launch Vehicle",
                "Asteroid Deflection Mission", "Orbital Space Station Module",
                "Radio Interferometer Array", "Gravitational Wave Detector",
                "Saturn Ring Spectroscopy", "Kuiper Belt Flyby Craft",
                "Autonomous Docking System", "Ion Thruster Spacecraft",
                "Lunar Gateway Habitat", "Martian Atmosphere Balloon",
                "Comet Nucleus Sampler", "Heliosphere Boundary Probe",
                "Ultraviolet Sky Survey", "Reusable Booster Stage",
                "Planetary Defense Radar", "High-Gain Deep Space Antenna",
                "Venusian Cloud Aerobot", "Titan Methane Lake Lander",
            ],
            "terms": [
                "telescope", "launch", "orbit", "spacecraft", "infrared",
                "spectroscopy", "exoplanet", "telemetry", "propulsion", "trajectory",
                "payload", "mission", "observatory", "solar", "mars", "discovery",
            ],
            "context": (
                "Engineers validated thermal shielding, star-tracker navigation, and "
                "high-bandwidth telemetry prior to orbital insertion. Spectroscopic "
                "instruments measure atmospheric composition, water vapor signatures, "
                "and mineral reflectance across distant planetary surfaces."
            ),
        },
        "Artificial Intelligence": {
            "subjects": [
                "Transformer Attention Architecture", "Sparse Mixture of Experts",
                "Reinforcement Learning Policy", "Convolutional Vision Backbone",
                "Self-Supervised Speech Model", "Distributed Gradient Training",
                "Neural Information Retrieval", "Graph Neural Network",
                "Diffusion Image Synthesis", "Quantized Edge Inference",
                "Multi-Agent Planning System", "Contrastive Embedding Space",
                "Recurrent Sequence Modeling", "Bayesian Uncertainty Estimation",
                "Federated Privacy Learning", "Autonomous Robotic Manipulation",
                "Zero-Shot Semantic Search", "Tokenization and Subword Vocab",
                "Synthetic Data Curriculum", "Reward Modeling Alignment",
                "Hyperparameter Search Engine", "Low-Rank Adaptation Tuning",
                "Memory-Augmented Neural Net", "Real-Time Anomaly Detection",
                "Causal Representation Learning", "Quantum Machine Learning",
            ],
            "terms": [
                "neural", "network", "training", "transformer", "architecture",
                "learning", "model", "gradient", "backpropagation", "inference",
                "embedding", "weights", "optimization", "attention", "deep", "quantum",
            ],
            "context": (
                "Training pipelines balance batch size, learning-rate warmup, and "
                "weight decay to stabilize gradient updates across billions of "
                "parameters. Evaluation benchmarks track generalization, calibration, "
                "and latency under strict memory constraints."
            ),
        },
        "World History": {
            "subjects": [
                "Roman Republic Constitutional Crisis", "Augustan Pax Romana Reforms",
                "Carthaginian Maritime Trade", "Byzantine Legal Codification",
                "Silk Road Caravan Networks", "Han Dynasty Civil Service",
                "Ming Maritime Expeditions", "Renaissance Florentine Banking",
                "Gutenberg Movable Type Press", "Industrial Steam Revolution",
                "Enlightenment Political Philosophy", "Mesopotamian Irrigation Law",
                "Ancient Greek City-States", "Alexandrian Library Scholarship",
                "Mongol Postal Relay System", "Ottoman Administrative Millet",
                "Maurya Empire Trade Routes", "Indus Valley Urban Planning",
                "Magna Carta Feudal Charter", "French Revolutionary Assemblies",
                "Transatlantic Maritime Navigation", "Medieval Guild Apprenticeship",
                "Egyptian Old Kingdom Monuments", "Persian Royal Road Network",
                "Bronze Age Mediterranean Collapse", "Early Modern Scientific Societies",
            ],
            "terms": [
                "history", "roman", "empire", "republic", "ancient", "trade",
                "dynasty", "treaty", "administration", "architecture", "chronicle",
                "archive", "civilization", "province", "legion", "aqueduct",
            ],
            "context": (
                "Archaeological excavations, epigraphic inscriptions, and surviving "
                "chronicles reveal how taxation, legal codes, and long-distance trade "
                "shaped imperial stability. Historians compare regional coinage and "
                "administrative archives to reconstruct demographic shifts."
            ),
        },
        "Financial Markets": {
            "subjects": [
                "Central Bank Interest Rate Policy", "Treasury Yield Curve Dynamics",
                "Equity Market Liquidity Risk", "Apple Quarterly Market Release",
                "Technology Sector Valuation", "Algorithmic Order Book Matching",
                "Sovereign Bond Auction Mechanics", "Foreign Exchange Carry Trade",
                "Exchange-Traded Index Funds", "Options Volatility Surface",
                "Corporate Credit Spreads", "Venture Capital Term Sheets",
                "Inflation Expectations Survey", "Clearinghouse Margin Rules",
                "Commodity Futures Hedging", "Initial Public Offering Pricing",
                "Dividend Discount Valuation", "Banking Capital Adequacy",
                "Monetary Quantitative Tightening", "Cross-Border Settlement Rails",
                "Consumer Price Index Basket", "Real Estate Investment Trusts",
                "Cryptocurrency Market Structure", "Financial Cryptography Ledger",
                "Macroeconomic Recession Indicators", "Corporate Share Buybacks",
            ],
            "terms": [
                "market", "release", "apple", "central", "bank", "interest",
                "rates", "equity", "liquidity", "inflation", "bond", "yield",
                "portfolio", "volatility", "capital", "cryptography",
            ],
            "context": (
                "Institutional investors monitor central bank guidance, liquidity "
                "depth, and earnings releases when rebalancing multi-asset portfolios. "
                "Risk desks stress-test duration exposure against sudden shifts in "
                "interest rates and macroeconomic inflation expectations."
            ),
        },
        "Climate Science": {
            "subjects": [
                "Global Carbon Emissions Budget", "Solar Photovoltaic Grid Integration",
                "Offshore Wind Turbine Arrays", "Arctic Permafrost Thaw Feedback",
                "Ocean Acidification Chemistry", "Polar Ice Sheet Albedo",
                "Methane Atmospheric Lifetime", "Battery Storage Grid Balancing",
                "Geothermal Baseload Generation", "Direct Air Carbon Capture",
                "Tropical Deforestation Monitoring", "Coral Reef Thermal Bleaching",
                "El Nino Southern Oscillation", "Urban Heat Island Mitigation",
                "Coastal Sea Level Projections", "Hydroelectric Pumped Storage",
                "Green Hydrogen Industrial Heat", "Smart Grid Demand Response",
                "Reforestation Carbon Sequestration", "Stratospheric Aerosol Modeling",
                "Glacial Meltwater Hydrology", "Sustainable Aviation Fuel",
                "Climate Model Ensemble Forecast", "Agricultural Soil Carbon",
                "Marine Phytoplankton Productivity", "Clean Energy Transmission Lines",
            ],
            "terms": [
                "climate", "carbon", "emissions", "global", "solar", "renewable",
                "energy", "grid", "warming", "atmosphere", "ocean", "permafrost",
                "albedo", "methane", "battery", "sustainability",
            ],
            "context": (
                "Satellite radiometers and ocean buoys track heat uptake, greenhouse "
                "gas concentrations, and seasonal sea-ice extent. Grid operators pair "
                "renewable solar and wind capacity with utility-scale storage to "
                "stabilize regional electricity supply."
            ),
        },
        "Sports": {
            "subjects": [
                "Olympic Marathon World Record", "Championship Football Tournament",
                "Track and Field Decathlon", "Tour de France Mountain Stages",
                "Grand Slam Grass Tennis", "Professional Basketball Playoff",
                "Swimming Freestyle Biomechanics", "Cricket Test Match Strategy",
                "Formula One Aerodynamic Downforce", "Rugby Union Set Piece",
                "Ice Hockey Power Play", "Baseball Pitching Sabermetrics",
                "Artistic Gymnastics Scoring", "Badminton Footwork Agility",
                "Volleyball Defensive Rotation", "Golf Links Course Management",
                "Endurance Lactate Threshold", "Sprint Starting Block Kinematics",
                "Rowing Eight Synchronization", "Triathlon Transition Pacing",
                "Archery Wind Compensation", "Fencing Epee Timing",
                "Weightlifting Snatch Technique", "Table Tennis Spin Physics",
                "Cross-Country Skiing VO2 Max", "Alpine Downhill Course Line",
            ],
            "terms": [
                "olympic", "marathon", "world", "record", "championship", "football",
                "tournament", "athlete", "training", "pacing", "biomechanics",
                "endurance", "stadium", "qualification", "medal", "sprint",
            ],
            "context": (
                "Coaches analyze split times, biomechanical efficiency, and tactical "
                "positioning across qualifying rounds and championship finals. "
                "Recovery protocols, altitude conditioning, and nutrition plans help "
                "athletes peak for major international tournaments."
            ),
        },
    }

    written = 0
    domain_list = list(domain_templates.items())
    idx = 0
    while written < count:
        domain_name, spec = domain_list[idx % len(domain_list)]
        subj_idx = (idx // len(domain_list)) % len(spec["subjects"])
        title = spec["subjects"][subj_idx]
        terms = spec["terms"]
        t0 = terms[subj_idx % len(terms)]
        t1 = terms[(subj_idx + 3) % len(terms)]
        t2 = terms[(subj_idx + 7) % len(terms)]
        t3 = terms[(subj_idx + 11) % len(terms)]

        # Vary document length intentionally so TF-IDF length normalization matters.
        extra_para = ""
        if subj_idx % 4 == 0:
            extra_para = (
                f"\n\nIn comparative studies of {domain_name.lower()}, researchers note "
                f"that {t0}, {t1}, and {t2} interact across broader market, historical, "
                f"and global system benchmarks. Extended survey reports often repeat "
                f"common terms like system, model, data, release, and global analysis "
                f"while examining {t3} in detail."
            )

        body = (
            f"{title}\n\n"
            f"{title} is a core topic within {domain_name}. Specialists focus on "
            f"{t0}, {t1}, and {t2} to understand long-term behavior and measurable "
            f"outcomes in modern {domain_name.lower()} research.\n\n"
            f"{spec['context']} Recent work highlights {t3} alongside {t0} as "
            f"primary drivers of performance and reliability.{extra_para}\n"
        )

        file_path = out_path / _safe_filename(f"{domain_name}_{title}")
        file_path.write_text(body, encoding="utf-8")
        written += 1
        idx += 1

    return written


def ensure_corpus(
    raw_dir: str | Path = "data/raw",
    queries_path: str | Path = "data/queries.txt",
    prefer_synthetic: bool = False,
    min_docs: int = 150,
) -> int:
    """Ensure `data/raw` has at least `min_docs` articles and `data/queries.txt` exists."""
    raw_path = Path(raw_dir)
    raw_path.mkdir(parents=True, exist_ok=True)
    ensure_queries_file(queries_path)

    existing = list(raw_path.glob("*.txt"))
    if len(existing) >= min_docs:
        return len(existing)

    if not prefer_synthetic:
        fetched = fetch_wikipedia_corpus(raw_path, min_docs=min_docs)
        existing = list(raw_path.glob("*.txt"))
        if len(existing) >= min_docs:
            return len(existing)
        if fetched > 0:
            # Top up with synthetic articles if partial network fetch occurred.
            needed = max(0, min_docs - len(existing))
            if needed > 0:
                generate_synthetic_corpus(raw_path, count=min_docs)
            return len(list(raw_path.glob("*.txt")))

    return generate_synthetic_corpus(raw_path, count=max(min_docs, 156))


def main() -> None:
    parser = argparse.ArgumentParser(description="Fetch 150+ Wikipedia articles or generate offline corpus.")
    parser.add_argument("--raw-dir", default="data/raw", help="Output directory for .txt documents")
    parser.add_argument("--queries-path", default="data/queries.txt", help="Output path for curated queries")
    parser.add_argument("--synthetic", action="store_true", help="Generate offline synthetic corpus without network")
    parser.add_argument("--count", type=int, default=156, help="Minimum number of documents to ensure")
    args = parser.parse_args()

    ensure_queries_file(args.queries_path)
    if args.synthetic:
        total = generate_synthetic_corpus(args.raw_dir, count=args.count)
        print(f"Generated {total} synthetic articles in {args.raw_dir}")
    else:
        total = ensure_corpus(args.raw_dir, args.queries_path, prefer_synthetic=False, min_docs=args.count)
        print(f"Corpus ready with {total} articles in {args.raw_dir}")


if __name__ == "__main__":
    main()
