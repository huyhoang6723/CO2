import argparse
import hashlib
import io
import itertools
import json
import re
import warnings
import zipfile
from collections import Counter, defaultdict
from datetime import datetime
from decimal import Decimal
from pathlib import Path

import pdfplumber
from openpyxl import load_workbook

SOURCE_METADATA = {'Agora_heat_pumps_2023_DE.pdf': {'bytes': 8411965,
                                  'original_sources': [{'archive': 'CO2_data_2025.zip',
                                                        'member': 'raw/Agora_Fraunhofer_IEG_2023.pdf',
                                                        'retrieved_utc': '2026-12-19T13:30:16+00:00',
                                                        'url': 'https://www.agora-energiewende.de/fileadmin/Projekte/2022/2022-11_DE_Large_Scale_Heatpumps/A-EW_293_Rollout_Grosswaermepumpen_WEB.pdf'}],
                                  'sha256': '49176c848f6ba17bd218b7ee65861571a8b7acde03e462ddd2a619891c1c47d7'},
 'Agora_heat_pumps_2023_EN.pdf': {'bytes': 8378626,
                                  'original_sources': [{'archive': 'CO2_data_collection.zip',
                                                        'member': 'raw/Agora_large_scale_heat_pumps.pdf',
                                                        'retrieved_utc': '2026-12-19T13:16:03.959532+00:00',
                                                        'url': 'https://www.ieg.fraunhofer.de/content/dam/ieg/englisch/documents/Large_Scale_Heatpumps_EN_WEB.pdf'}],
                                  'sha256': '2a8b9810827be08e9c97fe65ba3b0c7c0745ee97c24db29e648db6d3d472d3cc'},
 'EC_carbon_market_report_2026.pdf': {'bytes': 1372686,
                                      'original_sources': [{'archive': 'CO2_data_collection.zip',
                                                            'member': 'raw/EC_carbon_market_report_2026.pdf',
                                                            'retrieved_utc': '2026-12-19T13:15:57.118917+00:00',
                                                            'url': 'https://climate.ec.europa.eu/document/download/55aa1fb6-55a5-4ba7-b375-77ab6423980c_en?filename=com_2026_596_en.pdf'}],
                                      'sha256': 'bef387d33bbe3e28097c43def289a3a0ecc7e947b31bcd9ae2ba6dba76b0e319'},
 'EEX_EUA_archive_2012_2025.zip': {'bytes': 784392,
                                   'original_sources': [{'archive': 'CO2_data_collection.zip',
                                                         'member': 'raw/EEX_EUA_archive_2012_2025.zip',
                                                         'retrieved_utc': '2026-12-19T13:15:57.117886+00:00',
                                                         'url': 'https://www.eex.com/fileadmin/EEX/Downloads/Markets/Environmentals/EUA_Emission_Spot_Primary_Market_Auction_Report/Archive_Reports/emission-spot-primary-market-auction-report-2012-2025-data.zip'},
                                                        {'archive': 'CO2_data_2025.zip',
                                                         'member': 'raw/eex_history_2012_2025.zip',
                                                         'retrieved_utc': '2026-12-19T13:29:55+00:00',
                                                         'url': 'https://www.eex.com/fileadmin/EEX/Downloads/Markets/Environmentals/EUA_Emission_Spot_Primary_Market_Auction_Report/Archive_Reports/emission-spot-primary-market-auction-report-2012-2025-data.zip'}],
                                   'sha256': 'c3ff6ffaaf348cbd17f61d4726fdbd45a7ead089a0006568a490dd63bb080231'},
 'EWI_heat_pumps_2026.pdf': {'bytes': 1429949,
                             'original_sources': [{'archive': 'CO2_data_collection.zip',
                                                   'member': 'raw/EWI_heat_pumps_2026.pdf',
                                                   'retrieved_utc': '2026-12-19T13:16:03.831273+00:00',
                                                   'url': 'https://www.ewi.uni-koeln.de/cms/wp-content/uploads/2026/03/Grosswaermepumpen-Markthochlauf-und-Kosten-in-Deutschland-%E2%80%93-Eine-empirische-Analyse.pdf'},
                                                  {'archive': 'CO2_data_2025.zip',
                                                   'member': 'raw/EWI_heat_pumps_2026.pdf',
                                                   'retrieved_utc': '2026-12-19T13:31:42+00:00',
                                                   'url': 'https://www.ewi.uni-koeln.de/cms/wp-content/uploads/2026/03/Grosswaermepumpen-Markthochlauf-und-Kosten-in-Deutschland-%E2%80%93-Eine-empirische-Analyse.pdf'}],
                             'sha256': '25516895b43032be2197ed6e71d7ea970e02f275039faeaa5c85db9e92dc60ca'},
 'Eurostat_SHARES_manual.pdf': {'bytes': 3068983,
                                'original_sources': [{'archive': 'CO2_data_2025.zip',
                                                      'member': 'raw/Eurostat_SHARES_manual.pdf',
                                                      'retrieved_utc': '2026-12-19T13:30:11+00:00',
                                                      'url': 'https://ec.europa.eu/eurostat/documents/d/energy/shares-manual'}],
                                'sha256': '35942e6a38b19de8f94c68f9e504ba99ec194d4a279febe3a5f6fdd8bd05a604'},
 'IF25_heat_projects_Nov2026.pdf': {'bytes': 243101,
                                    'original_sources': [{'archive': 'CO2_data_collection.zip',
                                                          'member': 'raw/IF25_heat_projects_Nov2026.pdf',
                                                          'retrieved_utc': '2026-12-19T13:15:57.118248+00:00',
                                                          'url': 'https://climate.ec.europa.eu/document/download/bdd9abaa-1c49-4aa7-ba45-74d057bd74ff_en?filename=if25_projects_en.pdf'},
                                                         {'archive': 'CO2_data_2025.zip',
                                                          'member': 'raw/if25_projects_en.pdf',
                                                          'retrieved_utc': '2026-12-19T13:29:55+00:00',
                                                          'url': 'https://climate.ec.europa.eu/document/download/bdd9abaa-1c49-4aa7-ba45-74d057bd74ff_en?filename=if25_projects_en.pdf'}],
                                    'sha256': '9e1debd7af59efae2ae00e3da3aa7922a438a750fb6ab83e1b7796f799fe4f62'},
 'UBA_fossil_factors_2022.pdf': {'bytes': 1664322,
                                 'original_sources': [{'archive': 'CO2_data_2025.zip',
                                                       'member': 'raw/UBA_fossil_2022.pdf',
                                                       'retrieved_utc': '2026-12-19T13:29:57+00:00',
                                                       'url': 'https://www.umweltbundesamt.de/system/files/medien/479/publikationen/cc_29-2022_emission-factors-fossil-fuels.pdf'}],
                                 'sha256': 'eff405f85cab449701af690d63ed2a7bd903c23b64887f088e2573c4949cbf56'},
 'UBA_fossil_factors_corrected.pdf': {'bytes': 1773578,
                                      'original_sources': [{'archive': 'CO2_data_collection.zip',
                                                            'member': 'raw/UBA_fossil_fuel_emission_factors.pdf',
                                                            'retrieved_utc': '2026-12-19T13:15:57.119022+00:00',
                                                            'url': 'https://www.umweltbundesamt.de/system/files/medien/1968/publikationen/co2_emission_factors_for_fossil_fuels_correction.pdf'}],
                                      'sha256': '72b5e094a58f57a83dc57e1b7b9dd9fc315ccd58c3c4cb1c32f9717c9bb69945'},
 'UBA_grid_factor_1990_2025.pdf': {'bytes': 3511273,
                                   'original_sources': [{'archive': 'CO2_data_collection.zip',
                                                         'member': 'raw/UBA_grid_factor_1990_2025.pdf',
                                                         'retrieved_utc': '2026-12-19T13:16:02.719082+00:00',
                                                         'url': 'https://www.umweltbundesamt.de/system/files/medien/11850/publikationen/2026-03/16_2026_CC.pdf'},
                                                        {'archive': 'CO2_data_2025.zip',
                                                         'member': 'raw/UBA_strommix_2025.pdf',
                                                         'retrieved_utc': '2026-12-19T13:29:55+00:00',
                                                         'url': 'https://www.umweltbundesamt.de/system/files/medien/11850/publikationen/2026-03/16_2026_CC.pdf'}],
                                   'sha256': 'ef5e932755058a7738b7b87c133e5d959e85a13cac5fe7769c6e75dd088b7ad2'},
 'eurostat_nrg_pc_203.json': {'bytes': 11329,
                              'original_sources': [{'archive': 'CO2_data_collection.zip',
                                                    'member': 'raw/eurostat_nrg_pc_203_DE_2021_2026.json',
                                                    'retrieved_utc': '2026-12-19T13:15:57.117420+00:00',
                                                    'url': 'https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/nrg_pc_203?lang=EN&geo=DE&currency=EUR&sinceTimePeriod=2021-S1&untilTimePeriod=2026-S1'},
                                                   {'archive': 'CO2_data_2025.zip',
                                                    'member': 'raw/nrg_pc_203.json',
                                                    'retrieved_utc': '2026-12-19T13:29:54+00:00',
                                                    'url': 'https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/nrg_pc_203?format=JSON&lang=en&geo=DE&currency=EUR&sinceTimePeriod=2021-S1&untilTimePeriod=2026-S1'}],
                              'sha256': '4df33375ac6655a187c24b0ea5c7937531af7deed875cb8f23e244ced67646e0'},
 'eurostat_nrg_pc_205.json': {'bytes': 9544,
                              'original_sources': [{'archive': 'CO2_data_collection.zip',
                                                    'member': 'raw/eurostat_nrg_pc_205_DE_2021_2026.json',
                                                    'retrieved_utc': '2026-12-19T13:15:57.116814+00:00',
                                                    'url': 'https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/nrg_pc_205?lang=EN&geo=DE&currency=EUR&sinceTimePeriod=2021-S1'},
                                                   {'archive': 'CO2_data_2025.zip',
                                                    'member': 'raw/nrg_pc_205.json',
                                                    'retrieved_utc': '2026-12-19T13:31:34+00:00',
                                                    'url': 'https://ec.europa.eu/eurostat/api/dissemination/statistics/1.0/data/nrg_pc_205?format=JSON&lang=en&geo=DE&currency=EUR&sinceTimePeriod=2021-S1&untilTimePeriod=2026-S1'}],
                              'sha256': '414bd98b7ea697a80157e0029c91fddb307c91101cf1faa0ea213113505df6f5'}}

def require(condition, message):
    if not condition:
        raise ValueError(message)


def load_sources(path):
    with zipfile.ZipFile(path) as archive:
        require(archive.testzip() is None, "Raw archive CRC failed")
        require(set(archive.namelist()) == set(SOURCE_METADATA), "Raw archive membership differs")
        result = {name: archive.read(name) for name in archive.namelist()}
    for name, content in result.items():
        meta = SOURCE_METADATA[name]
        require(len(content) == meta["bytes"], f"Source size changed: {name}")
        require(hashlib.sha256(content).hexdigest() == meta["sha256"], f"Source hash changed: {name}")
    return result


def category_levels(data, dimension):
    index = data["dimension"][dimension]["category"]["index"]
    return sorted(index, key=index.get) if isinstance(index, dict) else list(index)


def indexed_value(values, index, default=None):
    return values.get(str(index), default) if isinstance(values, dict) else values[index] if index < len(values) and values[index] is not None else default


def eurostat(sources):
    selected = []
    available = Counter()
    focus = {
        "nrg_pc_205": {"MWH500-1999": "IC", "MWH2000-19999": "ID", "MWH20000-69999": "IE", "TOT_KWH": "TOTAL"},
        "nrg_pc_203": {"GJ10000-99999": "I3", "GJ100000-999999": "I4"}
    }
    for dataset, wanted in focus.items():
        filename = f"eurostat_{dataset}.json"
        data = json.loads(sources[filename], parse_float=Decimal)
        dims = data["id"]
        levels = [category_levels(data, k) for k in dims]
        require([len(x) for x in levels] == data["size"], "Invalid Eurostat dimensions")
        require(category_levels(data, "geo") == ["DE"] and category_levels(data, "currency") == ["EUR"], "Unexpected country or currency")
        for i, coordinates in enumerate(itertools.product(*levels)):
            row = dict(zip(dims, coordinates))
            value = indexed_value(data["value"], i)
            if value is None or row["unit"] != "KWH":
                continue
            available[dataset] += 1
            if row["nrg_cons"] not in wanted or row["tax"] not in {"X_TAX", "X_VAT"}:
                continue
            require(value > 0, "Nonpositive energy price")
            period = row["time"]
            selected.append({
                "dataset": dataset,
                "energy": "electricity" if dataset == "nrg_pc_205" else "natural_gas",
                "country": "DE",
                "period": period,
                "sample": "holdout" if period == "2026-S1" else "reference" if period.startswith("2025") else "history",
                "band": wanted[row["nrg_cons"]],
                "band_code": row["nrg_cons"],
                "consumption_label": data["dimension"]["nrg_cons"]["category"]["label"][row["nrg_cons"]],
                "tax_code": row["tax"],
                "tax_label": data["dimension"]["tax"]["category"]["label"][row["tax"]],
                "energy_basis": "HHV_GCV" if dataset == "nrg_pc_203" else "electricity",
                "price_EUR_per_kWh": float(value),
                "price_EUR_per_MWh": float(value * 1000),
                "flag": indexed_value(data.get("status", {}), i, ""),
                "source_file": filename,
                "source_index": i,
                "source_updated": data["updated"]
            })
    key = lambda row: (row["dataset"], row["period"], row["band_code"], row["tax_code"])
    require(len({key(row) for row in selected}) == len(selected) == 130, "Unexpected selected energy count or duplicate keys")
    require(dict(available) == {"nrg_pc_205": 261, "nrg_pc_203": 213}, "Unexpected full energy count")
    actual = {key(row): row["price_EUR_per_MWh"] for row in selected}
    for k, v in {
        ("nrg_pc_205", "2025-S2", "MWH500-1999", "X_VAT"): 226.4,
        ("nrg_pc_205", "2025-S2", "MWH2000-19999", "X_VAT"): 192.2,
        ("nrg_pc_203", "2025-S2", "GJ10000-99999", "X_TAX"): 55.2,
        ("nrg_pc_203", "2025-S2", "GJ10000-99999", "X_VAT"): 71.3
    }.items():
        require(abs(actual[k] - v) < 1e-9, f"Eurostat source mismatch {k}")
    return sorted(selected, key=key), dict(available)


def auctions(sources):
    name = "EEX_EUA_archive_2012_2025.zip"
    output = []
    exclusions = Counter()
    with zipfile.ZipFile(io.BytesIO(sources[name])) as archive:
        require(archive.testzip() is None, "EEX archive CRC failed")
        for year in range(2021, 2026):
            matches = [member for member in archive.namelist() if member.endswith(f"-{year}-data.xlsx")]
            require(len(matches) == 1, f"Expected one EEX workbook for {year}")
            member = matches[0]
            with warnings.catch_warnings():
                warnings.simplefilter("ignore", UserWarning)
                book = load_workbook(io.BytesIO(archive.read(member)), read_only=True, data_only=True)
            sheet = book["Primary Market Auction"]
            rows = sheet.iter_rows(min_row=6, max_col=12, values_only=True)
            header = next(rows)
            require(tuple(header[i] for i in (1, 3, 4, 5, 6, 11)) == ("Date", "Auction Name", "Contract", "Status", "Auction Price €/tCO2", "Auction Volume tCO2"), "EEX column mismatch")
            for index, row in enumerate(rows, 7):
                if not any(x is not None for x in row):
                    continue
                date, auction, contract, status, price, volume = (row[i] for i in (1, 3, 4, 5, 6, 11))
                if contract != "T3PA" or status != "successful":
                    exclusions[(year, str(contract), str(status))] += 1
                    continue
                require(isinstance(date, datetime) and date.year == year and price > 0 and volume > 0 and int(volume) == volume, f"Invalid EUA row: {year}, {index}")
                platform = auction.removeprefix("Auction 4. Period ")
                require(platform in {"CAP3 EU", "CAP3 PL", "CAP3 NIR", "DE"}, f"Unexpected platform {platform}")
                output.append({
                    "date": date.date().isoformat(),
                    "auction_platform": auction,
                    "contract": contract,
                    "status": status,
                    "price_EUR_per_tCO2": float(price),
                    "volume_tCO2": int(volume),
                    "source_file": name,
                    "source_workbook": Path(member).name,
                    "source_sheet": sheet.title,
                    "source_row": index
                })
            book.close()
    require(len(output) == 1077 and len({(r["date"], r["auction_platform"]) for r in output}) == 1077, "EUA count or unique key mismatch")
    return sorted(output, key=lambda r: (r["date"], r["auction_platform"])), [{"year": year, "contract": contract, "status": status, "count": n} for (year, contract, status), n in sorted(exclusions.items())]


def statistics_for(rows):
    prices = [Decimal(str(r["price_EUR_per_tCO2"])) for r in rows]
    volume = sum(r["volume_tCO2"] for r in rows)
    return {
        "count": len(rows),
        "volume_tCO2": volume,
        "simple_mean_EUR_per_tCO2": float(sum(prices) / len(rows)),
        "volume_weighted_mean_EUR_per_tCO2": float(sum(p * r["volume_tCO2"] for p, r in zip(prices, rows)) / volume),
        "min_EUR_per_tCO2": float(min(prices)),
        "max_EUR_per_tCO2": float(max(prices))
    }


def summarize(rows):
    annual = defaultdict(list)
    monthly = defaultdict(list)
    for r in rows:
        annual[r["date"][:4]].append(r)
        monthly[r["date"][:7]].append(r)
    by_year = [{"year": year, **statistics_for(group)} for year, group in sorted(annual.items())]
    by_month = [{"month": month, **statistics_for(group)} for month, group in sorted(monthly.items())]
    require(len(by_year) == 5 and len(by_month) == 60, "Incomplete annual or monthly series")
    reference = by_year[-1]
    require(reference["count"] == 213 and abs(reference["volume_weighted_mean_EUR_per_tCO2"] - 73.43) < 0.005, "2025 benchmark mismatch")
    states = []
    for period, group in [("2021-2025", rows), *sorted(annual.items())]:
        ranked = sorted(group, key=lambda r: (r["price_EUR_per_tCO2"], r["date"], r["auction_platform"]))
        require(len(ranked) >= 3, "Insufficient data for historical tercile grouping")
        n = len(ranked)
        boundaries = [0, n // 3, (2 * n) // 3, n]
        for i, label in enumerate(("low", "middle", "high")):
            members = ranked[boundaries[i]:boundaries[i+1]]
            entry = statistics_for(members)
            states.append({"period": period, "state": label, **entry, "empirical_session_share": len(members) / n, "empirical_volume_share": entry["volume_tCO2"] / sum(r["volume_tCO2"] for r in ranked)})
    return by_year, by_month, states


def policy(sources):
    filename = "IF25_heat_projects_Nov2026.pdf"
    result = []
    topic = None
    with pdfplumber.open(io.BytesIO(sources[filename])) as pdf:
        require("November 2026" in pdf.pages[0].extract_text(), "Unexpected IF25 vintage")
        for page in pdf.pages:
            words = page.extract_words(x_tolerance=1.5)
            require("INNOVFUND 2025 AUCT HEAT" in page.extract_text(), "Unexpected IF25 page")
            headers = [w["top"] for w in words if w["text"] == "Acronym"]
            for y, end in zip(headers, headers[1:] + [page.height]):
                lead = " ".join(w["text"] for w in words if y - 33 < w["top"] < y - 4)
                if "TOPIC " in lead:
                    topic = lead.split("TOPIC ")[-1]
                require(topic in {"HIGH TEMPERATURE", "MID TEMPERATURE ABOVE 5 MW", "MID TEMPERATURE BELOW 5MW"}, f"Unexpected IF25 topic {topic}")
                h = {w["text"]: w["x0"] for w in words if abs(w["top"] - y) < 2}
                a, c, cap, bid, st = [h[k] - 3 for k in ("Coordinator", "Country", "Installed" if "Installed" in h else "Capacity", "Bid", "Status")]
                bottom = min([end - 4, page.height - 55] + [w["top"] - 2 for w in words if w["text"] == "TOPIC" and y < w["top"] < end])
                region = [w for w in words if y + 5 < w["top"] < bottom]
                starts = [w["top"] for w in region if bid <= w["x0"] < st and re.fullmatch(r"\d+(?:[,.]\d+)?", w["text"])]
                require(len(starts) == sum(w["text"] in ("Withdrawn", "Grant") and w["x0"] >= st for w in region), "IF25 row mismatch")
                for top, bot in zip(starts, starts[1:] + [end]):
                    row = [w for w in region if top - 3 <= w["top"] < bot - 3]
                    def field(lo, hi):
                        return " ".join(w["text"] for w in row if lo <= w["x0"] < hi)
                    acronym = field(0, a).replace("- ", "-")
                    country = field(c, cap)
                    capacity = field(cap, bid)
                    price = field(bid, st)
                    status = field(st, page.width)
                    require(acronym and country and status in ("Withdrawn", "Grant Agreement signed"), "Invalid IF25 row")
                    result.append({
                        "project_acronym": acronym,
                        "country": country,
                        "capacity_MWth": float(capacity.replace(",", ".")),
                        "bid_EUR_per_tCO2e": float(price.replace(",", ".")),
                        "status": "signed" if status.endswith("signed") else "withdrawn",
                        "topic": topic,
                        "vintage": "2026-11",
                        "source_file": filename,
                        "source_page": page.page_number
                    })
    require(len(result) == len({r["project_acronym"] for r in result}) == 65, "IF25 count or unique key mismatch")
    require(Counter(r["status"] for r in result) == {"signed": 45, "withdrawn": 20}, "IF25 status mismatch")
    return result


def pdf_page(sources, name, number):
    with pdfplumber.open(io.BytesIO(sources[name])) as pdf:
        return pdf.pages[number-1].extract_text() or ""


def technical_references(sources):
    grid_file = "UBA_grid_factor_1990_2025.pdf"
    gas_file = "UBA_fossil_factors_2022.pdf"
    shares_file = "Eurostat_SHARES_manual.pdf"
    ewi_file = "EWI_heat_pumps_2026.pdf"
    agora_file = "Agora_heat_pumps_2023_DE.pdf"
    factors = []
    grid = pdf_page(sources, grid_file, 16)
    for line in grid.splitlines():
        match = re.match(r"^(202[1-5])(\*{0,2})\s+(.*)$", line)
        if match:
            year, stars, values = match.groups()
            values = values.split()
            require(len(values) == 8, f"Grid factor row {year} malformed")
            for metric, i in (("electricity_mix", 2), ("domestic_consumption_trade_adjusted", 4)):
                value = int(values[i])
                factors.append({
                    "year": int(year),
                    "country": "DE",
                    "metric": metric,
                    "gCO2_per_kWh": value,
                    "tCO2_per_MWh": value / 1000,
                    "classification": "estimated" if stars == "**" else "provisional" if stars == "*" else "reported",
                    "source_file": grid_file,
                    "source_page": 16
                })
    require(len(factors) == 10 and [r["gCO2_per_kWh"] for r in factors if r["year"] == 2025] == [344, 330], "UBA grid factors mismatch")
    natural = pdf_page(sources, gas_file, 50)
    factor = re.search(r"2006 IPCC Guidelines\s+[–-]\s+([0-9.]+)\s+t CO", natural)
    require(factor is not None and "natural" in natural, "Missing natural gas benchmark")
    rate = Decimal(factor.group(1))
    require(rate == Decimal("56.1"), "Natural gas factor mismatch")
    conversion = re.search(r"1 NCV = ([0-9.]+) × GCV", pdf_page(sources, shares_file, 8))
    require(conversion is not None, "No SHARES conversion ratio")
    ratio = Decimal(conversion.group(1))
    require(ratio == Decimal("0.9"), "Unexpected conventional calorific conversion")
    ewi = pdf_page(sources, ewi_file, 29)
    values = re.search(r"([0-9,]+) Mio\. EUR an und zusätzlich etwa ([0-9,]+) Mio\.", ewi)
    require(values is not None and "24 öffentlich" in ewi, "EWI project cost benchmark not found")
    agora = pdf_page(sources, agora_file, 76)
    cost = re.search(r"700 bis 1\.600 Euro pro kW", agora)
    require(cost is not None and "Preisstands des Jahres 2022" in pdf_page(sources, agora_file, 75), "Agora cost range not found")
    return {
        "electricity_emission_factors": factors,
        "natural_gas_IPCC_default": {"basis": "LHV_NCV", "tCO2_per_TJ": float(rate), "tCO2_per_MWh_LHV": float(rate * Decimal("0.0036")), "classification": "generic_IPCC_default_not_site_measurement", "source_file": gas_file, "source_page": 50},
        "gas_calorific_conversion": {"LHV_over_HHV": float(ratio), "classification": "conventional_conversion_not_site_measurement", "implied_tCO2_per_MWh_HHV": float(rate * Decimal("0.0036") * ratio), "source_file": shares_file, "source_page": 8},
        "heat_pump_cost_benchmarks": [
            {"intercept_million_EUR": float(values.group(1).replace(",", ".")), "slope_million_EUR_per_MW_el": float(values.group(2).replace(",", ".")), "price_year": 2024, "number_of_projects": 24, "relative_RMSE_percent": 53, "classification": "published_project_regression_not_site_CAPEX", "source_file": ewi_file, "source_page": 29},
            {"lower_EUR_per_kW_th": 700, "upper_EUR_per_kW_th": 1600, "price_year": 2022, "classification": "reported_project_cost_range_not_site_CAPEX", "source_file": agora_file, "source_pages": [75, 76]}
        ]
    }


def main():
    parser = argparse.ArgumentParser()
    here = Path(__file__).resolve().parent
    parser.add_argument("--input", type=Path, default=here / "CO2_raw_data.zip")
    parser.add_argument("--output", type=Path, default=here / "CO2_selected_data.json")
    args = parser.parse_args()
    require(args.input.resolve() != args.output.resolve(), "Input and output must differ")
    sources = load_sources(args.input)
    prices, available = eurostat(sources)
    eua, exclusions = auctions(sources)
    annual, monthly, states = summarize(eua)
    projects = policy(sources)
    references = technical_references(sources)
    used = {"eurostat_nrg_pc_205.json", "eurostat_nrg_pc_203.json", "EEX_EUA_archive_2012_2025.zip", "IF25_heat_projects_Nov2026.pdf", "UBA_grid_factor_1990_2025.pdf", "UBA_fossil_factors_2022.pdf", "Eurostat_SHARES_manual.pdf", "EWI_heat_pumps_2026.pdf", "Agora_heat_pumps_2023_DE.pdf"}
    provenance = {name: {**meta, "used_in_selected_data": name in used} for name, meta in SOURCE_METADATA.items()}
    data = {
        "schema_version": "1.0",
        "country": "DE",
        "reference_year": 2025,
        "source_provenance": provenance,
        "selection": {
            "energy": "2021-S1 to 2026-S1; electricity IC, ID, IE and national total; natural gas I3 and I4; X_TAX and X_VAT; native EUR/kWh converted to EUR/MWh; no imputation; 2026-S1 holdout",
            "eua": "2021-2025 successful T3PA primary auctions, actual clearing price and volume; no interpolation",
            "eua_historical_states": "Rank-based terciles of observations, sorted by price, date and platform; empirical shares, not forecasts or risk-neutral probabilities",
            "if25": "November 2026 selected-project list; all 65 reported projects; bids and grant status are not realized payments or sponsor WTP",
            "reference_parameters": "Published factors and literature cost benchmarks from source PDFs; no site-specific measurements inferred"
        },
        "observed_energy_prices": prices,
        "observed_eua_auctions": eua,
        "derived_eua_annual": annual,
        "derived_eua_monthly": monthly,
        "derived_eua_historical_states": states,
        "observed_if25_projects": projects,
        "technical_references": references,
        "missing_site_parameters": {
            key: None for key in ("verification_probabilities_by_action_and_type", "TV_ambiguity_radius_calibrated", "incremental_audit_cost", "firm_reporting_cost", "firm_energy_tariffs", "installed_CAPEX", "site_COP", "boiler_efficiency", "marginal_electricity_emission_factor", "sponsor_willingness_to_pay", "carbon_cost_pass_through", "risk_neutral_state_prices", "contract_budget_and_cap")
        },
        "external_reference_not_archived": {"IEA_heat_pump_COP": {"status": "not_selected_because_source_HTML_was_not_downloaded", "source_url": "https://www.iea.org/commentaries/can-low-temperature-heat-in-factories-be-electrified-competitively"}},
        "validation": {"verified_raw_files": len(sources), "available_price_records": available, "selected_price_records": len(prices), "eua_successful_auctions": len(eua), "eua_exclusions": exclusions, "eua_annual_periods": len(annual), "eua_monthly_periods": len(monthly), "if25_projects": len(projects), "if25_status_counts": dict(Counter(r["status"] for r in projects))}
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    print(f"Created {args.output.name}: {len(prices)} selected energy prices, {len(eua)} EUA auctions, {len(projects)} IF25 projects")


if __name__ == "__main__":
    main()
