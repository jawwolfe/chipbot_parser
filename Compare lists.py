import re
import shutil
from pathlib import Path
from typing import Dict, List, Tuple

# ==============================================================================
# CONFIGURATION — Adjust these to match your files
# ==============================================================================
# Underscore-separated file: each row is "Scientific name_Common name"
RESULTS_FILE = Path("species/phillippines_birdnet_24.txt")

# Tab-delimited reference file: scientific name and common name are in separate tab columns
REFERENCE_FILE = Path("species/global_birdnet_24.txt")

# 0-based tab column indices in REFERENCE_FILE
SCIENTIFIC_COL_INDEX = 0
COMMON_COL_INDEX = 1

# Set to True if REFERENCE_FILE has a header row on line 1
HAS_HEADER = False

# If a column in REFERENCE_FILE itself contains "Scientific_Common" joined by '_',
# set this to True to split that field on '_' as well.
SPLIT_REF_SCI_FIELD_ON_UNDERSCORE = True

# Case-insensitive & whitespace-normalized comparison
NORMALIZE_FOR_COMPARISON = True

# Update RESULTS_FILE for common-name and scientific-name mismatches
UPDATE_RESULTS_FILE = True
# Remove lines from RESULTS_FILE that match nothing in REFERENCE_FILE
REMOVE_UNMATCHED = True
CREATE_BACKUP = False   # recommended now that lines can be deleted
BACKUP_SUFFIX = ".bak"
# ==============================================================================


def normalize(text: str) -> str:
    """Normalize whitespace and optionally lowercase for fair comparison."""
    cleaned = re.sub(r"\s+", " ", text.strip())
    return cleaned.lower() if NORMALIZE_FOR_COMPARISON else cleaned


def split_underscore_pair(text: str, line_num: int, source_name: str) -> Tuple[str, str]:
    """Split a 'Scientific name_Common name' string on '_'."""
    if "_" not in text:
        print(f"[Warning] Line {line_num} in {source_name} has no '_': {text!r}")
        return text.strip(), ""
    sci_name, common_name = text.split("_", 1)
    return sci_name.strip(), common_name.strip()


def parse_results_file(filepath: Path) -> List[Tuple[str, str, int]]:
    """
    Read Results.txt where each row has 'Scientific name_Common name'
    and split on '_' into (scientific_name, common_name, line_num).
    """
    entries: List[Tuple[str, str, int]] = []
    with filepath.open("r", encoding="utf-8-sig") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.strip()
            if not line:
                continue

            sci_name, common_name = split_underscore_pair(line, line_num, filepath.name)
            if sci_name or common_name:
                entries.append((sci_name, common_name, line_num))
    return entries


def load_tab_reference_file(filepath: Path) -> List[Tuple[str, str, int]]:
    """
    Read the tab-delimited reference .txt file and return
    (scientific_name, common_name, line_num) tuples.
    """
    refs: List[Tuple[str, str, int]] = []
    with filepath.open("r", encoding="utf-8-sig") as f:
        for line_num, raw_line in enumerate(f, start=1):
            line = raw_line.rstrip("\r\n")
            if not line.strip():
                continue

            if line_num == 1 and HAS_HEADER:
                continue

            cols = line.split("\t")
            sci = cols[SCIENTIFIC_COL_INDEX].strip() if len(cols) > SCIENTIFIC_COL_INDEX else ""
            common = cols[COMMON_COL_INDEX].strip() if len(cols) > COMMON_COL_INDEX else ""

            if SPLIT_REF_SCI_FIELD_ON_UNDERSCORE and "_" in sci and not common:
                sci, common = split_underscore_pair(sci, line_num, filepath.name)
            elif SPLIT_REF_SCI_FIELD_ON_UNDERSCORE and "_" in sci:
                sci, _ = split_underscore_pair(sci, line_num, filepath.name)

            if sci or common:
                refs.append((sci, common, line_num))
    return refs


def compare_names(
    results_entries: List[Tuple[str, str, int]],
    ref_entries: List[Tuple[str, str, int]],
) -> Dict[str, List[dict]]:
    """
    Compare parsed entries from Results.txt against reference entries.
    Categorizes results into:
      - exact_matches: both scientific and common names match a reference entry
      - common_name_mismatches: scientific name matches, common name differs
      - scientific_name_mismatches: common name matches, scientific name differs
      - not_found_in_reference: neither scientific nor common name matched
    """
    by_sci: Dict[str, List[Tuple[str, str, int]]] = {}
    by_common: Dict[str, List[Tuple[str, str, int]]] = {}

    for ref_sci, ref_common, ref_line in ref_entries:
        by_sci.setdefault(normalize(ref_sci), []).append((ref_sci, ref_common, ref_line))
        by_common.setdefault(normalize(ref_common), []).append((ref_sci, ref_common, ref_line))

    report: Dict[str, List[dict]] = {
        "exact_matches": [],
        "common_name_mismatches": [],
        "scientific_name_mismatches": [],
        "not_found_in_reference": [],
    }

    for sci, common, line_num in results_entries:
        n_sci = normalize(sci)
        n_common = normalize(common)

        sci_hits = by_sci.get(n_sci, [])
        common_hits = by_common.get(n_common, [])

        exact_pair = any(
            normalize(r_sci) == n_sci and normalize(r_common) == n_common
            for r_sci, r_common, _ in sci_hits
        )
        if exact_pair:
            report["exact_matches"].append({
                "line": line_num,
                "scientific_name": sci,
                "common_name": common,
            })
            continue

        if sci_hits:
            report["common_name_mismatches"].append({
                "line": line_num,
                "scientific_name": sci,
                "actual_common_name": common,
                "expected_common_names": [r_common for _, r_common, _ in sci_hits],
            })
            continue

        if common_hits:
            report["scientific_name_mismatches"].append({
                "line": line_num,
                "actual_scientific_name": sci,
                "common_name": common,
                "expected_scientific_names": [r_sci for r_sci, _, _ in common_hits],
            })
            continue
        report["not_found_in_reference"].append({
            "line": line_num,
            "scientific_name": sci,
            "common_name": common,
        })
    return report


def update_results_file(
    filepath: Path,
    report: Dict[str, List[dict]],
    create_backup: bool = True,
    backup_suffix: str = ".bak",
    remove_unmatched: bool = True,
) -> Tuple[int, int, int]:
    """
    Update lines in `filepath` for:
      1) common_name_mismatches -> keep scientific name, replace common name with reference
      2) scientific_name_mismatches -> replace scientific name with reference, keep common name
      3) not_found_in_reference -> remove the line entirely (if remove_unmatched)

    Preserves exact matches and blank lines.
    Returns (common_updated_count, scientific_updated_count, removed_count).
    """
    replacements_by_line: Dict[int, Tuple[str, str, str]] = {}
    lines_to_remove = set()

    for item in report["common_name_mismatches"]:
        new_common = item["expected_common_names"][0]
        replacements_by_line[item["line"]] = (
            item["scientific_name"],
            new_common,
            "common",
        )

    for item in report["scientific_name_mismatches"]:
        new_sci = item["expected_scientific_names"][0]
        replacements_by_line[item["line"]] = (
            new_sci,
            item["common_name"],
            "scientific",
        )

    if remove_unmatched:
        lines_to_remove = {item["line"] for item in report["not_found_in_reference"]}

    if not replacements_by_line and not lines_to_remove:
        return 0, 0, 0

    if create_backup:
        backup_path = filepath.with_name(filepath.name + backup_suffix)
        shutil.copy2(filepath, backup_path)
        print(f"Backup created at: {backup_path}")

    with filepath.open("r", encoding="utf-8-sig") as f:
        original_lines = f.readlines()

    common_updated = 0
    sci_updated = 0
    removed = 0
    updated_lines: List[str] = []

    for line_num, raw_line in enumerate(original_lines, start=1):
        if line_num in lines_to_remove:
            removed += 1
            continue  # drop the line

        if line_num in replacements_by_line:
            new_sci, new_common, kind = replacements_by_line[line_num]
            line_ending = "\r\n" if raw_line.endswith("\r\n") else ("\n" if raw_line.endswith("\n") else "")
            updated_lines.append(f"{new_sci}_{new_common}{line_ending}")
            if kind == "common":
                common_updated += 1
            elif kind == "scientific":
                sci_updated += 1
        else:
            updated_lines.append(raw_line)

    with filepath.open("w", encoding="utf-8") as f:
        f.writelines(updated_lines)

    return common_updated, sci_updated, removed


def print_summary(report: Dict[str, List[dict]]) -> None:
    """Print a readable summary and detailed mismatch list."""
    print("=" * 70)
    print("NAME COMPARISON SUMMARY")
    print("=" * 70)
    print(f"Exact matches:               {len(report['exact_matches'])}")
    print(f"Common name mismatches:      {len(report['common_name_mismatches'])}")
    print(f"Scientific name mismatches:  {len(report['scientific_name_mismatches'])}")
    print(f"Not found in reference:      {len(report['not_found_in_reference'])}")
    print("=" * 70)

    if report["common_name_mismatches"]:
        print("\n--- COMMON NAME MISMATCHES (Scientific name matched) ---")
        for item in report["common_name_mismatches"]:
            expected = " / ".join(item["expected_common_names"])
            print(
                f"Line {item['line']} | {item['scientific_name']}: "
                f"got {item['actual_common_name']!r}, expected {expected!r}"
            )

    if report["scientific_name_mismatches"]:
        print("\n--- SCIENTIFIC NAME MISMATCHES (Common name matched) ---")
        for item in report["scientific_name_mismatches"]:
            expected = " / ".join(item["expected_scientific_names"])
            print(
                f"Line {item['line']} | {item['common_name']}: "
                f"got {item['actual_scientific_name']!r}, expected {expected!r}"
            )

    if report["not_found_in_reference"]:
        print("\n--- NOT FOUND IN REFERENCE ---")
        for item in report["not_found_in_reference"]:
            print(
                f"Line {item['line']} | {item['scientific_name']} _ {item['common_name']}"
            )


def main() -> None:
    results_entries = parse_results_file(RESULTS_FILE)
    ref_entries = load_tab_reference_file(REFERENCE_FILE)

    if ref_entries:
        print(f"Loaded {len(ref_entries)} reference entries. Sample: {ref_entries[0]}")

    report = compare_names(results_entries, ref_entries)
    print_summary(report)

    if UPDATE_RESULTS_FILE:
        common_cnt, sci_cnt, removed_cnt = update_results_file(
            RESULTS_FILE,
            report,
            create_backup=CREATE_BACKUP,
            backup_suffix=BACKUP_SUFFIX,
            remove_unmatched=REMOVE_UNMATCHED,
        )
        print("\n" + "=" * 70)
        print("RESULTS FILE UPDATE SUMMARY")
        print("=" * 70)
        print(f"Common names updated:      {common_cnt}")
        print(f"Scientific names updated:  {sci_cnt}")
        print(f"Lines removed (unmatched): {removed_cnt}")
        print(f"Total lines changed:       {common_cnt + sci_cnt + removed_cnt}")
        print("=" * 70)


if __name__ == "__main__":
    main()