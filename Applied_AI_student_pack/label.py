import csv

with open("pairs.csv", encoding="utf-8-sig", newline="") as f:
    reader = csv.DictReader(f)
    rows, cols = list(reader), list(reader.fieldnames)

for c in ("label", "reason"):
    if c not in cols:
        cols.append(c)

def save():
    with open("pairs.csv", "w", encoding="utf-8-sig", newline="") as f:
        w = csv.DictWriter(f, cols)
        w.writeheader()
        w.writerows(rows)

for i, r in enumerate(rows, 1):
    if r.get("label") in ("0", "1") and r.get("reason"):
        continue
    print(f"\n--- {i}/{len(rows)} ---")
    for c in cols:
        if c not in ("label", "reason"):
            print(f"{c}: {r[c]}")
    label = ""
    while label not in ("0", "1", "q"):
        label = input("Answers the question? 1/0 (q to quit): ").strip()
    if label == "q":
        break
    reason = ""
    while not reason:
        reason = input("Short reason: ").strip()
    r["label"], r["reason"] = label, reason
    save()