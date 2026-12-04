import sqlite3
import pandas as pd
import re

#Dictionary to convert note to num
NOTE_TO_NUM = {"C":0,"C#":1,"Db":1,"D":2,"D#":3,"Eb":3,"E":4,"Fb":4,"F":5,"F#":6,"Gb":6,"G":7,"G#":8,"Ab":8,"A":9,"A#":10,"Bb":10,"B":11,"Cb":11}

"""
Function simplify_quality(q): Given a quality, e.g. j, j9, -, standardises it to a chord quality
"""
def simplify_quality(q):
    if q == "":                  return "maj"
    if q.startswith("j"):        return "maj7"
    if q.startswith("m7b5") or q.startswith("07"): return "min7b5"
    if q.startswith("o"):        return "dim7"
    if q == "-":                 return "min"
    if q.startswith("-6"):       return "min6"
    if q.startswith("-j"):       return "minMaj7"
    if q.startswith("-") or q.startswith("m"): return "min7"
    if q.startswith("sus"):      return "sus"
    if q.startswith("+"):        return "aug"
    if q.startswith("6"):        return "maj6"
    if q[:1].isdigit():          return "dom7"
    return "other"

MODE_SHIFT = {"maj": 0, "min": 3, "dor": -2, "chr": 0,
             "mix": -7, "blu": 0}

"""
Turns key into its respective major key
"""
def key_to_tonic(key):
    m = re.match(r"^([A-G][b#]?)-?(.*)$", key or "")
    root, mode = m.groups()
    if m is None or m == "":
        return NOTE_TO_NUM[root]
    if mode is None or mode == "":
        return NOTE_TO_NUM[root]
    shift = MODE_SHIFT[mode[:3]]
    return (NOTE_TO_NUM[root] + shift) % 12

"""
Function parse_chord_changes: Given the chord changes and key, parses it into tokens.
"""
def parse_chord_changes(key, chords):
    #find the tonic using the key
    tonic = key_to_tonic(key)

    tokens = ["<START>"]
    chord_pattern = re.compile(
      r"(?<![A-Z])"
      r"[A-G](?:b|#)?"
      r"(?:(?![A-G](?:b|#)?)(?:[^\s/]))*"
      r"(?:/[A-G](?:b|#)?)?")

    #split by the tokens and call them sections - ?= is a lookahead so it matches the space before =[A-Z]\d+:
    for section in re.split(r"(?=[A-Z].*:)", chords):
        #each section has a token and the rest of it - let it be the label, and body.
        m = re.match(r"^\s*([A-Z]).*:\s*(.*)$", section, flags=re.S)
        if m is None:
            continue
        label, body = m.groups()
        tokens.append(f"<{label}>")
        
        #split the body by the bar |
        for bar in body.split("|"):
            #if bar has nothing go next bar
            if not bar.strip():
                continue
            
            found_chords = chord_pattern.findall(bar.strip())
            #if no chords in the bar skip
            if not found_chords:
                continue
            for chord in found_chords:
                #^ means not inside square brackets. The 3 groups are 1: root, 2:quality/extensions, 3:optional bass note
                c = re.match(r"^([A-G][b#]?)([^/]*)(?:/([A-G][b#]?))?$", chord)
                print(c)
                if c is None:
                    tokens.append("<NC>")
                    continue
                root, qual, bass = c.groups()
                root_n = (NOTE_TO_NUM[root] - tonic) % 12
                name = simplify_quality(qual)
                tokens.append(f"{root_n}:{name}")
            tokens.append("<BAR>")

    tokens.append("<END>")
    return tokens

if __name__ == "__main__":
    """
    Structuing data only, outputs csv file for data when run - will be used for ML

    init table format: 
    melid, style (bebop slow etc), tempoclass (speed categories), key (key it is in), chord_changes (chord list structured)

    changed to good_tbl:
    melid, style, tempoclass, chord_changes (standardised to C major)
    """
    #connection to the database, tbl creation
    con = sqlite3.connect("wjazzd.db")
    tbl = pd.read_sql_query("SELECT melid, style, tempoclass, key, chord_changes FROM solo_info WHERE signature = '4/4'", con)

    #drop missing keys
    tbl = tbl[tbl["key"].str.strip() != ""].reset_index(drop=True)
    #print(tbl.info())

    #creating variable to hold just the chord changes columns
    key_chord_changes = tbl[["key", "chord_changes"]]
    #print(key_chord_changes)

    #create new column as list
    standardised_chords = []
    for key, chord_changes in key_chord_changes.itertuples(index=False):
        standardised_chords.append(parse_chord_changes(key, chord_changes))

    #append to table
    standardtbl = tbl.copy()
    standardtbl["standard_chords"] = standardised_chords

    #delete old rows
    standardtbl = standardtbl.drop(columns=["key", "chord_changes"])

    #drop repeats
    standardtbl = standardtbl.drop_duplicates(subset="standard_chords").reset_index(drop=True)

    #make csv file
    print(standardtbl)
    standardtbl.to_csv("chords.csv", index=False)