import pandas as pd
import ast

df = pd.read_csv("chords.csv")

chord_list = []
for x in df["standard_chords"]:
    chord_list.append(ast.literal_eval(x))
df["standard_chords"] = chord_list
print(df.info())