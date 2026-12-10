import pandas as pd
from core import make_data, simulate, block

make_data(600, 1).to_csv("data/train.csv", index=False)
make_data(150, 2).to_csv("data/test.csv", index=False)
rep = block("rep"); inner = block("rep"); ripe = block("ripe"); empty = block("empty")
ripe["body"] = [block("harvest")]; empty["body"] = [block("wheat")]
inner["body"] = [ripe, empty, block("water"), block("right")]
rep["body"] = [inner]
programs = [[block("harvest"), block("water"), block("wheat")],
            [block("wheat"), block("water"), block("right"), block("carrot")], [rep]]
pd.DataFrame([simulate(p)[0] for p in programs]).to_csv("data/examples.csv", index=False)
