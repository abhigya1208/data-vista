import pandas as pd
from modules.profiler import profile_dataset

def test_profile_counts():
    df = pd.DataFrame({"a":[1,2,None], "b":["x","y","y"]})
    result = profile_dataset(df)
    assert result["rows"] == 3
    assert result["columns"] == 2
    assert result["missing_cells"] == 1
