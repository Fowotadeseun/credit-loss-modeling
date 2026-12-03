"""Download the two public datasets from the Hugging Face Hub into data/."""
from huggingface_hub import hf_hub_download, snapshot_download

# LendingClub accepted loans, 2007 to 2018 Q4 (CC0), about 1.7 GB.
hf_hub_download("codesignal/lending-club-loan-accepted", "accepted_2007_to_2018Q4.csv",
                repo_type="dataset", local_dir="data/lendingclub")

# Fannie Mae Single-Family Loan Performance data, acquisition quarters 2005 Q1 to 2008 Q4, about 2.8 GB.
patterns = [f"parquet/{y}Q{q}.parquet/*.parquet" for y in (2005, 2006, 2007, 2008) for q in (1, 2, 3, 4)]
snapshot_download("Alej0909/fannie-mae-loan-performance-raw", repo_type="dataset",
                  local_dir="data/fnma", allow_patterns=patterns, max_workers=4)
print("done")
