import os
db_path = r'c:\Users\M R\Downloads\Cervicalcanceranalysis (1)\Cervicalcanceranalysis\cervical_analysis.db'
if os.path.exists(db_path):
    os.remove(db_path)
    print(f"Deleted {db_path}")
else:
    print(f"{db_path} not found")
