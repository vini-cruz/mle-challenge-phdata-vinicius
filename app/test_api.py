import requests
import pandas as pd

# my endpoint
URL = "http://127.0.0.1:8000/predict"

df = pd.read_csv("./data/future_unseen_examples.csv")
examples = df.sample(n=5, random_state=1)

# send some examples
for index, row in examples.iterrows():
    payload = row.to_dict()

    print(f"House {index} from examples")   
    
    # print("Payload:")
    # for k, v in payload.items():
    #     print(f"  {k}: {v}")
    
    response = requests.post(URL, json=payload)
    print("Responde:")
    print(response.json())
    print("\n------\n")