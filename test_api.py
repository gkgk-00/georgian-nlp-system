import json
import sys
import urllib.request

if hasattr(sys.stdout, "reconfigure"):
    sys.stdout.reconfigure(encoding="utf-8")


def send_post(endpoint: str, payload: dict):
    url = f"http://127.0.0.1:8000{endpoint}"
    data = json.dumps(payload, ensure_ascii=False).encode("utf-8")
    req = urllib.request.Request(url, data=data, headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req) as resp:
        result = json.loads(resp.read().decode("utf-8"))
    print(f"\n=== POST {endpoint} ===")
    print(json.dumps(result, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    
    send_post("/fst", {"word": "ქალაქებში"})
    send_post("/spellcheck", {"text": "ბავშვები ეზოში თამაშობს."})
    send_post("/fol", {"sentence": "ყველა ექიმი არის სპეციალისტი."})
    send_post("/g2p", {"text": "უნივერსიტეტი"})
    send_post("/qa", {"question": "ვინ ესწრება იმ ღონისძიებას, რომელიც თბილისში დღეს გაიხსნა?", "multi_hop": True})
    send_post("/translate", {"sentence": "სტუდენტმა ამოცანა ამოხსნა.", "direction": "ka-en"})