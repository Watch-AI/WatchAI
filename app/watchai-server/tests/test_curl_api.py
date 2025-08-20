import requests
from base64 import b64encode
import yaml

ENDPOINT = "http://127.0.0.1:7860//gradio_api/call/topk"


def test_post_get():
    with open(
        "data/raw/汉米尔顿/H32659151/官方图(1张)/2974416106847356.jpg", "rb"
    ) as f:
        b64 = b64encode(f.read())

    topk = 2
    data = {
        "data": [
            {
                "url": "data:image/jpeg;base64," + b64.decode(),
                "meta": {"_type": "gradio.FileData"},
            },
            topk,
        ]
    }
    with requests.post(ENDPOINT, json=data) as r:
        rjson = r.json()

    event_id: str = rjson["event_id"]
    print(event_id)

    # sleep(6)
    with requests.get(ENDPOINT + "/" + event_id) as r:
        text = r.text.removeprefix("event: complete").strip()

    result, = yaml.safe_load(text)["data"]
    assert len(result) == topk
    assert result[0]["brand"] == "汉米尔顿"
    assert result[0]["model"] == "H32659151"


if __name__ == "__main__":
    test_post_get()
