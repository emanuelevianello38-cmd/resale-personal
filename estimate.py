from flask import Flask, request, jsonify
from PIL import Image, ImageStat, ImageFilter
import io, requests, re, numpy as np, time
from bs4 import BeautifulSoup
from transformers import CLIPProcessor, CLIPModel
import torch
from functools import lru_cache

app = Flask(__name__)

print("Loading AI model... (30 seconds first time)")
clip_model = CLIPModel.from_pretrained("openai/clip-vit-base-patch32")
clip_processor = CLIPProcessor.from_pretrained("openai/clip-vit-base-patch32")
print("AI Ready! Go to http://127.0.0.1:8080 in browser")

@lru_cache(maxsize=5000)
def get_prices(keyword):
    prices = []
    q = keyword.replace(' ', '+').lower()

    # eBay Sold
    try:
        url = f"https://www.ebay.com/sch/i.html?_nkw={q}&LH_Sold=1&LH_Complete=1&_ipg=200"
        headers = {'User-Agent': 'Mozilla/5.0'}
        time.sleep(1)
        r = requests.get(url, headers=headers, timeout=15)
        soup = BeautifulSoup(r.text, 'html.parser')
        for span in soup.select('.s-item__price'):
            nums = re.findall(r'\d+\.?\d*', span.get_text())
            for n in nums:
                val = float(n)
                if 1 < val < 10000:
                    prices.append(val)
    except: pass

    # Google Shopping
    try:
        url = f"https://www.google.com/search?tbm=shop&q={q}+used"
        headers = {'User-Agent': 'Mozilla/5.0'}
        time.sleep(1)
        r = requests.get(url, headers=headers, timeout=15)
        soup = BeautifulSoup(r.text, 'html.parser')
        for span in soup.find_all('span'):
            txt = span.get_text()
            if '$' in txt and len(txt) < 25:
                nums = re.findall(r'\d+\.?\d*', txt)
                for n in nums:
                    val = float(n)
                    if 1 < val < 10000:
                        prices.append(val)
    except: pass

    return sorted(list(set(prices)))[:100]

def get_condition(img):
    gray = img.convert('L')
    stat = ImageStat.Stat(gray)
    brightness = stat.mean[0] / 255 * 100
    arr = np.array(gray)
    lap = np.abs(np.diff(arr, axis=0)).std() + np.abs(np.diff(arr, axis=1)).std()
    sharpness = min(lap / 50, 100)
    edges = gray.filter(ImageFilter.FIND_EDGES)
    edge_density = np.array(edges).mean() / 255 * 100
    score = brightness * 0.3 + sharpness * 0.4 - edge_density * 0.3
    return max(10, min(100, round(score, 1)))

@app.route('/estimate', methods=['POST'])
def estimate():
    name = request.form.get('product_name', '').strip()
    file = request.files.get('file')
    if not name or not file:
        return jsonify({"error": "Need product_name + file"}), 400

    img = Image.open(file.stream).convert('RGB')

    inputs = clip_processor(text=[name], images=img, return_tensors="pt", padding=True)
    with torch.no_grad():
        prob = clip_model(**inputs).logits_per_image.softmax(dim=1).item()
    if prob < 0.15:
        return jsonify({"error": f"Photo doesn't match '{name}'"}), 400

    condition = get_condition(img)
    prices = get_prices(name)

    if len(prices) < 3:
        return jsonify({
            "product": name,
            "condition": condition,
            "confidence": round(prob * 100, 1),
            "min_price_usd": "N/A",
            "max_price_usd": "N/A",
            "listings": 0,
            "explanation": "No sold listings"
        })

    p10, p50, p90 = np.percentile(prices, [10, 50, 90])
    factor = condition / 100
    est = p50 * factor
    min_p = max(prices[0], est * 0.7)
    max_p = min(prices[-1], est * 1.3)

    return jsonify({
        "product": name,
        "condition": condition,
        "confidence": round(prob * 100, 1),
        "min_price_usd": round(min_p, 2),
        "max_price_usd": round(max_p, 2),
        "listings": len(prices),
        "explanation": f"Condition {condition}/100 → {int(factor*100)}% of market"
    })

@app.route('/')
def home():
    return "<h1>AI Running</h1><p>Open index.html in browser</p>"

if __name__ == '__main__':
    app.run(host='127.0.0.1', port=8080, debug=False)
