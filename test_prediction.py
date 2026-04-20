"""Test model prediction via HTTP to running Flask server."""
import urllib.request
import urllib.parse
import json
import io
import os

# Create a minimal JPEG test image (100x100 skin-colored)
try:
    from PIL import Image, ImageDraw
    import numpy as np
    img = Image.new('RGB', (224, 224), color=(210, 160, 130))  # skin-like color
    draw = ImageDraw.Draw(img)
    # Add some variation
    for i in range(20):
        x = (i * 37) % 224
        y = (i * 53) % 224
        draw.ellipse([x, y, x+20, y+20], fill=(180+i*3, 100+i*2, 90+i))
    img_bytes = io.BytesIO()
    img.save(img_bytes, 'JPEG', quality=85)
    img_bytes = img_bytes.getvalue()
    print(f"Test image size: {len(img_bytes)/1024:.1f} KB")
except Exception as e:
    print(f"PIL error: {e}")
    # Use a real image instead
    archive = os.path.join(os.path.dirname(__file__), 'archive', 'HAM10000_images_part_1')
    test_img = sorted(os.listdir(archive))[0]
    with open(os.path.join(archive, test_img), 'rb') as f:
        img_bytes = f.read()
    print(f"Using real image: {test_img}, size: {len(img_bytes)/1024:.1f} KB")

# Build multipart form data
boundary = b'testboundary'
body = (
    b'--' + boundary + b'\r\n'
    b'Content-Disposition: form-data; name="file"; filename="test.jpg"\r\n'
    b'Content-Type: image/jpeg\r\n\r\n'
    + img_bytes
    + b'\r\n--' + boundary + b'--\r\n'
)

# First login
login_data = urllib.parse.urlencode({'username': 'admin', 'password': 'admin'}).encode()
opener = urllib.request.build_opener(urllib.request.HTTPCookieProcessor())
login_req = urllib.request.Request('http://127.0.0.1:5000/login', data=login_data, method='POST')
login_req.add_header('Content-Type', 'application/x-www-form-urlencoded')
try:
    opener.open(login_req)
    print("Login: OK")
except Exception as e:
    print(f"Login redirect: {e}")

# Make prediction
req = urllib.request.Request(
    'http://127.0.0.1:5000/predict',
    data=body,
    method='POST'
)
req.add_header('Content-Type', f'multipart/form-data; boundary={boundary.decode()}')
req.add_header('Content-Length', str(len(body)))

try:
    resp = opener.open(req)
    result = json.loads(resp.read())
    print("\n=== MODEL PREDICTION RESULT ===")
    print(f"Predicted class:  {result.get('predicted_class')}")
    print(f"Confidence:       {result.get('confidence'):.2f}%")
    print(f"Risk level:       {result.get('risk_level')}")
    print(f"ICD code:         {result.get('icd', 'N/A')}")
    print("\nTop-3 predictions:")
    for cls, conf in result.get('top3', []):
        print(f"  {cls}: {conf:.2f}%")
    if result.get('confidence', 100) < 50:
        print("\n[!] Low confidence — model uncertain (may be out-of-distribution)")
    else:
        print("\n[OK] Prediction looks valid")
    print(f"\nSoftmax sum check: {sum(c for _,c in result.get('top3',[])):.1f}% (top-3 only)")
except Exception as e:
    print(f"Prediction error: {e}")
