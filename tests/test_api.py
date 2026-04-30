from fastapi.testclient import TestClient
from api.main import app
import io
from PIL import Image

client = TestClient(app)

def test_health_check():
    """Verify the API is online."""
    response = client.get("/health")
    assert response.status_code == 200
    assert response.json() == {"status": "operational", "version": "2.1"}

def test_predict_endpoint_mock_image():
    """Verify the /predict endpoint accepts an image and returns expected schema."""
    # Create a dummy 384x384 image in memory
    img = Image.new('RGB', (384, 384), color = 'pink')
    img_byte_arr = io.BytesIO()
    img.save(img_byte_arr, format='JPEG')
    img_byte_arr.seek(0)
    
    response = client.post(
        "/api/v1/predict",
        files={"file": ("dummy.jpg", img_byte_arr, "image/jpeg")},
        data={"risk_threshold": 10}
    )
    
    assert response.status_code == 200
    json_data = response.json()
    
    # Check that our ensemble keys exist in the response
    assert "efficientnet_prob" in json_data
    assert "swin_prob" in json_data
    assert "rf_prob" in json_data
    assert "meta_score" in json_data
    assert "final_decision" in json_data
    
    # Validate decision logic bounds
    assert json_data["final_decision"] in ["BENIGN", "MALIGNANT"]