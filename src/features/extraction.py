import numpy as np
import cv2
from skimage.feature import graycomatrix, graycoprops

def extract_color_features(image_cv2):
    """Extracts mean and std dev for RGB and HSV color spaces."""
    hsv = cv2.cvtColor(image_cv2, cv2.COLOR_BGR2HSV)
    features = []
    for img in [image_cv2, hsv]:
        for i in range(3): # For each channel
            features.append(np.mean(img[:, :, i]))
            features.append(np.std(img[:, :, i]))
    return features

def extract_texture_features(image_cv2):
    """Extracts GLCM texture features (Contrast, Correlation, Energy, Homogeneity)."""
    gray = cv2.cvtColor(image_cv2, cv2.COLOR_BGR2GRAY)
    # 256 levels, 1 pixel distance, 0 degrees
    glcm = graycomatrix(gray, distances=[1], angles=[0], levels=256, symmetric=True, normed=True)
    
    contrast = graycoprops(glcm, 'contrast')[0, 0]
    correlation = graycoprops(glcm, 'correlation')[0, 0]
    energy = graycoprops(glcm, 'energy')[0, 0]
    homogeneity = graycoprops(glcm, 'homogeneity')[0, 0]
    
    return [contrast, correlation, energy, homogeneity]

def extract_asymmetry(image_cv2):
    """Calculates a simple asymmetry index using image moments on a thresholded mask."""
    gray = cv2.cvtColor(image_cv2, cv2.COLOR_BGR2GRAY)
    _, mask = cv2.threshold(gray, 127, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)
    
    moments = cv2.moments(mask)
    if moments['m00'] == 0:
        return [0.0]
        
    # Calculate centroid
    cx = int(moments['m10'] / moments['m00'])
    cy = int(moments['m01'] / moments['m00'])
    
    # Asymmetry based on bounding box centering
    x, y, w, h = cv2.boundingRect(mask)
    asym_x = abs((x + w/2) - cx) / w if w > 0 else 0
    asym_y = abs((y + h/2) - cy) / h if h > 0 else 0
    
    return [asym_x + asym_y]

def get_all_handcrafted_features(image_path):
    """Master function to return a 1D vector of all features."""
    img = cv2.imread(image_path)
    if img is None:
        raise ValueError(f"Could not read image at {image_path}")
    
    img = cv2.resize(img, (224, 224)) # Standardize size for feature extraction
    
    color = extract_color_features(img)
    texture = extract_texture_features(img)
    asymmetry = extract_asymmetry(img)
    
    # Concatenate into a single feature vector
    feature_vector = np.concatenate([color, texture, asymmetry])
    return feature_vector.reshape(1, -1)