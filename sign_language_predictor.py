import cv2
import mediapipe as mp
import numpy as np
import tensorflow as tf
import pickle
import os

print("="*60)
print("STARTING SIGN LANGUAGE PREDICTOR")
print("="*60)

# Check files
print("\n1. Checking for required files...")
if not os.path.exists('sign_language_model.h5'):
    print("❌ ERROR: sign_language_model.h5 not found!")
    input("Press Enter to exit...")
    exit()

if not os.path.exists('label_encoder.pkl'):
    print("❌ ERROR: label_encoder.pkl not found!")
    input("Press Enter to exit...")
    exit()

print("✅ Files found!")

# Load model
print("\n2. Loading model...")
try:
    # Try to load with compile=False to avoid some compatibility issues
    model = tf.keras.models.load_model('sign_language_model.h5', compile=False)
    
    # Recompile manually
    model.compile(
        optimizer='adam',
        loss='sparse_categorical_crossentropy',
        metrics=['accuracy']
    )
    print("✅ Model loaded!")
except Exception as e:
    print(f"❌ ERROR loading model: {str(e)}")
    print("\nFull error details:")
    import traceback
    traceback.print_exc()
    print("\n💡 SOLUTION: Retrain the model using the updated training script")
    input("\nPress Enter to exit...")
    exit()

# Load label encoder
print("\n3. Loading label encoder...")
try:
    with open('label_encoder.pkl', 'rb') as f:
        label_encoder = pickle.load(f)
    print(f"✅ Label encoder loaded! Classes: {label_encoder.classes_}")
except Exception as e:
    print(f"❌ ERROR loading label encoder: {str(e)}")
    import traceback
    traceback.print_exc()
    input("\nPress Enter to exit...")
    exit()

# Initialize MediaPipe
print("\n4. Initializing MediaPipe...")
mp_hands = mp.solutions.hands
mp_drawing = mp.solutions.drawing_utils
hands = mp_hands.Hands(
    static_image_mode=False,
    max_num_hands=2,
    min_detection_confidence=0.5,
    min_tracking_confidence=0.5
)
print("✅ MediaPipe initialized!")

def normalize_landmarks(landmarks):
    """Normalize landmarks relative to wrist"""
    coords = np.array([[lm.x, lm.y, lm.z] for lm in landmarks])
    wrist = coords[0]
    normalized = coords - wrist
    max_dist = np.max(np.linalg.norm(normalized, axis=1))
    if max_dist > 0:
        normalized = normalized / max_dist
    return normalized.flatten()

def extract_features(image):
    """Extract features from image"""
    image_rgb = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
    results = hands.process(image_rgb)
    
    if not results.multi_hand_landmarks:
        return None, None
    
    # Extract features for 2 hands
    features_list = []
    for hand_landmarks in results.multi_hand_landmarks[:2]:
        hand_features = normalize_landmarks(hand_landmarks.landmark)
        features_list.append(hand_features)
    
    # Pad if only one hand
    while len(features_list) < 2:
        features_list.append(np.zeros(63))
    
    features = np.concatenate(features_list)
    return features, results.multi_hand_landmarks

def predict(features):
    """Predict sign from features"""
    features = features.reshape(1, -1)
    predictions = model.predict(features, verbose=0)
    predicted_class = np.argmax(predictions[0])
    confidence = predictions[0][predicted_class]
    label = label_encoder.inverse_transform([predicted_class])[0]
    return label, confidence

# Main menu
print("\n" + "="*60)
print("READY TO PREDICT!")
print("="*60)
print("\nChoose mode:")
print("1. Test with image file")
print("2. Real-time webcam prediction")
print("3. Exit")

choice = input("\nEnter choice (1, 2, or 3): ")

if choice == '1':
    # Test with image
    print("\n" + "="*60)
    image_path = input("Enter image path: ")
    
    image = cv2.imread(image_path)
    if image is None:
        print(f"❌ Could not read image: {image_path}")
    else:
        print("Processing image...")
        features, hand_landmarks = extract_features(image)
        
        if features is None:
            print("❌ No hand detected in image")
        else:
            label, confidence = predict(features)
            
            # Draw landmarks
            if hand_landmarks:
                for hand_landmark in hand_landmarks:
                    mp_drawing.draw_landmarks(
                        image, hand_landmark, mp_hands.HAND_CONNECTIONS
                    )
            
            print(f"\n✅ Prediction: {label}")
            print(f"📊 Confidence: {confidence*100:.2f}%")
            
            cv2.imshow('Prediction', image)
            print("\nPress any key to close...")
            cv2.waitKey(0)
            cv2.destroyAllWindows()

elif choice == '2':
    # Real-time webcam
    print("\n" + "="*60)
    print("🎥 Starting webcam...")
    print("Press 'q' to quit")
    print("="*60)
    
    cap = cv2.VideoCapture(1)
    
    if not cap.isOpened():
        print("❌ Could not open webcam")
    else:
        while True:
            ret, frame = cap.read()
            if not ret:
                break
            
            # Flip frame horizontally
            frame = cv2.flip(frame, 1)
            
            # Extract features
            features, hand_landmarks = extract_features(frame)
            
            if features is not None:
                # Predict
                label, confidence = predict(features)
                
                # Draw landmarks
                for hand_landmark in hand_landmarks:
                    mp_drawing.draw_landmarks(
                        frame, hand_landmark, mp_hands.HAND_CONNECTIONS
                    )
                
                # Display prediction
                text = f"{label} ({confidence*100:.1f}%)"
                cv2.putText(
                    frame, text, (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1.5, (0, 255, 0), 3
                )
            else:
                cv2.putText(
                    frame, "No hand detected", (10, 50),
                    cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 0, 255), 2
                )
            
            cv2.imshow('Sign Language Recognition', frame)
            
            if cv2.waitKey(1) & 0xFF == ord('q'):
                break
        
        cap.release()
        cv2.destroyAllWindows()
        print("\n✅ Webcam closed")

elif choice == '3':
    print("\n👋 Goodbye!")
else:
    print("\n❌ Invalid choice")

# Cleanup
hands.close()
print("\n✅ Done!")
input("\nPress Enter to exit...")