from flask import Flask, render_template, request, jsonify
import os
from webcam_detection import run_object_detection
from imageDetection import run_object_detection_image

app = Flask(__name__)

@app.route("/")
def index():
    return render_template("index.html")

@app.route("/run")
def run_detection():
    detections = run_object_detection()
    return jsonify(detections=detections)

@app.route("/run1", methods=["POST"])
def run_detection_image():
    if 'image' not in request.files:
        return "No image uploaded", 400

    image = request.files['image']
    image_path = os.path.join("uploads", image.filename)
    image.save(image_path)

    result = run_object_detection_image(image_path)
    os.remove(image_path)

    return result

if __name__ == "__main__":
    if not os.path.exists("uploads"):
        os.makedirs("uploads")
    app.run(debug=True)
