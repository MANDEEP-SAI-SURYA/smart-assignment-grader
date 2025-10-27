from flask import Flask, request, jsonify, render_template, session, redirect, url_for
from flask_cors import CORS
import base64
import os
import uuid
from datetime import datetime
import json
import io

local_memory = {"scores": {}}
# Google Cloud Vision API
try:
    from google.cloud import vision
    from google.oauth2 import service_account
    VISION_AVAILABLE = True
except ImportError:
    VISION_AVAILABLE = False
    print("Google Cloud Vision libraries not available.")

app = Flask(__name__)
CORS(app, supports_credentials=True, origins=["http://127.0.0.1:5000", "http://localhost:5000"])
app.secret_key = "random_secret_12345"
# Configuration
UPLOAD_FOLDER = 'uploads'
RESULTS_FOLDER = 'results'
os.makedirs(UPLOAD_FOLDER, exist_ok=True)
os.makedirs(RESULTS_FOLDER, exist_ok=True)

app.config['UPLOAD_FOLDER'] = UPLOAD_FOLDER
app.config['RESULTS_FOLDER'] = RESULTS_FOLDER
app.config['MAX_CONTENT_LENGTH'] = 16 * 1024 * 1024  # 16MB max file size

# Path to your Google Cloud Service Account key file
SERVICE_ACCOUNT_KEY_FILE = 'service-account-key.json'

# Initialize Google Cloud Vision client
if VISION_AVAILABLE:
    try:
        credentials = service_account.Credentials.from_service_account_file(SERVICE_ACCOUNT_KEY_FILE)
        vision_client = vision.ImageAnnotatorClient(credentials=credentials)
        print("Google Cloud Vision client initialized successfully")
    except Exception as e:
        print(f"Error initializing Vision client: {e}")
        VISION_AVAILABLE = False

# Mock database of questions
QUESTIONS = {
    1: "Solve the following differential equation: dy/dx = x² + 3x - 5. Show all your steps clearly.",
    2: "Prove that the square root of 2 is irrational. Show your proof with detailed explanations for each step.",
    3: "Calculate the area of the region bounded by the curves y = x² and y = 2x - x². Include a graph showing the region.",
    4: "Explain the concept of Newton's Laws of Motion and provide real-world examples for each law."
}

def extract_text_with_vision_api(image_data):
    """
    Extract text from image using Google Cloud Vision API
    """
    if not VISION_AVAILABLE:
        return "Google Cloud Vision API is not available. Please check configuration."
    
    try:
        # Remove the data URL prefix if present
        if ',' in image_data:
            image_data = image_data.split(',', 1)[1]
        
        # Decode the base64 image data
        image_bytes = base64.b64decode(image_data)
        
        # Create image object for Vision API
        image = vision.Image(content=image_bytes)
        
        # Perform text detection
        response = vision_client.text_detection(image=image)
        texts = response.text_annotations
        
        if texts:
            return texts[0].description
        else:
            return "No text found in the image."
            
    except Exception as e:
        return f"Error during Vision API processing: {str(e)}"

@app.route('/api/questions', methods=['GET'])
def get_questions():
    """
    Endpoint to retrieve all questions
    """
    return jsonify(QUESTIONS)

@app.route('/api/upload/<int:question_id>', methods=['POST'])
def upload_images(question_id):
    """
    Endpoint to upload images for a specific question and perform OCR using Google Vision API
    """
    if question_id not in QUESTIONS:
        return jsonify({"error": "Question not found"}), 404
    
    try:
        data = request.get_json()
        if not data or 'images' not in data:
            return jsonify({"error": "No images provided"}), 400
        
        images = data['images']
        if not isinstance(images, list):
            return jsonify({"error": "Images should be provided as a list"}), 400
        
        # Create a unique folder for this submission
        timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
        submission_id = f"q{question_id}_{timestamp}_{uuid.uuid4().hex[:8]}"
        submission_folder = os.path.join(app.config['UPLOAD_FOLDER'], submission_id)
        os.makedirs(submission_folder, exist_ok=True)
        
        all_extracted_text = []
        
        # Process each image
        for i, image_data in enumerate(images):
            # Save image to file
            image_filename = f"image_{i+1}.png"
            image_path = os.path.join(submission_folder, image_filename)
            
            # Remove the data URL prefix if present
            if ',' in image_data:
                image_data = image_data.split(',', 1)[1]
            
            with open(image_path, 'wb') as f:
                f.write(base64.b64decode(image_data))
            
            # Extract text from image using Google Vision API
            extracted_text = extract_text_with_vision_api(image_data)
            all_extracted_text.append(extracted_text)
        
        # Combine all extracted text
        combined_text = "\n\n".join(all_extracted_text)
        
        # Save results
        result_data = {
            "question_id": question_id,
            "question_text": QUESTIONS[question_id],
            "submission_id": submission_id,
            "timestamp": timestamp,
            "extracted_text": combined_text,
            "image_count": len(images)
        }
        
        result_filename = f"result_{submission_id}.json"
        result_path = os.path.join(app.config['RESULTS_FOLDER'], result_filename)
        
        with open(result_path, 'w') as f:
            json.dump(result_data, f, indent=4)
        
        return jsonify({
            "message": "Images processed successfully",
            "submission_id": submission_id,
            "extracted_text": combined_text,
            "image_count": len(images)
        })
        
    except Exception as e:
        return jsonify({"error": f"Server error: {str(e)}"}), 500

@app.route('/api/results', methods=['GET'])
def get_results():
    """
    Endpoint to retrieve all processing results
    """
    try:
        results = []
        for filename in os.listdir(app.config['RESULTS_FOLDER']):
            if filename.endswith('.json'):
                with open(os.path.join(app.config['RESULTS_FOLDER'], filename), 'r') as f:
                    result_data = json.load(f)
                    results.append(result_data)
        
        return jsonify(results)
    except Exception as e:
        return jsonify({"error": f"Error reading results: {str(e)}"}), 500

@app.route('/api/results/<int:question_id>', methods=['GET'])
def get_question_results(question_id):
    """
    Endpoint to retrieve results for a specific question
    """
    try:
        results = []
        for filename in os.listdir(app.config['RESULTS_FOLDER']):
            if filename.endswith('.json'):
                with open(os.path.join(app.config['RESULTS_FOLDER'], filename), 'r') as f:
                    result_data = json.load(f)
                    if result_data['question_id'] == question_id:
                        results.append(result_data)
        
        return jsonify(results)
    except Exception as e:
        return jsonify({"error": f"Error reading results: {str(e)}"}), 500
@app.route('/')
def home():
    return render_template('index.html')
@app.route("/api/submit", methods=["POST"])
def submit_assignment():
    """
    Endpoint to submit all answers (from local storage) to Groq for scoring.
    """
    try:
        data = request.get_json()
        if not data or "answers" not in data:
            return jsonify({"error": "No answers provided"}), 400

        answers = data["answers"]

        from groq import Groq
        client = Groq(api_key=os.getenv("GROQ_API_KEY"))

        system_prompt = """
        You are a highly experienced medical examiner evaluating a student's assignment.

        Evaluation rules:
        - Total marks = 100
        - Ignore spelling mistakes and punctuation errors completely.
        - If the question requires references, evaluate them; otherwise, ignore references.
        - If the content is irrelevant, set all scores = 0 and explain in feedback.

        Scoring criteria:
        1. Medical Accuracy (0-40 marks)
        2. Completeness & Coverage (0-30 marks)
        3. Clinical Research (0-20 marks)
        4. Language & Structure (0-10 mark)

        Output ONLY a JSON object with:
        {
          "scores": {
            "medical_accuracy": <0-40>,
            "completeness": <0-30>,
            "clinical_research": <0-20>,
            "language_structure": <0-10>,
            "total_score": <0-100>
          },
          "feedback": {
            "medical_accuracy": "...",
            "completeness": "...",
            "clinical_research": "...",
            "language_structure": "...",
            "overall": "..."
          }
        }
        Dont give any extra text other than json
        """

        response = client.chat.completions.create(
            model="llama-3.1-8b-instant",
            messages=[
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": f"Evaluate these answers:\n{json.dumps(answers, indent=2)}"}
            ]
        )

        # Extract Groq’s JSON response
        raw_output = response.choices[0].message.content.strip()


        try:
            result = json.loads(raw_output)  # Parse the JSON returned by Groq
        except json.JSONDecodeError:
            return jsonify({"error": "Groq returned invalid JSON", "raw_output": raw_output}), 500

        scores = result["scores"]
        feedback = result["feedback"]

        # Save in memory and session
        user_id = session.get("user_id", "default_user")
        local_memory["scores"][user_id] = scores

        session["feedback"] = feedback
        session["score"] = scores

        return jsonify({
    "message": "Evaluation complete",
    "redirect_url": url_for("report_page")
})

    except Exception as e:
        return jsonify({"error": f"Server error: {str(e)}"}), 500


@app.route("/report")
def report_page():
    """Render report.html with latest score + feedback"""
    score = session.get("score", "Not available")
    feedback = session.get("feedback", "No feedback yet.")
    return render_template("report.html", score=score, feedback=feedback)



if __name__ == '__main__':
    app.run(debug=True, host="localhost", port=5000)